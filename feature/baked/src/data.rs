use helio_mesh_api::{baked_object_row, LightmapRegion};

use crate::bake::{CachedAtlasRegion, CachedLightmap, CachedProbes};

/// What a bake of the light left on the GPU, read by its passes
/// ([`crate::BakedLightingFeature`]) for as long as the host keeps it
/// installed ([`crate::BakedLighting`]).
pub struct BakedData {
    pub(crate) lightmap: Option<Lightmap>,
    pub(crate) reflection: Option<Reflection>,
}

/// The lightmap atlas: indirect irradiance (not divided by pi) per texel,
/// and each object's region by `static_objects` row.
pub(crate) struct Lightmap {
    _texture: wgpu::Texture,
    pub(crate) view: wgpu::TextureView,
    pub(crate) sampler: wgpu::Sampler,
    /// `helio_mesh_api::LIGHTMAP_REGIONS`: one [`LightmapRegion`] per object
    /// row up to the highest baked one; rows without a lightmap are zero.
    pub(crate) regions: wgpu::Buffer,
}

/// The baked reflection probes: one cube array, six layers a probe.
pub(crate) struct Reflection {
    _texture: wgpu::Texture,
    pub(crate) view: wgpu::TextureView,
    pub(crate) sampler: wgpu::Sampler,
}

/// The baked regions as [`LightmapRegion`]s indexed by object row (a baked
/// mesh's id is its object's row, [`helio_mesh_api::bake_mesh_id`]), with
/// half-texel-inset clamps so bilinear filtering never reads a neighbouring
/// region. Always at least one (zero) region.
pub(crate) fn object_regions(
    regions: &[CachedAtlasRegion],
    (atlas_w, atlas_h): (u32, u32),
) -> Vec<LightmapRegion> {
    let half = [0.5 / atlas_w.max(1) as f32, 0.5 / atlas_h.max(1) as f32];
    let placed = || {
        regions
            .iter()
            .filter_map(|r| Some((baked_object_row(r.mesh_id)? as usize, r)))
    };
    let rows = placed().map(|(row, _)| row + 1).max().unwrap_or(1);
    let mut out = vec![LightmapRegion::default(); rows];
    for (row, r) in placed() {
        out[row] = LightmapRegion {
            offset: r.uv_offset,
            scale: r.uv_scale,
            clamp_min: [r.uv_offset[0] + half[0], r.uv_offset[1] + half[1]],
            clamp_max: [
                r.uv_offset[0] + r.uv_scale[0] - half[0],
                r.uv_offset[1] + r.uv_scale[1] - half[1],
            ],
        };
    }
    out
}

impl BakedData {
    /// Whether the bake holds a lightmap (the graph then requests
    /// `helio_mesh_api::LIGHTMAP_UV`).
    pub fn has_lightmap(&self) -> bool {
        self.lightmap.is_some()
    }

    // ── Upload cached data to the renderer's device ───────────────────────

    pub(crate) fn upload_to_gpu(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        lm: Option<CachedLightmap>,
        probes: Option<CachedProbes>,
    ) -> Self {
        Self {
            lightmap: None,
            reflection: None,
        }
        .with_lightmap(device, queue, lm)
        .with_probes(device, queue, probes)
    }

    fn with_lightmap(
        mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        lm: Option<CachedLightmap>,
    ) -> Self {
        let Some(lm) = lm else { return self };

        // Always upload as Rgba16Float — universally filterable on all backends (Vulkan, DX12,
        // Metal, WebGPU) without requiring FLOAT32_FILTERABLE. Full HDR range up to ~65504
        // is more than sufficient for lightmap irradiance values in any practical scene.
        // This also halves VRAM usage vs Rgba32Float.
        let format = wgpu::TextureFormat::Rgba16Float;
        let bytes_per_row = lm.width * 8; // 4 channels × 2 bytes (f16)

        // If the bake cache stored f32 data, convert each channel to f16 before upload.
        // Otherwise the texels are already f16 bytes and can be used directly.
        let converted: Vec<u8>;
        let texels: &[u8] = if lm.is_f32 {
            let src: &[f32] = bytemuck::cast_slice(&lm.texels);
            let dst: Vec<u16> = src
                .iter()
                .map(|&v| half::f16::from_f32(v).to_bits())
                .collect();
            converted = bytemuck::cast_slice::<u16, u8>(&dst).to_vec();
            &converted
        } else {
            &lm.texels
        };

        let tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("Baked Lightmap"),
            size: wgpu::Extent3d {
                width: lm.width,
                height: lm.height,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
            texture_binding_view_dimension: None,
        });
        queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: &tex,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            texels,
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(bytes_per_row),
                rows_per_image: Some(lm.height),
            },
            wgpu::Extent3d {
                width: lm.width,
                height: lm.height,
                depth_or_array_layers: 1,
            },
        );
        let view = tex.create_view(&Default::default());
        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("Baked Lightmap Sampler"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::MipmapFilterMode::Nearest,
            ..Default::default()
        });
        log::info!(
            "[baked-light] Uploaded lightmap atlas ({}×{}, {:?}) to GPU.",
            lm.width,
            lm.height,
            format
        );
        let regions = object_regions(&lm.atlas_regions, (lm.width, lm.height));
        let regions_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Lightmap regions"),
            size: std::mem::size_of_val(regions.as_slice()) as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        queue.write_buffer(&regions_buf, 0, bytemuck::cast_slice(&regions));
        self.lightmap = Some(Lightmap {
            _texture: tex,
            view,
            sampler,
            regions: regions_buf,
        });
        self
    }

    fn with_probes(
        mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        probes: Option<CachedProbes>,
    ) -> Self {
        let Some(probes) = probes else { return self };
        if probes.positions.is_empty() {
            return self;
        }

        let probe_count = probes.positions.len() as u32;
        let res = probes.face_resolution;
        let format = if probes.is_rgbe {
            wgpu::TextureFormat::Rgba8Unorm
        } else {
            wgpu::TextureFormat::Rgba32Float
        };
        let bytes_per_pixel = if probes.is_rgbe { 4u32 } else { 16u32 };

        // One cube array covering every baked probe: layer 6*i..6*i+6 is probe
        // i's faces, which is what GpuReflectionCapture.cubemap_index selects.
        let tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("Baked Reflection Cubemap Array"),
            size: wgpu::Extent3d {
                width: res,
                height: res,
                depth_or_array_layers: 6 * probe_count,
            },
            mip_level_count: probes.mip_levels,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
            texture_binding_view_dimension: None,
        });

        // Each probe's slice of face_data is laid out [mip][face], so walk it
        // per probe and clamp to that probe's slice — running the cursor past
        // bytes_per_probe would bleed one probe's mips into the next.
        for probe in 0..probe_count as usize {
            let probe_start = probe * probes.bytes_per_probe;
            let probe_end = (probe_start + probes.bytes_per_probe).min(probes.face_data.len());
            let mut offset = probe_start;
            for mip in 0..probes.mip_levels {
                let mip_res = (res >> mip).max(1);
                let face_bytes = (mip_res * mip_res * bytes_per_pixel) as usize;
                for face in 0..6u32 {
                    let end = (offset + face_bytes).min(probe_end);
                    if end <= offset {
                        break;
                    }
                    queue.write_texture(
                        wgpu::TexelCopyTextureInfo {
                            texture: &tex,
                            mip_level: mip,
                            origin: wgpu::Origin3d {
                                x: 0,
                                y: 0,
                                z: probe as u32 * 6 + face,
                            },
                            aspect: wgpu::TextureAspect::All,
                        },
                        &probes.face_data[offset..end],
                        wgpu::TexelCopyBufferLayout {
                            offset: 0,
                            bytes_per_row: Some(mip_res * bytes_per_pixel),
                            rows_per_image: Some(mip_res),
                        },
                        wgpu::Extent3d {
                            width: mip_res,
                            height: mip_res,
                            depth_or_array_layers: 1,
                        },
                    );
                    offset = end;
                }
            }
        }

        let view = tex.create_view(&wgpu::TextureViewDescriptor {
            label: Some("Baked Reflection View"),
            dimension: Some(wgpu::TextureViewDimension::CubeArray),
            ..Default::default()
        });
        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("Baked Reflection Sampler"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            address_mode_w: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::MipmapFilterMode::Linear,
            ..Default::default()
        });

        log::info!(
            "[baked-light] Uploaded {} reflection probe(s) ({}×{}, {} mips) to GPU.",
            probe_count,
            res,
            res,
            probes.mip_levels
        );
        self.reflection = Some(Reflection {
            _texture: tex,
            view,
            sampler,
        });
        self
    }
}

#[cfg(test)]
mod tests {
    use helio_mesh_api::bake_mesh_id;

    use super::*;

    /// A mesh id recovers to its object row at the region the drawer reads.
    #[test]
    fn mesh_ids_land_at_their_object_rows() {
        let regions: Vec<_> = [7u32, 2]
            .iter()
            .map(|&row| CachedAtlasRegion {
                mesh_id: *bake_mesh_id(row).as_bytes(),
                uv_offset: [0.5, 0.25],
                uv_scale: [0.25, 0.25],
            })
            .chain([CachedAtlasRegion {
                mesh_id: [0; 16],
                uv_offset: [0.0, 0.0],
                uv_scale: [1.0, 1.0],
            }])
            .collect();
        let dense = object_regions(&regions, (1024, 1024));
        assert_eq!(dense.len(), 8);
        assert_eq!(dense[7].offset, [0.5, 0.25]);
        assert_eq!(dense[2].scale, [0.25, 0.25]);
        assert_eq!(dense[0], LightmapRegion::default(), "nil ids get no region");
        let half = 0.5 / 1024.0;
        assert_eq!(dense[7].clamp_min, [0.5 + half, 0.25 + half]);
        assert_eq!(dense[7].clamp_max, [0.75 - half, 0.5 - half]);
    }
}
