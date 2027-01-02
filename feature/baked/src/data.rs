use std::collections::HashMap;
use std::sync::Mutex;

use helio_mesh_api::LightmapRegion;

use crate::scene::SurfaceKey;
use crate::store::{Cubes, Lightmap};
use crate::Bake;

/// A [`Bake`] on the GPU, read by the bake's passes ([`crate::BakeFeature`])
/// for as long as the host keeps it installed ([`crate::BakedLighting`]).
pub struct BakedData {
    pub(crate) lightmap: Option<BakedLightmap>,
    pub(crate) reflection: Option<Reflection>,
}

pub(crate) struct BakedLightmap {
    /// Irradiance over pi: all but what emitting surfaces a light sampler
    /// draws give, which `emitters` holds.
    pub light: wgpu::TextureView,
    pub emitters: Option<wgpu::TextureView>,
    pub sampler: wgpu::Sampler,
    placed: HashMap<SurfaceKey, LightmapRegion>,
    /// `helio_mesh_api::LIGHTMAP_REGIONS`: a region an object row, zero for a
    /// row without a lightmap.
    pub regions: Mutex<wgpu::Buffer>,
}

/// The captures' cubes: a cube array, black at layer 0 (the sky's).
pub(crate) struct Reflection {
    pub view: wgpu::TextureView,
    pub sampler: wgpu::Sampler,
}

const FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgb9e5Ufloat;

fn sampler(device: &wgpu::Device, label: &str) -> wgpu::Sampler {
    device.create_sampler(&wgpu::SamplerDescriptor {
        label: Some(label),
        address_mode_u: wgpu::AddressMode::ClampToEdge,
        address_mode_v: wgpu::AddressMode::ClampToEdge,
        address_mode_w: wgpu::AddressMode::ClampToEdge,
        mag_filter: wgpu::FilterMode::Linear,
        min_filter: wgpu::FilterMode::Linear,
        mipmap_filter: wgpu::MipmapFilterMode::Linear,
        ..Default::default()
    })
}

fn texture(
    device: &wgpu::Device,
    label: &str,
    [width, height, layers]: [u32; 3],
    mips: u32,
) -> wgpu::Texture {
    device.create_texture(&wgpu::TextureDescriptor {
        label: Some(label),
        size: wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: layers,
        },
        mip_level_count: mips,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: FORMAT,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
        texture_binding_view_dimension: None,
    })
}

/// Writes `texels`, in rows of `size[0]`, to mip `mip` of `texture` from layer
/// `layer` on.
fn write(
    queue: &wgpu::Queue,
    texture: &wgpu::Texture,
    mip: u32,
    layer: u32,
    size: [u32; 3],
    texels: &[u32],
) {
    queue.write_texture(
        wgpu::TexelCopyTextureInfo {
            texture,
            mip_level: mip,
            origin: wgpu::Origin3d {
                x: 0,
                y: 0,
                z: layer,
            },
            aspect: wgpu::TextureAspect::All,
        },
        bytemuck::cast_slice(texels),
        wgpu::TexelCopyBufferLayout {
            offset: 0,
            bytes_per_row: Some(size[0] * 4),
            rows_per_image: Some(size[1]),
        },
        wgpu::Extent3d {
            width: size[0],
            height: size[1],
            depth_or_array_layers: size[2],
        },
    );
}

fn regions_buffer(device: &wgpu::Device, rows: usize) -> wgpu::Buffer {
    device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("Lightmap regions"),
        size: (rows.max(1) * size_of::<LightmapRegion>()) as u64,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    })
}

impl BakedLightmap {
    fn new(device: &wgpu::Device, queue: &wgpu::Queue, lightmap: &Lightmap) -> Self {
        let size = [lightmap.size[0], lightmap.size[1], 1];
        let layer = |label: &str, texels: &[u32]| {
            let texture = texture(device, label, size, 1);
            write(queue, &texture, 0, 0, size, texels);
            texture.create_view(&Default::default())
        };
        Self {
            light: layer("Baked lightmap", &lightmap.light),
            emitters: lightmap
                .emitters
                .as_ref()
                .map(|texels| layer("Baked emitters' light", texels)),
            sampler: sampler(device, "Baked lightmap"),
            placed: lightmap.regions.iter().copied().collect(),
            regions: Mutex::new(regions_buffer(device, 1)),
        }
    }
}

impl Reflection {
    fn new(device: &wgpu::Device, queue: &wgpu::Queue, cubes: &Cubes) -> Self {
        let mips = crate::cubes::mips(cubes.face);
        let layers = 6 * (cubes.captures.len() as u32 + 1);
        let texture = texture(
            device,
            "Baked reflection cubes",
            [cubes.face, cubes.face, layers],
            mips,
        );
        for (cube, texels) in (1..).zip(cubes.texels.chunks_exact(cubes.cube_texels())) {
            let mut from = 0;
            for mip in 0..mips {
                let side = cubes.face >> mip;
                let to = from + (6 * side * side) as usize;
                let size = [side, side, 6];
                write(queue, &texture, mip, 6 * cube, size, &texels[from..to]);
                from = to;
            }
        }
        Self {
            view: texture.create_view(&wgpu::TextureViewDescriptor {
                label: Some("Baked reflection cubes"),
                dimension: Some(wgpu::TextureViewDimension::CubeArray),
                ..Default::default()
            }),
            sampler: sampler(device, "Baked reflection cubes"),
        }
    }
}

impl BakedData {
    /// `bake` on the GPU, its surfaces at no rows yet ([`Self::place`]).
    pub fn upload(device: &wgpu::Device, queue: &wgpu::Queue, bake: &Bake) -> Self {
        // More captures than the device's textures have layers stay unbaked.
        let most = device.limits().max_texture_array_layers;
        let cubes = bake.cubes.as_ref().filter(|cubes| {
            let fits = 6 * (cubes.captures.len() as u32 + 1) <= most;
            if !fits {
                log::warn!(
                    "[helio-bake] {} reflection captures: more than this GPU's {most} texture layers hold, so none shows",
                    cubes.captures.len()
                );
            }
            fits
        });
        Self {
            lightmap: bake
                .lightmap
                .as_ref()
                .map(|lightmap| BakedLightmap::new(device, queue, lightmap)),
            reflection: cubes.map(|cubes| Reflection::new(device, queue, cubes)),
        }
    }

    /// Says which `static_objects` rows show which surfaces: all of them, for
    /// those named no more keep no lightmap. For when they change, not every
    /// frame.
    pub fn place(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        rows: impl Iterator<Item = (SurfaceKey, u32)>,
    ) {
        let Some(lightmap) = &self.lightmap else {
            return;
        };
        let mut regions = vec![LightmapRegion::default()];
        for (key, row) in rows {
            let Some(region) = lightmap.placed.get(&key) else {
                continue;
            };
            let row = row as usize;
            if regions.len() <= row {
                regions.resize(row + 1, LightmapRegion::default());
            }
            regions[row] = *region;
        }
        let mut buffer = lightmap.regions.lock().unwrap();
        let bytes: &[u8] = bytemuck::cast_slice(&regions);
        // Rows past the last placed one stay out of a buffer as long as needed.
        if buffer.size() != bytes.len() as u64 {
            *buffer = regions_buffer(device, regions.len());
        }
        queue.write_buffer(&buffer, 0, bytes);
    }

    /// Whether the bake holds a lightmap (the graph then requests
    /// `helio_mesh_api::LIGHTMAP_UV`).
    pub fn has_lightmap(&self) -> bool {
        self.lightmap.is_some()
    }
}
