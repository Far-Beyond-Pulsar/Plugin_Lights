//! The closed form's table: linearly transformed cosines fitted to the
//! frame's specular lobe (`assets/ltc_ggx.bin`, written by the lights'
//! `lights_ltc_gen` tool, which documents the fit and the layout; its test
//! regenerates and compares it). Read in WGSL by [`crate::LIGHT_LTC_SNIPPET`]
//! (`light_ltc`) bound as `ltc_table`.

/// Entries along each axis (roughness, `sqrt(1 - cos_o)`); WGSL
/// `LIGHT_LTC_SIZE`.
pub const LTC_SIZE: u32 = 64;

/// The table: `LTC_SIZE^2` `Rgba32Float` texels (`M^-1`), row (`sqrt(1 -
/// cos_o)`) then column (roughness), little-endian. The lobe's magnitude is
/// the frame's (`bsdf_albedo`), not the table's.
pub const LTC_TABLE: &[u8] = include_bytes!("../assets/ltc_ggx.bin");

const _: () = assert!(LTC_TABLE.len() == (LTC_SIZE * LTC_SIZE) as usize * 16);

/// The table as the texture `light_ltc` binds (`ltc_table`:
/// `texture_2d<f32>`, loaded without a sampler). Small (64 KiB): a reader
/// makes it once, when it is created.
pub fn ltc_table(device: &wgpu::Device, queue: &wgpu::Queue) -> wgpu::TextureView {
    let size = wgpu::Extent3d {
        width: LTC_SIZE,
        height: LTC_SIZE,
        depth_or_array_layers: 1,
    };
    let texture = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("Lights LTC table"),
        size,
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba32Float,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
        texture_binding_view_dimension: None,
    });
    queue.write_texture(
        texture.as_image_copy(),
        LTC_TABLE,
        wgpu::TexelCopyBufferLayout {
            offset: 0,
            bytes_per_row: Some(LTC_SIZE * 16),
            rows_per_image: Some(LTC_SIZE),
        },
        size,
    );
    texture.create_view(&Default::default())
}

/// `ltc_table`'s layout entry at `binding` (fragment or compute: a
/// non-filterable float 2D texture).
pub fn ltc_table_layout_entry(
    binding: u32,
    visibility: wgpu::ShaderStages,
) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility,
        ty: wgpu::BindingType::Texture {
            sample_type: wgpu::TextureSampleType::Float { filterable: false },
            view_dimension: wgpu::TextureViewDimension::D2,
            multisampled: false,
        },
        count: None,
    }
}
