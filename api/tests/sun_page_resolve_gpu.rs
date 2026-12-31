//! A drawn view's pages copied into a layer's atlas on a real device: each
//! page lands where its physical page is, holding the distance from the near
//! plane, and no caster stays "none".

use helio_light_api::{
    SunDrawPage, SunPageDraw, SunPageResolve, SUN_DRAW_SIDE, SUN_OCCLUSION_ATLAS_PAGES,
    SUN_OCCLUSION_ATLAS_SIDE, SUN_OCCLUSION_FORMAT, SUN_OCCLUSION_PAGE,
};

/// A window's depth map at depth `clear` all over.
fn drawn(device: &wgpu::Device, queue: &wgpu::Queue, clear: f32) -> wgpu::TextureView {
    let texture = device.create_texture(&wgpu::TextureDescriptor {
        label: None,
        size: wgpu::Extent3d {
            width: SUN_DRAW_SIDE,
            height: SUN_DRAW_SIDE,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Depth32Float,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
        view_formats: &[],
        texture_binding_view_dimension: None,
    });
    let view = texture.create_view(&Default::default());
    let mut encoder = device.create_command_encoder(&Default::default());
    drop(encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
        color_attachments: &[],
        depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
            view: &view,
            depth_ops: Some(wgpu::Operations {
                load: wgpu::LoadOp::Clear(clear),
                store: wgpu::StoreOp::Store,
            }),
            stencil_ops: None,
        }),
        ..Default::default()
    }));
    queue.submit([encoder.finish()]);
    view
}

/// The first and last texel of physical page `physical` of `atlas`.
fn corners_of(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    atlas: &wgpu::Texture,
    physical: u32,
) -> [f32; 2] {
    let buffer = device.create_buffer(&wgpu::BufferDescriptor {
        label: None,
        size: u64::from(SUN_OCCLUSION_PAGE * SUN_OCCLUSION_PAGE * 4),
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    let mut encoder = device.create_command_encoder(&Default::default());
    encoder.copy_texture_to_buffer(
        wgpu::TexelCopyTextureInfo {
            texture: atlas,
            mip_level: 0,
            origin: wgpu::Origin3d {
                x: physical % SUN_OCCLUSION_ATLAS_PAGES * SUN_OCCLUSION_PAGE,
                y: physical / SUN_OCCLUSION_ATLAS_PAGES * SUN_OCCLUSION_PAGE,
                z: 0,
            },
            aspect: wgpu::TextureAspect::All,
        },
        wgpu::TexelCopyBufferInfo {
            buffer: &buffer,
            layout: wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(SUN_OCCLUSION_PAGE * 4),
                rows_per_image: None,
            },
        },
        wgpu::Extent3d {
            width: SUN_OCCLUSION_PAGE,
            height: SUN_OCCLUSION_PAGE,
            depth_or_array_layers: 1,
        },
    );
    queue.submit([encoder.finish()]);
    buffer
        .slice(..)
        .map_async(wgpu::MapMode::Read, |r| r.unwrap());
    device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
    let data = buffer.slice(..).get_mapped_range().unwrap();
    let texels: &[f32] = bytemuck::cast_slice(&data);
    [texels[0], texels[texels.len() - 1]]
}

#[test]
fn pages_land_where_they_are_kept() {
    let instance = wgpu::Instance::new(helio_core::wgpu_instance_descriptor());
    let Ok(adapter) = pollster::block_on(instance.request_adapter(&Default::default())) else {
        return;
    };
    let (device, queue) =
        pollster::block_on(adapter.request_device(&Default::default())).expect("a device");
    let atlas = device.create_texture(&wgpu::TextureDescriptor {
        label: None,
        size: wgpu::Extent3d {
            width: SUN_OCCLUSION_ATLAS_SIDE,
            height: SUN_OCCLUSION_ATLAS_SIDE,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: SUN_OCCLUSION_FORMAT,
        usage: wgpu::TextureUsages::STORAGE_BINDING | wgpu::TextureUsages::COPY_SRC,
        view_formats: &[],
        texture_binding_view_dimension: None,
    });
    let layer = atlas.create_view(&Default::default());
    let kernel = SunPageResolve::new(&device);
    // Past the first row of physical pages, and the last page of all.
    let physical = [
        70,
        SUN_OCCLUSION_ATLAS_PAGES * SUN_OCCLUSION_ATLAS_PAGES - 1,
    ];
    for (clear, held) in [(0.25, 25.0), (1.0, 0.0)] {
        let draw = SunPageDraw {
            view_proj: [0.0; 16],
            depth_span: 100.0,
            pages: physical
                .iter()
                .enumerate()
                .map(|(i, &physical)| SunDrawPage {
                    at: [i as u32, 7],
                    physical,
                    pad: 0,
                })
                .collect(),
        };
        let map = drawn(&device, &queue, clear);
        let mut encoder = device.create_command_encoder(&Default::default());
        {
            let mut pass =
                helio_core::ComputeCmds::from_wgpu(encoder.begin_compute_pass(&Default::default()));
            kernel.record(&device, &mut pass, &draw, &map, &layer);
        }
        queue.submit([encoder.finish()]);
        for page in physical {
            assert_eq!(corners_of(&device, &queue, &atlas, page), [held, held]);
        }
        // A page no draw names is left alone.
        assert_eq!(corners_of(&device, &queue, &atlas, 0), [0.0, 0.0]);
    }
}
