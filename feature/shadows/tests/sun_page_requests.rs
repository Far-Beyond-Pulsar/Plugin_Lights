//! The G-buffer's requests for the sun's occlusion pages
//! (`SunPageRequests`): the kernel's bitmap is the one the CPU reference
//! (`SunOcclusionFrame::request_bits`) gives for the same pixels, and a
//! surface's footprint picks its level (near surfaces the fine one).

use bytemuck::{bytes_of, cast_slice, Zeroable};
use helio_frame_api::rays::stream::pack_unit;
use helio_light_api::{
    SunOcclusionFrame, SunOcclusionRequestHeader, SUN_OCCLUSION_FRAME_BYTES,
    SUN_OCCLUSION_REQUEST_BYTES, SUN_OCCLUSION_REQUEST_HEADER_BYTES,
};
use helio_pass_shadow_matrix::sun_page_requests::{
    SunPageInputs, SunPageRequestParams, SunPageRequests,
};
use wgpu::util::DeviceExt;

const SIZE: u32 = 64;
const DEPTH: f32 = 0.5;

fn device() -> (wgpu::Device, wgpu::Queue) {
    let mut descriptor = helio_core::wgpu_instance_descriptor();
    descriptor.backends = wgpu::Backends::VULKAN;
    let instance = wgpu::Instance::new(descriptor.with_env());
    let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
        power_preference: wgpu::PowerPreference::HighPerformance,
        compatible_surface: None,
        force_fallback_adapter: false,
        apply_limit_buckets: false,
    }))
    .expect("GPU required");
    let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
        required_limits: adapter.limits(),
        ..Default::default()
    }))
    .unwrap();
    device.on_uncaptured_error(std::sync::Arc::new(|e| panic!("{e:?}")));
    (device, queue)
}

fn frame() -> SunOcclusionFrame {
    let mut frame = SunOcclusionFrame {
        info: [0.05, 8.0, 64.0, 128.0],
        atlas: [64, 0, 0, 0],
        ..Default::default()
    };
    let epoch = &mut frame.epochs[0];
    epoch.right = [1.0, 0.0, 0.0, 1.0];
    epoch.down = [0.0, 1.0, 0.0, 0.0];
    epoch.forward = [0.0, 0.0, -1.0, 0.0];
    frame
}

/// The requests of a 64x64 plane facing the eye, `pixel_scale` m a pixel
/// per metre of distance: the kernel's bits and the reference's.
fn requests_with_header(
    pixel_scale: f32,
    header_override: Option<SunOcclusionRequestHeader>,
) -> (Vec<usize>, Vec<usize>) {
    let (device, queue) = device();
    let frame = frame();
    let bytes = |label, contents: &[u8], usage| {
        device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some(label),
            contents,
            usage,
        })
    };
    let storage = wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST;
    // An identity view-projection: a pixel's world position is its NDC and
    // its depth, the eye the origin.
    let mut camera = [helio_core::GpuCameraUniforms::zeroed(); 2];
    camera[0].inv_view_proj = glam::Mat4::IDENTITY.to_cols_array();
    camera[0].position_near = [0.0, 0.0, 0.0, 0.1];
    let camera = bytes("camera", cast_slice(&camera), storage);
    let params = bytes(
        "params",
        bytes_of(&SunPageRequestParams {
            size: [SIZE, SIZE],
            turn: 0,
            pixel_scale,
        }),
        wgpu::BufferUsages::UNIFORM,
    );
    let frame_buffer = bytes("frame", bytes_of(&frame), wgpu::BufferUsages::UNIFORM);
    assert_eq!(
        std::mem::size_of::<SunOcclusionFrame>() as u64,
        SUN_OCCLUSION_FRAME_BYTES
    );
    let pages = bytes("pages", &[0u8; 16], wgpu::BufferUsages::STORAGE);
    let header = header_override.unwrap_or_else(|| SunOcclusionRequestHeader::for_frame(&frame, 0));
    let mut request_init = vec![0u8; SUN_OCCLUSION_REQUEST_BYTES as usize];
    request_init[..SUN_OCCLUSION_REQUEST_HEADER_BYTES as usize].copy_from_slice(bytes_of(&header));
    let requests = bytes(
        "requests",
        &request_init,
        wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
    );
    let read = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("read"),
        size: SUN_OCCLUSION_REQUEST_BYTES,
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let texture = |format, data: Vec<u8>, bytes_per_pixel: u32, size: u32| {
        device
            .create_texture_with_data(
                &queue,
                &wgpu::TextureDescriptor {
                    label: None,
                    size: wgpu::Extent3d {
                        width: size,
                        height: size,
                        depth_or_array_layers: 1,
                    },
                    mip_level_count: 1,
                    sample_count: 1,
                    dimension: wgpu::TextureDimension::D2,
                    format,
                    usage: wgpu::TextureUsages::TEXTURE_BINDING,
                    view_formats: &[],
                    texture_binding_view_dimension: None,
                },
                wgpu::util::TextureDataOrder::LayerMajor,
                &data,
            )
            .create_view(&Default::default())
            .tap(|_| assert_eq!(data.len() as u32, size * size * bytes_per_pixel))
    };
    // Depth cannot be written by the queue: a pass clears it to the plane's.
    let depth_texture = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("depth"),
        size: wgpu::Extent3d {
            width: SIZE,
            height: SIZE,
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
    let depth = depth_texture.create_view(&Default::default());
    let normal = texture(
        helio_frame_api::gbuffer::NORMAL_FORMAT,
        cast_slice(&[pack_unit([0.0, 0.0, 1.0]); (SIZE * SIZE) as usize]).to_vec(),
        4,
        SIZE,
    );
    let maps = texture(wgpu::TextureFormat::R32Float, vec![0u8; 4], 4, 1);
    let kernel = SunPageRequests::new(&device);
    let mut encoder = device.create_command_encoder(&Default::default());
    drop(encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
        label: Some("clear depth"),
        color_attachments: &[],
        depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
            view: &depth,
            depth_ops: Some(wgpu::Operations {
                load: wgpu::LoadOp::Clear(DEPTH),
                store: wgpu::StoreOp::Store,
            }),
            stencil_ops: None,
        }),
        timestamp_writes: None,
        occlusion_query_set: None,
        multiview_mask: None,
    }));
    {
        let mut pass = encoder.begin_compute_pass(&Default::default());
        kernel.record(
            &device,
            &mut pass,
            &SunPageInputs {
                params: &params,
                camera: &camera,
                depth: &depth,
                normal: &normal,
                frame: &frame_buffer,
                maps: &maps,
                pages: &pages,
                requests: &requests,
            },
            [SIZE, SIZE],
        );
    }
    encoder.copy_buffer_to_buffer(&requests, 0, &read, 0, SUN_OCCLUSION_REQUEST_BYTES);
    queue.submit([encoder.finish()]);
    read.slice(..)
        .map_async(wgpu::MapMode::Read, |r| r.unwrap());
    device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
    let mapped = read.slice(..).get_mapped_range().unwrap();
    let words: Vec<u32> =
        cast_slice(&mapped[SUN_OCCLUSION_REQUEST_HEADER_BYTES as usize..]).to_vec();
    let gpu: Vec<usize> = (0..words.len() * 32)
        .filter(|&b| words[b / 32] >> (b % 32) & 1 == 1)
        .collect();
    // The reference, over the pixels of this frame's turn.
    let mut cpu = std::collections::BTreeSet::new();
    for y in (0..SIZE).step_by(2) {
        for x in (0..SIZE).step_by(2) {
            let uv = [
                (x as f32 + 0.5) / SIZE as f32,
                (y as f32 + 0.5) / SIZE as f32,
            ];
            let p = [uv[0] * 2.0 - 1.0, 1.0 - uv[1] * 2.0, DEPTH];
            let distance = (p[0] * p[0] + p[1] * p[1] + p[2] * p[2]).sqrt();
            let facing = (p[2] / distance).abs().clamp(0.2, 1.0);
            cpu.extend(frame.request_bits(p, pixel_scale * distance / facing));
        }
    }
    (gpu, cpu.into_iter().collect())
}

trait Tap: Sized {
    fn tap(self, f: impl FnOnce(&Self)) -> Self {
        f(&self);
        self
    }
}
impl<T> Tap for T {}

fn level_of(bit: usize) -> usize {
    bit / (128 * 128)
}

#[test]
fn the_kernel_asks_for_the_pages_the_reference_does_and_footprint_picks_the_level() {
    let (near_gpu, near_cpu) = requests_with_header(0.02, None);
    let (far_gpu, far_cpu) = requests_with_header(0.5, None);
    for (gpu, cpu) in [(&near_gpu, &near_cpu), (&far_gpu, &far_cpu)] {
        assert!(!cpu.is_empty());
        let missing = cpu.iter().filter(|b| !gpu.contains(b)).count();
        let extra = gpu.iter().filter(|b| !cpu.contains(b)).count();
        // Rounding at a page's edge may move a request to the next page.
        assert!(
            missing + extra <= (cpu.len() / 50).max(2),
            "gpu {gpu:?} vs cpu {cpu:?}"
        );
    }
    let levels = |bits: &[usize]| {
        bits.iter()
            .map(|&b| level_of(b))
            .collect::<std::collections::BTreeSet<_>>()
    };
    assert!(
        levels(&near_gpu).iter().max() < levels(&far_gpu).iter().min(),
        "{:?} {:?}",
        levels(&near_gpu),
        levels(&far_gpu)
    );
}

#[test]
fn mismatched_request_header_drops_marks_instead_of_aliasing() {
    let mut stale_epoch = SunOcclusionRequestHeader::for_frame(&frame(), 0);
    stale_epoch.epoch[0] = stale_epoch.epoch[0].wrapping_add(1);
    let (gpu_epoch, cpu) = requests_with_header(0.02, Some(stale_epoch));
    assert!(!cpu.is_empty());
    assert!(
        gpu_epoch.is_empty(),
        "stale epoch header wrote bits: {gpu_epoch:?}"
    );

    let mut shifted_eye = SunOcclusionRequestHeader::for_frame(&frame(), 0);
    for eye in &mut shifted_eye.eye_pages {
        eye[0] += 1;
    }
    let (gpu_eye, _) = requests_with_header(0.02, Some(shifted_eye));
    assert!(
        gpu_eye.is_empty(),
        "shifted eye_pages header wrote bits: {gpu_eye:?}"
    );
}
