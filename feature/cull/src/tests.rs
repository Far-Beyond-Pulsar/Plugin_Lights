use super::*;

fn gpu_device() -> (wgpu::Device, wgpu::Queue) {
    pollster::block_on(async {
        let instance = wgpu::Instance::new(helio_core::wgpu_instance_descriptor());
        let adapter = instance
            .request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::HighPerformance,
                compatible_surface: None,
                force_fallback_adapter: false,
                apply_limit_buckets: false,
            })
            .await
            .expect("GPU required for light-cull test");
        let (device, queue) = adapter
            .request_device(&wgpu::DeviceDescriptor {
                required_limits: adapter.limits(),
                ..Default::default()
            })
            .await
            .unwrap();
        device.on_uncaptured_error(std::sync::Arc::new(|error| panic!("{error:?}")));
        (device, queue)
    })
}

fn dispatch_zbin(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    pass: &mut LightCullPass,
    camera: &wgpu::Buffer,
    lights: &wgpu::Buffer,
    num_lights: u32,
) -> (Vec<u32>, Vec<u32>) {
    pass.ensure_layout(device, num_lights);
    let z_near = 0.1f32;
    let z_far = DEFAULT_Z_FAR;
    let z_inv_log_span = (LIGHT_ZBINS_COUNT as f32) / (z_far / z_near).log2();
    let params = ZBinCullParams {
        num_tiles_x: pass.layout.num_tiles_x,
        num_tiles_y: pass.layout.num_tiles_y,
        words_per_tile: pass.layout.words_per_tile,
        num_lights,
        max_local: pass.layout.max_local,
        screen_width: pass.width,
        screen_height: pass.height,
        sorted_offset: pass.layout.sorted_offset,
        masks_offset: pass.layout.masks_offset,
        remapped_offset: pass.layout.remapped_offset,
        z_bin_count: LIGHT_ZBINS_COUNT,
        z_near,
        z_far,
        z_inv_log_span,
        _pad0: 0,
        _pad1: 0,
    };
    queue.write_buffer(&pass.params_buf, 0, bytemuck::bytes_of(&params));
    let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("LightZBin Test BG"),
        layout: &pass.bgl,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: camera.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: pass.params_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: lights.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 3,
                resource: pass.zbin_data.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 4,
                resource: pass.visible_lights.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 5,
                resource: pass.bin_counts.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 6,
                resource: pass.bin_offsets.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 7,
                resource: pass.tile_light_counts.as_entire_binding(),
            },
        ],
    });
    let zbin_bytes = pass.zbin_data.size();
    let counts_bytes = pass.tile_light_counts.size();
    let staging_zbin = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("zbin readback"),
        size: zbin_bytes,
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    let staging_counts = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("counts readback"),
        size: counts_bytes,
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });

    let mut enc = device.create_command_encoder(&Default::default());
    enc.clear_buffer(&pass.zbin_data, 16, Some(12));
    enc.clear_buffer(&pass.bin_counts, 0, None);
    let (masks_offset, masks_len) = pass.layout.mask_bytes();
    enc.clear_buffer(&pass.zbin_data, masks_offset, Some(masks_len));
    {
        let mut c = enc.begin_compute_pass(&Default::default());
        c.set_bind_group(0, &bg, &[]);
        c.set_pipeline(&pass.prep_pipeline);
        c.dispatch_workgroups(num_lights.div_ceil(256).max(1), 1, 1);
        c.set_pipeline(&pass.prefix_pipeline);
        c.set_bind_group(1, &pass.prefix_bg_1, &[]);
        c.dispatch_workgroups(1, 1, 1);
    }
    {
        let mut c = enc.begin_compute_pass(&Default::default());
        c.set_bind_group(0, &bg, &[]);
        c.set_pipeline(&pass.scatter_pipeline);
        c.dispatch_workgroups_indirect(&pass.scatter_indirect, 0);
        c.set_pipeline(&pass.counts_pipeline);
        c.dispatch_workgroups(pass.layout.tiles().div_ceil(COUNTS_WORKGROUP), 1, 1);
    }
    enc.copy_buffer_to_buffer(&pass.zbin_data, 0, &staging_zbin, 0, zbin_bytes);
    enc.copy_buffer_to_buffer(&pass.tile_light_counts, 0, &staging_counts, 0, counts_bytes);
    queue.submit([enc.finish()]);

    let read_u32s = |buf: &wgpu::Buffer| {
        let (tx, rx) = std::sync::mpsc::channel();
        buf.slice(..)
            .map_async(wgpu::MapMode::Read, move |r| tx.send(r).unwrap());
        device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
        rx.recv().unwrap().unwrap();
        let data =
            bytemuck::cast_slice::<u8, u32>(&buf.slice(..).get_mapped_range().unwrap()).to_vec();
        buf.unmap();
        data
    };
    (read_u32s(&staging_zbin), read_u32s(&staging_counts))
}

/// The masks grow with the screen's sides, not with its tiles: the most lights
/// a frame holds fit the least binding size WebGPU promises, at any resolution.
#[test]
fn the_most_lights_fit_a_baseline_binding_at_8k() {
    let layout = BufferLayout::compute(7680, 4320, u32::MAX);
    assert_eq!(layout.max_local, LIGHT_ZBIN_MAX_LOCAL);
    let baseline = u64::from(wgpu::Limits::default().max_storage_buffer_binding_size);
    assert!(u64::from(layout.total_words) * 4 <= baseline);
}

/// The rows of the lights `LIGHT_ZBIN_DATA` lists for the tile (`tx`, `ty`).
fn tile_lights(zbin: &[u32], tx: usize, ty: usize) -> Vec<u32> {
    let (tiles_x, words) = (zbin[0] as usize, zbin[3] as usize);
    let (sorted, masks) = (zbin[10] as usize, zbin[11] as usize);
    let mut lights = Vec::new();
    for w in 0..words {
        let mut mask = zbin[masks + tx * words + w] & zbin[masks + (tiles_x + ty) * words + w];
        while mask != 0 {
            lights.push(zbin[sorted + w * 32 + mask.trailing_zeros() as usize]);
            mask &= mask - 1;
        }
    }
    lights
}

#[test]
fn sparse_light_ids_reach_every_tile_and_deleted_lights_disappear() {
    let (device, queue) = gpu_device();
    let mut pass = LightCullPass::new(&device, 32, 32);
    let row = crate::GPU_LIGHT_BYTES as u64;
    let max_lights = device.limits().max_storage_buffer_binding_size as u64 / row;
    let high = 2_000_003u32.min((max_lights - 2) as u32);
    let usage = wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST;
    let lights = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("sparse lights"),
        size: (high as u64 + 1) * row,
        usage,
        mapped_at_creation: false,
    });
    let camera = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("camera"),
        size: 2 * std::mem::size_of::<helio_core::GpuCameraUniforms>() as u64,
        usage,
        mapped_at_creation: false,
    });

    for expected in [vec![7u32, high], vec![high], vec![]] {
        for i in [7u32, high] {
            let intensity = if expected.contains(&i) {
                8.0f32
            } else {
                0.0f32
            };
            queue.write_buffer(&lights, i as u64 * row + 44, bytemuck::bytes_of(&intensity));
        }
        let (zbin, counts) = dispatch_zbin(&device, &queue, &mut pass, &camera, &lights, high + 1);
        let dir_count = zbin[4] as usize;
        assert_eq!(dir_count, expected.len());
        let mut actual: Vec<u32> = zbin
            [LIGHT_ZBIN_DIR_OFFSET as usize..LIGHT_ZBIN_DIR_OFFSET as usize + dir_count]
            .to_vec();
        actual.sort_unstable();
        assert_eq!(actual, expected);
        for &c in &counts[..4] {
            assert_eq!(c as usize, expected.len());
        }
    }
}

fn light_buffer(device: &wgpu::Device, rows: &[GpuLight]) -> wgpu::Buffer {
    wgpu::util::DeviceExt::create_buffer_init(
        device,
        &wgpu::util::BufferInitDescriptor {
            label: Some("lights"),
            contents: bytemuck::cast_slice(rows),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        },
    )
}

/// A camera at the origin that looks down -Z, 90 degrees across a square view.
fn camera_at_origin(device: &wgpu::Device) -> wgpu::Buffer {
    let mut cam = helio_core::GpuCameraUniforms::zeroed();
    // Infinite reversed-Z right-handed perspective, near plane 0.1.
    let identity = [
        1.0, 0.0, 0.0, 0.0, //
        0.0, 1.0, 0.0, 0.0, //
        0.0, 0.0, 1.0, 0.0, //
        0.0, 0.0, 0.0, 1.0,
    ];
    let proj = [
        1.0, 0.0, 0.0, 0.0, //
        0.0, 1.0, 0.0, 0.0, //
        0.0, 0.0, 0.0, -1.0, //
        0.0, 0.0, 0.1, 0.0,
    ];
    cam.view = identity;
    cam.proj = proj;
    cam.view_proj = proj;
    cam.position_near = [0.0, 0.0, 0.0, 0.1];
    cam.forward_far = [0.0, 0.0, -1.0, 4096.0];
    wgpu::util::DeviceExt::create_buffer_init(
        device,
        &wgpu::util::BufferInitDescriptor {
            label: Some("camera"),
            contents: bytemuck::cast_slice(&[cam, cam]),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        },
    )
}

/// Verifies that z-binned light culling handles more than 64 overlapping local
/// lights in a single tile without truncation (no 64-light cap).
#[test]
fn more_than_64_overlapping_lights_in_one_tile_without_truncation() {
    let (device, queue) = gpu_device();
    let mut pass = LightCullPass::new(&device, 64, 64);
    let n_lights = 128u32;
    let mut light_rows = Vec::with_capacity(n_lights as usize);
    for i in 0..n_lights {
        let mut l = GpuLight::zeroed();
        // Place all 128 point lights directly in front of the camera at z = -10.0 with radius 5.0
        l.position_range = [0.0, 0.0, -10.0 - (i as f32) * 0.01, 5.0];
        l.color_intensity = [1.0, 1.0, 1.0, 10.0];
        l.light_type = 1; // LIGHT_POINT
        l.shadow_index = u32::MAX;
        light_rows.push(l);
    }
    let lights = light_buffer(&device, &light_rows);
    let camera = camera_at_origin(&device);

    let (zbin, counts) = dispatch_zbin(&device, &queue, &mut pass, &camera, &lights, n_lights);
    assert_eq!(zbin[5], n_lights, "all 128 local lights must be visible");
    // The pixel at (32, 32) is in tile (2, 2) of the 4 x 4.
    assert_eq!(
        counts[2 * 4 + 2],
        n_lights,
        "tile_light_counts must report all 128 lights without 64-light truncation"
    );
    let mut seen = tile_lights(&zbin, 2, 2);
    seen.sort_unstable();
    assert_eq!(seen, (0..n_lights).collect::<Vec<u32>>());
}

/// A light is listed for the tiles its screen rectangle covers and for no
/// other, whatever its size: one that fills the view, and one beside the axis.
#[test]
fn a_light_reaches_the_tiles_of_its_rectangle_and_no_other() {
    let (device, queue) = gpu_device();
    let (tiles_x, tiles_y) = (40usize, 25usize);
    let mut pass = LightCullPass::new(&device, 640, 400);
    let point = |position: [f32; 3], radius: f32| GpuLight {
        position_range: [position[0], position[1], position[2], radius],
        color_intensity: [1.0, 1.0, 1.0, 10.0],
        light_type: 1, // LIGHT_POINT
        ..GpuLight::zeroed()
    };
    // Around the camera; and a sphere right of and above the axis.
    let (center, depth, radius) = ([4.0f32, 3.0f32], 10.0f32, 1.0f32);
    let rows = [
        point([0.0; 3], 100.0),
        point([center[0], center[1], -depth], radius),
    ];
    let lights = light_buffer(&device, &rows);
    let camera = camera_at_origin(&device);
    let (zbin, counts) = dispatch_zbin(&device, &queue, &mut pass, &camera, &lights, 2);

    // The sphere's silhouette on an axis: its center's angle and its half angle,
    // in tiles, with the pixel the culler adds on each side.
    let span = |coordinate: f32, pixels: f32, sign: f32| {
        let angle = (coordinate / depth).atan();
        let half = (radius / coordinate.hypot(depth)).asin();
        let pixel = |a: f32| (0.5 + 0.5 * sign * a.tan()) * pixels;
        let (a, b) = (pixel(angle - half), pixel(angle + half));
        let (low, high) = (a.min(b).floor() - 1.0, a.max(b).ceil() + 1.0);
        (low as usize / 16)..=(high as usize / 16)
    };
    let (columns, lines) = (span(center[0], 640.0, 1.0), span(center[1], 400.0, -1.0));
    for ty in 0..tiles_y {
        for tx in 0..tiles_x {
            let mut expected = vec![0u32];
            if columns.contains(&tx) && lines.contains(&ty) {
                expected.push(1);
            }
            let mut seen = tile_lights(&zbin, tx, ty);
            seen.sort_unstable();
            assert_eq!(seen, expected, "tile {tx}, {ty}");
            assert_eq!(counts[ty * tiles_x + tx] as usize, expected.len());
        }
    }
}
