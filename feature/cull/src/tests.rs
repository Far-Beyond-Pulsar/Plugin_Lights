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
        tile_shift: pass.layout.tile_shift,
        words_per_tile: pass.layout.words_per_tile,
        num_lights,
        max_local: pass.layout.max_local,
        screen_width: pass.width,
        screen_height: pass.height,
        counts_tiles_x: pass.counts_tiles_x,
        counts_tiles_y: pass.counts_tiles_y,
        sorted_offset: pass.layout.sorted_offset,
        masks_offset: pass.layout.masks_offset,
        remapped_offset: pass.layout.remapped_offset,
        z_bin_count: LIGHT_ZBINS_COUNT,
        z_near,
        z_far,
        z_inv_log_span,
        _pad0: 0,
        _pad1: 0,
        _pad2: 0,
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
    let masks_off = u64::from(pass.layout.masks_offset) * 4;
    let masks_len = u64::from(pass.layout.num_tiles_x)
        * u64::from(pass.layout.num_tiles_y)
        * u64::from(pass.layout.words_per_tile)
        * 4;
    enc.clear_buffer(&pass.zbin_data, masks_off, Some(masks_len));
    {
        let mut c = enc.begin_compute_pass(&Default::default());
        c.set_bind_group(0, &bg, &[]);
        c.set_pipeline(&pass.prep_pipeline);
        c.dispatch_workgroups(num_lights.div_ceil(256).max(1), 1, 1);
        c.set_pipeline(&pass.prefix_pipeline);
        c.set_bind_group(1, &pass.prefix_bg_1, &[]);
        c.dispatch_workgroups(1, 1, 1);
        c.set_pipeline(&pass.seed_counts_pipeline);
        c.dispatch_workgroups(
            (pass.counts_tiles_x * pass.counts_tiles_y)
                .div_ceil(64)
                .max(1),
            1,
            1,
        );
    }
    {
        let mut c = enc.begin_compute_pass(&Default::default());
        c.set_bind_group(0, &bg, &[]);
        c.set_pipeline(&pass.scatter_pipeline);
        c.dispatch_workgroups_indirect(&pass.scatter_indirect, 0);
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

#[test]
fn buffer_layout_scales_tile_shift_within_budget() {
    let small = BufferLayout::compute(1920, 1080, 1024, 128 * 1024 * 1024);
    assert_eq!(small.tile_shift, 4);
    let huge = BufferLayout::compute(1920, 1080, 65_536, 128 * 1024 * 1024);
    assert!(u64::from(huge.total_words) * 4 <= MAX_ZBIN_TARGET_BYTES);
    assert!(huge.tile_shift >= 5);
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
    let lights = wgpu::util::DeviceExt::create_buffer_init(
        &device,
        &wgpu::util::BufferInitDescriptor {
            label: Some("128 overlapping lights"),
            contents: bytemuck::cast_slice(&light_rows),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        },
    );
    let mut cam = helio_core::GpuCameraUniforms::zeroed();
    // 90-deg FOV, aspect 1.0, infinite reversed-Z RH perspective (near = 0.1).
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
    let camera = wgpu::util::DeviceExt::create_buffer_init(
        &device,
        &wgpu::util::BufferInitDescriptor {
            label: Some("camera"),
            contents: bytemuck::cast_slice(&[cam, cam]),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        },
    );

    let (zbin, counts) = dispatch_zbin(&device, &queue, &mut pass, &camera, &lights, n_lights);
    assert_eq!(zbin[5], n_lights, "all 128 local lights must be visible");
    let words_per_tile = zbin[3] as usize;
    let masks_offset = zbin[11] as usize;
    let sorted_offset = zbin[10] as usize;
    // Center tile covers (32, 32) -> tile (2, 2) in 4x4 grid -> index 10.
    let center_tile = 2 * 4 + 2;
    assert_eq!(
        counts[center_tile], n_lights,
        "tile_light_counts must report all 128 lights without 64-light truncation"
    );
    let mut seen = Vec::new();
    for w in 0..words_per_tile {
        let mut mask = zbin[masks_offset + center_tile * words_per_tile + w];
        while mask != 0 {
            let bit = mask.trailing_zeros() as usize;
            let sorted_idx = w * 32 + bit;
            seen.push(zbin[sorted_offset + sorted_idx]);
            mask &= mask - 1;
        }
    }
    seen.sort_unstable();
    assert_eq!(seen, (0..n_lights).collect::<Vec<u32>>());
}
