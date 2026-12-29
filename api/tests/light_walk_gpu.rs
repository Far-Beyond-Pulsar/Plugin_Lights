//! The walk over a point's lights (`light_zbin_walk`)
//! against the lists it reads: each light of the tile and the depth once, in
//! order, whatever words they fall in.

use wgpu::util::DeviceExt;

const SHADER: &str = "//!use light_zbins
struct Point { xy: vec2<f32>, view_z: f32, remapped: u32 }
@group(0) @binding(0) var<storage, read> light_zbin_data: array<u32>;
@group(0) @binding(1) var<storage, read> points: array<Point>;
@group(0) @binding(2) var<storage, read_write> out: array<array<u32, 128>>;
@compute @workgroup_size(1)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    let h = light_zbin_header();
    let at = points[id.x];
    var walk: LightZBinWalk;
    if at.remapped != 0u { walk = light_zbin_walk_remapped(h); } else { walk = light_zbin_walk(h, at.xy, at.view_z); }
    var count = 0u;
    for (var w = 0u; w < walk.words; w++) {
        var mask = light_zbin_walk_word(h, walk, w);
        while mask != 0u && count < 126u {
            count += 1u;
            out[id.x][count] = light_zbin_walk_light(h, walk, w, countTrailingZeros(mask));
            mask &= mask - 1u;
        }
    }
    out[id.x][0] = count;
}
";

const POINTS: usize = 6;
const TILES: u32 = 2;
/// Local lights: more than two words of 32.
const LOCALS: u32 = 70;

/// Two tiles across and two down, two depth slices with a light, `locals` lights.
/// Tile (0, 0) has every third light, tile (1, 1) only those past the first word.
fn lists(directional: &[u32], locals: u32, remapped: &[u32]) -> Vec<u32> {
    let words = LOCALS.div_ceil(32);
    let sorted = 176u32;
    let masks = sorted + LOCALS;
    let remapped_at = masks + 2 * TILES * words;
    let mut data = vec![0u32; remapped_at as usize + remapped.len().max(1)];
    data[..13].copy_from_slice(&[
        TILES,
        TILES,
        4,
        words,
        directional.len() as u32,
        locals,
        remapped.len() as u32,
        64,
        1.0f32.to_bits(),
        1.0f32.to_bits(),
        sorted,
        masks,
        remapped_at,
    ]);
    data[16..16 + directional.len()].copy_from_slice(directional);
    for bin in 0..64 {
        data[48 + 2 * bin] = 1;
    }
    data[48..50].copy_from_slice(&[0, LOCALS - 1]);
    data[50..52].copy_from_slice(&[5, 40]);
    for i in 0..LOCALS {
        data[(sorted + i) as usize] = 1000 + i;
        for (tile, holds) in [(0, i % 3 == 0), (1, i >= 32)] {
            if holds {
                for list in [tile, TILES + tile] {
                    data[(masks + list * words + i / 32) as usize] |= 1 << (i % 32);
                }
            }
        }
    }
    data[remapped_at as usize..][..remapped.len()].copy_from_slice(remapped);
    data
}

/// x, y, view depth, whether the pixel is remapped.
fn walked(data: &[u32], points: &[(f32, f32, f32, u32); POINTS]) -> Option<Vec<Vec<u32>>> {
    let instance = wgpu::Instance::new(helio_core::wgpu_instance_descriptor().with_env());
    let Ok(adapter) = pollster::block_on(instance.request_adapter(&Default::default())) else {
        assert!(
            !std::env::var("PULSAR_REQUIRE_GPU").is_ok_and(|value| value == "1"),
            "PULSAR_REQUIRE_GPU=1 and no adapter"
        );
        eprintln!("GPU_VALIDATION_SKIPPED_NO_ADAPTER");
        return None;
    };
    let (device, queue) = pollster::block_on(adapter.request_device(&Default::default())).unwrap();
    let init = |contents: &[u8]| {
        device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("light walk"),
            contents,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        })
    };
    let points: Vec<[u32; 4]> = points
        .iter()
        .map(|(x, y, z, remapped)| [x.to_bits(), y.to_bits(), z.to_bits(), *remapped])
        .collect();
    let buffers = [
        init(bytemuck::cast_slice(data)),
        init(bytemuck::cast_slice(&points)),
        init(&[0; 128 * 4 * POINTS]),
    ];
    let module = helio_core::shader::module_with(
        &device,
        "light walk",
        SHADER,
        &[helio_light_api::LIGHT_ZBINS_SNIPPET],
    );
    let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some("light walk"),
        layout: None,
        module: &module,
        entry_point: Some("main"),
        compilation_options: Default::default(),
        cache: None,
    });
    let entries: Vec<_> = buffers
        .iter()
        .enumerate()
        .map(|(binding, buffer)| wgpu::BindGroupEntry {
            binding: binding as u32,
            resource: buffer.as_entire_binding(),
        })
        .collect();
    let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: None,
        layout: &pipeline.get_bind_group_layout(0),
        entries: &entries,
    });
    let read = device.create_buffer(&wgpu::BufferDescriptor {
        label: None,
        size: buffers[2].size(),
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    let mut encoder = device.create_command_encoder(&Default::default());
    {
        let mut pass = encoder.begin_compute_pass(&Default::default());
        pass.set_pipeline(&pipeline);
        pass.set_bind_group(0, &group, &[]);
        pass.dispatch_workgroups(POINTS as u32, 1, 1);
    }
    encoder.copy_buffer_to_buffer(&buffers[2], 0, &read, 0, read.size());
    queue.submit([encoder.finish()]);
    read.slice(..)
        .map_async(wgpu::MapMode::Read, |result| result.unwrap());
    device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
    let mapped = read.slice(..).get_mapped_range().expect("mapped");
    let words: &[u32] = bytemuck::cast_slice(&mapped);
    Some(
        words
            .chunks(128)
            .map(|row| row[1..=row[0] as usize].to_vec())
            .collect(),
    )
}

#[test]
fn a_walk_gives_each_light_of_the_point_once() {
    let points = [
        (3.0, 3.0, 1.5, 0),
        (20.0, 20.0, 1.5, 0),
        (3.0, 3.0, 2.5, 0),
        // Tiles that share no light: a column of one and a row of the other.
        (3.0, 20.0, 1.5, 0),
        // A depth with no light.
        (3.0, 3.0, 1000.0, 0),
        (3.0, 3.0, 1.5, 1),
    ];
    let Some(got) = walked(&lists(&[7, 9], LOCALS, &[400, 401, 402]), &points) else {
        return;
    };
    let with_suns = |locals: &dyn Fn(u32) -> bool| -> Vec<u32> {
        [7, 9]
            .into_iter()
            .chain((0..LOCALS).filter(|i| locals(*i)).map(|i| 1000 + i))
            .collect()
    };
    assert_eq!(got[0], with_suns(&|i| i % 3 == 0));
    assert_eq!(got[1], with_suns(&|i| i >= 32));
    assert_eq!(got[2], with_suns(&|i| i % 3 == 0 && (5..=40).contains(&i)));
    assert_eq!(got[3], with_suns(&|i| i % 3 == 0 && i >= 32));
    assert_eq!(got[4], [7, 9]);
    assert_eq!(got[5], [7, 9, 400, 401, 402]);

    // More listed lights than a word holds.
    let many: Vec<u32> = (400..433).collect();
    let got = walked(&lists(&[7, 9], LOCALS, &many), &points).unwrap();
    assert_eq!(got[5], [&[7, 9][..], &many].concat());

    // With no light of a kind the walk goes on to the next, and it ends.
    let got = walked(&lists(&[], 0, &[]), &points).unwrap();
    assert!(got.iter().all(Vec::is_empty), "{got:?}");
}
