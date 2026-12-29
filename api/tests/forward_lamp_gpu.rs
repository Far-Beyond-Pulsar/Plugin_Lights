//! One light on a forward drawn surface (`light_forward_open` with
//! `ForwardLampModel::Full`), against the lights' sampler: the mean over a
//! light's shape of its sampled incidence times the frame's BSDF, which is
//! what the sampled tier of the deferred lighting converges to.
//!
//! - A rect, a tube and a sphere where the surface mirrors them to the eye:
//!   within 5%, the closed form's error there (its outline, its table's fit
//!   and one Fresnel for the whole lobe; `shapes_gpu.rs` bounds the first
//!   two). As a point at its centre the rect lights the plastic 34% too much.
//! - A spot with an IES profile and a sun through the air: a delta light's
//!   sampled incidence is exact, so the two agree to f32's rounding (without
//!   its profile the spot is 17 times too bright).
//! - The sun under a cloud: the clear sun's light times the share the media's
//!   map lets through.
//! - A metal has no body light, and a black dielectric only highlights: the
//!   split is the surface's.

use std::sync::Arc;

use helio_core::GpuCameraUniforms;
use helio_light_api::{ForwardLampModel, GpuLight, LightShape, LightType};
use wgpu::util::DeviceExt;

const SHADER: &str = "//!use helio_prelude
//!use frame_surface
//!use frame_ray_stream
//!use frame_bsdf
//!use frame_sky
//!use frame_hash
//!use light_list
//!use light_zbins
//!use sun_occlusion
//!use light_incidence
//!use light_shapes
//!use light_ltc
//!use sun_transmittance
//!use light_forward_lamp
//!use light_forward
//!use light_visibility
struct Case {
    p: vec4<f32>,
    n: vec4<f32>,
    albedo: vec4<f32>,
    f0: vec4<f32>,
}
struct Lit {
    body: vec4<f32>,
    specular: vec4<f32>,
    // rgb: the sampled mean, w: the standard error of its green.
    sampled: vec4<f32>,
}
@group(0) @binding(0) var<storage, read> cameras: array<Camera, 2>;
@group(0) @binding(1) var<storage, read> lights: array<GpuLight>;
@group(0) @binding(2) var<storage, read> cases: array<Case>;
@group(0) @binding(3) var<storage, read_write> out: array<Lit>;
@group(0) @binding(4) var<uniform> sky_frame: SkyFrame;
@group(0) @binding(5) var ies_textures: texture_2d_array<f32>;
@group(0) @binding(6) var ies_sampler: sampler;
@group(0) @binding(7) var ltc_table: texture_2d<f32>;
@group(0) @binding(8) var sun_transmittance_map: texture_2d<f32>;
@group(0) @binding(9) var<uniform> sun_transmittance_frame: SunTransmittanceFrame;
// What the rest of the forward function reads: not reached here.
@group(1) @binding(0) var<storage, read> light_zbin_data: array<u32>;
@group(1) @binding(1) var<uniform> sun_occlusion_frame: SunOcclusionFrame;
@group(1) @binding(2) var sun_occlusion_maps: texture_2d<f32>;
@group(1) @binding(3) var<storage, read> sun_occlusion_pages: array<u32>;

const SIDE: u32 = 64u;

@compute @workgroup_size(1)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    let c = cases[id.x];
    let light = lights[id.x];
    let eye = cameras[0].position_near.xyz;
    let p = c.p.xyz;
    let V = normalize(eye - p);
    let lit = light_forward_open(light, p,
        light_forward_surface(c.n.xyz, V, c.f0.rgb, c.albedo.rgb, c.albedo.a, c.f0.a));
    var s = surface_data(c.albedo.rgb, c.n.xyz, c.albedo.a, c.f0.a, vec3<f32>(0.0));
    s.specular_f0 = c.f0.rgb;
    var sum = vec3<f32>(0.0);
    var squares = 0.0;
    for (var k = 0u; k < SIDE * SIDE; k++) {
        let jitter = frame_hash2(vec2<u32>(k, id.x));
        let u = (vec2<f32>(f32(k % SIDE), f32(k / SIDE)) + vec2<f32>(frame_unit(jitter.x), frame_unit(jitter.y))) / f32(SIDE);
        let drawn = light_sample_evaluate(light, p, light_point_word(u.x, u.y), eye);
        let value = bsdf_eval(s, V, drawn.L) * drawn.radiance;
        sum += value;
        squares += value.g * value.g;
    }
    let count = f32(SIDE * SIDE);
    let mean = sum / count;
    out[id.x] = Lit(vec4<f32>(lit.diffuse, 0.0), vec4<f32>(lit.specular, 0.0),
        vec4<f32>(mean, sqrt(max(squares / count - mean.g * mean.g, 0.0) / count)));
}
";

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct Case {
    p: [f32; 4],
    n: [f32; 4],
    /// w: roughness.
    albedo: [f32; 4],
    /// w: metallic.
    f0: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Debug, bytemuck::Pod, bytemuck::Zeroable)]
struct Lit {
    body: [f32; 4],
    specular: [f32; 4],
    sampled: [f32; 4],
}

/// The share of the sun the cloud in these tests lets through.
const CLOUD: f32 = 0.4;
/// The sun's way: low, so the air colours it.
const SUN: [f32; 3] = [-0.98, -0.198_997_5, 0.0];

/// `SkyFrame`'s words with an atmosphere like the Earth's, the eye on the
/// ground at the frame's origin.
fn sky_frame() -> Vec<f32> {
    let (bottom, top) = (6360.0, 6460.0);
    let mut words = vec![0.0f32; helio_frame_api::lighting::sky::SKY_FRAME_BYTES as usize / 4];
    words[0..4].copy_from_slice(&[0.0, -bottom, 0.0, 1.0]);
    words[4..8].copy_from_slice(&[0.0, 1.0, 0.0, 0.004_65f32.cos()]);
    words[12..16].copy_from_slice(&[0.0, bottom, 0.0, 0.0]);
    words[16..44].copy_from_slice(&[
        0.0, 0.0, 0.0, 0.0, // placement: the ground at the world's origin
        5.802e-3, 13.558e-3, 33.1e-3, 8.0, // Rayleigh
        3.996e-3, 3.996e-3, 3.996e-3, 1.2, // Mie scattering
        4.40e-3, 4.40e-3, 4.40e-3, 0.8, // Mie absorption
        0.650e-3, 1.881e-3, 0.085e-3, 25.0, // ozone
        0.3, 0.3, 0.3, 15.0, // ground
        bottom, top, 0.004_65, 0.0,
    ]);
    words[43] = f32::from_bits(1);
    words
}

fn lit(cases: &[(GpuLight, Case)], cloud: bool) -> Option<Vec<Lit>> {
    let instance = wgpu::Instance::new(helio_core::wgpu_instance_descriptor().with_env());
    let adapter = pollster::block_on(instance.request_adapter(&Default::default())).ok();
    let Some(adapter) = adapter else {
        assert!(
            !std::env::var("PULSAR_REQUIRE_GPU").is_ok_and(|value| value == "1"),
            "PULSAR_REQUIRE_GPU=1 and no adapter"
        );
        eprintln!("GPU_VALIDATION_SKIPPED_NO_ADAPTER");
        return None;
    };
    let (device, queue) = pollster::block_on(adapter.request_device(&Default::default())).unwrap();
    let (device, queue) = (Arc::new(device), Arc::new(queue));
    let init = |contents: &[u8], usage| {
        device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("forward lamp"),
            contents,
            usage,
        })
    };
    let (storage, uniform) = (wgpu::BufferUsages::STORAGE, wgpu::BufferUsages::UNIFORM);
    let mut snippets = vec![
        helio_frame_api::gbuffer::SURFACE_SNIPPET,
        helio_frame_api::rays::stream::SNIPPET,
        helio_frame_api::gbuffer::BSDF_SNIPPET,
        helio_frame_api::lighting::sky::SKY_SNIPPET,
        helio_frame_api::sampling::HASH_SNIPPET,
        helio_light_api::LIGHT_LIST_SNIPPET,
        helio_light_api::LIGHT_ZBINS_SNIPPET,
        helio_light_api::SUN_OCCLUSION_SNIPPET,
        helio_light_api::LIGHT_FORWARD_SNIPPET,
        helio_light_api::LIGHT_UNSHADOWED_SNIPPET,
    ];
    snippets.extend(ForwardLampModel::Full.snippets());
    let module = helio_core::shader::module_with(&device, "forward lamp", SHADER, &snippets);
    let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some("forward lamp"),
        layout: None,
        module: &module,
        entry_point: Some("main"),
        compilation_options: Default::default(),
        cache: None,
    });

    let identity = glam::Mat4::IDENTITY;
    let camera = GpuCameraUniforms::new(
        identity,
        identity,
        glam::Vec3::new(0.0, 1.6, 2.0),
        0.1,
        100.0,
        0,
        [0.0; 2],
        identity,
    );
    let cameras = init(bytemuck::cast_slice(&[camera; 2]), storage);
    let lights: Vec<GpuLight> = cases.iter().map(|(light, _)| *light).collect();
    let lights = init(bytemuck::cast_slice(&lights), storage);
    let rows: Vec<Case> = cases.iter().map(|(_, case)| *case).collect();
    let rows = init(bytemuck::cast_slice(&rows), storage);
    let sky = init(bytemuck::cast_slice(&sky_frame()), uniform);
    let ies = helio_light_api::ies_stand_in(&device, &queue);
    let sampler = helio_light_api::ies_sampler(&device);
    let ltc = helio_light_api::ltc_table(&device, &queue);
    // A thin layer over everything (`w` alone, an optical depth), in the maps'
    // high part; the low part is off.
    let (map, frame) = if cloud {
        let texel = [0.0f32, 0.0, 0.0, -CLOUD.ln()].map(half);
        let map = device
            .create_texture_with_data(
                &queue,
                &wgpu::TextureDescriptor {
                    label: Some("a cloud"),
                    size: wgpu::Extent3d {
                        width: 2,
                        height: 1,
                        depth_or_array_layers: 1,
                    },
                    mip_level_count: 1,
                    sample_count: 1,
                    dimension: wgpu::TextureDimension::D2,
                    format: helio_frame_api::lighting::sun_transmittance::FORMAT,
                    usage: wgpu::TextureUsages::TEXTURE_BINDING,
                    view_formats: &[],
                    texture_binding_view_dimension: None,
                },
                Default::default(),
                bytemuck::cast_slice(&[texel; 2]),
            )
            .create_view(&Default::default());
        const VECS: usize = helio_frame_api::lighting::sun_transmittance::FRAME_BYTES as usize / 16;
        let mut frame = [[0.0f32; 4]; VECS];
        // The high media's sphere, which follows both parts: 10 km round the camera.
        frame[VECS - 1] = [0.0, 0.0, 0.0, 10.0];
        frame[..5].copy_from_slice(&[
            [0.0, 0.0, 1.0, 1.0],
            [-SUN[1], SUN[0], 0.0, 0.0],
            [SUN[0], SUN[1], SUN[2], 1.0],
            [0.0, 0.0, 0.0, 1.0],
            [0.0, 0.0, 0.0, 10.0],
        ]);
        (map, init(bytemuck::cast_slice(&frame), uniform))
    } else {
        // What the blank of the map's and frame's contracts holds: zeros, no medium.
        let zero = device
            .create_texture_with_data(
                &queue,
                &wgpu::TextureDescriptor {
                    label: Some("no sun transmittance"),
                    size: wgpu::Extent3d {
                        width: 1,
                        height: 1,
                        depth_or_array_layers: 1,
                    },
                    mip_level_count: 1,
                    sample_count: 1,
                    dimension: wgpu::TextureDimension::D2,
                    format: helio_frame_api::lighting::sun_transmittance::FORMAT,
                    usage: wgpu::TextureUsages::TEXTURE_BINDING,
                    view_formats: &[],
                    texture_binding_view_dimension: None,
                },
                Default::default(),
                bytemuck::cast_slice(&[[0u16; 4]]),
            )
            .create_view(&Default::default());
        let frame = [0u8; helio_frame_api::lighting::sun_transmittance::FRAME_BYTES as usize];
        (zero, init(&frame, uniform))
    };
    let size = (cases.len() * std::mem::size_of::<Lit>()) as u64;
    let out = device.create_buffer(&wgpu::BufferDescriptor {
        label: None,
        size,
        usage: storage | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    });
    let staging = device.create_buffer(&wgpu::BufferDescriptor {
        label: None,
        size,
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    let bind = |binding, resource| wgpu::BindGroupEntry { binding, resource };
    let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: None,
        layout: &pipeline.get_bind_group_layout(0),
        entries: &[
            bind(0, cameras.as_entire_binding()),
            bind(1, lights.as_entire_binding()),
            bind(2, rows.as_entire_binding()),
            bind(3, out.as_entire_binding()),
            bind(4, sky.as_entire_binding()),
            bind(5, wgpu::BindingResource::TextureView(&ies)),
            bind(6, wgpu::BindingResource::Sampler(&sampler)),
            bind(7, wgpu::BindingResource::TextureView(&ltc)),
            bind(8, wgpu::BindingResource::TextureView(&map)),
            bind(9, frame.as_entire_binding()),
        ],
    });
    let mut encoder = device.create_command_encoder(&Default::default());
    {
        let mut pass = encoder.begin_compute_pass(&Default::default());
        pass.set_pipeline(&pipeline);
        pass.set_bind_group(0, &group, &[]);
        pass.dispatch_workgroups(cases.len() as u32, 1, 1);
    }
    encoder.copy_buffer_to_buffer(&out, 0, &staging, 0, size);
    queue.submit([encoder.finish()]);
    staging
        .slice(..)
        .map_async(wgpu::MapMode::Read, |r| r.unwrap());
    device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
    let data = staging.slice(..).get_mapped_range().unwrap();
    Some(bytemuck::cast_slice(&data).to_vec())
}

/// `value` as an f16's bits (a normal number or zero).
fn half(value: f32) -> u16 {
    if value == 0.0 {
        return 0;
    }
    let bits = value.to_bits();
    let exponent = ((bits >> 23) & 0xff) as i32 - 127 + 15;
    assert!((1..31).contains(&exponent));
    ((bits >> 16) & 0x8000) as u16 | (exponent as u16) << 10 | ((bits >> 13) & 0x3ff) as u16
}

fn local(kind: LightShape, position: [f32; 3], shape: [f32; 4]) -> GpuLight {
    GpuLight {
        position_range: [position[0], position[1], position[2], 50.0],
        direction_outer: [0.0, -1.0, 0.0, 0.0],
        color_intensity: [1.0, 0.8, 0.6, 20.0],
        light_type: LightType::Area as u32,
        shape: [kind as u32 as f32, shape[1], shape[2], shape[3]],
        tangent: [1.0, 0.0, 0.0, 0.0],
        ies_profile_index: -1,
        light_function_index: -1,
        ..Default::default()
    }
}

fn sun() -> GpuLight {
    GpuLight {
        direction_outer: [SUN[0], SUN[1], SUN[2], 0.0],
        color_intensity: [1.0, 1.0, 1.0, 10.0],
        light_type: LightType::Directional as u32,
        ies_profile_index: -1,
        light_function_index: -1,
        ..Default::default()
    }
}

/// A profiled spot: the stand-in's first layer, brightest at the middle.
fn profiled() -> GpuLight {
    GpuLight {
        position_range: [0.6, 2.0, 0.2, 50.0],
        direction_outer: [0.0, -1.0, 0.0, 0.2],
        inner_angle: 0.4,
        color_intensity: [1.0, 0.8, 0.6, 20.0],
        light_type: LightType::Spot as u32,
        ies_profile_index: 0,
        ies_angle_scale: 1.0,
        light_function_index: -1,
        ..Default::default()
    }
}

/// A point on the floor before the eye.
fn floor(albedo: f32, roughness: f32, f0: f32, metallic: f32) -> Case {
    Case {
        p: [0.1, 0.0, 0.0, 1.0],
        n: [0.0, 1.0, 0.0, 0.0],
        albedo: [albedo, albedo, albedo, roughness],
        f0: [f0, f0, f0, metallic],
    }
}

fn sum(lit: &Lit) -> [f32; 3] {
    std::array::from_fn(|k| lit.body[k] + lit.specular[k])
}

#[test]
fn a_shaped_lamp_lights_as_its_samples_do() {
    let lamps = [
        (
            "rect",
            local(LightShape::Rect, [0.0, 1.5, -1.8], [0.0, 0.0, 1.2, 0.8]),
        ),
        (
            "tube",
            local(LightShape::Tube, [0.0, 1.5, -1.8], [0.0, 0.05, 1.5, 0.0]),
        ),
        (
            "sphere",
            local(LightShape::Sphere, [0.0, 1.5, -1.8], [0.0, 0.3, 0.0, 0.0]),
        ),
    ];
    let surfaces = [
        ("plastic", floor(0.5, 0.35, 0.04, 0.0)),
        ("black gloss", floor(0.0, 0.3, 0.04, 0.0)),
        ("metal", floor(0.0, 0.3, 0.9, 1.0)),
    ];
    let mut cases = Vec::new();
    let mut names = Vec::new();
    for (lamp, light) in lamps {
        for (surface, case) in surfaces {
            cases.push((light, case));
            names.push(format!("{lamp} on {surface}"));
        }
    }
    let Some(lit) = lit(&cases, false) else {
        return;
    };
    for ((name, lit), (_, case)) in names.iter().zip(&lit).zip(&cases) {
        let full = sum(lit);
        let error = full[1] / lit.sampled[1] - 1.0;
        println!(
            "{name}: {:.5} sampled {:.5} +- {:.5} ({:+.2}%)",
            full[1],
            lit.sampled[1],
            lit.sampled[3],
            100.0 * error
        );
        assert!(lit.sampled[1] > 0.0, "{name}: dark");
        assert!(
            (full[1] - lit.sampled[1]).abs() <= 0.05 * lit.sampled[1] + 5.0 * lit.sampled[3],
            "{name}: {full:?} against {:?}",
            lit.sampled
        );
        if case.albedo[0] == 0.0 {
            assert_eq!(lit.body[..3], [0.0; 3], "{name}: body light");
        }
    }
}

#[test]
fn a_profile_the_air_and_a_cloud_reach_a_forward_surface() {
    let surface = floor(0.5, 0.35, 0.04, 0.0);
    let cases = [(profiled(), surface), (sun(), surface)];
    let (Some(clear), Some(clouded)) = (lit(&cases, false), lit(&cases, true)) else {
        return;
    };
    let near = |a: f32, b: f32| (a - b).abs() <= 1e-4 * b.abs();
    for (name, lit) in ["profiled spot", "sun"].iter().zip(&clear) {
        let full = sum(lit);
        println!("{name}: {full:?} sampled {:?}", lit.sampled);
        assert!(
            (0..3).all(|k| full[k] > 0.0 && near(full[k], lit.sampled[k])),
            "{name}: {full:?} against {:?}",
            lit.sampled
        );
    }
    let low_sun = sum(&clear[1]);
    assert!(
        low_sun[0] > 1.5 * low_sun[2],
        "a low sun is warm: {low_sun:?}"
    );
    let under = sum(&clouded[1]);
    assert!(
        // The map's half floats hold the depth to 1 part in 2048.
        (0..3).all(|k| (under[k] / low_sun[k] - CLOUD).abs() <= 1e-3),
        "the cloud lets {CLOUD} through: {under:?} of {low_sun:?}"
    );
    let (spot, spot_under) = (sum(&clear[0]), sum(&clouded[0]));
    assert!(
        (0..3).all(|k| near(spot_under[k], spot[k])),
        "a cloud's map is along the sun alone: {spot_under:?} of {spot:?}"
    );
}
