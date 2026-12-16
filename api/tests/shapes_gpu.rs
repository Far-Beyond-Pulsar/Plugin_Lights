//! Shaped lights on a real device, against quadratures of their integrals
//! computed here on the CPU (f64, over the shape's area or its cone):
//!
//! - **Sampled incidence** (`light_sample_evaluate`): at a point, the mean of
//!   `radiance * max(n.l, 0)` over jittered-stratified samples equals the
//!   quadrature of `L_e max(n.w, 0)` over the solid angle the light covers,
//!   within five standard errors (the samples' spread over sqrt(N), which
//!   over-states a stratified mean's error) plus 1e-4 of it for f32.
//! - **Densities**: a sample's reported density is `light_shape_pdf` of its
//!   direction, and `light_shape_pdf` integrates to 1 over the light (the
//!   quadrature's directions), a tube's to its share of samples that are
//!   not null.
//! - **The closed form** (`light_ltc`): the diffuse lobe's form factor
//!   against the quadrature of `cos / pi` (exact for a rect; the disk's,
//!   sphere's and tube's outlines as `light_ltc.wgsl` states their error);
//!   the specular lobe against the quadrature of the frame's lobe
//!   (`lights_ltc_gen::lobe`) times the frame's multiple-scattering factor
//!   at table entries, within the table's own L1 error (a bound on any
//!   polygon's integral error, `lights_ltc_gen::measure`), the frame's
//!   albedo fit's distance from the lobe's integral, and the outline's.
//! - **Points in the light's own coordinates** (`light_shape_at`): a drawn
//!   sample's point names one place from every receiver and moves with its
//!   light; and an "at" answer is in the light's own measure: its mean over
//!   points uniform in that measure (a rect's, disk's or tube's area, a
//!   sun's disc), times the measure's size, equals the quadrature of the
//!   light's incidence, within five standard errors.

use std::f64::consts::PI;
use std::sync::Arc;

use helio_light_api::{GpuLight, LightShape, LightType, LTC_TABLE};

type V3 = [f64; 3];

fn add(a: V3, b: V3) -> V3 {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}
fn sub(a: V3, b: V3) -> V3 {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}
fn scale(a: V3, s: f64) -> V3 {
    [a[0] * s, a[1] * s, a[2] * s]
}
fn dot(a: V3, b: V3) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}
fn cross(a: V3, b: V3) -> V3 {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}
fn norm(a: V3) -> V3 {
    scale(a, 1.0 / dot(a, a).sqrt())
}
fn f32x4(a: V3, w: f64) -> [f32; 4] {
    [a[0] as f32, a[1] as f32, a[2] as f32, w as f32]
}

/// Two unit vectors across unit `n`.
fn basis(n: V3) -> (V3, V3) {
    let t = norm(cross(
        n,
        if n[0].abs() < 0.9 {
            [1.0, 0.0, 0.0]
        } else {
            [0.0, 1.0, 0.0]
        },
    ));
    (t, cross(n, t))
}

/// A test light: its row, and the quadrature of what it sends to `p`
/// (unit directions with their solid angles, over the part `p` sees).
struct Shape {
    row: GpuLight,
    /// The radiance a point of it emits (white light).
    radiance: f64,
    /// The share of its samples that are not null (1 except a tube).
    valid: Option<f64>,
}

const RANGE: f32 = 1.0e4;
const INTENSITY: f32 = 10.0;

fn local(
    kind: LightShape,
    centre: V3,
    axis: V3,
    tangent: V3,
    shape: [f32; 4],
    two_sided: bool,
) -> Shape {
    let mut row = GpuLight {
        position_range: f32x4(centre, RANGE as f64),
        direction_outer: f32x4(axis, 0.0),
        color_intensity: [1.0, 1.0, 1.0, INTENSITY],
        light_type: if kind == LightShape::Sphere && shape[1] == 0.0 {
            LightType::Point as u32
        } else {
            LightType::Area as u32
        },
        shape,
        tangent: f32x4(tangent, if two_sided { 1.0 } else { 0.0 }),
        ..Default::default()
    };
    row.shape[0] = kind as u32 as f32;
    let r = shape[1] as f64;
    let area = match kind {
        LightShape::Rect => shape[2] as f64 * shape[3] as f64,
        LightShape::Tube => 2.0 * r * shape[2] as f64 + PI * r * r,
        _ => PI * r * r,
    };
    Shape {
        row,
        radiance: INTENSITY as f64 / area,
        valid: None,
    }
}

/// The directions from `p` to the part of `shape` it sees, each with its
/// solid angle (midpoint rules over the shape's area, or its cone).
fn quadrature(shape: &GpuLight, p: V3, n_steps: usize) -> Vec<(V3, f64)> {
    let c = [
        shape.position_range[0] as f64,
        shape.position_range[1] as f64,
        shape.position_range[2] as f64,
    ];
    let axis = norm([
        shape.direction_outer[0] as f64,
        shape.direction_outer[1] as f64,
        shape.direction_outer[2] as f64,
    ]);
    let tangent = [
        shape.tangent[0] as f64,
        shape.tangent[1] as f64,
        shape.tangent[2] as f64,
    ];
    let two_sided = shape.tangent[3] > 0.5;
    let r = shape.shape[1] as f64;
    let mut out = Vec::new();
    // A surface point `y` with outward normal `ny` and area `da`.
    let area_point = |y: V3, ny: V3, da: f64, out: &mut Vec<(V3, f64)>| {
        let d = sub(y, p);
        let d2 = dot(d, d);
        let w = scale(d, 1.0 / d2.sqrt());
        let cos_l = -dot(ny, w);
        if cos_l > 0.0 {
            out.push((w, da * cos_l / d2));
        }
    };
    let n = n_steps;
    if shape.light_type == LightType::Directional as u32 {
        let toward = norm(scale(axis, -1.0));
        cone(toward, 1.0 - (shape.shape[1] as f64).cos(), n, &mut out);
        return out;
    }
    match shape.shape[0] as u32 {
        k if k == LightShape::Rect as u32 => {
            let ex = tangent;
            let ey = cross(axis, ex);
            let (w, h) = (shape.shape[2] as f64, shape.shape[3] as f64);
            let side = if two_sided && dot(axis, sub(p, c)) < 0.0 {
                -1.0
            } else {
                1.0
            };
            for i in 0..n {
                for j in 0..n {
                    let x = ((i as f64 + 0.5) / n as f64 - 0.5) * w;
                    let y = ((j as f64 + 0.5) / n as f64 - 0.5) * h;
                    area_point(
                        add(c, add(scale(ex, x), scale(ey, y))),
                        scale(axis, side),
                        w * h / (n * n) as f64,
                        &mut out,
                    );
                }
            }
        }
        k if k == LightShape::Disk as u32 => {
            let (e1, e2) = basis(axis);
            let side = if two_sided && dot(axis, sub(p, c)) < 0.0 {
                -1.0
            } else {
                1.0
            };
            for i in 0..n {
                let rho = (i as f64 + 0.5) / n as f64 * r;
                for j in 0..4 * n {
                    let t = (j as f64 + 0.5) / (4 * n) as f64 * 2.0 * PI;
                    let y = add(c, add(scale(e1, rho * t.cos()), scale(e2, rho * t.sin())));
                    area_point(
                        y,
                        scale(axis, side),
                        rho * (r / n as f64) * (2.0 * PI / (4 * n) as f64),
                        &mut out,
                    );
                }
            }
        }
        k if k == LightShape::Tube as u32 => {
            let len = shape.shape[2] as f64;
            let a = norm(tangent);
            let (e1, e2) = basis(a);
            // The cylinder.
            for i in 0..n {
                let z = ((i as f64 + 0.5) / n as f64 - 0.5) * len;
                for j in 0..4 * n {
                    let t = (j as f64 + 0.5) / (4 * n) as f64 * 2.0 * PI;
                    let ny = add(scale(e1, t.cos()), scale(e2, t.sin()));
                    let y = add(add(c, scale(a, z)), scale(ny, r));
                    area_point(
                        y,
                        ny,
                        len / n as f64 * r * 2.0 * PI / (4 * n) as f64,
                        &mut out,
                    );
                }
            }
            // The two hemispherical ends.
            for (end, out_axis) in [
                (add(c, scale(a, 0.5 * len)), a),
                (sub(c, scale(a, 0.5 * len)), scale(a, -1.0)),
            ] {
                let (f1, f2) = basis(out_axis);
                for i in 0..n {
                    let th = (i as f64 + 0.5) / n as f64 * 0.5 * PI;
                    for j in 0..4 * n {
                        let ph = (j as f64 + 0.5) / (4 * n) as f64 * 2.0 * PI;
                        let ny = add(
                            scale(out_axis, th.cos()),
                            add(
                                scale(f1, th.sin() * ph.cos()),
                                scale(f2, th.sin() * ph.sin()),
                            ),
                        );
                        let da =
                            r * r * th.sin() * (0.5 * PI / n as f64) * (2.0 * PI / (4 * n) as f64);
                        area_point(add(end, scale(ny, r)), ny, da, &mut out);
                    }
                }
            }
        }
        _ => {
            let to = sub(c, p);
            let d2 = dot(to, to);
            let sin2 = r * r / d2;
            cone(norm(to), sin2 / (1.0 + (1.0 - sin2).sqrt()), n, &mut out);
        }
    }
    out
}

/// The cone about unit `axis` whose `1 - cos` is `one_minus`, by its solid
/// angle (uniform in cosine and azimuth).
fn cone(axis: V3, one_minus: f64, n: usize, out: &mut Vec<(V3, f64)>) {
    let (e1, e2) = basis(axis);
    let dw = one_minus / n as f64 * 2.0 * PI / (4 * n) as f64;
    for i in 0..n {
        let k = (i as f64 + 0.5) / n as f64 * one_minus;
        let cos_t = 1.0 - k;
        let sin_t = (k * (2.0 - k)).max(0.0).sqrt();
        for j in 0..4 * n {
            let ph = (j as f64 + 0.5) / (4 * n) as f64 * 2.0 * PI;
            let w = add(
                scale(axis, cos_t),
                add(scale(e1, sin_t * ph.cos()), scale(e2, sin_t * ph.sin())),
            );
            out.push((w, dw));
        }
    }
}

// ── The device side ─────────────────────────────────────────────────────────

const SHADER: &str = "//!use frame_surface
//!use frame_ray_stream
//!use frame_bsdf
//!use frame_sky
//!use frame_hash
//!use light_list
//!use light_incidence
//!use light_shapes
//!use light_ltc
struct Case {
    p: vec4<f32>,
    n: vec4<f32>,
    wo: vec4<f32>,
    // x: the light's row; y: the roughness's bits.
    light: vec4<u32>,
}
@group(0) @binding(0) var<uniform> sky_frame: SkyFrame;
@group(0) @binding(1) var ies_textures: texture_2d_array<f32>;
@group(0) @binding(2) var ies_sampler: sampler;
@group(0) @binding(3) var ltc_table: texture_2d<f32>;
@group(0) @binding(4) var<storage, read> lights: array<GpuLight>;
@group(0) @binding(5) var<storage, read> cases: array<Case>;
@group(0) @binding(6) var<storage, read> dirs: array<vec4<f32>>;
@group(0) @binding(7) var<storage, read_write> out: array<vec4<f32>>;
// x: samples a case (a square), y: cases, z: directions.
@group(0) @binding(8) var<uniform> params: vec4<u32>;

@compute @workgroup_size(64)
fn samples(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = id.x;
    if i >= params.x * params.y { return; }
    let c = cases[i / params.x];
    let k = i % params.x;
    let side = u32(round(sqrt(f32(params.x))));
    let jitter = frame_hash2(vec2<u32>(k, i / params.x));
    let u = (vec2<f32>(f32(k % side), f32(k / side)) + vec2<f32>(frame_unit(jitter.x), frame_unit(jitter.y))) / f32(side);
    let light = lights[c.light.x];
    let s = light_sample_evaluate(light, c.p.xyz, light_point_word(u.x, u.y), vec3<f32>(0.0));
    let cos_r = max(dot(c.n.xyz, s.L), 0.0);
    let empty = select(0.0, 1.0, all(s.radiance <= vec3<f32>(0.0)));
    let check = select(light_shape_pdf(light, c.p.xyz, s.L), 0.0, empty > 0.0);
    out[i] = vec4<f32>(s.radiance.x * cos_r, s.pdf, check, empty);
}

// Points uniform in the light's own coordinates (stratified), answered at
// the case's point: the radiance a unit of the light's measure sends there
// times the receiver's cosine.
@compute @workgroup_size(64)
fn at_points(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = id.x;
    if i >= params.x * params.y { return; }
    let c = cases[i / params.x];
    let k = i % params.x;
    let side = u32(round(sqrt(f32(params.x))));
    let jitter = frame_hash2(vec2<u32>(k, i / params.x));
    let u = (vec2<f32>(f32(k % side), f32(k / side)) + vec2<f32>(frame_unit(jitter.x), frame_unit(jitter.y))) / f32(side);
    let a = light_shape_at(lights[c.light.x], c.p.xyz, light_point_word(u.x, u.y), vec3<f32>(0.0));
    out[i] = vec4<f32>(a.seen.x * a.measure * max(dot(c.n.xyz, a.L), 0.0), 0.0, 0.0, 0.0);
}

// A sample drawn at the case's point, its point answered from another
// receiver (`wo.xyz`) and for the light moved (row `light.z`): the place
// each names (a directional light's: its direction), and whether found (the
// moved light's: 2, plus 1 where the answer at the draw's receiver is the
// draw).
@compute @workgroup_size(64)
fn same_place(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = id.x;
    if i >= params.x * params.y { return; }
    let c = cases[i / params.x];
    let k = i % params.x;
    let side = u32(round(sqrt(f32(params.x))));
    let jitter = frame_hash2(vec2<u32>(k, i / params.x));
    let u = (vec2<f32>(f32(k % side), f32(k / side)) + vec2<f32>(frame_unit(jitter.x), frame_unit(jitter.y))) / f32(side);
    let light = lights[c.light.x];
    let s = light_sample_evaluate(light, c.p.xyz, light_point_word(u.x, u.y), vec3<f32>(0.0));
    let far = light.light_type == LIGHT_DIRECTIONAL;
    let found = any(s.radiance > vec3<f32>(0.0));
    let here = light_shape_at(light, c.p.xyz, s.point, vec3<f32>(0.0));
    let there = light_shape_at(light, c.wo.xyz, s.point, vec3<f32>(0.0));
    let moved = light_shape_at(lights[c.light.z], c.p.xyz, s.point, vec3<f32>(0.0));
    let place = select(c.p.xyz + s.L * s.distance, s.L, far);
    let place_there = select(c.wo.xyz + there.L * there.distance, there.L, far);
    let place_moved = select(c.p.xyz + moved.L * moved.distance, moved.L, far);
    // The answer at the draw's own receiver is the draw's: its density and
    // its radiance over that density.
    let same = select(0.0, 1.0, found && abs(here.pdf - s.pdf) <= 1e-5 * s.pdf && all(abs(here.seen / here.pdf - s.radiance) <= 1e-5 * s.radiance + vec3<f32>(1e-30)));
    out[3u * i] = vec4<f32>(place, select(0.0, 1.0, found));
    out[3u * i + 1u] = vec4<f32>(place_there, select(0.0, 1.0, any(there.seen > vec3<f32>(0.0))));
    // (A sphere's point may face away from `p` once the sphere moved.)
    let moved_found = select(0.0, 2.0, any(moved.seen > vec3<f32>(0.0)));
    out[3u * i + 2u] = vec4<f32>(place_moved, same + moved_found);
}

@compute @workgroup_size(64)
fn densities(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = id.x;
    if i >= params.z { return; }
    let d = dirs[i];
    let c = cases[u32(d.w)];
    out[i] = vec4<f32>(light_shape_pdf(lights[c.light.x], c.p.xyz, normalize(d.xyz)), 0.0, 0.0, 0.0);
}

@compute @workgroup_size(64)
fn closed_form(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = id.x;
    if i >= params.y { return; }
    let c = cases[i];
    let light = lights[c.light.x];
    let roughness = bitcast<f32>(c.light.y);
    // All diffuse: albedo 1, no specular reflectance (the diffuse
    // reflectance is then exactly 1).
    let diffuse = SurfaceData(vec4<f32>(1.0), c.n.xyz, 1.0, roughness, 0.0, vec3<f32>(0.0), vec3<f32>(0.0), 1.0, 0u, vec3<f32>(0.0), 0.0, 0.0, 0.0, 0.0);
    // All specular: a metal of reflectance 1 (Fresnel is then 1).
    let specular = SurfaceData(vec4<f32>(0.0, 0.0, 0.0, 1.0), c.n.xyz, 1.0, roughness, 1.0, vec3<f32>(1.0), vec3<f32>(0.0), 1.0, 0u, vec3<f32>(0.0), 0.0, 0.0, 0.0, 0.0);
    // The frame's albedo of the lobe and its multiple-scattering factor.
    let e = bsdf_albedo(clamp(dot(c.n.xyz, c.wo.xyz), LIGHT_LTC_MIN_COS, 1.0), bsdf_alphas(specular));
    out[i] = vec4<f32>(light_ltc(light, c.p.xyz, diffuse, c.wo.xyz).x, light_ltc(light, c.p.xyz, specular, c.wo.xyz).x, e.x, bsdf_compensation(e, vec3<f32>(1.0)).x);
}

@compute @workgroup_size(64)
fn arrival_widths(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = id.x;
    if i >= params.y { return; }
    let c = cases[i];
    let width = bitcast<f32>(c.light.y);
    let r = light_arrival_at(lights[c.light.x], c.p.xyz, width);
    out[i] = vec4<f32>(r.radiance, r.distance);
}
";

const SNIPPETS: [helio_core::shader::ShaderSnippet; 9] = [
    helio_frame_api::gbuffer::SURFACE_SNIPPET,
    helio_frame_api::rays::stream::SNIPPET,
    helio_frame_api::gbuffer::BSDF_SNIPPET,
    helio_frame_api::lighting::sky::SKY_SNIPPET,
    helio_frame_api::sampling::HASH_SNIPPET,
    helio_light_api::LIGHT_LIST_SNIPPET,
    helio_light_api::LIGHT_INCIDENCE_SNIPPET,
    helio_light_api::LIGHT_SHAPES_SNIPPET,
    helio_light_api::LIGHT_LTC_SNIPPET,
];

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct Case {
    p: [f32; 4],
    n: [f32; 4],
    wo: [f32; 4],
    light: [u32; 4],
}

struct Gpu {
    device: Arc<wgpu::Device>,
    queue: Arc<wgpu::Queue>,
}

fn gpu() -> Option<Gpu> {
    let instance = wgpu::Instance::new(helio_core::wgpu_instance_descriptor());
    let adapter = pollster::block_on(instance.request_adapter(&Default::default())).ok()?;
    let (device, queue) = pollster::block_on(adapter.request_device(&Default::default())).ok()?;
    Some(Gpu {
        device: Arc::new(device),
        queue: Arc::new(queue),
    })
}

/// Runs `entry` over `threads` invocations; returns `out`.
fn run(
    gpu: &Gpu,
    entry: &str,
    lights: &[GpuLight],
    cases: &[Case],
    dirs: &[[f32; 4]],
    params: [u32; 4],
    threads: u32,
) -> Vec<[f32; 4]> {
    use wgpu::util::DeviceExt;
    let device = &gpu.device;
    let source = helio_core::shader::resolve_with(SHADER, &SNIPPETS);
    let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("shapes test"),
        source: wgpu::ShaderSource::Wgsl(source),
    });
    let buffer = |binding: u32, ty: wgpu::BufferBindingType| wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer {
            ty,
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    };
    let read = wgpu::BufferBindingType::Storage { read_only: true };
    let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: None,
        entries: &[
            buffer(0, wgpu::BufferBindingType::Uniform),
            wgpu::BindGroupLayoutEntry {
                binding: 1,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Texture {
                    sample_type: wgpu::TextureSampleType::Float { filterable: true },
                    view_dimension: wgpu::TextureViewDimension::D2Array,
                    multisampled: false,
                },
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 2,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                count: None,
            },
            helio_light_api::ltc_table_layout_entry(3, wgpu::ShaderStages::COMPUTE),
            buffer(4, read),
            buffer(5, read),
            buffer(6, read),
            buffer(7, wgpu::BufferBindingType::Storage { read_only: false }),
            buffer(8, wgpu::BufferBindingType::Uniform),
        ],
    });
    let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: None,
        bind_group_layouts: &[Some(&layout)],
        immediate_size: 0,
    });
    let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: None,
        layout: Some(&pipeline_layout),
        module: &module,
        entry_point: Some(entry),
        compilation_options: Default::default(),
        cache: None,
    });
    let storage = |data: &[u8]| {
        device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: None,
            contents: data,
            usage: wgpu::BufferUsages::STORAGE,
        })
    };
    let sky = device.create_buffer(&wgpu::BufferDescriptor {
        label: None,
        size: helio_frame_api::lighting::sky::SKY_FRAME_BYTES,
        usage: wgpu::BufferUsages::UNIFORM,
        mapped_at_creation: false,
    });
    let ies = helio_light_api::ies_stand_in(device, &gpu.queue);
    let ies_sampler = helio_light_api::ies_sampler(device);
    let ltc = helio_light_api::ltc_table(device, &gpu.queue);
    let lights_buf = storage(bytemuck::cast_slice(lights));
    let cases_buf = storage(bytemuck::cast_slice(cases));
    let dirs_buf = storage(bytemuck::cast_slice(if dirs.is_empty() {
        &[[0.0f32; 4]]
    } else {
        dirs
    }));
    let out_size = (threads.max(1) as u64) * 16;
    let out = device.create_buffer(&wgpu::BufferDescriptor {
        label: None,
        size: out_size,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    });
    let params_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: None,
        contents: bytemuck::bytes_of(&params),
        usage: wgpu::BufferUsages::UNIFORM,
    });
    let entries: Vec<wgpu::BindGroupEntry> = vec![
        wgpu::BindGroupEntry {
            binding: 0,
            resource: sky.as_entire_binding(),
        },
        wgpu::BindGroupEntry {
            binding: 1,
            resource: wgpu::BindingResource::TextureView(&ies),
        },
        wgpu::BindGroupEntry {
            binding: 2,
            resource: wgpu::BindingResource::Sampler(&ies_sampler),
        },
        wgpu::BindGroupEntry {
            binding: 3,
            resource: wgpu::BindingResource::TextureView(&ltc),
        },
        wgpu::BindGroupEntry {
            binding: 4,
            resource: lights_buf.as_entire_binding(),
        },
        wgpu::BindGroupEntry {
            binding: 5,
            resource: cases_buf.as_entire_binding(),
        },
        wgpu::BindGroupEntry {
            binding: 6,
            resource: dirs_buf.as_entire_binding(),
        },
        wgpu::BindGroupEntry {
            binding: 7,
            resource: out.as_entire_binding(),
        },
        wgpu::BindGroupEntry {
            binding: 8,
            resource: params_buf.as_entire_binding(),
        },
    ];
    let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: None,
        layout: &layout,
        entries: &entries,
    });
    let staging = device.create_buffer(&wgpu::BufferDescriptor {
        label: None,
        size: out_size,
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    let mut encoder = device.create_command_encoder(&Default::default());
    {
        let mut pass = encoder.begin_compute_pass(&Default::default());
        pass.set_pipeline(&pipeline);
        pass.set_bind_group(0, &group, &[]);
        let groups = threads.div_ceil(64);
        pass.dispatch_workgroups(groups.min(65535), groups.div_ceil(65535), 1);
    }
    encoder.copy_buffer_to_buffer(&out, 0, &staging, 0, out_size);
    gpu.queue.submit([encoder.finish()]);
    staging
        .slice(..)
        .map_async(wgpu::MapMode::Read, |r| r.unwrap());
    device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
    let data = staging.slice(..).get_mapped_range().unwrap();
    bytemuck::cast_slice(&data).to_vec()
}

/// A test point: where, its normal, the light it looks at.
struct Point {
    p: V3,
    n: V3,
    shape: Shape,
    name: &'static str,
}

fn points() -> Vec<Point> {
    let down = [0.0, -1.0, 0.0];
    let x = [1.0, 0.0, 0.0];
    let up = [0.0, 1.0, 0.0];
    let tilted = norm([0.8, 0.45, 0.0]);
    let mut tube = local(
        LightShape::Tube,
        [0.0, 1.0, 0.3],
        down,
        x,
        [0.0, 0.1, 1.2, 0.0],
        false,
    );
    tube.valid = Some(0.0);
    let mut sun = GpuLight {
        direction_outer: f32x4(norm([-0.3, -1.0, -0.2]), 0.0),
        color_intensity: [1.0, 1.0, 1.0, 3.0],
        light_type: LightType::Directional as u32,
        shape: [0.0, 5.0f32.to_radians(), 0.0, 0.0],
        ..Default::default()
    };
    // A light of another space crosses no air.
    sun._pad = 1 << 23;
    vec![
        Point {
            name: "rect",
            p: [0.3, 0.0, 0.2],
            n: up,
            shape: local(
                LightShape::Rect,
                [0.0, 2.0, 0.0],
                down,
                x,
                [0.0, 0.0, 1.0, 0.5],
                false,
            ),
        },
        Point {
            name: "rect across the horizon",
            p: [0.3, 0.0, 0.2],
            n: tilted,
            shape: local(
                LightShape::Rect,
                [-0.4, 1.0, 0.0],
                down,
                x,
                [0.0, 0.0, 2.0, 1.5],
                false,
            ),
        },
        Point {
            name: "small far rect (by area)",
            p: [0.2, 0.0, 0.0],
            n: up,
            shape: local(
                LightShape::Rect,
                [0.0, 5.0, 0.0],
                down,
                x,
                [0.0, 0.0, 0.1, 0.1],
                false,
            ),
        },
        Point {
            name: "disk",
            p: [0.2, 0.0, -0.1],
            n: up,
            shape: local(
                LightShape::Disk,
                [0.0, 1.5, 0.0],
                down,
                x,
                [0.0, 0.5, 0.0, 0.0],
                false,
            ),
        },
        Point {
            name: "two-sided disk from behind",
            p: [0.2, 2.5, -0.1],
            n: down,
            shape: local(
                LightShape::Disk,
                [0.0, 1.5, 0.0],
                down,
                x,
                [0.0, 0.5, 0.0, 0.0],
                true,
            ),
        },
        Point {
            name: "sphere",
            p: [0.0, 0.0, 0.0],
            n: up,
            shape: local(
                LightShape::Sphere,
                [0.5, 1.2, 0.0],
                down,
                x,
                [0.0, 0.4, 0.0, 0.0],
                false,
            ),
        },
        Point {
            name: "tube",
            p: [0.1, 0.0, 0.0],
            n: up,
            shape: tube,
        },
        Point {
            name: "directional disc",
            p: [0.0; 3],
            n: up,
            shape: Shape {
                row: sun,
                radiance: 0.0,
                valid: None,
            },
        },
    ]
}

/// The quadrature of what `point`'s light sends it times its cosine.
fn expected(point: &Point, q: &[(V3, f64)]) -> f64 {
    let directional = point.shape.row.light_type == LightType::Directional as u32;
    let le = if directional {
        // A disc of irradiance E: radiance E over its solid angle.
        let total: f64 = q.iter().map(|(_, w)| w).sum();
        point.shape.row.color_intensity[3] as f64 / total
    } else {
        point.shape.radiance
    };
    q.iter()
        .map(|(w, dw)| le * dot(point.n, *w).max(0.0) * dw)
        .sum()
}

/// `(mean, standard error)` of the first numbers of `rows`.
fn mean_se(rows: &[[f32; 4]]) -> (f64, f64) {
    let values: Vec<f64> = rows.iter().map(|r| r[0] as f64).collect();
    let mean = values.iter().sum::<f64>() / values.len() as f64;
    let var =
        values.iter().map(|v| (v - mean) * (v - mean)).sum::<f64>() / (values.len() - 1) as f64;
    (mean, (var / values.len() as f64).sqrt())
}

fn cases_of(points: &[Point]) -> Vec<Case> {
    points
        .iter()
        .enumerate()
        .map(|(i, p)| Case {
            p: f32x4(p.p, 1.0),
            n: f32x4(p.n, 0.0),
            wo: f32x4(p.n, 0.0),
            light: [i as u32, 0, 0, 0],
        })
        .collect()
}

#[test]
fn sampled_shapes_match_their_integrals_and_their_densities_integrate_to_one() {
    let Some(gpu) = gpu() else {
        eprintln!("GPU_VALIDATION_SKIPPED_NO_ADAPTER");
        return;
    };
    let points = points();
    let lights: Vec<GpuLight> = points.iter().map(|p| p.shape.row).collect();
    let cases = cases_of(&points);
    let side = 256u32;
    let samples = side * side;
    let drawn = run(
        &gpu,
        "samples",
        &lights,
        &cases,
        &[],
        [samples, cases.len() as u32, 0, 0],
        samples * cases.len() as u32,
    );
    let mut dirs = Vec::new();
    let mut quads = Vec::new();
    for (i, point) in points.iter().enumerate() {
        let q = quadrature(&point.shape.row, point.p, 400);
        for (w, _) in &q {
            dirs.push(f32x4(*w, i as f64));
        }
        quads.push(q);
    }
    let densities = run(
        &gpu,
        "densities",
        &lights,
        &cases,
        &dirs,
        [0, cases.len() as u32, dirs.len() as u32, 0],
        dirs.len() as u32,
    );
    let mut at = 0;
    for (i, point) in points.iter().enumerate() {
        let q = &quads[i];
        let rows = &drawn[i * samples as usize..(i + 1) * samples as usize];
        // Sampled incidence against the quadrature.
        let expected = expected(point, q);
        let (mean, se) = mean_se(rows);
        println!(
            "{}: sampled {mean:.6} quadrature {expected:.6} (se {se:.2e})",
            point.name
        );
        assert!(
            (mean - expected).abs() <= 5.0 * se + 1e-4 * expected,
            "{}: sampled mean {mean} against {expected} (se {se})",
            point.name
        );
        // A sample's density is its direction's. Where a ray grazes a
        // curved surface the density (over the cosine there) is fixed by the
        // f32 direction's own rounding: a direction 6e-8 off moves a hit
        // whose cosine is 0.007 by 2% of it. A tube's samples within that
        // band of its silhouette (0.7% of them here) may disagree; at most
        // one in a hundred.
        let nulls = rows.iter().filter(|r| r[3] > 0.5).count();
        let mut disagree = 0;
        for r in rows.iter().filter(|r| r[3] < 0.5) {
            assert!(r[1] > 0.0, "{}: a shaped sample has a density", point.name);
            if ((r[2] - r[1]) / r[1]).abs() >= 2e-3 {
                disagree += 1;
            }
        }
        println!(
            "{}: {disagree} of {samples} samples' densities disagree with their directions'",
            point.name
        );
        assert!(
            disagree * 100 <= samples as usize,
            "{}: {disagree} samples' densities are not their directions'",
            point.name
        );
        // The density integrates to the share of samples that are not null.
        let integral: f64 = q
            .iter()
            .zip(&densities[at..at + q.len()])
            .map(|((_, dw), d)| d[0] as f64 * dw)
            .sum();
        at += q.len();
        let valid = 1.0 - nulls as f64 / samples as f64;
        println!(
            "{}: density integrates to {integral:.5}, {valid:.5} of samples not null",
            point.name
        );
        match point.shape.valid {
            None => {
                assert_eq!(nulls, 0, "{}: null samples", point.name);
                assert!(
                    (integral - 1.0).abs() < 2e-3,
                    "{}: density integrates to {integral}",
                    point.name
                );
            }
            Some(_) => {
                // The share of non-null samples is itself an estimate:
                // binomial standard error.
                let se = (valid * (1.0 - valid) / samples as f64).sqrt();
                assert!(
                    (integral - valid).abs() < 5.0 * se + 2e-3,
                    "{}: density integrates to {integral}, {valid} of samples are not null",
                    point.name
                );
            }
        }
    }
}

/// The size of the measure a light's point words are uniform in (its
/// area; a sun's disc: its solid angle), `None` where they are not uniform
/// in it (a sphere's direction from its centre, packed octahedrally) or the
/// light is a delta.
fn word_measure(row: &GpuLight) -> Option<f64> {
    if row.light_type == LightType::Directional as u32 {
        let s = (0.5 * row.shape[1] as f64).sin();
        return (row.shape[1] > 0.0).then_some(2.0 * PI * 2.0 * s * s);
    }
    let r = row.shape[1] as f64;
    match row.shape[0] as u32 {
        1 => Some(row.shape[2] as f64 * row.shape[3] as f64),
        2 => Some(PI * r * r),
        3 => Some(2.0 * PI * r * (row.shape[2] as f64 + 2.0 * r)),
        _ => None,
    }
}

/// An "at" answer is the light's radiance in its own measure: over points
/// uniform in that measure, its mean times the measure's size is the
/// light's incidence (the quadrature), within five standard errors.
#[test]
fn answers_at_a_light_s_own_points_integrate_to_its_light() {
    let Some(gpu) = gpu() else {
        eprintln!("GPU_VALIDATION_SKIPPED_NO_ADAPTER");
        return;
    };
    let points: Vec<Point> = points()
        .into_iter()
        .filter(|p| word_measure(&p.shape.row).is_some())
        .collect();
    assert_eq!(points.len(), 7, "every shape but the sphere");
    let lights: Vec<GpuLight> = points.iter().map(|p| p.shape.row).collect();
    let cases = cases_of(&points);
    let side = 256u32;
    let samples = side * side;
    let rows = run(
        &gpu,
        "at_points",
        &lights,
        &cases,
        &[],
        [samples, cases.len() as u32, 0, 0],
        samples * cases.len() as u32,
    );
    for (i, point) in points.iter().enumerate() {
        let expected = expected(point, &quadrature(&point.shape.row, point.p, 400));
        let size = word_measure(&point.shape.row).unwrap();
        let (mean, se) = mean_se(&rows[i * samples as usize..(i + 1) * samples as usize]);
        let (mean, se) = (mean * size, se * size);
        println!(
            "{}: at its points {mean:.6} quadrature {expected:.6} (se {se:.2e})",
            point.name
        );
        assert!(
            (mean - expected).abs() <= 5.0 * se + 1e-4 * expected,
            "{}: answers at its points integrate to {mean} against {expected} (se {se})",
            point.name
        );
    }
}

/// A drawn sample's point names one place: answered from another receiver
/// it is the same place (where that receiver sees it), answered for the
/// light moved it moved with the light, and answered at the draw's own
/// receiver it is the draw (density and radiance).
#[test]
fn a_point_on_a_light_names_one_place_from_every_receiver() {
    let Some(gpu) = gpu() else {
        eprintln!("GPU_VALIDATION_SKIPPED_NO_ADAPTER");
        return;
    };
    let points = points();
    let offset = [0.7, -0.2, 0.4];
    let mut lights: Vec<GpuLight> = points.iter().map(|p| p.shape.row).collect();
    for p in &points {
        let mut moved = p.shape.row;
        for (k, o) in offset.iter().enumerate() {
            moved.position_range[k] += *o as f32;
        }
        lights.push(moved);
    }
    let n = points.len() as u32;
    let cases: Vec<Case> = cases_of(&points)
        .into_iter()
        .enumerate()
        .map(|(i, mut c)| {
            // Another receiver, beside the first, lit from the same side.
            let there = add(points[i].p, [0.25, 0.05, -0.15]);
            c.wo = f32x4(there, 1.0);
            c.light[2] = i as u32 + n;
            c
        })
        .collect();
    let side = 64u32;
    let samples = side * side;
    let rows = run(
        &gpu,
        "same_place",
        &lights,
        &cases,
        &[],
        [samples, n, 0, 0],
        3 * samples * n,
    );
    for (i, point) in points.iter().enumerate() {
        let directional = point.shape.row.light_type == LightType::Directional as u32;
        let size = if directional {
            1.0
        } else {
            let c = point.shape.row.position_range;
            let d = sub([c[0] as f64, c[1] as f64, c[2] as f64], point.p);
            dot(d, d).sqrt()
        };
        // A point's place is read from its packed direction and distance:
        // `scene_pack_unit`'s step (about 5e-5 of a radian) over the
        // distance, from each of two receivers.
        let tolerance = 2e-4 * size + 1e-5;
        let (mut found, mut seen_there, mut found_moved) = (0, 0, 0);
        for k in 0..samples as usize {
            let at = 3 * (i * samples as usize + k);
            let [here, there, moved] = [rows[at], rows[at + 1], rows[at + 2]];
            if here[3] < 0.5 {
                continue;
            }
            found += 1;
            let place = [here[0] as f64, here[1] as f64, here[2] as f64];
            let flags = moved[3] as u32;
            assert!(
                flags & 1 == 1,
                "{}: the answer at the draw's receiver is not the draw",
                point.name
            );
            if flags & 2 != 0 {
                found_moved += 1;
                let shifted = if directional {
                    place
                } else {
                    add(place, offset)
                };
                let m = [moved[0] as f64, moved[1] as f64, moved[2] as f64];
                let gap = sub(m, shifted);
                assert!(
                    dot(gap, gap).sqrt() <= tolerance,
                    "{}: the moved light's point is {m:?}, not {shifted:?}",
                    point.name
                );
            }
            if there[3] > 0.5 {
                seen_there += 1;
                let t = [there[0] as f64, there[1] as f64, there[2] as f64];
                let gap = sub(t, place);
                assert!(
                    dot(gap, gap).sqrt() <= tolerance,
                    "{}: from another receiver the point is {t:?}, not {place:?}",
                    point.name
                );
            }
        }
        println!(
            "{}: {found} of {samples} drawn, {seen_there} seen from the other receiver, {found_moved} on the moved light",
            point.name
        );
        assert!(
            found * 2 > samples as usize,
            "{}: too few samples",
            point.name
        );
        assert!(
            found_moved * 2 > found,
            "{}: the moved light shows too few",
            point.name
        );
        assert!(
            seen_there * 2 > found,
            "{}: the other receiver sees too few",
            point.name
        );
    }
}

/// The table's texel `(i, j)`.
fn table(i: usize, j: usize) -> [f32; 4] {
    let size = lights_ltc_gen::SIZE;
    let at = (j * size + i) * 16;
    let f =
        |k: usize| f32::from_le_bytes(LTC_TABLE[at + 4 * k..at + 4 * k + 4].try_into().unwrap());
    [f(0), f(1), f(2), f(3)]
}

#[test]
fn the_closed_form_matches_the_quadrature_within_the_fit() {
    let Some(gpu) = gpu() else {
        eprintln!("GPU_VALIDATION_SKIPPED_NO_ADAPTER");
        return;
    };
    // Each outline's own error against the shape's form factor
    // (`light_ltc.wgsl`): exact for a rect; the octagons 0.1%; the tube's
    // chords 2%.
    let outline = |name: &str| -> f64 {
        if name.starts_with("rect") || name.starts_with("small") {
            1e-4
        } else if name.starts_with("tube") {
            0.02
        } else {
            0.003
        }
    };
    let points: Vec<Point> = points()
        .into_iter()
        .filter(|p| p.shape.row.light_type != LightType::Directional as u32)
        .collect();
    let lights: Vec<GpuLight> = points.iter().map(|p| p.shape.row).collect();
    // Table entries: (roughness column, view row).
    let entries = [(32usize, 24usize), (16, 40), (48, 10)];
    let mut cases = Vec::new();
    for (i, point) in points.iter().enumerate() {
        for &(ri, vj) in &entries {
            let roughness = lights_ltc_gen::roughness_at(ri);
            let cos_o = lights_ltc_gen::cos_at(vj);
            let (t, _) = basis(point.n);
            let wo = norm(add(
                scale(point.n, cos_o),
                scale(t, (1.0 - cos_o * cos_o).sqrt()),
            ));
            cases.push((i, ri, vj, roughness, wo));
        }
    }
    let rows: Vec<Case> = cases
        .iter()
        .map(|&(i, _, _, roughness, wo)| Case {
            p: f32x4(points[i].p, 1.0),
            n: f32x4(points[i].n, 0.0),
            wo: f32x4(wo, 0.0),
            light: [i as u32, (roughness as f32).to_bits(), 0, 0],
        })
        .collect();
    let got = run(
        &gpu,
        "closed_form",
        &lights,
        &rows,
        &[],
        [0, rows.len() as u32, 0, 0],
        rows.len() as u32,
    );
    for (k, &(i, ri, vj, roughness, wo)) in cases.iter().enumerate() {
        let point = &points[i];
        let q = quadrature(&point.shape.row, point.p, 600);
        let le = point.shape.radiance;
        let n = point.n;
        let (t1, t2) = {
            let t = norm(sub(wo, scale(n, dot(wo, n))));
            (t, cross(n, t))
        };
        let to_local = |w: V3| [dot(w, t1), dot(w, t2), dot(w, n)];
        let wo_local = to_local(wo);
        let form: f64 = q
            .iter()
            .map(|(w, dw)| dot(n, *w).max(0.0) / PI * dw)
            .sum::<f64>()
            * le;
        let lobe: f64 = q
            .iter()
            .map(|(w, dw)| lights_ltc_gen::lobe(roughness, wo_local, to_local(*w)) * dw)
            .sum::<f64>()
            * le;
        let [diffuse, specular, albedo, compensation] = got[k].map(f64::from);
        let (a, l1) = lights_ltc_gen::measure(roughness, lights_ltc_gen::cos_at(vj), table(ri, vj));
        // The closed form is `c E_fit int_P D` against the BSDF's `c int_P
        // rho`: `c (|E_fit - A| int_P D + A |int_P D - int_P rho / A|)`.
        let lobe = compensation * lobe;
        let bound = compensation * le * ((albedo - a).abs() + a * l1) + outline(point.name) * lobe;
        println!(
            "{} r {roughness:.3} cos {:.3}: diffuse {diffuse:.6} / {form:.6}, specular {specular:.6} / {lobe:.6} (bound {bound:.6})",
            point.name,
            dot(wo, n),
        );
        // A two-sided light from behind or a back-facing one is the same
        // to the form factor.
        assert!(
            (diffuse - form).abs() <= outline(point.name) * form + 1e-5 * le,
            "{}: diffuse {diffuse} against {form}",
            point.name
        );
        assert!(
            (specular - lobe).abs() <= bound + 1e-5 * le * compensation,
            "{} at roughness {roughness}, view {vj}: specular {specular} against {lobe} (A {a}, fit {albedo}, L1 {l1})",
            point.name
        );
    }
}

#[test]
fn footprint_averaged_arrival_matches_point_and_caps_singularity() {
    let Some(gpu) = gpu() else {
        eprintln!("no GPU: skipped");
        return;
    };
    let light = helio_light_api::GpuLight {
        position_range: [0.0, 0.0, 0.0, 20.0],
        color_intensity: [1.0, 0.5, 0.25, 10.0],
        shadow_index: u32::MAX,
        light_type: 1,
        ..Default::default()
    };
    let lights = [light];
    // (distance d, width)
    let specs: [(f32, f32); 4] = [
        (5.0, 0.0),   // point arrival
        (5.0, 0.005), // small u <= 1e-4 Taylor fallback
        (0.02, 0.0),  // singular 1/d^2 point arrival
        (0.02, 1.0),  // finite footprint averages over disc of radius 0.5
    ];
    let rows: Vec<Case> = specs
        .iter()
        .map(|&(d, width)| Case {
            p: [d, 0.0, 0.0, 1.0],
            n: [1.0, 0.0, 0.0, 0.0],
            wo: [1.0, 0.0, 0.0, 0.0],
            light: [0, width.to_bits(), 0, 0],
        })
        .collect();
    let got = run(
        &gpu,
        "arrival_widths",
        &lights,
        &rows,
        &[],
        [0, rows.len() as u32, 0, 0],
        rows.len() as u32,
    );
    // Point vs Taylor fallback at d = 5.0 (u = (0.0025/5)^2 = 2.5e-7 <= 1e-4).
    assert!(
        (got[1][0] - got[0][0]).abs() <= 1e-5 * got[0][0],
        "small-u Taylor branch mismatch: {} vs {}",
        got[1][0],
        got[0][0]
    );
    // Exact ln(1 + r^2/d2)/r^2 vs point 1/d2 where d2 = d^2 + 1e-4 (`light_arrival_at`).
    let d2 = f64::from(0.02f32) * f64::from(0.02f32) + 1e-4;
    let r = 0.5f64;
    let ratio = (got[3][0] / got[2][0]) as f64;
    let expected_ratio = ((r * r / d2).ln_1p() / (r * r)) / (1.0 / d2);
    assert!(
        (ratio - expected_ratio).abs() <= 1e-3 * expected_ratio,
        "footprint-averaged arrival ratio {ratio} vs exact {expected_ratio}"
    );
    assert!(
        got[3][0] < 0.05 * got[2][0],
        "finite footprint must cap 1/d^2 spike: {} vs {}",
        got[3][0],
        got[2][0]
    );
}
