//! The lights' sampler on a real device: a light batch sampled through the
//! frame's contract (`light_samples::sample`, the sampler offered as a kind
//! offers it, the frame's light tree as Helio's presets offer it), its rows
//! read back and checked against a brute-force sum over every light computed
//! on the GPU with the same `light_incidence` the sampler and the deferred
//! lighting call.
//!
//! - **Unbiased**: at each point, the mean over N samples of
//!   `light_sample_radiance * max(n.l, 0)` converges to the sum over all
//!   lights of `light_incidence * max(n.l, 0)`. Tolerance: five standard
//!   errors of the mean (the samples' own spread over sqrt(N)), plus 1e-4 of
//!   the sum for f32 and the samples' packing. At 48 lights about the eye,
//!   and at 10,000 and 100,000 lights over 50 km (cities, the roads between
//!   them, floodlights), at points in a city, at its edge, between cities and
//!   tens of kilometres from the eye: the choice has no extent.
//! - **Delta lights**: every sample's density is 0 (point, spot and
//!   directional lights are deltas); a point no light reaches gets none.
//! - **Spaces**: a point of one coordinate space is lit only by its space's
//!   lights (and a query of every space by all), as the deferred lighting
//!   matches them.
//! - **Sides**: a light behind a one-sided point is never chosen.
//! - **"At" queries**: a query naming a drawn sample's light and point
//!   (`QUERY_AT`) is answered at that point: at the draw's receiver with the
//!   draw's direction, distance and density, its radiance the draw's
//!   carried into the light's own measure (`L cos_l / d^2` for a surface, `L`
//!   for a sun's disc); from another receiver at the same place; a light no
//!   longer in the list, a cleared row.

use helio_frame_api::sampling::hash;
use std::sync::Arc;

use bytemuck::Zeroable;
use glam::{DVec3, Vec3};
use helio_core::graph::ports::{Io, PortDecl};
use helio_core::{
    BufferHandle, GpuCameraUniforms, PassContext, PassIo, RenderGraph, RenderPass,
    Result as HelioResult, SceneBufferProjection, SceneInput,
};
use helio_feature_api::{BuildEnv, FrameDesc, NodeBuild};
use helio_frame_api::rays::light_samples::{
    self, LightBatch, LightBatchBuffers, LightBatchPorts, LightQuery, LightSample, QUERY_ANY_SIDE,
    QUERY_AT, QUERY_BOUNCED, QUERY_NO_DIRECT_INFINITE,
};
use helio_frame_api::rays::stream::{self, pack_unit, unpack_unit, StreamHeader};
use helio_light_api::{DirectSettings, GpuLight};

struct Gpu {
    device: Arc<wgpu::Device>,
    queue: Arc<wgpu::Queue>,
}

fn gpu() -> Option<&'static Gpu> {
    static GPU: std::sync::OnceLock<Option<Gpu>> = std::sync::OnceLock::new();
    GPU.get_or_init(|| {
        let instance = wgpu::Instance::new(helio_core::wgpu_instance_descriptor().with_env());
        let adapter = pollster::block_on(instance.request_adapter(&Default::default())).ok()?;
        // The adapter's limits, as the engine's device asks for them (a batch
        // past 4 M rows binds more than WebGPU's baseline 128 MiB).
        let limits = adapter.limits();
        let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            required_limits: wgpu::Limits {
                max_buffer_size: limits.max_buffer_size.min(u32::MAX as u64),
                ..limits
            },
            ..Default::default()
        }))
        .ok()?;
        Some(Gpu {
            device: Arc::new(device),
            queue: Arc::new(queue),
        })
    })
    .as_ref()
}

fn read<T: bytemuck::Pod>(gpu: &Gpu, buffer: &wgpu::Buffer) -> Vec<T> {
    let staging = gpu.device.create_buffer(&wgpu::BufferDescriptor {
        label: None,
        size: buffer.size(),
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    let mut encoder = gpu.device.create_command_encoder(&Default::default());
    encoder.copy_buffer_to_buffer(buffer, 0, &staging, 0, buffer.size());
    gpu.queue.submit([encoder.finish()]);
    staging
        .slice(..)
        .map_async(wgpu::MapMode::Read, |r| r.unwrap());
    gpu.device
        .poll(wgpu::PollType::wait_indefinitely())
        .unwrap();
    bytemuck::cast_slice(&staging.slice(..).get_mapped_range().unwrap()).to_vec()
}

/// A point of the test: where, its normal, its space (the ray encoding),
/// lit from every side or not.
#[derive(Clone, Copy)]
struct Point {
    at: Vec3,
    normal: Vec3,
    space: u32,
    any_side: bool,
}

/// The test's queries: `samples` rows a point, each with its own numbers.
struct Queries {
    decls: Vec<PortDecl>,
    ports: LightBatchPorts,
    buffers: LightBatchBuffers,
    rows: Vec<LightQuery>,
}

impl RenderPass for Queries {
    fn name(&self) -> &'static str {
        "TestQueries"
    }

    fn ports(&self) -> &[PortDecl] {
        &self.decls
    }

    fn execute(&mut self, ctx: &mut PassContext) -> HelioResult<()> {
        ctx.queue.write_buffer(
            &self.buffers.header,
            0,
            bytemuck::bytes_of(&StreamHeader::of(self.rows.len() as u32)),
        );
        ctx.queue
            .write_buffer(&self.buffers.queries, 0, bytemuck::cast_slice(&self.rows));
        Ok(())
    }

    fn publish(&self, io: &mut PassIo<'_>) {
        self.buffers.publish(&self.ports, io);
    }
}

struct Scene {
    gpu: &'static Gpu,
    camera: wgpu::Buffer,
    camera_data: GpuCameraUniforms,
    buffers: SceneBufferProjection,
}

impl SceneInput for Scene {
    fn world_origin(&self) -> DVec3 {
        DVec3::ZERO
    }
    fn device(&self) -> &Arc<wgpu::Device> {
        &self.gpu.device
    }
    fn queue(&self) -> &Arc<wgpu::Queue> {
        &self.gpu.queue
    }
    fn frame_count(&self) -> u64 {
        0
    }
    fn camera(&self) -> &wgpu::Buffer {
        &self.camera
    }
    fn camera_data(&self) -> &GpuCameraUniforms {
        &self.camera_data
    }
    fn camera_generation(&self) -> u64 {
        0
    }
    fn scene_buffers(&self) -> &SceneBufferProjection {
        &self.buffers
    }
}

/// The brute force: at each point, the sum over every light of
/// `light_incidence * cosine` (the side test and space match the sampler
/// applies), by the lights' own WGSL.
const BRUTE: &str = r#"
//!use light_list
//!use light_incidence
//!use frame_sky
//!use frame_ray_stream
//!use frame_hash
//!use frame_light_samples
@group(0) @binding(0) var<storage, read> lights: array<GpuLight>;
@group(0) @binding(1) var<storage, read> points: array<LightQuery>;
@group(0) @binding(2) var<storage, read_write> sums: array<vec4<f32>>;
@group(0) @binding(3) var<uniform> sky_frame: SkyFrame;
@group(0) @binding(4) var ies_textures: texture_2d_array<f32>;
@group(0) @binding(5) var ies_sampler: sampler;
@group(0) @binding(6) var<uniform> eye: vec4<f32>;

@compute @workgroup_size(64)
fn brute(@builtin(global_invocation_id) id: vec3<u32>) {
    if id.x >= arrayLength(&points) { return; }
    let q = points[id.x];
    var sum = vec3<f32>(0.0);
    for (var i = 0u; i < arrayLength(&lights); i++) {
        let light = lights[i];
        if light.color_intensity.w <= 0.0 { continue; }
        if !light_query_sees_space(q, light_space(light)) { continue; }
        let inc = light_incidence(light, q.position, eye.xyz);
        var cosine = 1.0;
        if (q.space & LIGHT_QUERY_ANY_SIDE) == 0u {
            cosine = max(dot(scene_unpack_unit(q.normal), inc.L), 0.0);
        }
        sum += inc.radiance * cosine;
    }
    sums[id.x] = vec4<f32>(sum, 0.0);
}
"#;

fn brute_force(gpu: &Gpu, lights: &wgpu::Buffer, points: &[LightQuery], eye: Vec3) -> Vec<Vec3> {
    use wgpu::util::DeviceExt;
    let device = &gpu.device;
    let init = |contents: &[u8], usage| {
        device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("brute force"),
            contents,
            usage,
        })
    };
    let points_buffer = init(bytemuck::cast_slice(points), wgpu::BufferUsages::STORAGE);
    let sums = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("brute force sums"),
        size: points.len() as u64 * 16,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    });
    let sky = init(
        &vec![0u8; helio_frame_api::lighting::sky::SKY_FRAME_BYTES as usize],
        wgpu::BufferUsages::UNIFORM,
    );
    let eye_buffer = init(
        bytemuck::cast_slice(&[eye.extend(0.0)]),
        wgpu::BufferUsages::UNIFORM,
    );
    let ies = helio_light_api::ies_stand_in(device, &gpu.queue);
    let sampler = helio_light_api::ies_sampler(device);
    let module = helio_core::shader::module_with(
        device,
        "brute force",
        BRUTE,
        &helio_pass_light_sampler::SNIPPETS,
    );
    let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some("brute force"),
        layout: None,
        module: &module,
        entry_point: Some("brute"),
        compilation_options: Default::default(),
        cache: None,
    });
    let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("brute force"),
        layout: &pipeline.get_bind_group_layout(0),
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: lights.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: points_buffer.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: sums.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 3,
                resource: sky.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 4,
                resource: wgpu::BindingResource::TextureView(&ies),
            },
            wgpu::BindGroupEntry {
                binding: 5,
                resource: wgpu::BindingResource::Sampler(&sampler),
            },
            wgpu::BindGroupEntry {
                binding: 6,
                resource: eye_buffer.as_entire_binding(),
            },
        ],
    });
    let mut encoder = device.create_command_encoder(&Default::default());
    {
        let mut pass = encoder.begin_compute_pass(&Default::default());
        pass.set_pipeline(&pipeline);
        pass.set_bind_group(0, Some(&group), &[]);
        pass.dispatch_workgroups((points.len() as u32).div_ceil(64), 1, 1);
    }
    gpu.queue.submit([encoder.finish()]);
    read::<[f32; 4]>(gpu, &sums)
        .into_iter()
        .map(|s| Vec3::new(s[0], s[1], s[2]))
        .collect()
}

/// Samples `samples` rows at each of `points` among `lights`, the eye at
/// `eye`: the rows, and the brute-force sum at each point.
fn sample(
    gpu: &'static Gpu,
    lights: &[GpuLight],
    points: &[Point],
    samples: u32,
    eye: Vec3,
) -> (Vec<LightSample>, Vec<Vec3>) {
    let query = |p: &Point, pick: u32, random: u32| LightQuery {
        position: p.at.to_array(),
        width: 0.0,
        normal: pack_unit(p.normal.to_array()),
        random,
        pick,
        space: p.space | if p.any_side { QUERY_ANY_SIDE } else { 0 },
    };
    let mut rows = Vec::new();
    for (k, p) in points.iter().enumerate() {
        for s in 0..samples {
            let n = (k as u32) * samples + s;
            rows.push(query(p, hash(n ^ 0x51ed_270b), hash(n ^ 0x2c1b_3c6d)));
        }
    }
    let out = answer(gpu, lights, &rows, eye);
    let firsts: Vec<LightQuery> = points.iter().map(|p| query(p, 0, 0)).collect();
    let brute = brute_force(gpu, &out.1, &firsts, eye);
    (out.0, brute)
}

/// Answers the light batch `rows` among `lights`, the eye at `eye`, through
/// the frame's contract: the rows, and the lights' buffer.
fn answer(
    gpu: &'static Gpu,
    lights: &[GpuLight],
    rows: &[LightQuery],
    eye: Vec3,
) -> (Vec<LightSample>, wgpu::Buffer) {
    answer_with_direct(gpu, lights, rows, eye, None)
}

fn answer_with_direct(
    gpu: &'static Gpu,
    lights: &[GpuLight],
    rows: &[LightQuery],
    eye: Vec3,
    direct: Option<DirectSettings>,
) -> (Vec<LightSample>, wgpu::Buffer) {
    let rows = rows.to_vec();
    let batch = LightBatch::new("test_lights", rows.len() as u32);
    let buffers = LightBatchBuffers::new(&gpu.device, &batch);
    let samples_buffer = buffers.samples.clone();
    let stats = helio_core::FrameStats::new(&gpu.device);
    let camera = gpu.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("test camera"),
        size: std::mem::size_of::<GpuCameraUniforms>() as u64,
        usage: wgpu::BufferUsages::UNIFORM
            | wgpu::BufferUsages::STORAGE
            | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let frame = FrameDesc {
        width: 16,
        height: 16,
        internal_width: 16,
        internal_height: 16,
        surface_format: wgpu::TextureFormat::Rgba8Unorm,
        xr: false,
    };
    let mut env = BuildEnv::new(
        &gpu.device,
        &gpu.queue,
        frame,
        &camera,
        &camera,
        &stats,
        true,
    );
    light_samples::offer(&mut env, helio_pass_light_sampler::sampler());
    light_samples::offer_tree(&mut env, helio_pass_light_tree::tree());
    if let Some(direct) = direct {
        env.insert_setting(direct);
    }
    let mut graph = RenderGraph::new(&gpu.device, &gpu.queue);
    let mut io = Io::default();
    let ports = batch.declare_owner(&mut io);
    graph.add_pass(Box::new(Queries {
        decls: io.into_ports(),
        ports,
        buffers,
        rows: rows.clone(),
    }));
    let params = helio_feature_api::Params::default();
    let answered = light_samples::sample(
        &mut NodeBuild {
            graph: &mut graph,
            env: &mut env,
            params: &params,
            node_id: "test",
        },
        &batch,
    )
    .unwrap();
    assert_eq!(answered, 1);
    graph.lock(16, 16);
    use wgpu::util::DeviceExt;
    let light_buffer = gpu
        .device
        .create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("test lights"),
            contents: bytemuck::cast_slice(lights),
            usage: wgpu::BufferUsages::STORAGE,
        });
    let mut camera_data = GpuCameraUniforms::zeroed();
    camera_data.position_near = [eye.x, eye.y, eye.z, 0.1];
    let scene = Scene {
        gpu,
        camera,
        camera_data,
        buffers: SceneBufferProjection::from_handles([(
            helio_light_api::SCENE_LIGHTS.key(),
            BufferHandle {
                buffer: light_buffer.clone(),
                epoch: 0,
                row_bytes: std::mem::size_of::<GpuLight>() as u64,
                content_generation: 1,
            },
        )]),
    };
    let texture = |format| {
        gpu.device
            .create_texture(&wgpu::TextureDescriptor {
                label: None,
                size: wgpu::Extent3d {
                    width: 16,
                    height: 16,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT
                    | wgpu::TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
                texture_binding_view_dimension: None,
            })
            .create_view(&Default::default())
    };
    let (target, depth) = (
        texture(wgpu::TextureFormat::Rgba8Unorm),
        texture(wgpu::TextureFormat::Depth32Float),
    );
    graph
        .execute(&scene, &target, &depth)
        .expect("the frame renders");
    gpu.device
        .poll(wgpu::PollType::wait_indefinitely())
        .unwrap();
    let out = read::<LightSample>(gpu, &samples_buffer);
    (out[..rows.len()].to_vec(), light_buffer)
}

fn point_light(at: Vec3, color: Vec3, intensity: f32, range: f32) -> GpuLight {
    GpuLight {
        position_range: [at.x, at.y, at.z, range],
        color_intensity: [color.x, color.y, color.z, intensity],
        shadow_index: u32::MAX,
        light_type: 1,
        ..Default::default()
    }
}

fn spot_light(at: Vec3, dir: Vec3, intensity: f32, range: f32, outer: f32, inner: f32) -> GpuLight {
    GpuLight {
        position_range: [at.x, at.y, at.z, range],
        direction_outer: [dir.x, dir.y, dir.z, outer],
        color_intensity: [1.0, 0.9, 0.7, intensity],
        inner_angle: inner,
        shadow_index: u32::MAX,
        light_type: 2,
        ..Default::default()
    }
}

fn sun(dir: Vec3, illuminance: f32) -> GpuLight {
    GpuLight {
        direction_outer: [dir.x, dir.y, dir.z, 0.0],
        color_intensity: [1.0, 0.95, 0.9, illuminance],
        shadow_index: u32::MAX,
        light_type: 0,
        ..Default::default()
    }
}

fn in_space(mut light: GpuLight, slot: u32) -> GpuLight {
    light._pad = (light._pad & !(255 << 23)) | (slot << 23);
    light
}

/// `(mean, standard error)` of `light_sample_radiance * cosine` (luminance
/// and colour) over a point's rows.
fn estimate(rows: &[LightSample], point: &Point) -> (Vec3, Vec3) {
    let n = rows.len() as f64;
    let mut sum = [0.0f64; 3];
    let mut sq = [0.0f64; 3];
    for s in rows {
        let c = s.radiance;
        let dir = Vec3::from(unpack_unit(s.dir));
        let cosine = if point.any_side {
            1.0
        } else {
            point.normal.dot(dir).max(0.0)
        };
        for k in 0..3 {
            let v = f64::from(c[k] * cosine);
            sum[k] += v;
            sq[k] += v * v;
        }
    }
    let mean = sum.map(|s| s / n);
    let se = [0, 1, 2].map(|k| ((sq[k] / n - mean[k] * mean[k]).max(0.0) / n).sqrt());
    (
        Vec3::new(mean[0] as f32, mean[1] as f32, mean[2] as f32),
        Vec3::new(se[0] as f32, se[1] as f32, se[2] as f32),
    )
}

fn check(rows: &[LightSample], brute: &[Vec3], points: &[Point], samples: usize) {
    for (k, point) in points.iter().enumerate() {
        let rows = &rows[k * samples..(k + 1) * samples];
        let (mean, se) = estimate(rows, point);
        let truth = brute[k];
        let tolerance = se * 5.0 + truth * 1e-4 + Vec3::splat(1e-6);
        assert!(
            (mean - truth).abs().cmple(tolerance).all(),
            "point {k} at {}: mean {mean} (standard error {se}) against the sum {truth}",
            point.at
        );
        for s in rows {
            // Every light here is a delta light.
            assert_eq!(s.pdf, 0.0);
        }
    }
}

/// Many lights of many ranges (from 0.6 m to 900 m, a spot, two suns),
/// points near the eye and 1.7 km from it: the mean of the samples converges
/// to the sum.
#[test]
fn the_samples_are_unbiased_against_the_sum_of_every_light() {
    let Some(gpu) = gpu() else { return };
    let eye = Vec3::new(3.0, 2.0, -1.0);
    let mut lights = Vec::new();
    for i in 0..48u32 {
        let f = i as f32;
        let at = Vec3::new(
            (f * 7.3).sin() * 20.0,
            1.0 + (f * 1.7).cos().abs() * 4.0,
            (f * 3.1).cos() * 20.0,
        );
        let range = [0.6, 1.5, 3.0, 8.0, 20.0, 70.0][i as usize % 6];
        let color = Vec3::new(1.0, 0.5 + 0.5 * (f * 0.9).sin().abs(), 0.3);
        lights.push(point_light(at, color, 5.0 + f, range));
    }
    // A light of long range, far from the others.
    lights.push(point_light(
        Vec3::new(400.0, 50.0, 0.0),
        Vec3::ONE,
        2.0e5,
        900.0,
    ));
    lights.push(spot_light(
        Vec3::new(0.0, 6.0, 0.0),
        Vec3::new(0.0, -1.0, 0.0),
        300.0,
        15.0,
        0.7,
        0.9,
    ));
    lights.push(sun(Vec3::new(0.3, -1.0, 0.2).normalize(), 3.0));
    lights.push(sun(Vec3::new(-0.6, -0.4, 0.0).normalize(), 0.5));
    // An unused (zeroed) row and a black light: no light.
    lights.push(bytemuck::Zeroable::zeroed());
    lights.push(point_light(Vec3::ZERO, Vec3::ONE, 0.0, 5.0));
    let points: Vec<Point> = [
        (Vec3::new(0.0, 0.0, 0.0), Vec3::Y),
        (
            Vec3::new(5.0, 1.0, 3.0),
            Vec3::new(0.2, 1.0, 0.1).normalize(),
        ),
        (
            Vec3::new(-12.0, 0.5, 8.0),
            Vec3::new(1.0, 0.3, 0.0).normalize(),
        ),
        (
            Vec3::new(18.0, 3.0, -15.0),
            Vec3::new(-1.0, 0.0, 0.2).normalize(),
        ),
        // 150 m and 1.7 km from the eye.
        (Vec3::new(150.0, 2.0, 40.0), Vec3::Y),
        (Vec3::new(1500.0, 0.0, -900.0), Vec3::Y),
    ]
    .into_iter()
    .map(|(at, normal)| Point {
        at,
        normal,
        space: 0,
        any_side: false,
    })
    .chain([Point {
        at: Vec3::new(1.0, 2.0, 1.0),
        normal: Vec3::Y,
        space: 0,
        any_side: true,
    }])
    .collect();
    let samples = 8192;
    let (rows, brute) = sample(gpu, &lights, &points, samples as u32, eye);
    check(&rows, &brute, &points, samples);
    assert!(brute.iter().all(|b| b.max_element() > 0.0));
}

/// A light behind a one-sided point is never chosen, and a point no light
/// reaches gets no sample.
#[test]
fn lights_behind_a_point_and_out_of_range_give_nothing() {
    let Some(gpu) = gpu() else { return };
    let lights = vec![
        point_light(Vec3::new(0.0, -2.0, 0.0), Vec3::ONE, 50.0, 10.0),
        point_light(Vec3::new(0.0, 3.0, 0.0), Vec3::ONE, 50.0, 10.0),
    ];
    let up = Point {
        at: Vec3::ZERO,
        normal: Vec3::Y,
        space: 0,
        any_side: false,
    };
    let far = Point {
        at: Vec3::new(40.0, 0.0, 0.0),
        normal: Vec3::Y,
        space: 0,
        any_side: false,
    };
    let samples = 512;
    let (rows, brute) = sample(gpu, &lights, &[up, far], samples, Vec3::ZERO);
    for s in &rows[..samples as usize] {
        assert!(s.found());
        // The light above, whose id is row 1.
        assert_eq!(s.light & 0x0fff_ffff, 1);
        assert!(Vec3::from(unpack_unit(s.dir)).dot(Vec3::Y) > 0.99);
    }
    assert!(rows[samples as usize..].iter().all(|s| !s.found()));
    assert_eq!(brute[1], Vec3::ZERO);
}

/// Lights in two coordinate spaces at the same place: a point of each space
/// is lit by its own space's light, a point of every space by both.
#[test]
fn a_point_is_lit_by_the_lights_of_its_space() {
    let Some(gpu) = gpu() else { return };
    let lights = vec![
        in_space(
            point_light(
                Vec3::new(0.0, 2.0, 0.0),
                Vec3::new(1.0, 0.0, 0.0),
                40.0,
                10.0,
            ),
            0,
        ),
        in_space(
            point_light(
                Vec3::new(0.0, 2.0, 0.0),
                Vec3::new(0.0, 0.0, 1.0),
                40.0,
                10.0,
            ),
            3,
        ),
    ];
    let at = |space| Point {
        at: Vec3::ZERO,
        normal: Vec3::Y,
        space,
        any_side: false,
    };
    // World (slot 0 + 1), slot 3 + 1, every space (0).
    let points = [at(1), at(4), at(0)];
    let samples = 1024;
    let (rows, brute) = sample(gpu, &lights, &points, samples as u32, Vec3::ZERO);
    check(&rows, &brute, &points, samples);
    let mean = |k: usize| estimate(&rows[k * samples..(k + 1) * samples], &points[k]).0;
    assert!(mean(0).z == 0.0 && mean(0).x > 0.0, "{}", mean(0));
    assert!(mean(1).x == 0.0 && mean(1).z > 0.0, "{}", mean(1));
    assert!(mean(2).x > 0.0 && mean(2).z > 0.0, "{}", mean(2));
}

/// A shaped light of the lights' list (`LightShape`'s number `kind`).
fn shaped(
    kind: u32,
    at: Vec3,
    axis: Vec3,
    tangent: Vec3,
    shape: [f32; 3],
    intensity: f32,
) -> GpuLight {
    GpuLight {
        position_range: [at.x, at.y, at.z, 100.0],
        direction_outer: [axis.x, axis.y, axis.z, 0.0],
        color_intensity: [1.0, 1.0, 1.0, intensity],
        shadow_index: u32::MAX,
        light_type: 3,
        shape: [kind as f32, shape[0], shape[1], shape[2]],
        tangent: [tangent.x, tangent.y, tangent.z, 0.0],
        ..Default::default()
    }
}

/// A drawn sample's point asked again ("at" queries): at the draw's own
/// receiver the answer is the draw in the light's measure; from another
/// receiver the same place; for a light gone from the list, nothing.
#[test]
fn an_at_query_answers_the_drawn_point() {
    let Some(gpu) = gpu() else { return };
    let down = Vec3::NEG_Y;
    let mut disc_sun = sun(Vec3::new(0.3, -1.0, 0.2).normalize(), 4.0);
    disc_sun.shape[1] = 3.0f32.to_radians();
    let lights = vec![
        // A rect, a sphere, a tube, a sun with a disc, a point light.
        shaped(
            1,
            Vec3::new(0.0, 3.0, 0.0),
            down,
            Vec3::X,
            [0.0, 1.5, 0.8],
            40.0,
        ),
        shaped(
            0,
            Vec3::new(2.0, 2.5, 1.0),
            down,
            Vec3::ZERO,
            [0.3, 0.0, 0.0],
            30.0,
        ),
        shaped(
            3,
            Vec3::new(-2.0, 2.0, 0.5),
            down,
            Vec3::Z,
            [0.08, 1.2, 0.0],
            30.0,
        ),
        disc_sun,
        point_light(Vec3::new(0.5, 2.0, -1.5), Vec3::ONE, 20.0, 30.0),
    ];
    let here = Vec3::ZERO;
    let there = Vec3::new(0.4, 0.1, -0.3);
    let query = |at: Vec3, pick: u32, random: u32, space: u32| LightQuery {
        position: at.to_array(),
        width: 0.0,
        normal: pack_unit([0.0, 1.0, 0.0]),
        random,
        pick,
        space,
    };
    let draws: Vec<LightQuery> = (0..4096u32)
        .map(|n| query(here, hash(n ^ 0x7f4a_7c15), hash(n ^ 0x1b87_3593), 0))
        .collect();
    let (drawn, _) = answer(gpu, &lights, &draws, here);
    let kept: Vec<LightSample> = drawn.into_iter().filter(|s| s.found()).collect();
    assert!(kept.len() > 3500, "{} of 4096 drawn", kept.len());
    let at = |from: Vec3, s: &LightSample| query(from, s.light, s.point, QUERY_AT);
    let mut asks: Vec<LightQuery> = kept.iter().map(|s| at(here, s)).collect();
    asks.extend(kept.iter().map(|s| at(there, s)));
    let (answers, _) = answer(gpu, &lights, &asks, here);
    let (same, other) = answers.split_at(kept.len());
    let mut by_light = [0usize; 5];
    let mut seen_there = 0;
    // The largest relative miss of an answer's radiance, per light, and the
    // largest share of its derived bound it takes (below).
    let mut worst = [(0.0f32, 0.0f32); 5];
    for ((s, a), b) in kept.iter().zip(same).zip(other) {
        let row = (s.light & 0x0fff_ffff) as usize;
        by_light[row] += 1;
        assert_eq!(
            (a.light, a.point),
            (s.light, s.point),
            "an answer names what it was asked"
        );
        let dir = Vec3::from(unpack_unit(s.dir));
        assert!(Vec3::from(unpack_unit(a.dir)).dot(dir) > 1.0 - 1e-6);
        assert_eq!(a.pdf, 0.0, "a density is a question of its own");
        let infinite = s.distance >= 1e29;
        // What a unit of solid angle holds of the light's measure there.
        // The GPU answers at the point the word names exactly (the draw
        // evaluated at the decoded word, the "at" row decodes the same word),
        // so the two GPU sides differ by f32 rounding only. The CPU's measure
        // is read at the place the *packed* direction names: `pack_unit`
        // (octahedral, 16 bits an axis) is within e = 5e-5 radians of the
        // direction (its largest error, 4.8e-5, is at the octahedron's
        // folds), so the place is within `d e` of the true one, and on a
        // curved shape of radius r the normal there is within `d e / r`
        // radians of the true normal; the cosine `n . -dir` also takes the
        // direction's own error e. Its change is at most `(d / r + 1) e`
        // times the sine, so its relative error at most `(d / r + 1) e /
        // cos_l`. A flat shape's normal is exact: only `e tan` remains, under
        // 2e-5 for this rect. 2e-3 is the slack for f32 rounding.
        let mut packing = 0.0;
        let measure = if infinite || s.pdf == 0.0 {
            1.0
        } else {
            assert!((a.distance - s.distance).abs() <= 1e-4 * s.distance);
            let y = here + dir * s.distance;
            let light = &lights[row];
            let c = Vec3::from_slice(&light.position_range[..3]);
            let normal = match row {
                0 => Vec3::NEG_Y,
                1 => (y - c).normalize(),
                _ => {
                    // The tube along z: its cylinder's normal or a cap's.
                    let along = (y - c).z;
                    let end = c + Vec3::Z * along.clamp(-0.6, 0.6);
                    (y - end).normalize()
                }
            };
            let cos_l = normal.dot(-dir);
            let radius = [f32::INFINITY, 0.3, 0.08][row.min(2)];
            packing = (s.distance / radius + 1.0) * 5e-5 / cos_l;
            cos_l / (s.distance * s.distance)
        };
        // The draw's radiance over the whole choice times its density is
        // the light's radiance along the ray (a delta's: its incidence over
        // the tree's probability, which the answer does not divide out).
        if s.pdf > 0.0 {
            for k in 0..3 {
                let expected = s.radiance[k] * s.pdf * measure;
                let miss = (a.radiance[k] - expected).abs() / expected;
                let bound = 2e-3 + packing;
                worst[row].0 = worst[row].0.max(miss);
                worst[row].1 = worst[row].1.max(miss / bound);
            }
        } else {
            assert!(a.radiance[0] > 0.0 && a.radiance[0] <= s.radiance[0] * 1.0001);
        }
        if b.found() {
            seen_there += 1;
            let place = |from: Vec3, r: &LightSample| {
                let d = Vec3::from(unpack_unit(r.dir));
                if infinite {
                    d
                } else {
                    from + d * r.distance
                }
            };
            let gap = (place(there, b) - place(here, s)).length();
            let tolerance = if infinite { 1e-4 } else { 3e-4 * s.distance };
            assert!(
                gap <= tolerance,
                "light {row}: from another receiver {gap} m away"
            );
        }
    }
    println!(
        "drawn by light {by_light:?}, {seen_there} of {} seen from the other receiver; \
         largest relative miss and share of its bound by light {worst:?}",
        kept.len()
    );
    assert!(
        worst.iter().all(|&(_, share)| share <= 1.0),
        "an answer's radiance past its bound: {worst:?}"
    );
    assert!(
        by_light.iter().all(|&n| n > 50),
        "every light is drawn: {by_light:?}"
    );
    assert!(seen_there * 10 > kept.len() * 8);
    // A light gone (its row cleared): its points answer nothing.
    let mut gone = lights.clone();
    gone[0] = bytemuck::Zeroable::zeroed();
    let asks: Vec<LightQuery> = kept
        .iter()
        .filter(|s| s.light & 0x0fff_ffff == 0)
        .map(|s| at(here, s))
        .collect();
    let (answers, _) = answer(gpu, &gone, &asks, here);
    assert!(
        answers.iter().all(|a| !a.found()),
        "a gone light answers nothing"
    );
}

/// A uniform number in [0, 1) from the frame's hash of `n`.
fn uniform01(n: u32) -> f32 {
    helio_frame_api::sampling::unit(hash(n))
}

/// `count` lights over 50 km about the eye at the origin: eight cities
/// (street lights of 20 to 60 m range, a third of them spots pointing down,
/// within 600 m of each city's centre), lamps along the roads between them,
/// and 2% floodlights of 2 to 8 km range anywhere. The lights' total power is
/// fixed: each is fainter as there are more.
fn spread_lights(count: u32) -> (Vec<GpuLight>, [Vec3; 8]) {
    let cities: [Vec3; 8] = std::array::from_fn(|k| {
        let k = k as u32;
        Vec3::new(
            (uniform01(k * 7 + 1) - 0.5) * 50_000.0,
            0.0,
            (uniform01(k * 7 + 2) - 0.5) * 50_000.0,
        )
    });
    let scale = 1000.0 / count as f32;
    let mut lights = Vec::with_capacity(count as usize);
    for i in 0..count {
        let r = |k: u32| uniform01(i.wrapping_mul(0x9e37_79b9) ^ k.wrapping_mul(0x85eb_ca6b));
        let kind = r(1);
        let colour = Vec3::new(1.0, 0.7 + 0.3 * r(2), 0.4 + 0.5 * r(3));
        let light = if kind < 0.02 {
            let at = Vec3::new(
                (r(4) - 0.5) * 50_000.0,
                15.0 + 40.0 * r(5),
                (r(6) - 0.5) * 50_000.0,
            );
            point_light(at, colour, 4.0e7 * scale, 2_000.0 + 6_000.0 * r(7))
        } else {
            let city = cities[(r(8) * 8.0) as usize % 8];
            let at = if kind < 0.85 {
                // Within a city: a disc of 600 m, denser at its centre.
                let a = r(9) * std::f32::consts::TAU;
                let d = 600.0 * r(10) * r(10);
                city + Vec3::new(a.cos() * d, 5.0 + 3.0 * r(11), a.sin() * d)
            } else {
                // Along the road to the next city.
                let next = cities[((r(8) * 8.0) as usize + 1) % 8];
                city.lerp(next, r(12)) + Vec3::new(0.0, 6.0, 0.0)
            };
            let range = 20.0 + 40.0 * r(13);
            if r(14) < 0.33 {
                spot_light(at, Vec3::NEG_Y, 4.0e5 * scale, range, 0.5, 0.8)
            } else {
                point_light(at, colour, 3.0e5 * scale, range)
            }
        };
        lights.push(light);
    }
    (lights, cities)
}

/// Points over the 50 km: in a city, at its edge, on the road out of it,
/// between cities, and far from everything (each tens of kilometres from the
/// eye at the origin, where an eye-centred structure no longer reaches).
fn spread_points(lights: &[GpuLight], cities: &[Vec3; 8]) -> Vec<Point> {
    let up = |at: Vec3| Point {
        at,
        normal: Vec3::Y,
        space: 0,
        any_side: false,
    };
    let mut points = Vec::new();
    for (k, c) in cities.iter().take(3).enumerate() {
        points.push(up(*c + Vec3::new(3.0, 0.0, -2.0)));
        points.push(up(*c + Vec3::new(550.0, 0.0, 0.0)));
        points.push(up(c.lerp(cities[k + 1], 0.3)));
        points.push(up(c.lerp(cities[k + 1], 0.5) + Vec3::new(900.0, 0.0, 700.0)));
    }
    // Under the brightest floodlight (by its own value), and a wall facing
    // a city from 1.5 km.
    let flood = lights
        .iter()
        .filter(|l| l.position_range[3] > 1_000.0)
        .max_by(|a, b| a.color_intensity[3].total_cmp(&b.color_intensity[3]))
        .expect("the spread has floodlights");
    let at = Vec3::new(flood.position_range[0], 0.0, flood.position_range[2]);
    points.push(up(at + Vec3::new(40.0, 0.0, 30.0)));
    points.push(Point {
        at: cities[4] + Vec3::new(1_500.0, 10.0, 0.0),
        normal: Vec3::NEG_X,
        space: 0,
        any_side: false,
    });
    // A point in a medium, inside a city.
    points.push(Point {
        at: cities[5] + Vec3::new(0.0, 20.0, 0.0),
        normal: Vec3::Y,
        space: 0,
        any_side: true,
    });
    points
}

fn spread_case(count: u32) {
    let Some(gpu) = gpu() else { return };
    let (lights, cities) = spread_lights(count);
    let points = spread_points(&lights, &cities);
    let samples = 8192;
    let (rows, brute) = sample(gpu, &lights, &points, samples as u32, Vec3::ZERO);
    check(&rows, &brute, &points, samples);
    // Every point gets light (a test of the far field, not of black).
    for (k, b) in brute.iter().enumerate() {
        assert!(
            b.max_element() > 0.0,
            "point {k} at {} gets no light",
            points[k].at
        );
    }
    // At least half the points are a kilometre from the eye or farther.
    assert!(points.iter().filter(|p| p.at.length() > 1_000.0).count() * 2 >= points.len());
}

/// 10,000 lights over 50 km: the mean converges to the sum at every point.
#[test]
fn the_samples_are_unbiased_among_ten_thousand_lights_over_fifty_kilometres() {
    spread_case(10_000);
}

/// 100,000 lights over 50 km.
#[test]
fn the_samples_are_unbiased_among_a_hundred_thousand_lights_over_fifty_kilometres() {
    spread_case(100_000);
}

/// A batch past the widest dispatch along x (65,535 workgroups: 4,194,240
/// rows) is answered whole: its header wraps into y and the tree's choice and
/// the sampler's evaluation read each row by `ray_stream_row`. Two rows of y,
/// the last group partly filled: as many queries as the 128 MiB every device
/// binds hold; every query sees the light.
#[test]
fn a_batch_past_the_widest_dispatch_is_answered_whole() {
    let Some(gpu) = gpu() else {
        return;
    };
    let count = 2 * stream::ROW_GROUPS * stream::GROUP - 24;
    assert!(count > 65_535 * stream::GROUP);
    assert_eq!(StreamHeader::of(count).groups, [stream::ROW_GROUPS, 2, 1]);
    let light = point_light(Vec3::new(0.0, 4.0, 0.0), Vec3::ONE, 100.0, 50.0);
    let rows: Vec<LightQuery> = (0..count)
        .map(|n| LightQuery {
            position: [
                (n % 1024) as f32 * 0.01 - 5.0,
                0.0,
                (n / 1024 % 1024) as f32 * 0.01 - 5.0,
            ],
            width: 0.0,
            normal: pack_unit([0.0, 1.0, 0.0]),
            random: hash(n ^ 0x51ed_270b),
            pick: hash(n ^ 0x2c1b_3c6d),
            space: 0,
        })
        .collect();
    let (out, _) = answer(gpu, &[light], &rows, Vec3::ZERO);
    assert_eq!(out.len(), count as usize);
    let missing: Vec<usize> = (0..out.len()).filter(|&i| !out[i].found()).collect();
    assert!(
        missing.is_empty(),
        "{} of {count} rows unanswered, the first {:?}",
        missing.len(),
        &missing[..missing.len().min(8)]
    );
}

/// When `DirectSettings` budgets `B = 1` infinite light, the brightest
/// infinite light (`row 1`) receives `LIGHT_RECORD_DIRECT_INFINITE` while the
/// dimmer infinite light (`row 0`) and local light (`row 2`) do not. Queries
/// carrying `QUERY_NO_DIRECT_INFINITE` skip only `row 1`, whereas normal
/// queries still draw from all three.
/// A point that passes its light on gets the light's indirect intensity of it, of a
/// drawn and of a named point; any other point gets the light as it is.
#[test]
fn only_a_bounced_query_takes_the_indirect_intensity() {
    let Some(gpu) = gpu() else { return };
    let light = GpuLight {
        indirect_intensity: 0.25,
        ..point_light(Vec3::new(0.0, 2.0, 0.0), Vec3::ONE, 20.0, 10.0)
    };
    let query = |space: u32, pick: u32| LightQuery {
        position: [0.0; 3],
        width: 0.0,
        normal: pack_unit([0.0, 1.0, 0.0]),
        random: 0,
        pick,
        space,
    };
    let (drawn, _) = answer(
        gpu,
        &[light],
        &[query(0, 1), query(QUERY_BOUNCED, 1)],
        Vec3::ZERO,
    );
    let (named, _) = answer(
        gpu,
        &[light],
        &[
            query(QUERY_AT, drawn[0].light),
            query(QUERY_AT | QUERY_BOUNCED, drawn[0].light),
        ],
        Vec3::ZERO,
    );
    for pair in [drawn, named] {
        let [whole, bounced] = [0, 1].map(|i| Vec3::from(pair[i].radiance));
        assert!(whole.min_element() > 0.0);
        assert!(
            (bounced / whole - 0.25).abs().max_element() < 0.01,
            "{bounced} of {whole}"
        );
    }
}

#[test]
fn query_no_direct_infinite_skips_budgeted_infinite_lights_only() {
    let Some(gpu) = gpu() else { return };
    let lights = vec![
        sun(Vec3::new(0.2, -1.0, 0.0).normalize(), 4.0), // row 0: dimmer sun
        sun(Vec3::new(-0.2, -1.0, 0.0).normalize(), 12.0), // row 1: brightest sun -> budgeted
        point_light(Vec3::new(0.0, 2.0, 0.0), Vec3::ONE, 20.0, 10.0), // row 2: local
    ];
    let direct = DirectSettings {
        enabled: true,
        infinite_budget: 1,
        quality: helio_light_api::DirectQuality::Resampled,
        ..Default::default()
    };
    let n_queries = 512u32;
    let make_queries = |extra_space: u32| -> Vec<LightQuery> {
        (0..n_queries)
            .map(|i| LightQuery {
                position: [0.0, 0.0, 0.0],
                width: 0.0,
                normal: pack_unit([0.0, 1.0, 0.0]),
                random: hash(i ^ 0x1357_2468),
                pick: hash(i ^ 0x2468_1357),
                space: extra_space,
            })
            .collect()
    };
    let (filtered, _) = answer_with_direct(
        gpu,
        &lights,
        &make_queries(QUERY_NO_DIRECT_INFINITE),
        Vec3::ZERO,
        Some(direct),
    );
    let mut seen_filtered = [0usize; 3];
    for s in &filtered {
        assert!(s.found());
        seen_filtered[(s.light & 0x0fff_ffff) as usize] += 1;
    }
    assert_eq!(seen_filtered[1], 0, "budgeted sun row 1 was not skipped");
    assert!(seen_filtered[0] > 0, "unbudgeted sun row 0 should remain");
    assert!(seen_filtered[2] > 0, "local light row 2 should remain");

    let (unfiltered, _) =
        answer_with_direct(gpu, &lights, &make_queries(0), Vec3::ZERO, Some(direct));
    let mut seen_unfiltered = [0usize; 3];
    for s in &unfiltered {
        assert!(s.found());
        seen_unfiltered[(s.light & 0x0fff_ffff) as usize] += 1;
    }
    assert!(
        seen_unfiltered[1] > 0,
        "normal queries must still sample row 1"
    );
    assert!(seen_unfiltered[0] > 0);
    assert!(seen_unfiltered[2] > 0);
}

/// Empty light rows (zeroed, which reads as a directional light of no
/// power) are no infinite records: with more of them than the budget's
/// candidate list holds, the sun is still flagged, so queries that leave the
/// budgeted lights out never sample it (it was lit twice).
#[test]
fn empty_rows_do_not_crowd_the_sun_out_of_the_infinite_budget() {
    let Some(gpu) = gpu() else { return };
    let empty: GpuLight = bytemuck::Zeroable::zeroed();
    let mut lights = vec![empty; 6000];
    lights.push(sun(Vec3::new(0.2, -1.0, 0.0).normalize(), 4.0));
    let sun_row = lights.len() - 1;
    lights.push(point_light(Vec3::new(0.0, 2.0, 0.0), Vec3::ONE, 20.0, 10.0));
    let direct = DirectSettings {
        enabled: true,
        infinite_budget: 4,
        quality: helio_light_api::DirectQuality::Resampled,
        ..Default::default()
    };
    let queries: Vec<LightQuery> = (0..512u32)
        .map(|i| LightQuery {
            position: [0.0, 0.0, 0.0],
            width: 0.0,
            normal: pack_unit([0.0, 1.0, 0.0]),
            random: hash(i ^ 0x1357_2468),
            pick: hash(i ^ 0x2468_1357),
            space: QUERY_NO_DIRECT_INFINITE,
        })
        .collect();
    let (rows, _) = answer_with_direct(gpu, &lights, &queries, Vec3::ZERO, Some(direct));
    for s in &rows {
        assert!(s.found());
        assert_ne!(
            (s.light & 0x0fff_ffff) as usize,
            sun_row,
            "the budgeted sun was sampled"
        );
    }
}

/// A query's width (the footprint of the ray that found the point) never
/// dims a light: averaging its inverse square over that disk took 30% of the
/// cathedral's indirect light and biased the path tracer past a bounce.
#[test]
fn a_wide_query_reads_a_near_light_as_a_point_does() {
    let Some(gpu) = gpu() else { return };
    let lights = vec![point_light(
        Vec3::new(0.0, 0.45, 0.0),
        Vec3::ONE,
        20.0,
        10.0,
    )];
    let queries: Vec<LightQuery> = [0.0f32, 4.0]
        .iter()
        .map(|&width| LightQuery {
            position: [0.0, 0.0, 0.0],
            width,
            normal: pack_unit([0.0, 1.0, 0.0]),
            random: hash(7),
            pick: hash(11),
            space: 0,
        })
        .collect();
    let (rows, _) = answer(gpu, &lights, &queries, Vec3::ZERO);
    assert!(rows[0].found() && rows[1].found());
    assert!(rows[0].radiance[0] > 0.0);
    assert_eq!(rows[0].radiance, rows[1].radiance);
}
