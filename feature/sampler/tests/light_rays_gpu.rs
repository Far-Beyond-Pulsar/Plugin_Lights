//! The lights' tracer on a real device (`helio_pass_light_sampler::tracer`):
//! a stream that meets lights (`Stream::meeting_lights`), traced by the
//! lights' tracer over the frame's light tree, with the lights' sampler's
//! samples and density answers in the same graph.
//!
//! - **What a ray meets**: a ray toward a rect, a disk, a sphere or a tube
//!   light meets its shape at the analytic distance, the hit naming the
//!   light's row, the surface emitting what a light sample of that direction
//!   carries times its density (`light_seen`); a ray at a one-sided rect's
//!   back, toward a point light or into the empty sky meets nothing; a ray
//!   inside a sun's disc that met nothing meets the sun at its whole length.
//! - **Densities**: for every sample of a shaped light or the disc, a ray
//!   along its direction meets that light, and the sampler's density answer
//!   for that hit is the sample's own density (`light_samples::pdf`): the two
//!   sides of multiple importance sampling agree.
//! - **Membership**: with point and spot lights alone (no disc), no pass of
//!   the tracer joins the frame; a rect light brings them in (the lights'
//!   records count the lights a ray can meet, read back without waiting).
//! - **Cost** (ignored: a measurement): a million rays among a thousand rect
//!   lights, the frame's time with and without the tracer.

use std::sync::{Arc, Mutex};

use bytemuck::Zeroable;
use glam::{DVec3, Vec3};
use helio_core::{
    BufferHandle, GpuCameraUniforms, PassContext, PrepareContext, RenderGraph, RenderPass,
    Result as HelioResult, SceneBufferProjection, SceneInput,
};
use helio_feature_api::{BuildEnv, FrameDesc, NodeBuild};
use helio_frame_api::rays::light_samples::{
    self, LightBatch, LightBatchBuffers, LightPdfBatch, LightPdfBatchBuffers, LightPdfQuery,
    LightQuery, LightSample,
};
use helio_frame_api::rays::stream::{
    self, pack_unit, unpack_radiance, unpack_unit, RayClass, SceneHit, SceneRay, SceneSurface,
    Stream, StreamBuffers, StreamHeader, MASK_ALL,
};
use helio_frame_api::sampling::hash;
use helio_light_api::GpuLight;

struct Gpu {
    device: Arc<wgpu::Device>,
    queue: Arc<wgpu::Queue>,
}

fn gpu() -> Option<&'static Gpu> {
    static GPU: std::sync::OnceLock<Option<Gpu>> = std::sync::OnceLock::new();
    GPU.get_or_init(|| {
        let instance = wgpu::Instance::new(helio_core::wgpu_instance_descriptor());
        let adapter = pollster::block_on(instance.request_adapter(&Default::default())).ok()?;
        let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            required_limits: adapter.limits(),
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

/// What the probe writes each frame (set by the test between frames).
#[derive(Default)]
struct Rows {
    queries: Vec<LightQuery>,
    rays: Vec<SceneRay>,
    asked: Vec<LightPdfQuery>,
}

/// The test's consumer: a light batch, a stream that meets lights and a
/// density batch about it.
struct Probe {
    batch: LightBatch,
    lights: LightBatchBuffers,
    stream: Stream,
    rays: StreamBuffers,
    pdf_batch: LightPdfBatch,
    pdfs: LightPdfBatchBuffers,
    rows: Arc<Mutex<Rows>>,
    writes: &'static [&'static str],
}

impl RenderPass for Probe {
    fn name(&self) -> &'static str {
        "TestProbe"
    }

    fn writes(&self) -> &'static [&'static str] {
        self.writes
    }

    fn prepare(&mut self, ctx: &PrepareContext) -> HelioResult<()> {
        let rows = self.rows.lock().unwrap();
        let header = |n: usize| StreamHeader::of(n as u32);
        ctx.write_buffer(
            &self.lights.header,
            0,
            bytemuck::bytes_of(&header(rows.queries.len())),
        );
        if !rows.queries.is_empty() {
            ctx.write_buffer(&self.lights.queries, 0, bytemuck::cast_slice(&rows.queries));
        }
        ctx.write_buffer(
            &self.rays.header,
            0,
            bytemuck::bytes_of(&header(rows.rays.len())),
        );
        if !rows.rays.is_empty() {
            ctx.write_buffer(&self.rays.rays, 0, bytemuck::cast_slice(&rows.rays));
        }
        ctx.write_buffer(
            &self.pdfs.header,
            0,
            bytemuck::bytes_of(&header(rows.asked.len())),
        );
        if !rows.asked.is_empty() {
            ctx.write_buffer(&self.pdfs.queries, 0, bytemuck::cast_slice(&rows.asked));
        }
        Ok(())
    }

    fn execute(&mut self, ctx: &mut PassContext) -> HelioResult<()> {
        let mut cmds = ctx.graphics_cmds();
        self.lights.clear(&mut cmds);
        self.rays.clear(&mut cmds);
        self.pdfs.clear(&mut cmds);
        Ok(())
    }

    fn publish<'a>(&self, frame: &mut helio_core::ResourceRegistry<'a>) {
        self.lights.publish(&self.batch, frame, "TestProbe");
        self.rays.publish(&self.stream, frame, "TestProbe");
        self.pdfs.publish(&self.pdf_batch, frame, "TestProbe");
    }
}

struct Scene {
    gpu: &'static Gpu,
    camera: wgpu::Buffer,
    camera_data: GpuCameraUniforms,
    buffers: SceneBufferProjection,
    frame: u64,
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
        self.frame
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

/// A graph of the probe, the lights' sampler, tracer and tree, over
/// `lights`, for up to `capacity` rows of each kind; and the scene, the
/// probe's rows and the buffers it reads back.
struct Harness {
    graph: RenderGraph,
    scene: Scene,
    rows: Arc<Mutex<Rows>>,
    samples: wgpu::Buffer,
    hits: wgpu::Buffer,
    surfaces: wgpu::Buffer,
    densities: wgpu::Buffer,
    radiances: wgpu::Buffer,
    target: (wgpu::TextureView, wgpu::TextureView),
    met: u32,
}

fn harness(gpu: &'static Gpu, lights: &[GpuLight], capacity: u32, meets_lights: bool) -> Harness {
    let batch = LightBatch::new("test_lights", capacity);
    let mut stream = Stream::new("test_rays", RayClass::Nearest, capacity);
    if meets_lights {
        stream = stream.meeting_lights();
    }
    let pdf_batch = LightPdfBatch::new("test_rays", capacity, stream);
    let lights_buffers = LightBatchBuffers::new(&gpu.device, &batch);
    let rays = StreamBuffers::new(&gpu.device, &stream);
    let pdfs = LightPdfBatchBuffers::new(&gpu.device, &pdf_batch);
    let (samples, hits, surfaces, densities, radiances) = (
        lights_buffers.samples.clone(),
        rays.hits.clone(),
        rays.surfaces.clone().unwrap(),
        pdfs.densities.clone(),
        pdfs.radiances.clone(),
    );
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
    stream::offer_light_tracer(&mut env, helio_pass_light_sampler::tracer::tracer());
    let rows = Arc::new(Mutex::new(Rows::default()));
    let mut writes = vec![batch.header, batch.queries, batch.samples];
    writes.extend([stream.header, stream.rays, stream.hits]);
    writes.extend(stream.surfaces);
    writes.extend([
        pdf_batch.header,
        pdf_batch.queries,
        pdf_batch.densities,
        pdf_batch.radiances,
    ]);
    let mut graph = RenderGraph::new(&gpu.device, &gpu.queue);
    graph.add_pass(Box::new(Probe {
        batch,
        lights: lights_buffers,
        stream,
        rays,
        pdf_batch,
        pdfs,
        rows: rows.clone(),
        writes: helio_frame_api::static_names(&writes),
    }));
    let params = helio_feature_api::Params::default();
    let mut build = NodeBuild {
        graph: &mut graph,
        env: &mut env,
        params: &params,
        node_id: "test",
    };
    assert_eq!(light_samples::sample(&mut build, &batch).unwrap(), 1);
    stream::trace(&mut build, &stream).unwrap();
    let met = light_samples::pdf(&mut build, &pdf_batch).unwrap();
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
    camera_data.position_near = [0.0, 0.0, 0.0, 0.1];
    let scene = Scene {
        gpu,
        camera,
        camera_data,
        buffers: SceneBufferProjection::from_handles([(
            helio_light_api::SCENE_LIGHTS.key(),
            BufferHandle {
                buffer: light_buffer,
                epoch: 0,
                row_bytes: std::mem::size_of::<GpuLight>() as u64,
                content_generation: 1,
            },
        )]),
        frame: 0,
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
    Harness {
        graph,
        scene,
        rows,
        samples,
        hits,
        surfaces,
        densities,
        radiances,
        target: (
            texture(wgpu::TextureFormat::Rgba8Unorm),
            texture(wgpu::TextureFormat::Depth32Float),
        ),
        met,
    }
}

impl Harness {
    fn frame(&mut self) {
        let mut registry = helio_core::ResourceRegistry::empty();
        self.graph
            .execute_with_registry(&self.scene, &self.target.0, &self.target.1, &mut registry)
            .expect("the frame renders");
        self.scene
            .gpu
            .device
            .poll(wgpu::PollType::wait_indefinitely())
            .unwrap();
        self.scene.frame += 1;
    }

    /// Whether every pass of the lights' tracer is scheduled (`Some(true)`),
    /// none is (`Some(false)`), or there is none.
    fn tracer_scheduled(&self) -> Option<bool> {
        let tracer: Vec<bool> = self
            .graph
            .build_order_declarations()
            .into_iter()
            .filter(|(pass, _)| pass.pass.starts_with("LightRay"))
            .map(|(_, member)| member)
            .collect();
        if tracer.is_empty() {
            return None;
        }
        assert!(tracer.iter().all(|m| *m == tracer[0]), "{tracer:?}");
        Some(tracer[0])
    }
}

fn light(
    kind: u32,
    at: Vec3,
    axis: Vec3,
    intensity: f32,
    shape: [f32; 4],
    tangent: [f32; 4],
) -> GpuLight {
    GpuLight {
        position_range: [at.x, at.y, at.z, 100.0],
        direction_outer: [axis.x, axis.y, axis.z, -1.0],
        color_intensity: [1.0, 0.8, 0.6, intensity],
        shadow_index: u32::MAX,
        light_type: kind,
        ies_profile_index: -1,
        light_function_index: -1,
        shape,
        tangent,
        ..Default::default()
    }
}

const POINT: u32 = 1;
const SPOT: u32 = 2;
const AREA: u32 = 3;

/// The scene: a one-sided rect overhead facing down (row 0), a two-sided
/// disk to the +x (row 1), a sphere to the -x (row 2), a tube behind (row
/// 3), a point light to the front (row 4), a sun straight down with a disc
/// of 0.05 rad (row 5).
fn shaped_lights() -> Vec<GpuLight> {
    vec![
        light(
            AREA,
            Vec3::new(0.0, 3.0, 0.0),
            -Vec3::Y,
            500.0,
            [1.0, 0.0, 1.0, 0.5],
            [1.0, 0.0, 0.0, 0.0],
        ),
        light(
            AREA,
            Vec3::new(4.0, 0.0, 0.0),
            Vec3::X,
            300.0,
            [2.0, 0.4, 0.0, 0.0],
            [0.0, 1.0, 0.0, 1.0],
        ),
        light(
            POINT,
            Vec3::new(-4.0, 0.0, 0.0),
            -Vec3::Y,
            200.0,
            [0.0, 0.3, 0.0, 0.0],
            [0.0; 4],
        ),
        light(
            POINT,
            Vec3::new(0.0, 0.0, -4.0),
            -Vec3::Y,
            200.0,
            [3.0, 0.1, 1.2, 0.0],
            [1.0, 0.0, 0.0, 0.0],
        ),
        light(
            POINT,
            Vec3::new(0.0, 0.0, 4.0),
            -Vec3::Y,
            200.0,
            [0.0; 4],
            [0.0; 4],
        ),
        GpuLight {
            direction_outer: [0.0, -1.0, 0.0, 0.0],
            color_intensity: [1.0, 0.95, 0.9, 3.0],
            shadow_index: u32::MAX,
            light_type: 0,
            ies_profile_index: -1,
            light_function_index: -1,
            shape: [0.0, 0.05, 0.0, 0.0],
            ..Default::default()
        },
    ]
}

fn ray(dir: Vec3, t_max: f32) -> SceneRay {
    SceneRay::new(
        [0.0; 3],
        t_max,
        dir.normalize().to_array(),
        SceneRay::cone(0.0, 0.0, MASK_ALL),
    )
}

#[test]
fn rays_meet_the_lights_shapes_and_their_densities_agree() {
    let Some(gpu) = gpu() else { return };
    let lights = shaped_lights();
    let mut h = harness(gpu, &lights, 4096, true);
    assert_ne!(
        h.met & 2,
        0,
        "the lights answer the stream's densities: {}",
        h.met
    );
    // Frames until the tracer joins (the count of lights a ray meets comes
    // back without waiting).
    for _ in 0..6 {
        h.frame();
        if h.tracer_scheduled() == Some(true) {
            break;
        }
    }
    assert_eq!(
        h.tracer_scheduled(),
        Some(true),
        "the tracer joins with shaped lights"
    );
    // What the rays meet: (direction, expected distance, expected row).
    let far = 1000.0;
    let tilted = Vec3::new(0.1, 1.0, 0.05).normalize();
    let cases: [(Vec3, Option<(f32, u32)>); 8] = [
        // The rect overhead (nearer than the sun's disc behind it).
        (Vec3::Y, Some((3.0, 0))),
        (tilted, Some((3.0 / tilted.y, 0))),
        (Vec3::X, Some((4.0, 1))),
        (-Vec3::X, Some((3.7, 2))),
        (-Vec3::Z, Some((3.9, 3))),
        // A point light: no extent.
        (Vec3::Z, None),
        (Vec3::new(1.0, 1.0, 1.0), None),
        // Down, away from the sun.
        (-Vec3::Y, None),
    ];
    {
        let mut rows = h.rows.lock().unwrap();
        rows.rays = cases.iter().map(|(d, _)| ray(*d, far)).collect();
        // The sun's disc, seen past the rect's edge: from beside it.
        rows.rays.push(SceneRay::new(
            [3.0, 0.0, 3.0],
            far,
            Vec3::new(0.02, 1.0, 0.0).normalize().to_array(),
            SceneRay::cone(0.0, 0.0, MASK_ALL),
        ));
    }
    h.frame();
    let hits: Vec<SceneHit> = read(gpu, &h.hits);
    let surfaces: Vec<SceneSurface> = read(gpu, &h.surfaces);
    for (k, (_, want)) in cases.iter().enumerate() {
        let hit = hits[k];
        match want {
            Some((t, row)) => {
                assert!(hit.t > 0.0, "ray {k}: no hit");
                assert!(
                    (hit.t - t).abs() < 1e-3 * t.max(1.0),
                    "ray {k}: t {} want {t}",
                    hit.t
                );
                assert_eq!(hit.payload(), *row, "ray {k}");
                let e = unpack_radiance(surfaces[k].emissive);
                assert!(e.iter().any(|c| *c > 0.0), "ray {k}: no emission {e:?}");
                assert_eq!(
                    surfaces[k].base_color()[..3],
                    [0.0; 3],
                    "ray {k}: a light is black"
                );
            }
            None => assert_eq!(hit.t, 0.0, "ray {k}: met {hit:?}"),
        }
    }
    let sun = hits[cases.len()];
    assert_eq!(sun.t, far, "the disc at the ray's length: {sun:?}");
    assert_eq!(sun.payload(), 5);
    // Densities: samples at a point, rays along them, the answers.
    let at = Vec3::new(0.3, 0.5, 0.2);
    let n = 2048u32;
    {
        let mut rows = h.rows.lock().unwrap();
        rows.rays.clear();
        rows.queries = (0..n)
            .map(|i| LightQuery {
                position: at.to_array(),
                width: 0.0,
                normal: pack_unit([0.0, 1.0, 0.0]),
                random: hash(i ^ 0x51ed_270b),
                pick: hash(i ^ 0x2c1b_3c6d),
                space: light_samples::QUERY_ANY_SIDE,
            })
            .collect();
    }
    h.frame();
    let samples: Vec<LightSample> = read(gpu, &h.samples);
    {
        let mut rows = h.rows.lock().unwrap();
        rows.queries.clear();
        rows.rays = samples[..n as usize]
            .iter()
            .map(|s| {
                SceneRay::new(
                    at.to_array(),
                    far,
                    unpack_unit(s.dir),
                    SceneRay::cone(0.0, 0.0, MASK_ALL),
                )
            })
            .collect();
        rows.asked = (0..n)
            .map(|i| LightPdfQuery {
                position: at.to_array(),
                width: 0.0,
                normal: pack_unit([0.0, 1.0, 0.0]),
                space: light_samples::QUERY_ANY_SIDE,
                row: i,
                _pad: 0,
            })
            .collect();
    }
    h.frame();
    let hits: Vec<SceneHit> = read(gpu, &h.hits);
    let surfaces: Vec<SceneSurface> = read(gpu, &h.surfaces);
    let densities: Vec<f32> = read(gpu, &h.densities);
    let radiances: Vec<[f32; 4]> = read(gpu, &h.radiances);
    // The ray follows the sample's direction as the row packs it
    // (`scene_pack_unit`, 16 bits a component: within EPSILON radians), so
    // it meets the light away from the sampled point: by `t EPSILON / cos`
    // along the surface, the ray meeting it at a cosine `cos`. Where the
    // density depends on where (a tube's `t^2 / cos` over its curved side,
    // its normal turning by that distance over the radius, the cosine with
    // it) the two agree within `2 EPSILON + t EPSILON / (r cos^2)`.
    const EPSILON: f32 = 5e-5;
    let mut compared = 0;
    let mut widest = 0.0f32;
    for (i, s) in samples[..n as usize].iter().enumerate() {
        if !s.found() || s.pdf <= 0.0 {
            continue;
        }
        let row = s.light & 0x0fff_ffff;
        let hit = hits[i];
        if hit.t <= 0.0 || hit.payload() != row {
            // Another light in front of it along the way.
            continue;
        }
        let d = densities[i];
        let mut tolerance = 2e-3;
        if row == 3 {
            let n = Vec3::from(unpack_unit(surfaces[i].normal));
            let cos = n.dot(-Vec3::from(unpack_unit(s.dir))).abs().max(1e-3);
            let radius = lights[3].shape[1];
            tolerance += 2.0 * EPSILON + hit.t * EPSILON / (radius * cos * cos);
            widest = widest.max(tolerance);
        }
        assert!(
            (d - s.pdf).abs() <= tolerance * s.pdf,
            "sample {i} of light {row}: density {d} against the sample's {} (tolerance {tolerance})",
            s.pdf
        );
        let ans = radiances[i];
        assert_eq!(ans[3], 1.0, "sample {i} of light {row}: radiance owned");
        let surf_e = unpack_radiance(surfaces[i].emissive);
        for c in 0..3 {
            let diff = (ans[c] - surf_e[c]).abs();
            assert!(
                diff <= 0.02 * ans[c].max(1.0),
                "sample {i} ch {c}: sampler radiance {} vs surface {:?}",
                ans[c],
                surf_e
            );
        }
        compared += 1;
    }
    assert!(compared > n / 2, "{compared} samples compared");
    eprintln!("densities: {compared} samples compared; the tube's widest tolerance {widest}");
}

#[test]
fn point_and_spot_lights_run_no_pass_of_the_tracer() {
    let Some(gpu) = gpu() else { return };
    let lights = vec![
        light(
            POINT,
            Vec3::new(0.0, 3.0, 0.0),
            -Vec3::Y,
            100.0,
            [0.0; 4],
            [0.0; 4],
        ),
        GpuLight {
            direction_outer: [0.0, -1.0, 0.0, 0.8],
            inner_angle: 0.9,
            ..light(
                SPOT,
                Vec3::new(2.0, 3.0, 0.0),
                -Vec3::Y,
                100.0,
                [0.0; 4],
                [0.0; 4],
            )
        },
        // A sun without a disc: a delta.
        GpuLight {
            direction_outer: [0.0, -1.0, 0.0, 0.0],
            color_intensity: [1.0; 4],
            shadow_index: u32::MAX,
            light_type: 0,
            ies_profile_index: -1,
            light_function_index: -1,
            ..Default::default()
        },
    ];
    let mut h = harness(gpu, &lights, 64, true);
    assert_eq!(
        h.tracer_scheduled(),
        Some(false),
        "dormant before any frame"
    );
    for _ in 0..6 {
        h.frame();
    }
    assert_eq!(
        h.tracer_scheduled(),
        Some(false),
        "point and spot lights: dormant"
    );
    // A stream that does not meet lights has no pass of the tracer at all.
    let h = harness(gpu, &shaped_lights(), 64, false);
    assert_eq!(h.tracer_scheduled(), None);
    assert_eq!(h.met & 2, 0);
}

/// The tracer's cost a ray batch: a million rays from the origin in every
/// direction among a thousand one-sided rect lights on a sphere of 50 m
/// facing in, the frame's time with the stream meeting lights against the
/// same frame without (the probe, the samplers' passes and the tree alike).
#[test]
#[ignore = "a measurement: run by name"]
fn the_tracer_s_cost_a_ray_batch() {
    let Some(gpu) = gpu() else { return };
    let mut lights = Vec::new();
    for i in 0..1000u32 {
        let u = (f32::from(i as u16) + 0.5) / 1000.0;
        let z = 1.0 - 2.0 * u;
        let phi = i as f32 * 2.399_963;
        let d = Vec3::new(
            (1.0 - z * z).sqrt() * phi.cos(),
            z,
            (1.0 - z * z).sqrt() * phi.sin(),
        );
        let t = d
            .cross(if d.y.abs() < 0.9 { Vec3::Y } else { Vec3::X })
            .normalize();
        lights.push(light(
            AREA,
            d * 50.0,
            -d,
            100.0,
            [1.0, 0.0, 1.0, 1.0],
            [t.x, t.y, t.z, 0.0],
        ));
    }
    let rays: Vec<SceneRay> = (0..1u32 << 20)
        .map(|i| {
            let u = (hash(i) >> 8) as f32 / 16_777_216.0;
            let v = (hash(i ^ 0x9e37_79b9) >> 8) as f32 / 16_777_216.0;
            let z = 1.0 - 2.0 * u;
            let phi = v * std::f32::consts::TAU;
            let r = (1.0 - z * z).max(0.0).sqrt();
            ray(Vec3::new(r * phi.cos(), z, r * phi.sin()), 1000.0)
        })
        .collect();
    let time = |meets: bool| {
        let mut h = harness(gpu, &lights, rays.len() as u32, meets);
        h.rows.lock().unwrap().rays = rays.clone();
        for _ in 0..6 {
            h.frame();
        }
        if meets {
            assert_eq!(h.tracer_scheduled(), Some(true));
        }
        let frames = 30;
        let start = std::time::Instant::now();
        for _ in 0..frames {
            h.frame();
        }
        let ms = start.elapsed().as_secs_f64() * 1000.0 / frames as f64;
        if meets {
            let hits: Vec<SceneHit> = read(gpu, &h.hits);
            let met = hits.iter().filter(|h| h.t > 0.0).count();
            eprintln!("rays meeting a light: {met} of {}", hits.len());
        }
        ms
    };
    let without = time(false);
    let with = time(true);
    eprintln!(
        "lights' tracer: {:.3} ms a frame with it, {:.3} ms without: {:.3} ms for {} rays among {} rect lights",
        with,
        without,
        with - without,
        rays.len(),
        lights.len()
    );
}

const GROUND_WGSL: &str = r#"//!use frame_ray_stream
//!use frame_ray_surface
//!use frame_surface
@group(0) @binding(0) var<storage, read> header: RayStreamHeader;
@group(0) @binding(1) var<storage, read> rays: array<SceneRay>;
@group(0) @binding(2) var<storage, read_write> hits: array<SceneHit>;
@group(0) @binding(3) var<storage, read_write> surfaces: array<SceneSurface>;
// x: tracer id, y: 1 for occlusion.
@group(0) @binding(4) var<uniform> info: vec4<u32>;

@compute @workgroup_size(RAY_STREAM_GROUP)
fn trace(@builtin(global_invocation_id) id: vec3<u32>) {
    let row = ray_stream_row(id);
    if row >= header.count { return; }
    let ray = rays[row];
    if ray.t_max <= 0.0 || ray.dir.y >= 0.0 || ray.origin.y <= 0.0 { return; }
    let t = -ray.origin.y / ray.dir.y;
    if t <= 0.0 || t >= scene_hit_reach(ray, hits[row]) { return; }
    if info.y == 1u {
        hits[row] = scene_occlusion(hits[row], vec3<f32>(0.0));
        return;
    }
    hits[row] = scene_nearest(info.x, t, false, 0u, 0u, 0u);
    let p = ray.origin + ray.dir * t;
    let n = vec3<f32>(0.0, 1.0, 0.0);
    // Left half (x < 0): rough dielectric; right half (x >= 0): smooth metallic.
    let smooth_half = p.x >= 0.0;
    let albedo = select(vec3<f32>(0.7), vec3<f32>(0.75), smooth_half);
    let roughness = select(0.85, 0.16, smooth_half);
    let metallic = select(0.0, 0.85, smooth_half);
    let s = surface_data(albedo, n, roughness, metallic, vec3<f32>(0.0));
    surfaces[row] = scene_surface_pack(s, n);
}
"#;

struct GroundPass {
    pipeline: wgpu::ComputePipeline,
    info: wgpu::Buffer,
    names: Vec<&'static str>,
    reads: &'static [&'static str],
    writes: &'static [&'static str],
}

impl GroundPass {
    fn new(device: &wgpu::Device, stream: &Stream, id: stream::TracerId, occlusion: bool) -> Self {
        use wgpu::util::DeviceExt;
        let module = helio_core::shader::module_with(
            device,
            "GroundTracer",
            GROUND_WGSL,
            &[
                stream::SNIPPET,
                stream::SURFACE_SNIPPET,
                helio_frame_api::gbuffer::SURFACE_SNIPPET,
            ],
        );
        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("GroundTracer"),
            layout: None,
            module: &module,
            entry_point: Some("trace"),
            compilation_options: Default::default(),
            cache: None,
        });
        let names = vec![
            stream.header,
            stream.rays,
            stream.hits,
            stream.surfaces.unwrap_or(stream.hits),
        ];
        let mut writes = vec![stream.hits];
        writes.extend(stream.surfaces);
        let info = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("GroundTracerInfo"),
            contents: bytemuck::cast_slice(&[id.0, u32::from(occlusion), 0, 0]),
            usage: wgpu::BufferUsages::UNIFORM,
        });
        Self {
            pipeline,
            info,
            reads: helio_frame_api::static_names(&names),
            writes: helio_frame_api::static_names(&writes),
            names,
        }
    }
}

impl RenderPass for GroundPass {
    fn name(&self) -> &'static str {
        "GroundTracer"
    }
    fn reads(&self) -> &'static [&'static str] {
        self.reads
    }
    fn writes(&self) -> &'static [&'static str] {
        self.writes
    }
    fn execute(&mut self, ctx: &mut PassContext) -> HelioResult<()> {
        let mut bufs = Vec::with_capacity(self.names.len());
        for name in &self.names {
            let Some(b) = ctx.registry.buffer_binding(name) else {
                return Ok(());
            };
            bufs.push(b.clone());
        }
        let mut entries: Vec<wgpu::BindGroupEntry<'_>> = bufs
            .iter()
            .enumerate()
            .map(|(i, b)| wgpu::BindGroupEntry {
                binding: i as u32,
                resource: b.as_entire_binding(),
            })
            .collect();
        entries.push(wgpu::BindGroupEntry {
            binding: bufs.len() as u32,
            resource: self.info.as_entire_binding(),
        });
        let group = ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("GroundTracer"),
            layout: &self.pipeline.get_bind_group_layout(0),
            entries: &entries,
        });
        let mut cmds = ctx.graphics_cmds();
        let mut pass = cmds.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("GroundTracer"),
            timestamp_writes: None,
        });
        pass.set_bind_group(0, Some(&group), &[]);
        pass.set_pipeline(&self.pipeline);
        pass.dispatch_workgroups_indirect(&bufs[0], 0);
        Ok(())
    }
}

fn ground_tracer() -> stream::Tracer {
    stream::Tracer {
        name: "ground",
        supported: Arc::new(|_| true),
        trace: Arc::new(|build, s, id| {
            let occlusion = s.class == RayClass::Occlusion;
            let pass = GroundPass::new(build.env.device, s, id, occlusion);
            build.graph.add_pass(Box::new(pass));
            Ok(())
        }),
        surface: Arc::new(|_, _, _| Ok(())),
        way: helio_frame_api::rays::stream::no_way(),
    }
}

struct RefScene {
    gpu: &'static Gpu,
    camera: wgpu::Buffer,
    camera_data: GpuCameraUniforms,
    cam_gen: u64,
    buffers: SceneBufferProjection,
    frame: u64,
}

impl SceneInput for RefScene {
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
        self.frame
    }
    fn camera(&self) -> &wgpu::Buffer {
        &self.camera
    }
    fn camera_data(&self) -> &GpuCameraUniforms {
        &self.camera_data
    }
    fn camera_generation(&self) -> u64 {
        self.cam_gen
    }
    fn scene_buffers(&self) -> &SceneBufferProjection {
        &self.buffers
    }
}

fn make_camera(eye: Vec3, target: Vec3, up: Vec3) -> GpuCameraUniforms {
    use bytemuck::Zeroable;
    let view = glam::camera::rh::view::look_at_mat4(eye, target, up);
    let proj = glam::camera::rh::proj::directx::perspective_infinite_reverse(
        60f32.to_radians(),
        1.0,
        0.05,
    );
    let view_proj = proj * view;
    let mut c = GpuCameraUniforms::zeroed();
    c.view = view.to_cols_array();
    c.proj = proj.to_cols_array();
    c.view_proj = view_proj.to_cols_array();
    c.inv_view_proj = view_proj.inverse().to_cols_array();
    c.position_near = [eye.x, eye.y, eye.z, 0.05];
    c
}

const REF_SIZE: u32 = 32;

#[derive(Clone, Copy)]
struct RefOpts {
    with_ground: bool,
    depth: u32,
    frames: u32,
    light_samples: bool,
    bsdf_samples: bool,
}

fn render_reference_scene(
    gpu: &'static Gpu,
    lights: &[GpuLight],
    camera_data: GpuCameraUniforms,
    opts: RefOpts,
) -> Vec<Vec3> {
    let RefOpts {
        with_ground,
        depth,
        frames,
        light_samples,
        bsdf_samples,
    } = opts;
    use helio_feature_api::{FeatureSet, NodeRegistry};
    use helio_frame_api::lighting::LightingSettings;
    use helio_pass_reference::{
        ReferenceDisplay, ReferenceFeature, ReferenceSettings, REFERENCE_VIEW,
    };
    use wgpu::util::DeviceExt;

    let light_buffer = gpu
        .device
        .create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("ref test lights"),
            contents: bytemuck::cast_slice(lights),
            usage: wgpu::BufferUsages::STORAGE,
        });
    let camera_buffer = gpu
        .device
        .create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("ref test camera"),
            contents: bytemuck::bytes_of(&camera_data),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::STORAGE,
        });
    let stats = helio_core::FrameStats::new(&gpu.device);
    let frame = FrameDesc {
        width: REF_SIZE,
        height: REF_SIZE,
        internal_width: REF_SIZE,
        internal_height: REF_SIZE,
        surface_format: wgpu::TextureFormat::Rgba8Unorm,
        xr: false,
    };
    let mut env = BuildEnv::new(
        &gpu.device,
        &gpu.queue,
        frame,
        &camera_buffer,
        &camera_buffer,
        &stats,
        true,
    )
    .with_setting(ReferenceSettings {
        resolution_scale: 1.0,
        paths_per_frame: REF_SIZE * REF_SIZE,
        max_depth: depth,
        roulette_depth: 3,
        light_samples,
        bsdf_samples,
    })
    .with_setting(LightingSettings {
        debug_mode: REFERENCE_VIEW,
        ..Default::default()
    });
    if with_ground {
        stream::offer(&mut env, ground_tracer());
    }
    stream::offer_light_tracer(&mut env, helio_pass_light_sampler::tracer::tracer());
    light_samples::offer(&mut env, helio_pass_light_sampler::sampler());
    light_samples::offer_tree(&mut env, helio_pass_light_tree::tree());

    let mut registry = NodeRegistry::new();
    FeatureSet::new()
        .with(ReferenceFeature)
        .register_into(&mut registry);
    let mut graph = RenderGraph::new(&gpu.device, &gpu.queue);
    for id in ["helio.pass.reference", "helio.pass.reference_display"] {
        let node = registry.get(id).expect("the node is registered");
        let params = node.effective_params(&Default::default());
        node.run(&mut NodeBuild {
            graph: &mut graph,
            env: &mut env,
            params: &params,
            node_id: id,
        })
        .expect("the reference builds");
    }
    graph.lock(REF_SIZE, REF_SIZE);
    graph.set_debug_mode(REFERENCE_VIEW);

    let mut input = RefScene {
        gpu,
        camera: camera_buffer,
        camera_data,
        cam_gen: 0,
        buffers: SceneBufferProjection::from_handles([(
            helio_light_api::SCENE_LIGHTS.key(),
            BufferHandle {
                buffer: light_buffer,
                epoch: 0,
                row_bytes: std::mem::size_of::<GpuLight>() as u64,
                content_generation: 1,
            },
        )]),
        frame: 0,
    };
    let texture = |format| {
        gpu.device
            .create_texture(&wgpu::TextureDescriptor {
                label: None,
                size: wgpu::Extent3d {
                    width: REF_SIZE,
                    height: REF_SIZE,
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
    let (target, depth_view) = (
        texture(wgpu::TextureFormat::Rgba8Unorm),
        texture(wgpu::TextureFormat::Depth32Float),
    );
    // Warm up until the lights' tracer has joined (`Hittable` readback),
    // then reset accumulation via `cam_gen = 1` so every measurement frame
    // traces the lights' own surfaces.
    for _ in 0..6 {
        let mut res = helio_core::ResourceRegistry::empty();
        graph
            .execute_with_registry(&input, &target, &depth_view, &mut res)
            .expect("warmup frame");
        gpu.device
            .poll(wgpu::PollType::wait_indefinitely())
            .unwrap();
        input.frame += 1;
    }
    input.cam_gen = 1;
    for _ in 0..frames {
        let mut res = helio_core::ResourceRegistry::empty();
        graph
            .execute_with_registry(&input, &target, &depth_view, &mut res)
            .expect("measurement frame");
        gpu.device
            .poll(wgpu::PollType::wait_indefinitely())
            .unwrap();
        input.frame += 1;
    }
    let image = graph
        .find_pass::<ReferenceDisplay>()
        .and_then(ReferenceDisplay::image)
        .expect("reference image");
    assert_eq!(image.frames, frames);
    let sums: Vec<[f32; 4]> = read(gpu, &image.image);
    sums.iter()
        .take((REF_SIZE * REF_SIZE) as usize)
        .map(|s| Vec3::new(s[0], s[1], s[2]) / s[3].max(1.0))
        .collect()
}

/// Ray-meets-light-surface returns exact linear `f32` radiance from the light
/// sampler (not RGB9E5 `SceneSurface`, which saturates at `65,408`), both at
/// the `LightPdfBatch::radiances` contract and through `ReferenceFeature`.
#[test]
fn sampler_radiance_preserves_physical_sun_above_rgb9e5_ceiling() {
    let Some(gpu) = gpu() else { return };
    let angular_radius = 0.045f32;
    let intensity = 1000.0f32;
    let color = Vec3::new(1.0, 0.9, 0.7);
    let omega = std::f32::consts::TAU * (1.0 - angular_radius.cos());
    let expected = color * (intensity / omega);
    assert!(
        expected.x > 150_000.0 && expected.z > 100_000.0,
        "physical sun radiance must exceed RGB9E5 ceiling 65,408: {expected}"
    );
    let lights = vec![GpuLight {
        direction_outer: [0.0, -1.0, 0.0, 0.0],
        color_intensity: [color.x, color.y, color.z, intensity],
        shadow_index: u32::MAX,
        light_type: 0,
        ies_profile_index: -1,
        light_function_index: -1,
        shape: [0.0, angular_radius, 0.0, 0.0],
        ..Default::default()
    }];
    let mut h = harness(gpu, &lights, 64, true);
    for _ in 0..6 {
        h.frame();
        if h.tracer_scheduled() == Some(true) {
            break;
        }
    }
    assert_eq!(h.tracer_scheduled(), Some(true));
    {
        let mut rows = h.rows.lock().unwrap();
        rows.rays = vec![ray(Vec3::Y, 1000.0)];
        rows.asked = vec![LightPdfQuery {
            position: [0.0, 0.0, 0.0],
            width: 0.0,
            normal: pack_unit([0.0, 1.0, 0.0]),
            space: light_samples::QUERY_ANY_SIDE,
            row: 0,
            _pad: 0,
        }];
    }
    h.frame();
    let surfaces: Vec<SceneSurface> = read(gpu, &h.surfaces);
    let radiances: Vec<[f32; 4]> = read(gpu, &h.radiances);
    let rgb9e5 = unpack_radiance(surfaces[0].emissive);
    assert!(
        rgb9e5[0] <= 65_500.0,
        "SceneSurface RGB9E5 saturates near 65,408: {rgb9e5:?}"
    );
    assert_eq!(radiances[0][3], 1.0);
    let got = Vec3::new(radiances[0][0], radiances[0][1], radiances[0][2]);
    assert!(
        (got - expected).length() <= 1e-3 * expected.length(),
        "sampler radiance {got} against expected {expected}"
    );

    // End-to-end camera looking straight up at the sun disc in ReferenceFeature.
    let cam = make_camera(
        Vec3::new(0.0, 1.0, 0.0),
        Vec3::new(0.0, 2.0, 0.0),
        Vec3::NEG_Z,
    );
    let image = render_reference_scene(
        gpu,
        &lights,
        cam,
        RefOpts {
            with_ground: true,
            depth: 1,
            frames: 8,
            light_samples: true,
            bsdf_samples: true,
        },
    );
    let center = image[((REF_SIZE / 2) * REF_SIZE + (REF_SIZE / 2)) as usize];
    assert!(
        center.x > 140_000.0 && (center - expected).length() <= 1e-3 * expected.length(),
        "reference center pixel seeing sun disc got {center}, expected {expected}"
    );
}

/// Large area light, small area light, and physical sun's disc (> 65,408
/// radiance) over a ground plane split into rough (left) and smooth (right).
fn mis_test_scene() -> (Vec<GpuLight>, GpuCameraUniforms) {
    let sun_dir = Vec3::new(0.22, -0.92, -0.32).normalize();
    let lights = vec![
        // Large area rect overhead.
        GpuLight {
            color_intensity: [1.0, 0.85, 0.7, 400.0],
            ..light(
                AREA,
                Vec3::new(0.0, 3.8, -1.0),
                -Vec3::Y,
                400.0,
                [1.0, 0.0, 3.0, 2.0],
                [1.0, 0.0, 0.0, 0.0],
            )
        },
        // Small area rect.
        GpuLight {
            color_intensity: [0.7, 0.9, 1.0, 300.0],
            ..light(
                AREA,
                Vec3::new(1.0, 2.6, -0.4),
                -Vec3::Y,
                300.0,
                [1.0, 0.0, 0.35, 0.35],
                [1.0, 0.0, 0.0, 0.0],
            )
        },
        // Physical sun's disc (radiance ~76,400 > 65,408 RGB9E5 ceiling).
        GpuLight {
            direction_outer: [sun_dir.x, sun_dir.y, sun_dir.z, 0.0],
            color_intensity: [1.0, 0.95, 0.88, 150.0],
            shadow_index: u32::MAX,
            light_type: 0,
            ies_profile_index: -1,
            light_function_index: -1,
            shape: [0.0, 0.025, 0.0, 0.0],
            ..Default::default()
        },
    ];
    let cam = make_camera(Vec3::new(0.0, 3.0, 4.0), Vec3::new(0.0, 0.0, -1.0), Vec3::Y);
    (lights, cam)
}

fn luma(c: Vec3) -> f32 {
    c.dot(Vec3::new(0.2126, 0.7152, 0.0722))
}

fn half_stats(image: &[Vec3], smooth: bool) -> (Vec3, f32) {
    let mut sum = Vec3::ZERO;
    let mut count = 0usize;
    for y in 0..REF_SIZE {
        for x in 0..REF_SIZE {
            let in_smooth = x >= REF_SIZE / 2;
            if in_smooth == smooth {
                sum += image[(y * REF_SIZE + x) as usize];
                count += 1;
            }
        }
    }
    let mean = sum / count as f32;
    (mean, luma(mean))
}

fn paired_diff_luma_and_se(a: &[Vec3], b: &[Vec3], smooth: bool) -> (f32, f32) {
    let mut diffs = Vec::with_capacity((REF_SIZE * REF_SIZE / 2) as usize);
    for y in 0..REF_SIZE {
        for x in 0..REF_SIZE {
            let in_smooth = x >= REF_SIZE / 2;
            if in_smooth == smooth {
                let i = (y * REF_SIZE + x) as usize;
                diffs.push(luma(a[i]) - luma(b[i]));
            }
        }
    }
    let k = diffs.len() as f32;
    let mean = diffs.iter().sum::<f32>() / k;
    let var = diffs.iter().map(|d| (d - mean) * (d - mean)).sum::<f32>() / (k * (k - 1.0));
    (mean, var.sqrt())
}

#[test]
fn mis_light_only_matches_expectation() {
    let Some(gpu) = gpu() else { return };
    let (lights, cam) = mis_test_scene();
    // Depth 1 (`max_depth = 1`) draws only light samples (weight 1); depth 2
    // with `bsdf_samples = false` must match it without double-counting BSDF
    // hits on lights.
    let direct = render_reference_scene(
        gpu,
        &lights,
        cam,
        RefOpts {
            with_ground: true,
            depth: 1,
            frames: 256,
            light_samples: true,
            bsdf_samples: true,
        },
    );
    let light_only = render_reference_scene(
        gpu,
        &lights,
        cam,
        RefOpts {
            with_ground: true,
            depth: 2,
            frames: 512,
            light_samples: true,
            bsdf_samples: false,
        },
    );
    for c in &light_only {
        assert!(c.is_finite() && luma(*c) > 0.0, "non-positive pixel {c}");
    }
    for (name, smooth) in [("rough", false), ("smooth", true)] {
        let (_, m_dir) = half_stats(&direct, smooth);
        let (_, m_lo) = half_stats(&light_only, smooth);
        let (diff, se) = paired_diff_luma_and_se(&light_only, &direct, smooth);
        let bound = (4.5 * se).max(0.01 * m_dir);
        eprintln!(
            "light_only [{name}]: mean={m_lo:.3}, direct={m_dir:.3}, diff={diff:.4}, se={se:.4}"
        );
        assert!(
            diff.abs() <= bound,
            "light_only [{name}] diverged from direct expectation: diff={diff} > bound={bound}"
        );
    }
}

#[test]
fn mis_bsdf_only_matches_expectation() {
    let Some(gpu) = gpu() else { return };
    let (lights, cam) = mis_test_scene();
    let light_only = render_reference_scene(
        gpu,
        &lights,
        cam,
        RefOpts {
            with_ground: true,
            depth: 2,
            frames: 512,
            light_samples: true,
            bsdf_samples: false,
        },
    );
    let bsdf_only = render_reference_scene(
        gpu,
        &lights,
        cam,
        RefOpts {
            with_ground: true,
            depth: 2,
            frames: 512,
            light_samples: false,
            bsdf_samples: true,
        },
    );
    for c in &bsdf_only {
        assert!(c.is_finite(), "non-finite pixel {c}");
    }
    for (name, smooth) in [("rough", false), ("smooth", true)] {
        let (_, m_lo) = half_stats(&light_only, smooth);
        let (_, m_bsdf) = half_stats(&bsdf_only, smooth);
        let (diff, se) = paired_diff_luma_and_se(&bsdf_only, &light_only, smooth);
        let bound = (4.5 * se).max(0.02 * m_lo);
        eprintln!("bsdf_only [{name}]: mean={m_bsdf:.3}, light_only={m_lo:.3}, diff={diff:.4}, se={se:.4}");
        assert!(m_bsdf > 0.0, "bsdf_only [{name}] produced zero radiance");
        assert!(
            diff.abs() <= bound,
            "bsdf_only [{name}] diverged from expectation: diff={diff} > bound={bound}"
        );
    }
}

#[test]
fn mis_combined_equals_light_only_and_bsdf_only_in_expectation() {
    let Some(gpu) = gpu() else { return };
    let (lights, cam) = mis_test_scene();
    let frames = 512;
    let light_only = render_reference_scene(
        gpu,
        &lights,
        cam,
        RefOpts {
            with_ground: true,
            depth: 2,
            frames,
            light_samples: true,
            bsdf_samples: false,
        },
    );
    let bsdf_only = render_reference_scene(
        gpu,
        &lights,
        cam,
        RefOpts {
            with_ground: true,
            depth: 2,
            frames,
            light_samples: false,
            bsdf_samples: true,
        },
    );
    let mis = render_reference_scene(
        gpu,
        &lights,
        cam,
        RefOpts {
            with_ground: true,
            depth: 2,
            frames,
            light_samples: true,
            bsdf_samples: true,
        },
    );
    for (name, smooth) in [("rough", false), ("smooth", true)] {
        let (rgb_mis, m_mis) = half_stats(&mis, smooth);
        let (rgb_lo, m_lo) = half_stats(&light_only, smooth);
        let (rgb_bsdf, m_bsdf) = half_stats(&bsdf_only, smooth);
        let (d_lo, se_lo) = paired_diff_luma_and_se(&mis, &light_only, smooth);
        let (d_bsdf, se_bsdf) = paired_diff_luma_and_se(&mis, &bsdf_only, smooth);
        let b_lo = (4.5 * se_lo).max(0.015 * m_mis);
        let b_bsdf = (4.5 * se_bsdf).max(0.02 * m_mis);
        eprintln!(
            "mis [{name}]: mis={m_mis:.3} ({rgb_mis}), light_only={m_lo:.3} ({rgb_lo}, d={d_lo:.4}, se={se_lo:.4}), bsdf_only={m_bsdf:.3} ({rgb_bsdf}, d={d_bsdf:.4}, se={se_bsdf:.4})"
        );
        assert!(
            d_lo.abs() <= b_lo,
            "MIS [{name}] != light_only: diff={d_lo} > {b_lo}"
        );
        assert!(
            d_bsdf.abs() <= b_bsdf,
            "MIS [{name}] != bsdf_only: diff={d_bsdf} > {b_bsdf}"
        );
    }
}
