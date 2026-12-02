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
    let (samples, hits, surfaces, densities) = (
        lights_buffers.samples.clone(),
        rays.hits.clone(),
        rays.surfaces.clone().unwrap(),
        pdfs.densities.clone(),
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
    writes.extend([pdf_batch.header, pdf_batch.queries, pdf_batch.densities]);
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
