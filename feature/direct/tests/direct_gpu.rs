//! The direct pass in a mesh scene's deferred graph (the meshes' tracer for
//! visibility and the meshes' emitter sampler, both on ray queries; the
//! lights' sampler): a floor, an occluder, a rect light, a sphere light, a
//! point light and a glowing box.
//!
//! - **Unbiased**: the estimate through the candidates, temporal and
//!   spatial reuse equals the one without reuse (this frame's resampled
//!   candidate alone, from its draw: an estimator whose expectation the
//!   samplers' tests check against the sum over every light) within five
//!   standard errors, by tiles of the image, diffuse and specular. Frames of
//!   the estimate without reuse are independent; those with reuse are not (a
//!   kept sample lives up to the M cap's frames and spreads to neighbours),
//!   so their error is taken from the means of batches of frames much longer
//!   than that.
//! - **A light switched off**: the frame it happens every texel it lit
//!   reads its reservoir's light gone (confidence 0), and after the
//!   history's length no light of it is left.
//! - **A moved light**: its reservoirs follow it (the frame after the move,
//!   most texels it lights keep more than this frame's worth), and the
//!   estimate after the move matches the one without reuse at the new place.
//!
//! Every wait is on a signal (the pipelines built, the signal written), under
//! a wall-clock guard.

use std::sync::Arc;
use std::time::{Duration, Instant};

use glam::{Mat4, Vec3};
use helio::{
    required_experimental_features, required_wgpu_features_with, required_wgpu_limits, Camera,
    RendererBuilder, RendererConfig,
};
use helio_core::graph::ports::{Io, Port, PortDecl, Ports, Texture};
use helio_core::PortReads;
use helio_frame_api::rays::stream::{RayClass, RegisterRayTracer, Stream, StreamPorts, Tracer};
use helio_light_api::{DirectSettings, GpuLight, LightRow};
use helio_light_host::LightComponent;
use helio_mats::host_rows::MaterialComponent;
use helio_mesh_host::ray_tracing::SceneDbRayTracing;
use helio_mesh_host::{MeshComponent, StaticObjectComponent};

const SIZE: u32 = 64;
const GUARD: Duration = Duration::from_secs(300);
/// Tiles a side of the image the estimates are compared by.
const TILES: usize = 4;

fn adapter() -> Option<wgpu::Adapter> {
    let instance = wgpu::Instance::new(helio_core::wgpu_instance_descriptor().with_env());
    pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
        power_preference: wgpu::PowerPreference::HighPerformance,
        ..Default::default()
    }))
    .ok()
}

fn scene_db(device: &Arc<wgpu::Device>, queue: &Arc<wgpu::Queue>) -> pulsar_scenedb::SceneDb {
    let mut scene_db = pulsar_scenedb::SceneDb::new();
    let ctx = pulsar_scenedb::gpu::EngineGpuContext::new(device.clone(), queue.clone());
    let store = pulsar_scenedb::gpu::SceneGpuStore::new(
        &ctx,
        pulsar_scenedb::gpu::SceneGpuConfig {
            classes: Vec::new(),
            tombstone_headroom: 0,
            max_cells_metadata: 0,
        },
    );
    MeshComponent::register_gpu_columns_growable(&store, 64, device);
    MaterialComponent::register_gpu_columns_growable(&store, 64, device);
    StaticObjectComponent::register_gpu_columns_growable(&store, 64, device);
    LightComponent::register_gpu_columns_growable(&store, helio_light_api::MAX_LIGHTS, device);
    scene_db
        .world
        .attach_gpu_mirror(pulsar_scenedb::gpu::GpuMirrorHandle::new(
            Arc::new(store),
            queue.clone(),
        ));
    scene_db
}

/// An axis-aligned box of half extent `half` at `centre`, of `colour` and
/// roughness `roughness`, glowing with `glow` from every face.
fn spawn_box(
    world: &mut pulsar_scenedb::World,
    centre: Vec3,
    half: Vec3,
    colour: f32,
    roughness: f32,
    glow: f32,
) {
    let (vertices, indices) = box_mesh(half);
    let material = grey(colour, roughness, glow);
    spawn_mesh(world, centre, half.length(), vertices, indices, material);
}

fn grey(colour: f32, roughness: f32, glow: f32) -> helio_mats::MaterialRow {
    helio_mats::MaterialRow::new(
        [colour, colour, colour, 1.0],
        roughness,
        0.0,
        [1.0; 3],
        glow,
    )
}

/// The vertices and indices of a box of half extent `half`.
fn box_mesh(half: Vec3) -> (Vec<helio_mesh_api::PackedVertex>, Vec<u32>) {
    let mut vertices = Vec::new();
    let mut indices = Vec::new();
    for axis in 0..3 {
        for sign in [-1.0f32, 1.0] {
            let n = Vec3::from_array(std::array::from_fn(|k| if k == axis { sign } else { 0.0 }));
            let u = Vec3::from_array(std::array::from_fn(|k| f32::from(k == (axis + 1) % 3)));
            let v = Vec3::from_array(std::array::from_fn(|k| f32::from(k == (axis + 2) % 3)));
            let (u, v) = if sign > 0.0 { (u, v) } else { (v, u) };
            let base = vertices.len() as u32;
            for (a, b) in [(-1.0, -1.0), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0)] {
                vertices.push(helio_mesh_api::PackedVertex::from_components(
                    ((n + u * a + v * b) * half).to_array(),
                    n.to_array(),
                    [0.0; 2],
                    u.to_array(),
                    1.0,
                ));
            }
            indices.extend_from_slice(&[base, base + 1, base + 2, base, base + 2, base + 3]);
        }
    }
    (vertices, indices)
}

/// A mesh at `centre` within `radius` of it, of `material`.
fn spawn_mesh(
    world: &mut pulsar_scenedb::World,
    centre: Vec3,
    radius: f32,
    vertices: Vec<helio_mesh_api::PackedVertex>,
    indices: Vec<u32>,
    material_row: helio_mats::MaterialRow,
) {
    let mesh = world.spawn();
    world.insert(mesh, MeshComponent { vertices, indices });
    let material = world.spawn();
    let row = MaterialComponent::from(material_row);
    world.insert(material, row);
    let store = world.gpu_mirror().cloned().unwrap();
    let vertex_range = MeshComponent::vertices_gpu_handle(store.store(), mesh.index()).unwrap();
    let index_range = MeshComponent::indices_gpu_handle(store.store(), mesh.index()).unwrap();
    let object = StaticObjectComponent::from(helio_mesh_api::StaticObjectRow::new(
        mesh.index(),
        mesh.generation().wrapping_add(1),
        material.index(),
        material.generation().wrapping_add(1),
        Mat4::from_translation(centre),
        [centre.x, centre.y, centre.z, radius],
        index_range.count,
        index_range.offset,
        vertex_range.offset as i32,
        row.material_class,
        0,
        0,
    ));
    let entity = world.spawn();
    world.insert(entity, object);
}

/// A rect light facing down at `at`, 1 m by 0.5 m.
fn rect_light(at: Vec3, intensity: f32) -> GpuLight {
    GpuLight {
        position_range: [at.x, at.y, at.z, 20.0],
        direction_outer: [0.0, -1.0, 0.0, 0.0],
        color_intensity: [1.0, 0.9, 0.8, intensity],
        shadow_index: u32::MAX,
        light_type: 3,
        shape: [1.0, 0.0, 1.0, 0.5],
        tangent: [1.0, 0.0, 0.0, 0.0],
        ..Default::default()
    }
}

/// A sphere light of radius `radius` (0: a point light).
fn sphere_light(at: Vec3, radius: f32, intensity: f32, colour: [f32; 3]) -> GpuLight {
    GpuLight {
        position_range: [at.x, at.y, at.z, 12.0],
        color_intensity: [colour[0], colour[1], colour[2], intensity],
        shadow_index: u32::MAX,
        light_type: 1,
        shape: [0.0, radius, 0.0, 0.0],
        ..Default::default()
    }
}

/// The floor and the occluder.
fn room(world: &mut pulsar_scenedb::World) {
    floor(world);
    occluder(world);
}

fn floor(world: &mut pulsar_scenedb::World) {
    spawn_box(
        world,
        Vec3::new(0.0, -0.25, 0.0),
        Vec3::new(5.0, 0.25, 5.0),
        0.7,
        0.4,
        0.0,
    );
}

fn occluder(world: &mut pulsar_scenedb::World) {
    spawn_box(
        world,
        Vec3::new(0.0, 0.5, 0.0),
        Vec3::new(0.4, 0.5, 0.4),
        0.7,
        0.4,
        0.0,
    );
}

fn light(world: &mut pulsar_scenedb::World, row: GpuLight) -> pulsar_scenedb::Entity {
    let entity = world.spawn();
    world.insert(entity, LightComponent::from(LightRow::from(row)));
    entity
}

/// Every kind the test checks: a shaped light, a sphere, a point and an
/// emitter, about the occluder.
fn lit_room(world: &mut pulsar_scenedb::World) {
    room(world);
    light(world, rect_light(Vec3::new(1.2, 2.0, 0.8), 20.0));
    light(
        world,
        sphere_light(Vec3::new(-1.5, 1.5, -1.0), 0.2, 15.0, [0.9, 1.0, 0.8]),
    );
    light(
        world,
        sphere_light(Vec3::new(-1.0, 2.0, 1.5), 0.0, 10.0, [1.0, 1.0, 1.0]),
    );
    spawn_box(
        world,
        Vec3::new(1.0, 0.3, -1.5),
        Vec3::splat(0.15),
        0.5,
        0.5,
        5.0,
    );
}

fn camera() -> Camera {
    Camera::perspective_look_at(
        Vec3::new(0.0, 5.0, 4.0),
        Vec3::ZERO,
        Vec3::Y,
        std::f32::consts::FRAC_PI_3,
        1.0,
        0.1,
        100.0,
    )
}

/// The settings of the sampled method, which is not the default.
fn resampled_settings() -> DirectSettings {
    DirectSettings {
        quality: helio_light_api::DirectQuality::Resampled,
        ..Default::default()
    }
}

struct Run {
    device: Arc<wgpu::Device>,
    queue: Arc<wgpu::Queue>,
    scene: pulsar_scenedb::SceneDb,
    renderer: helio::Renderer,
    rays: SceneDbRayTracing,
    /// Whether the ray structures keep the scene as it was: what is spawned
    /// from then on is drawn and in no ray. From the start on a device
    /// without ray queries, which holds none.
    rays_held: bool,
    target_tex: wgpu::Texture,
    target: wgpu::TextureView,
    /// The traced block the direct settings ask for (the signals' extent).
    block: helio_frame_api::denoise::TraceBlock,
}

impl Run {
    /// A renderer of the scene `fill` builds with the direct pass's
    /// `reuse`, or none without ray queries.
    fn new(reuse: bool, fill: impl FnOnce(&mut pulsar_scenedb::World)) -> Option<Self> {
        Self::with_config(
            RendererConfig::new(SIZE, SIZE, wgpu::TextureFormat::Rgba8Unorm).with_feature(
                DirectSettings {
                    enabled: true,
                    reuse,
                    // Reservoir-invariant tests expect one reservoir per pixel at `SIZE = 64`.
                    block: 1,
                    // These read the signals of rooms whose lights go out.
                    skip_without_local_lights: false,
                    ..resampled_settings()
                },
            ),
            fill,
        )
    }

    fn with_config(
        config: RendererConfig,
        fill: impl FnOnce(&mut pulsar_scenedb::World),
    ) -> Option<Self> {
        Self::with_features(config, &helio_feature_api::FeatureSet::new(), fill)
    }

    /// With `extra` features beside the meshes' and the lights', on a device
    /// without ray queries where `config` says so.
    fn with_features(
        config: RendererConfig,
        extra: &helio_feature_api::FeatureSet,
        fill: impl FnOnce(&mut pulsar_scenedb::World),
    ) -> Option<Self> {
        let adapter = adapter()?;
        let features = required_wgpu_features_with(
            helio::usable_adapter_features(&adapter),
            config.hardware_ray_queries,
        );
        if config.hardware_ray_queries && !features.contains(wgpu::Features::EXPERIMENTAL_RAY_QUERY)
        {
            eprintln!("no ray queries: skipped");
            return None;
        }
        let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            required_features: features,
            required_limits: required_wgpu_limits(adapter.limits()),
            experimental_features: required_experimental_features(features),
            ..Default::default()
        }))
        .unwrap();
        let (device, queue) = (Arc::new(device), Arc::new(queue));
        let mut scene = scene_db(&device, &queue);
        fill(&mut scene.world);
        let renderer =
            RendererBuilder::new(config.clone(), scene.world.gpu_mirror().cloned().unwrap())
                .with_graph(helio_mesh_host::presets::with(
                    helio_presets::Preset::Deferred,
                    extra,
                ))
                .with_external_device()
                .build(
                    device.clone(),
                    queue.clone(),
                    SIZE,
                    SIZE,
                    config.surface_format,
                );
        let target_tex = device.create_texture(&wgpu::TextureDescriptor {
            label: None,
            size: wgpu::Extent3d {
                width: SIZE,
                height: SIZE,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: config.surface_format,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
            texture_binding_view_dimension: None,
        });
        let target = target_tex.create_view(&Default::default());
        let rays = SceneDbRayTracing::partial(device.clone(), queue.clone());
        Some(Self {
            device,
            queue,
            scene,
            renderer,
            rays,
            rays_held: !config.hardware_ray_queries,
            block: config
                .features
                .get::<DirectSettings>()
                .and_then(|settings| {
                    helio_frame_api::denoise::TraceBlock::of_pixels(settings.block)
                })
                .unwrap_or_default(),
            target_tex,
            target,
        })
    }

    fn frame(&mut self) {
        self.frame_with(&camera());
    }

    fn frame_with(&mut self, cam: &Camera) {
        self.scene.world.flush_gpu_mirror(&self.queue);
        if !self.rays_held {
            self.rays.prepare(&self.scene.world).unwrap();
        }
        self.rays.publish(&mut self.renderer);
        self.renderer.render(cam, &self.target).unwrap();
    }

    /// Whether the graph holds the pass, once a frame is drawn.
    fn has_pass(&self, name: &str) -> Option<()> {
        self.renderer
            .graph_timeline()
            .passes
            .iter()
            .any(|pass| pass.name == name)
            .then_some(())
    }

    /// Present when the graph holds the direct passes (any stage: they share
    /// the buffers).
    fn shade(&self) -> Option<()> {
        self.has_pass("DirectShade")
    }

    /// The four signal textures (diffuse 0, 1, specular 0, 1), four floats
    /// a texel.
    fn signals(&self) -> Option<[Vec<f32>; 4]> {
        let diffuse = helio_pass_light_direct::diffuse_signal(self.block);
        let specular = helio_pass_light_direct::specular_signal(self.block);
        let columns = [
            diffuse.input(0),
            diffuse.input(1),
            specular.input(0),
            specular.input(1),
        ];
        let textures = columns.map(|column| self.renderer.view_of(column));
        if textures.iter().any(Option::is_none) {
            return None;
        }
        Some(textures.map(|view| read_texture(&self.device, &self.queue, view.unwrap().texture())))
    }

    /// This frame's reservoirs (9 words each).
    fn reservoirs(&self) -> Vec<u32> {
        let buffer = self
            .renderer
            .buffer_of(helio_pass_light_direct::RESERVOIRS)
            .expect("the reservoirs");
        read(&self.device, &self.queue, buffer)
    }

    /// Renders until the signal is written and lit somewhere.
    fn ready(&mut self) {
        let start = Instant::now();
        loop {
            assert!(
                start.elapsed() < GUARD,
                "the direct pass never wrote its signal"
            );
            self.frame();
            if let Some(s) = self.signals() {
                if s[0].chunks(4).any(|t| t[0] > 0.0) {
                    return;
                }
            }
        }
    }

    fn infinite(&self) -> Option<()> {
        self.has_pass("DirectInfiniteResolve")
    }

    fn directional_visibility(&self) -> Option<(Vec<u32>, Vec<Vec<f32>>)> {
        self.infinite()?;
        let tex = self
            .renderer
            .view_of(helio_frame_api::lighting::DIRECTIONAL_VISIBILITY)?
            .texture()
            .clone();
        // Until a sun is traced the pass publishes a single texel, all lit.
        if tex.width() == 1 {
            return None;
        }
        let lights = self
            .renderer
            .buffer_of(helio_frame_api::lighting::DIRECTIONAL_VISIBILITY_LIGHTS)?;
        let ids = read(&self.device, &self.queue, lights);
        let layers: Vec<Vec<f32>> = (0..tex.depth_or_array_layers())
            .map(|layer| read_texture_layer(&self.device, &self.queue, &tex, layer))
            .collect();
        Some((ids, layers))
    }

    /// The tiles' mean diffuse and specular luminance (YCoCg's Y, and the
    /// same weights of the specular rgb) this frame.
    fn tiles(&mut self) -> Vec<[f64; 2]> {
        self.frame();
        let [d0, _, s0, _] = self.signals().unwrap();
        // The traced image (the internal resolution: square here).
        let side = ((d0.len() / 4) as f64).sqrt() as usize;
        let tile = side / TILES;
        let tiles = TILES;
        let mut out = vec![[0.0f64; 2]; tiles * tiles];
        for y in 0..side {
            for x in 0..side {
                let t = ((y / tile).min(tiles - 1)) * tiles + (x / tile).min(tiles - 1);
                let i = (y * side + x) * 4;
                out[t][0] += f64::from(d0[i]) / (tile * tile) as f64;
                let s = &s0[i..i + 3];
                out[t][1] += f64::from(s[0] + 2.0 * s[1] + s[2]) / 4.0 / (tile * tile) as f64;
            }
        }
        out
    }
}

/// Means and standard errors a tile: of `frames` independent frames
/// (`batch` 1), or of the means of batches of `batch` frames.
fn estimate(run: &mut Run, frames: usize, batch: usize) -> Vec<[(f64, f64); 2]> {
    let batches = frames / batch;
    let mut means: Vec<Vec<[f64; 2]>> = Vec::with_capacity(batches);
    for _ in 0..batches {
        let mut sum: Vec<[f64; 2]> = Vec::new();
        for _ in 0..batch {
            let t = run.tiles();
            sum.resize(t.len(), [0.0; 2]);
            for (s, v) in sum.iter_mut().zip(t) {
                s[0] += v[0] / batch as f64;
                s[1] += v[1] / batch as f64;
            }
        }
        means.push(sum);
    }
    let n = means.len() as f64;
    (0..means[0].len())
        .map(|t| {
            [0, 1].map(|k| {
                let mean = means.iter().map(|m| m[t][k]).sum::<f64>() / n;
                let var = means.iter().map(|m| (m[t][k] - mean).powi(2)).sum::<f64>() / (n - 1.0);
                (mean, (var / n).sqrt())
            })
        })
        .collect()
}

/// An estimate against the reference one, a tile and a signal: within
/// five standard errors of their difference, plus the half floats' rounding
/// of the signal (2^-11 of the value).
fn check(what: &str, measured: &[[(f64, f64); 2]], reference: &[[(f64, f64); 2]]) {
    let mut lit = 0;
    for (t, (r, p)) in measured.iter().zip(reference).enumerate() {
        for k in 0..2 {
            let ((a, sa), (b, sb)) = (r[k], p[k]);
            let bound = 5.0 * (sa * sa + sb * sb).sqrt() + 4.9e-4 * b.abs();
            eprintln!(
                "{what} tile {t} {}: {a:.5} +- {sa:.5}, reference {b:.5} +- {sb:.5}",
                ["diffuse", "specular"][k]
            );
            assert!(
                (a - b).abs() <= bound,
                "{what} tile {t} signal {k}: {a} against {b} (bound {bound})"
            );
            lit += usize::from(b > 0.0);
        }
    }
    assert!(
        lit > measured.len(),
        "{what}: too little of the image is lit to test"
    );
}

/// Frames of the plain estimate, and of the reused one in batches: a kept
/// sample lives at most the M cap's 8 frames (a new one replaces it with odds
/// 1 in M + 1 a frame) and spatial reuse spreads it a few texels a frame, so
/// batches of 64 frames are many times longer than any frame's correlation.
const PLAIN_FRAMES: usize = 256;
const BATCH: usize = 64;
const REUSED_FRAMES: usize = 16 * BATCH;

#[test]
fn the_reused_estimate_is_the_plain_one() {
    let Some(mut plain) = Run::new(false, lit_room) else {
        return;
    };
    plain.ready();
    let reference = estimate(&mut plain, PLAIN_FRAMES, 1);
    drop(plain);
    let mut reused = Run::new(true, lit_room).unwrap();
    reused.ready();
    // The history full (M at its cap) before measuring.
    for _ in 0..BATCH {
        reused.frame();
    }
    let measured = estimate(&mut reused, REUSED_FRAMES, BATCH);
    check("still scene", &measured, &reference);
}

/// A mesh's light is its triangles' light, however they are grouped: a tile
/// chooses one triangle of the mesh for all its texels
/// (`light_evaluate_part`), and where each triangle is a mesh of its own the
/// lights' tree chooses it instead.
#[test]
fn a_mesh_lights_as_its_triangles_do_apart() {
    let lit = |apart: bool| {
        move |world: &mut pulsar_scenedb::World| {
            room(world);
            // One stands on the floor beside the occluder, where a tile holds
            // texels of its near face, its foot and the floor; one hangs over
            // the floor, seen from below by all of it.
            for (centre, half) in [
                (Vec3::new(1.0, 0.45, -0.6), Vec3::new(0.15, 0.4, 0.5)),
                (Vec3::new(-1.4, 1.2, 0.9), Vec3::new(0.6, 0.05, 0.2)),
            ] {
                let (vertices, indices) = box_mesh(half);
                let material = grey(0.5, 0.5, 5.0);
                if apart {
                    for t in indices.chunks(3) {
                        let own = t.iter().map(|i| vertices[*i as usize]).collect();
                        spawn_mesh(world, centre, half.length(), own, vec![0, 1, 2], material);
                    }
                } else {
                    spawn_mesh(world, centre, half.length(), vertices, indices, material);
                }
            }
        }
    };
    let measured = [false, true].map(|apart| {
        let mut run = Run::new(false, lit(apart))?;
        run.ready();
        Some(estimate(&mut run, PLAIN_FRAMES, 1))
    });
    let [Some(whole), Some(apart)] = measured else {
        return;
    };
    check("triangles apart", &whole, &apart);
}

/// The texels' confidences (the specular signal's: the diffuse one tells its
/// light's change).
fn confidences(signals: &[Vec<f32>; 4]) -> Vec<f32> {
    signals[3].chunks(4).map(|t| t[3]).collect()
}

/// The light arriving at the texels (diffuse Y) and its change since the last
/// frame, each summed over them.
fn arriving_and_change(signals: &[Vec<f32>; 4]) -> (f64, f64) {
    let sum = |signal: &Vec<f32>, at: usize| signal.chunks(4).map(|t| f64::from(t[at])).sum();
    (sum(&signals[0], 0), sum(&signals[1], 3))
}

/// The reservoirs tell by how much the light changed (`Signal::change`): not
/// at all while it stays, by what is new when it grows, dims or moves away, and
/// all of it when it goes out.
#[test]
fn the_change_of_the_light_is_told() {
    let at = Vec3::new(1.2, 2.0, 0.8);
    let mut entity = None;
    let Some(mut run) = Run::new(true, |world| {
        room(world);
        entity = Some(light(world, rect_light(at, 20.0)));
    }) else {
        return;
    };
    run.ready();
    // The room's light, a mean over the frames it stands still in, and the
    // most those frames told it changed by.
    let settle = |run: &mut Run| {
        for _ in 0..BATCH {
            run.frame();
        }
        let (mut sum, mut told) = (0.0, 0.0f64);
        for _ in 0..BATCH {
            run.frame();
            let (light, change) = arriving_and_change(&run.signals().unwrap());
            sum += light;
            told = told.max(change.abs());
        }
        (sum / BATCH as f64, told)
    };
    // One frame's reservoirs know the room's light to a few percent, and what
    // they tell of a change is as good.
    const NOISE: f64 = 0.03;
    let (mut before, still) = settle(&mut run);
    assert_eq!(still, 0.0, "a light that stays changes by nothing");
    for (what, to, intensity) in [
        ("grows", at, 24.0),
        ("dims", at, 15.0),
        ("moves", at + Vec3::new(-0.2, 0.1, 0.2), 15.0),
        ("goes out", at, 0.0),
    ] {
        run.scene.world.insert(
            entity.unwrap(),
            LightComponent::from(LightRow::from(rect_light(to, intensity))),
        );
        run.frame();
        let (_, change) = arriving_and_change(&run.signals().unwrap());
        let after = if intensity > 0.0 {
            settle(&mut run).0
        } else {
            0.0
        };
        eprintln!("a light that {what}: {before:.2} to {after:.2}, told {change:.2}");
        assert!(
            (change - (after - before)).abs() < NOISE * before,
            "{what}: {before} to {after}, told {change}"
        );
        before = after;
    }
}

#[test]
fn a_light_switched_off_leaves_no_light() {
    let mut entity = None;
    let Some(mut run) = Run::new(true, |world| {
        room(world);
        entity = Some(light(world, rect_light(Vec3::new(1.2, 2.0, 0.8), 20.0)));
    }) else {
        return;
    };
    run.ready();
    for _ in 0..BATCH {
        run.frame();
    }
    // The texels whose reservoir keeps a sample of the light.
    let before: Vec<bool> = run.reservoirs().chunks(9).map(|r| r[0] != 0).collect();
    let kept = before.iter().filter(|k| **k).count();
    assert!(kept > 1000, "{kept} reservoirs name the light");
    run.scene.world.insert(
        entity.unwrap(),
        LightComponent::from(LightRow::from(rect_light(Vec3::new(1.2, 2.0, 0.8), 0.0))),
    );
    run.frame();
    let after = confidences(&run.signals().unwrap());
    // The frame it happens, each of them reads its light gone.
    let dropped = before
        .iter()
        .zip(&after)
        .filter(|(was, c)| **was && **c == 0.0)
        .count();
    eprintln!("{dropped} of {kept} reservoirs read their light gone");
    assert_eq!(dropped, kept);
    // After the history's length (the M cap), no light at all (DirectPass may
    // also go dormant and drop its signal buffers once live local lights reach 0).
    for _ in 0..20 {
        run.frame();
    }
    if let Some([d0, _, s0, _]) = run.signals() {
        assert!(d0.chunks(4).all(|t| t[0] == 0.0), "diffuse light left");
        assert!(
            s0.chunks(4).all(|t| t[..3].iter().all(|v| *v == 0.0)),
            "specular light left"
        );
    }
}

fn directional_sun(dir: Vec3, intensity: f32, angular_radius: f32) -> GpuLight {
    let d = dir.normalize();
    GpuLight {
        direction_outer: [d.x, d.y, d.z, 0.0],
        color_intensity: [1.0, 0.95, 0.9, intensity],
        shadow_index: u32::MAX,
        light_type: 0,
        shape: [0.0, angular_radius, 0.0, 0.0],
        ..Default::default()
    }
}

#[test]
fn infinite_lights_order_brightest_first_and_write_disc_visibility_array() {
    let dim_dir = Vec3::new(0.4, -1.0, 0.1).normalize();
    let bright_dir = Vec3::new(-0.35, -1.0, 0.15).normalize();
    let mut ids_ref = [0u32; 2];
    let Some(mut run) = Run::new(true, |world| {
        room(world);
        // `light(...)` writes into SceneDB's `Light` column at `entity.index()`.
        // Row A (dimmer) vs Row B (brighter) -> layer 0 must be brighter.
        ids_ref[0] = light(world, directional_sun(dim_dir, 5.0, 0.02)).index();
        ids_ref[1] = light(world, directional_sun(bright_dir, 25.0, 0.01)).index();
    }) else {
        return;
    };
    let start = Instant::now();
    let mut frames = 0u32;
    let (ids, layers) = loop {
        assert!(
            start.elapsed() < GUARD,
            "the direct infinite pass never wrote directional visibility"
        );
        run.frame();
        frames += 1;
        if let Some((ids, layers)) = run.directional_visibility() {
            let lit0 = layers
                .first()
                .map_or(0, |l| l.chunks(4).filter(|t| t[0] > 0.9).count());
            let shadowed0 = layers
                .first()
                .map_or(0, |l| l.chunks(4).filter(|t| t[0] < 0.2).count());
            eprintln!(
                "infinite_lights frame={frames} ids0={} layers={} lit0={lit0} shadowed0={shadowed0}",
                ids[0],
                layers.len()
            );
            if ids[0] == 2 && layers.len() == 2 && lit0 > 100 && shadowed0 > 10 {
                break (ids, layers);
            }
        }
    };
    assert_eq!(ids[0], 2);
    // Brightest sun (`ids_ref[1]`) is layer 0, dimmer sun (`ids_ref[0]`) is layer 1.
    assert_eq!(ids[4] & 0x0fff_ffff, ids_ref[1]);
    assert_eq!(ids[5] & 0x0fff_ffff, ids_ref[0]);
    // Each holds a term, the brightest sun's with and without an occluder.
    let lit0 = layers[0].chunks(4).filter(|t| t[0] > 0.9).count();
    let shadowed0 = layers[0].chunks(4).filter(|t| t[0] < 0.2).count();
    assert!(
        lit0 > 100 && shadowed0 > 10,
        "layer 0 lit={lit0} shadowed={shadowed0}"
    );
    for (k, layer) in layers.iter().enumerate() {
        assert!(
            layer.chunks(4).all(|t| t[3] == 1.0),
            "layer {k} holds no term somewhere"
        );
    }
}

#[test]
fn a_moved_light_s_reservoirs_follow_it() {
    let at = Vec3::new(1.2, 2.0, 0.8);
    let moved = at + Vec3::new(-0.6, 0.2, 0.5);
    let fill = |to: Vec3| {
        move |world: &mut pulsar_scenedb::World| {
            room(world);
            light(world, rect_light(to, 20.0));
        }
    };
    let Some(mut plain) = Run::new(false, fill(moved)) else {
        return;
    };
    plain.ready();
    let reference = estimate(&mut plain, PLAIN_FRAMES, 1);
    drop(plain);
    let mut entity = None;
    let mut run = Run::new(true, |world| {
        room(world);
        entity = Some(light(world, rect_light(at, 20.0)));
    })
    .unwrap();
    run.ready();
    for _ in 0..BATCH {
        run.frame();
    }
    run.scene.world.insert(
        entity.unwrap(),
        LightComponent::from(LightRow::from(rect_light(moved, 20.0))),
    );
    run.frame();
    // The frame after the move: the reservoirs that name a light keep more
    // than this frame's sample's worth (their history followed the light).
    let words = run.reservoirs();
    let (mut named, mut kept) = (0, 0);
    for r in words.chunks(9) {
        if r[0] != 0 {
            named += 1;
            kept += usize::from(f32::from((r[4] & 0xffff) as u16) / 16.0 > 1.0);
        }
    }
    eprintln!("{kept} of {named} reservoirs kept history across the move");
    assert!(named > 1000 && kept * 2 > named, "{kept} of {named}");
    for _ in 0..BATCH {
        run.frame();
    }
    let measured = estimate(&mut run, REUSED_FRAMES, BATCH);
    check("moved light", &measured, &reference);
}

fn read_rgba8(device: &wgpu::Device, queue: &wgpu::Queue, texture: &wgpu::Texture) -> Vec<[u8; 4]> {
    let (width, height) = (texture.width(), texture.height());
    let row = (width * 4).div_ceil(256) * 256;
    let staging = device.create_buffer(&wgpu::BufferDescriptor {
        label: None,
        size: u64::from(row * height),
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    let mut encoder = device.create_command_encoder(&Default::default());
    encoder.copy_texture_to_buffer(
        texture.as_image_copy(),
        wgpu::TexelCopyBufferInfo {
            buffer: &staging,
            layout: wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(row),
                rows_per_image: Some(height),
            },
        },
        wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        },
    );
    queue.submit([encoder.finish()]);
    staging
        .slice(..)
        .map_async(wgpu::MapMode::Read, |r| r.unwrap());
    device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
    let bytes = staging.slice(..).get_mapped_range().unwrap().to_vec();
    let mut out = Vec::with_capacity((width * height) as usize);
    for y in 0..height {
        let line = &bytes[(y * row) as usize..];
        for x in 0..width {
            let at = (x * 4) as usize;
            out.push([line[at], line[at + 1], line[at + 2], line[at + 3]]);
        }
    }
    out
}

#[test]
fn deferred_composite_combines_direct_and_respects_view_gating() {
    let sun_dir = Vec3::new(-0.35, -1.0, 0.15).normalize();
    let primary_cfg = RendererConfig::new(SIZE, SIZE, wgpu::TextureFormat::Rgba8Unorm)
        .with_feature(DirectSettings {
            enabled: true,
            ..resampled_settings()
        });
    let Some(mut run) = Run::with_config(primary_cfg, |world| {
        lit_room(world);
        light(world, directional_sun(sun_dir, 6.0, 0.01));
    }) else {
        return;
    };
    run.frame();
    assert!(
        run.shade().is_some(),
        "primary view must build DirectPass (pipeline_status={:?})",
        run.renderer.pipeline_status()
    );
    assert!(
        run.infinite().is_some(),
        "primary view must build DirectInfinitePass"
    );
    run.ready();
    for _ in 0..16 {
        run.frame();
    }
    let pixels = read_rgba8(&run.device, &run.queue, &run.target_tex);
    let bright = pixels
        .iter()
        .filter(|p| p[0] > 40 || p[1] > 40 || p[2] > 40)
        .count();
    let mean_luma = mean_luma(pixels.iter());
    assert!(
        bright > 200 && mean_luma > 10.0,
        "composite rendered too dark: bright={bright}, mean_luma={mean_luma:.2}"
    );
    drop(run);

    // Capture view: DirectLightFeature must build neither DirectPass nor DirectInfinitePass.
    let capture_cfg = RendererConfig::new(SIZE, SIZE, wgpu::TextureFormat::Rgba8Unorm)
        .with_feature(DirectSettings {
            enabled: true,
            ..resampled_settings()
        })
        .with_feature(helio_frame_api::view::ViewDescription {
            kind: helio_frame_api::view::ViewKind::Capture,
            ..helio_frame_api::view::ViewDescription::PRIMARY
        });
    let mut capture = Run::with_config(capture_cfg, |world| {
        lit_room(world);
        light(world, directional_sun(sun_dir, 6.0, 0.01));
    })
    .unwrap();
    capture.frame();
    assert!(
        capture.shade().is_none(),
        "capture view must not build DirectPass"
    );
    assert!(
        capture.infinite().is_none(),
        "capture view must not build DirectInfinitePass"
    );
}

/// The mean luma (0 to 255) of `pixels`.
fn mean_luma<'a>(pixels: impl Iterator<Item = &'a [u8; 4]>) -> f64 {
    let (sum, count) = pixels.fold((0.0, 0u32), |(sum, count), p| {
        let luma = (f64::from(p[0]) + 2.0 * f64::from(p[1]) + f64::from(p[2])) / 4.0;
        (sum + luma, count + 1)
    });
    sum / f64::from(count.max(1))
}

/// The image once the room is drawn with its sun traced (the passes' pipelines
/// build meanwhile: until the meshes' is there the visibility is written over
/// an empty image) and the denoiser has settled.
fn sunlit_image(run: &mut Run) -> Vec<[u8; 4]> {
    let start = Instant::now();
    // A material is drawn as the plain one until its own shader is compiled.
    while helio_core::compile::in_flight() > 0
        || run.directional_visibility().is_none()
        || mean_luma(read_rgba8(&run.device, &run.queue, &run.target_tex).iter()) == 0.0
    {
        assert!(
            start.elapsed() < GUARD,
            "the room was never drawn with its sun traced"
        );
        run.frame();
    }
    for _ in 0..32 {
        run.frame();
    }
    read_rgba8(&run.device, &run.queue, &run.target_tex)
}

/// The sun is lit once whichever way the direct light is evaluated: the
/// closed form adds the traced suns in a draw of their own, and its light
/// loop must leave them out.
#[test]
fn the_closed_form_lights_the_sun_as_the_resampled_composite_does() {
    let sun_dir = Vec3::new(-0.35, -1.0, 0.15).normalize();
    let image = |quality| -> Option<Vec<[u8; 4]>> {
        let config = RendererConfig::new(SIZE, SIZE, wgpu::TextureFormat::Rgba8Unorm).with_feature(
            DirectSettings {
                enabled: true,
                quality,
                ..resampled_settings()
            },
        );
        let mut run = Run::with_config(config, |world| {
            room(world);
            light(world, directional_sun(sun_dir, 2.0, 0.01));
        })?;
        Some(sunlit_image(&mut run))
    };
    let Some(resampled) = image(helio_light_api::DirectQuality::Resampled) else {
        return;
    };
    let analytic = image(helio_light_api::DirectQuality::Analytic).unwrap();
    let (resampled, analytic) = (mean_luma(resampled.iter()), mean_luma(analytic.iter()));
    eprintln!("sunlit room: resampled {resampled:.1}, closed form {analytic:.1}");
    assert!(
        resampled > 20.0 && resampled < 200.0,
        "the room's exposure tells nothing: {resampled:.1}"
    );
    assert!(
        (analytic / resampled - 1.0).abs() < 0.03,
        "closed form {analytic:.1} against resampled {resampled:.1}"
    );
}

/// A kind that draws no shadow map (terrain) and answers rays without ray
/// queries: of every occlusion ray that starts at x < 0 it lets `through` pass,
/// per channel.
struct SoftwareTracedKind {
    through: [f32; 3],
}

const OPAQUE_KIND: SoftwareTracedKind = SoftwareTracedKind { through: [0.0; 3] };

const SOFTWARE_TRACER_WGSL: &str = "
//!use frame_ray_stream
@group(0) @binding(0) var<storage, read> header: RayStreamHeader;
@group(0) @binding(1) var<storage, read> rays: array<SceneRay>;
@group(0) @binding(2) var<storage, read_write> hits: array<SceneHit>;
@compute @workgroup_size(64)
fn cover_the_left_half(@builtin(global_invocation_id) id: vec3<u32>) {
    let row = ray_stream_row(id);
    if row >= header.count || rays[row].t_max <= 0.0 || rays[row].origin.x >= 0.0 { return; }
    hits[row] = scene_occlusion_at(hits[row], THROUGH, 5.0);
}
";

impl helio_feature_api::Feature for SoftwareTracedKind {
    fn id(&self) -> &'static str {
        "test.software_traced_kind"
    }

    fn register(&self, registrar: &mut helio_feature_api::FeatureRegistrar<'_>) {
        let through = self.through;
        registrar.ray_tracer(Tracer {
            name: "software_traced_kind",
            supported: Arc::new(|_| true),
            trace: Arc::new(move |build, stream, _| {
                if stream.class == RayClass::Occlusion {
                    let pass = SoftwareTracerPass::new(build.env.device, *stream, through);
                    build.graph.add_pass(Box::new(pass));
                }
                Ok(())
            }),
            surface: Arc::new(|_, _, _| Ok(())),
            way: helio_frame_api::rays::stream::no_way(),
        });
    }
}

struct SoftwareTracerPass {
    decls: Vec<PortDecl>,
    ports: StreamPorts,
    layout: wgpu::BindGroupLayout,
    pipeline: helio_core::shader::DeferredCompute,
}

impl SoftwareTracerPass {
    fn new(device: &wgpu::Device, stream: Stream, through: [f32; 3]) -> Self {
        let [r, g, b] = through;
        let source =
            format!("{SOFTWARE_TRACER_WGSL}const THROUGH = vec3<f32>({r:?}, {g:?}, {b:?});\n");
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("Software tracer"),
            entries: &[0, 1, 2].map(|binding| wgpu::BindGroupLayoutEntry {
                binding,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage {
                        read_only: binding < 2,
                    },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            }),
        });
        let module = helio_core::shader::module_with(
            device,
            "Software tracer",
            source.as_str(),
            &[helio_frame_api::rays::stream::SNIPPET],
        );
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("Software tracer"),
            bind_group_layouts: &[Some(&layout)],
            immediate_size: 0,
        });
        let pipeline = helio_core::shader::create_compute_pipeline_deferred(
            device,
            wgpu::ComputePipelineDescriptor {
                label: Some("Software tracer"),
                layout: Some(&pipeline_layout),
                module: &module,
                entry_point: Some("cover_the_left_half"),
                compilation_options: Default::default(),
                cache: None,
            },
        );
        let mut io = Io::default();
        let ports = stream.declare_tracer(&mut io);
        Self {
            decls: io.into_ports(),
            ports,
            layout,
            pipeline,
        }
    }
}

impl helio_core::RenderPass for SoftwareTracerPass {
    fn name(&self) -> &'static str {
        "SoftwareTracer"
    }

    fn ports(&self) -> &[PortDecl] {
        &self.decls
    }

    fn execute(&mut self, ctx: &mut helio_core::PassContext) -> helio_core::Result<()> {
        let header = ctx.buffer(self.ports.header);
        let rays = ctx.buffer(self.ports.rays);
        let hits = ctx.buffer(self.ports.hits);
        let group = ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("Software tracer"),
            layout: &self.layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: header.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: rays.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: hits.as_entire_binding(),
                },
            ],
        });
        let mut cmds = ctx.graphics_cmds();
        let mut pass = cmds.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("Software tracer"),
            timestamp_writes: None,
        });
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, &group, &[]);
        pass.dispatch_workgroups_indirect(&header, 0);
        Ok(())
    }
}

/// Without ray queries, a kind that is in no shadow map still shadows the
/// sun through its own tracer, the local lights still light the picture (in
/// closed form: no resampled pass builds), and a scene whose casters are all
/// in the shadow atlas traces nothing.
#[test]
fn without_ray_queries_a_software_traced_kind_shadows_the_sun() {
    let sun_dir = Vec3::new(-0.35, -1.0, 0.15).normalize();
    let new = |extra: &helio_feature_api::FeatureSet, lamp: bool| {
        let config = RendererConfig::new(SIZE, SIZE, wgpu::TextureFormat::Rgba8Unorm)
            .with_hardware_ray_queries(false);
        Run::with_features(config, extra, |world| {
            room(world);
            light(world, directional_sun(sun_dir, 2.0, 0.01));
            if lamp {
                light(world, rect_light(Vec3::new(-1.5, 2.0, 1.0), 20.0));
            }
        })
    };
    let traced = helio_feature_api::FeatureSet::new().with(OPAQUE_KIND);
    // The floor beside the box, left and right of x = 0: the image's columns
    // away from its middle.
    let halves = |pixels: &[[u8; 4]]| {
        let side = |columns: std::ops::Range<usize>| {
            mean_luma(
                pixels
                    .iter()
                    .enumerate()
                    .filter(|(i, _)| columns.contains(&(i % SIZE as usize)))
                    .map(|(_, p)| p),
            )
        };
        (side(8..24), side(40..56))
    };
    let Some(mut run) = new(&traced, false) else {
        return;
    };
    let (left, right) = halves(&sunlit_image(&mut run));
    assert!(
        run.shade().is_none(),
        "the lights are resampled without ray queries"
    );
    drop(run);
    let (left_lamp, _) = halves(&sunlit_image(&mut new(&traced, true).unwrap()));
    eprintln!("software traced: left {left:.1}, right {right:.1}, left with a lamp {left_lamp:.1}");
    assert!(
        left < 0.6 * right,
        "the kind's shadow is not in the picture: left={left:.1} right={right:.1}"
    );
    assert!(
        left_lamp > 1.3 * left,
        "the lamp is not in the picture: {left_lamp:.1} against {left:.1}"
    );
    let mut plain = new(&helio_feature_api::FeatureSet::new(), false).unwrap();
    plain.frame();
    assert!(
        plain.infinite().is_none(),
        "the atlas's casters are traced as well"
    );
}

/// The sun through coloured glass lights what is behind it in the glass's
/// colour: the visibility keeps it through the filter, and the picture shows
/// it. (A scalar visibility made it grey, of the glass's luminance.)
#[test]
fn the_sun_through_coloured_glass_keeps_its_colour() {
    const GLASS: [f32; 3] = [0.8, 0.2, 0.05];
    let glass = SoftwareTracedKind { through: GLASS };
    let config = RendererConfig::new(SIZE, SIZE, wgpu::TextureFormat::Rgba8Unorm)
        .with_hardware_ray_queries(false);
    let kinds = helio_feature_api::FeatureSet::new().with(glass);
    let Some(mut run) = Run::with_features(config, &kinds, |world| {
        room(world);
        let toward = Vec3::new(-0.35, -1.0, 0.15).normalize();
        light(world, directional_sun(toward, 2.0, 0.01));
    }) else {
        return;
    };
    let picture = sunlit_image(&mut run);
    let (_, layers) = run.directional_visibility().expect("the sun is traced");
    let side = (layers[0].len() / 4).isqrt();
    // The floor left of the glass's edge and clear of the box.
    let behind: Vec<&[f32]> = layers[0]
        .chunks(4)
        .enumerate()
        .filter(|(i, _)| i / side >= side * 3 / 4 && (side / 8..side * 3 / 8).contains(&(i % side)))
        .map(|(_, t)| t)
        .collect();
    let mean = [0, 1, 2].map(|c| behind.iter().map(|t| t[c]).sum::<f32>() / behind.len() as f32);
    let shown = [0, 1, 2].map(|c| {
        let texels = picture.iter().enumerate();
        texels
            .filter(|(i, _)| {
                let side = SIZE as usize;
                let (x, y) = (i % side, i / side);
                y >= side * 3 / 4 && (side / 8..side * 3 / 8).contains(&x)
            })
            .map(|(_, p)| u32::from(p[c]))
            .sum::<u32>()
    });
    eprintln!("behind the glass: visibility {mean:.3?}, picture {shown:?}");
    for c in 0..3 {
        assert!(
            (mean[c] - GLASS[c]).abs() < 0.01,
            "the glass lets {GLASS:?} through, the sun's visibility holds {mean:?}"
        );
    }
    assert!(
        shown[0] > 2 * shown[1] && shown[1] > shown[2],
        "the floor behind red glass is not red: {shown:?}"
    );
}

/// With the sun in its shadow maps, on a device with ray queries, the direct
/// pass's own visibility holds the maps' shadow: of a box no acceleration
/// structure was built for, so nothing but the maps can know of it. A kind
/// that draws no shadow map (it stops every ray left of x = 0) still shadows.
#[test]
fn the_sun_in_shadow_maps_is_shadowed_by_the_maps_and_by_what_draws_none() {
    let config = RendererConfig::new(SIZE, SIZE, wgpu::TextureFormat::Rgba8Unorm)
        .with_hardware_ray_queries(true)
        .with_feature(helio_light_api::ShadowSettings {
            sun_mode: helio_light_api::SunMode::Maps,
            ..Default::default()
        });
    let traced = helio_feature_api::FeatureSet::new().with(OPAQUE_KIND);
    let Some(mut run) = Run::with_features(config, &traced, |world| {
        room(world);
        // The box's shadow falls to the right.
        let mut sun = directional_sun(Vec3::new(0.8, -1.0, 0.15), 6.0, 0.01);
        sun.shadow_index = 0;
        light(world, sun);
    }) else {
        return;
    };
    run.rays_held = true;
    let start = Instant::now();
    loop {
        run.frame();
        let Some((_, layers)) = run.directional_visibility() else {
            assert!(start.elapsed() < GUARD, "no visibility was written");
            continue;
        };
        // The layer is square, of the internal resolution (the upscaler's);
        // its top quarter is the sky and the floor's far end.
        let side = (layers[0].len() / 4).isqrt();
        let count = |columns: std::ops::Range<usize>, keep: fn(f32) -> bool| {
            let texels = layers[0].chunks(4).enumerate();
            texels
                .filter(|(i, t)| {
                    i / side >= side / 4 && columns.contains(&(i % side)) && keep(t[0])
                })
                .count()
        };
        let half = side / 2;
        let left_lit = count(0..half - 2, |v| v > 0.5);
        let right_dark = count(half + 2..2 * half, |v| v < 0.2);
        let right_lit = count(half + 2..2 * half, |v| v > 0.9);
        // Of a half's floor: the kind's shadow covers the left, and the
        // box's a part of the right.
        let texels = half * side * 3 / 4;
        if right_dark * 64 > texels && right_lit * 4 > texels && left_lit * 20 < texels {
            break;
        }
        assert!(
            start.elapsed() < GUARD,
            "left lit {left_lit}, right dark {right_dark}, right lit {right_lit}"
        );
    }
}

/// The closed form marches a traced sun's contact shadow, the only shadow of
/// what no ray tests (grass; here a box the ray structures do not hold), and
/// the light's switch turns it off. Where the closed form stands in for the
/// resampled tier (no ray queries) it marches none, as that tier. A surface
/// that lets light through takes none either: the march shadows a leaf with
/// itself, which its rays pass.
#[test]
fn the_chosen_closed_form_marches_a_traced_sun_s_contact_shadow() {
    let traced = helio_feature_api::FeatureSet::new().with(OPAQUE_KIND);
    // The texels the light's contact shadow darkens and brightens.
    let changed = |chosen: bool, leaf: bool| -> Option<(u32, u32)> {
        let image = |contact: bool| -> Option<Vec<[u8; 4]>> {
            let config = RendererConfig::new(SIZE, SIZE, wgpu::TextureFormat::Rgba8Unorm)
                .with_hardware_ray_queries(chosen)
                .with_feature(helio_mats::MaterialTemplates::default())
                .with_feature(DirectSettings {
                    enabled: true,
                    quality: if chosen {
                        helio_light_api::DirectQuality::Analytic
                    } else {
                        helio_light_api::DirectQuality::Resampled
                    },
                    ..resampled_settings()
                });
            let mut run = Run::with_features(config, &traced, |world| {
                if leaf {
                    let half = Vec3::new(5.0, 0.25, 5.0);
                    let (vertices, indices) = box_mesh(half);
                    let centre = Vec3::new(0.0, -0.25, 0.0);
                    let material = grey(0.4, 0.4, 0.0).foliage(1.0);
                    spawn_mesh(world, centre, half.length(), vertices, indices, material);
                } else {
                    floor(world);
                }
                let mut sun = directional_sun(Vec3::new(-0.35, -1.0, 0.15), 2.0, 0.01);
                sun.set_shadow_policy(1.0, 1024, true, true, contact);
                light(world, sun);
            })?;
            sunlit_image(&mut run);
            run.rays_held = true;
            occluder(&mut run.scene.world);
            Some(sunlit_image(&mut run))
        };
        let (with, without) = (image(true)?, image(false)?);
        let luma = |p: &[u8; 4]| mean_luma(std::iter::once(p));
        let mut count = (0, 0);
        for (a, b) in with.iter().zip(&without) {
            count.0 += u32::from(luma(a) < 0.7 * luma(b));
            count.1 += u32::from(luma(b) < 0.7 * luma(a));
        }
        Some(count)
    };
    if let Some((darker, brighter)) = changed(true, false) {
        eprintln!("contact shadow: {darker} texels darker, {brighter} brighter");
        assert!(
            darker >= 8 && brighter == 0,
            "the contact shadow is not in the picture: {darker} darker, {brighter} brighter"
        );
    }
    if let Some(count) = changed(true, true) {
        assert_eq!(count, (0, 0), "a leaf takes the sun's contact shadow");
    }
    if let Some(count) = changed(false, false) {
        assert_eq!(
            count,
            (0, 0),
            "the stand-in closed form marches contact shadows"
        );
    }
}

/// The closed-form setting reads the sun rays it traces: a sun with no shadow
/// map is shadowed by a slab over the room (out of the camera's sight).
#[test]
fn the_closed_form_setting_shadows_a_sun_without_a_shadow_map() {
    let sun_dir = Vec3::new(-0.35, -1.0, 0.15).normalize();
    let luma = |covered: bool| -> Option<f64> {
        let config = RendererConfig::new(SIZE, SIZE, wgpu::TextureFormat::Rgba8Unorm).with_feature(
            DirectSettings {
                enabled: true,
                quality: helio_light_api::DirectQuality::Analytic,
                ..resampled_settings()
            },
        );
        let mut run = Run::with_config(config, |world| {
            room(world);
            if covered {
                spawn_box(
                    world,
                    Vec3::new(0.0, 8.0, 0.0),
                    Vec3::new(12.0, 0.1, 12.0),
                    0.7,
                    0.4,
                    0.0,
                );
            }
            light(world, directional_sun(sun_dir, 6.0, 0.01));
        })?;
        Some(mean_luma(sunlit_image(&mut run).iter()))
    };
    let (Some(open), Some(covered)) = (luma(false), luma(true)) else {
        return;
    };
    assert!(
        covered < 0.85 * open,
        "the slab casts no shadow: covered={covered:.1} open={open:.1}"
    );
}

/// Unbiasedness of screen-tile presampling against exact brute-force summation
/// over every light, on a scene where a single 16x16 tile contains strictly
/// opposing normals (`+X` and `-X` faces lit by mutually-backfacing lights)
/// AND an 11x depth discontinuity (`z = 2.5 m` foreground vs `z = 28 m` far
/// wall with range-limited far lights), plus a 0-light check.
#[test]
fn tile_presampling_matches_brute_force_across_opposing_normals_and_depth_discontinuity() {
    // At SIZE = 64 with default TSR 0.75x internal resolution, traced size is 48x48,
    // which divides cleanly into 6x6 presampling tiles of 8x8 (`DIRECT_TILE_SIDE`).
    // Aiming slightly off-origin places world (0, 0, 5.5) at pixel ~(21, 21), dead
    // center of 8x8 tile (2, 2), so the +X face, -X face, and far wall gap all land
    // inside the exact same 8x8 presampling tile.
    let cam = Camera::perspective_look_at(
        Vec3::new(0.0, 0.0, 8.0),
        Vec3::new(0.55, -0.75, 0.0),
        Vec3::Y,
        std::f32::consts::FRAC_PI_3,
        1.0,
        0.1,
        100.0,
    );
    let lights_spec: Vec<GpuLight> = vec![
        // Lit exclusively from +X side (in front of left +X face, behind right -X face).
        GpuLight {
            position_range: [0.8, 0.14, 5.5, 4.0],
            color_intensity: [1.0, 0.7, 0.5, 18.0],
            shadow_index: u32::MAX,
            light_type: 1,
            ..Default::default()
        },
        // Lit exclusively from -X side (in front of right -X face, behind left +X face).
        GpuLight {
            position_range: [-0.8, -0.14, 5.5, 4.0],
            color_intensity: [0.5, 0.9, 1.0, 18.0],
            shadow_index: u32::MAX,
            light_type: 1,
            ..Default::default()
        },
        // Far background wall lights (out of range of foreground z=5.5 faces).
        GpuLight {
            position_range: [0.0, 2.0, -18.0, 14.0],
            color_intensity: [0.8, 1.0, 0.7, 80.0],
            shadow_index: u32::MAX,
            light_type: 1,
            ..Default::default()
        },
        GpuLight {
            position_range: [3.0, -2.0, -18.0, 14.0],
            color_intensity: [1.0, 0.85, 0.95, 70.0],
            shadow_index: u32::MAX,
            light_type: 1,
            ..Default::default()
        },
        // Foreground front fill & mid-range distractors so candidates (2) < lights (9).
        GpuLight {
            position_range: [0.0, 0.0, 6.8, 4.0],
            color_intensity: [0.9, 0.9, 1.0, 8.0],
            shadow_index: u32::MAX,
            light_type: 1,
            ..Default::default()
        },
        GpuLight {
            position_range: [0.0, 4.0, -5.0, 6.0],
            color_intensity: [1.0, 1.0, 1.0, 25.0],
            shadow_index: u32::MAX,
            light_type: 1,
            ..Default::default()
        },
        GpuLight {
            position_range: [0.0, -4.0, -5.0, 6.0],
            color_intensity: [1.0, 1.0, 1.0, 25.0],
            shadow_index: u32::MAX,
            light_type: 1,
            ..Default::default()
        },
        GpuLight {
            position_range: [-5.0, 0.0, -5.0, 6.0],
            color_intensity: [1.0, 0.9, 0.8, 25.0],
            shadow_index: u32::MAX,
            light_type: 1,
            ..Default::default()
        },
        GpuLight {
            position_range: [5.0, 0.0, -5.0, 6.0],
            color_intensity: [0.8, 0.9, 1.0, 25.0],
            shadow_index: u32::MAX,
            light_type: 1,
            ..Default::default()
        },
    ];
    let mut entities = Vec::new();
    let cfg = RendererConfig::new(SIZE, SIZE, wgpu::TextureFormat::Rgba8Unorm).with_feature(
        DirectSettings {
            enabled: true,
            candidates: 2,
            reuse: false,
            block: 1,
            // The zero-light step reads the signals.
            skip_without_local_lights: false,
            ..resampled_settings()
        },
    );
    let Some(mut run) = Run::with_config(cfg, |world| {
        // Upper foreground pillar on the left (exposes +X face at x = -0.16, y in [0.04, 0.24], z in [4.8, 6.2]).
        spawn_box(
            world,
            Vec3::new(-0.28, 0.14, 5.5),
            Vec3::new(0.12, 0.10, 0.70),
            0.7,
            0.45,
            0.0,
        );
        // Lower foreground pillar on the right (exposes -X face at x = +0.14, y in [-0.24, -0.04], z in [4.8, 6.2]).
        spawn_box(
            world,
            Vec3::new(0.26, -0.14, 5.5),
            Vec3::new(0.12, 0.10, 0.70),
            0.7,
            0.45,
            0.0,
        );
        // Far background wall at z = -20 (depth ~28 m vs ~2.5 m foreground: 11x discontinuity).
        spawn_box(
            world,
            Vec3::new(0.0, 0.0, -20.5),
            Vec3::new(30.0, 30.0, 0.5),
            0.7,
            0.5,
            0.0,
        );
        for &l in &lights_spec {
            entities.push(light(world, l));
        }
    }) else {
        return;
    };

    // Wait for pipelines and first lit signal; read the actual traced side (e.g. 48).
    let start = Instant::now();
    let side = loop {
        assert!(start.elapsed() < GUARD, "direct pass never wrote signal");
        run.frame_with(&cam);
        if let Some(s) = run.signals() {
            if s[0].chunks(4).any(|t| t[0] > 0.0) {
                break ((s[0].len() / 4) as f64).sqrt() as usize;
            }
        }
    };

    // 1. Exact brute-force ground truth: enable one delta light at a time and sum
    //    exact deterministic diffuse & specular signals per actual 16x16 presampling tile.
    let tile_side = helio_pass_light_direct::TILE_SIDE as usize;
    let tiles = side.div_ceil(tile_side);
    let tile_count = tiles * tiles;
    let tile_area = |tx: usize, ty: usize| -> f64 {
        let w = (side - tx * tile_side).min(tile_side);
        let h = (side - ty * tile_side).min(tile_side);
        (w * h) as f64
    };
    let mut brute = vec![[0.0f64; 2]; tile_count];
    let mut brute_per_light_tile = vec![vec![0.0f64; tile_count]; lights_spec.len()];
    let zero_light = |mut l: GpuLight| {
        l.color_intensity[3] = 0.0;
        l
    };
    for (idx, &spec) in lights_spec.iter().enumerate() {
        for (j, &e) in entities.iter().enumerate() {
            let row = if j == idx {
                spec
            } else {
                zero_light(lights_spec[j])
            };
            run.scene
                .world
                .insert(e, LightComponent::from(LightRow::from(row)));
        }
        // Two frames so light-tree refit + signal reflect the exact single light.
        run.frame_with(&cam);
        run.frame_with(&cam);
        let [d0, _, s0, _] = run.signals().unwrap();
        for y in 0..side {
            for x in 0..side {
                let (tx, ty) = (x / tile_side, y / tile_side);
                let t = ty * tiles + tx;
                let area = tile_area(tx, ty);
                let i = (y * side + x) * 4;
                let dy = f64::from(d0[i]) / area;
                let sp = f64::from(s0[i] + 2.0 * s0[i + 1] + s0[i + 2]) / 4.0 / area;
                brute[t][0] += dy;
                brute[t][1] += sp;
                brute_per_light_tile[idx][t] += dy;
            }
        }
    }
    // Verify at least one single 16x16 tile receives nonzero contribution from ALL
    // three mutually-constrained light groups (+X light 0, -X light 1, far light 2).
    let mixed_tiles: Vec<usize> = (0..tile_count)
        .filter(|&t| {
            brute_per_light_tile[0][t] > 1e-4
                && brute_per_light_tile[1][t] > 1e-4
                && brute_per_light_tile[2][t] > 1e-4
        })
        .collect();
    assert!(
        !mixed_tiles.is_empty(),
        "test geometry must put +X light, -X light and far-wall light in the same 8x8 tile: \
         l0={:?}, l1={:?}, l2={:?}",
        brute_per_light_tile[0],
        brute_per_light_tile[1],
        brute_per_light_tile[2]
    );

    // 2. Zero-light edge case: all lights at intensity 0 must yield exact 0, no NaN.
    for (j, &e) in entities.iter().enumerate() {
        run.scene.world.insert(
            e,
            LightComponent::from(LightRow::from(zero_light(lights_spec[j]))),
        );
    }
    run.frame_with(&cam);
    run.frame_with(&cam);
    if let Some([d0, _, s0, _]) = run.signals() {
        assert!(d0.chunks(4).all(|t| t[0] == 0.0 && t[0].is_finite()));
        assert!(s0
            .chunks(4)
            .all(|t| t[..3].iter().all(|v| *v == 0.0 && v.is_finite())));
    }

    // 3. Re-enable all 9 lights and measure 256 independent tile-presampled frames.
    for (j, &e) in entities.iter().enumerate() {
        run.scene
            .world
            .insert(e, LightComponent::from(LightRow::from(lights_spec[j])));
    }
    // Wait until async readback settles and DirectPass stays active with lit
    // signals across 4 consecutive frames (guards against a stale zero readback
    // from step 2 landing mid-loop).
    let resume = Instant::now();
    let mut steady = 0u32;
    loop {
        assert!(
            resume.elapsed() < GUARD,
            "direct pass never resumed after re-enabling lights"
        );
        run.frame_with(&cam);
        if run
            .signals()
            .is_some_and(|s| s[0].chunks(4).any(|t| t[0] > 0.0))
        {
            steady += 1;
            if steady >= 4 {
                break;
            }
        } else {
            steady = 0;
        }
    }
    let frames = PLAIN_FRAMES;
    let mut samples: Vec<Vec<[f64; 2]>> = Vec::with_capacity(frames);
    for _ in 0..frames {
        run.frame_with(&cam);
        let [d0, _, s0, _] = run.signals().unwrap();
        let mut out = vec![[0.0f64; 2]; tile_count];
        for y in 0..side {
            for x in 0..side {
                let (tx, ty) = (x / tile_side, y / tile_side);
                let t = ty * tiles + tx;
                let area = tile_area(tx, ty);
                let i = (y * side + x) * 4;
                out[t][0] += f64::from(d0[i]) / area;
                out[t][1] += f64::from(s0[i] + 2.0 * s0[i + 1] + s0[i + 2]) / 4.0 / area;
            }
        }
        samples.push(out);
    }
    let n = frames as f64;
    for t in 0..tile_count {
        for k in 0..2 {
            let mean = samples.iter().map(|m| m[t][k]).sum::<f64>() / n;
            let var = samples
                .iter()
                .map(|m| (m[t][k] - mean).powi(2))
                .sum::<f64>()
                / (n - 1.0);
            let se = (var / n).sqrt();
            let truth = brute[t][k];
            let bound = 5.0 * se + 1.5e-3 * truth.abs() + 1e-4;
            eprintln!(
                "tile_presample tile {t} {}: est {mean:.5} +- {se:.5}, brute {truth:.5} (mixed={})",
                ["diffuse", "specular"][k],
                mixed_tiles.contains(&t)
            );
            assert!(
                (mean - truth).abs() <= bound,
                "tile {t} signal {k} biased: est {mean} vs brute {truth} (bound {bound}, se {se})"
            );
        }
    }
}

/// The most a tile's mean may be off, in what independent texels would leave.
const SHARED_NOISE: f64 = 1.7;

/// The noise of a tile's texels is their own. Texels that draw from one
/// presampled set are too bright or too dark together when the set holds a
/// rare bright sample or misses a lamp, which reads as square clumps of the
/// tile's size that reuse then holds: the error of a tile's mean is then
/// several times what independent texels would leave.
#[test]
fn a_tile_s_texels_do_not_share_their_noise() {
    let cfg = RendererConfig::new(SIZE, SIZE, wgpu::TextureFormat::Rgba8Unorm).with_feature(
        DirectSettings {
            enabled: true,
            reuse: false,
            block: 1,
            ..resampled_settings()
        },
    );
    // Lamps close over a floor, so a texel is lit by few of the many.
    let Some(mut run) = Run::with_config(cfg, |world| {
        floor(world);
        for x in 0..8 {
            for z in 0..8 {
                let at = Vec3::new(-4.2 + 1.2 * x as f32, 0.35, -4.2 + 1.2 * z as f32);
                light(world, sphere_light(at, 0.0, 2.0, [1.0, 1.0, 1.0]));
            }
        }
    }) else {
        return;
    };
    run.ready();
    let frames: Vec<Vec<f64>> = (0..PLAIN_FRAMES)
        .map(|_| {
            run.frame();
            let [d0, ..] = run.signals().unwrap();
            d0.chunks(4).map(|t| f64::from(t[0])).collect()
        })
        .collect();
    let texels = frames[0].len();
    let side = (texels as f64).sqrt() as usize;
    let mean: Vec<f64> = (0..texels)
        .map(|i| frames.iter().map(|f| f[i]).sum::<f64>() / frames.len() as f64)
        .collect();
    let tile = helio_pass_light_direct::TILE_SIDE as usize;
    let (mut together, mut apart) = (0.0, 0.0);
    for frame in &frames {
        let error: Vec<f64> = frame.iter().zip(&mean).map(|(v, m)| v - m).collect();
        // What the whole frame is off by is no tile's.
        let offset = error.iter().sum::<f64>() / texels as f64;
        for ty in 0..side / tile {
            for tx in 0..side / tile {
                let of_tile: Vec<f64> = (0..tile * tile)
                    .map(|k| error[(ty * tile + k / tile) * side + tx * tile + k % tile] - offset)
                    .collect();
                let n = of_tile.len() as f64;
                together += (of_tile.iter().sum::<f64>() / n).powi(2);
                apart += of_tile.iter().map(|e| e * e).sum::<f64>() / n / n;
            }
        }
    }
    let shared = together / apart;
    eprintln!("a tile's mean is off {shared:.2} times what independent texels would leave");
    assert!(apart > 0.0, "no noise to measure");
    assert!(
        shared < SHARED_NOISE,
        "a tile's texels share their noise: {shared}"
    );
}

fn read(device: &wgpu::Device, queue: &wgpu::Queue, buffer: &wgpu::Buffer) -> Vec<u32> {
    let staging = device.create_buffer(&wgpu::BufferDescriptor {
        label: None,
        size: buffer.size(),
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    let mut encoder = device.create_command_encoder(&Default::default());
    encoder.copy_buffer_to_buffer(buffer, 0, &staging, 0, buffer.size());
    queue.submit([encoder.finish()]);
    staging
        .slice(..)
        .map_async(wgpu::MapMode::Read, |r| r.unwrap());
    device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
    bytemuck::cast_slice(&staging.slice(..).get_mapped_range().unwrap()).to_vec()
}

/// An `Rgba16Float` texture's texels (layer `0`) as f32.
fn read_texture(device: &wgpu::Device, queue: &wgpu::Queue, texture: &wgpu::Texture) -> Vec<f32> {
    read_texture_layer(device, queue, texture, 0)
}

/// An `Rgba16Float` texture layer's texels as f32.
fn read_texture_layer(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    texture: &wgpu::Texture,
    layer: u32,
) -> Vec<f32> {
    let (width, height) = (texture.width(), texture.height());
    let row = (width * 8).div_ceil(256) * 256;
    let staging = device.create_buffer(&wgpu::BufferDescriptor {
        label: None,
        size: u64::from(row * height),
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    let mut encoder = device.create_command_encoder(&Default::default());
    let mut copy = texture.as_image_copy();
    copy.origin.z = layer;
    encoder.copy_texture_to_buffer(
        copy,
        wgpu::TexelCopyBufferInfo {
            buffer: &staging,
            layout: wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(row),
                rows_per_image: Some(height),
            },
        },
        wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        },
    );
    queue.submit([encoder.finish()]);
    staging
        .slice(..)
        .map_async(wgpu::MapMode::Read, |r| r.unwrap());
    device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
    let bytes = staging.slice(..).get_mapped_range().unwrap().to_vec();
    let mut out = Vec::with_capacity((width * height * 4) as usize);
    for y in 0..height {
        let line = &bytes[(y * row) as usize..];
        for x in 0..width * 4 {
            let at = (x * 2) as usize;
            out.push(half(u16::from_le_bytes([line[at], line[at + 1]])));
        }
    }
    out
}

fn half(bits: u16) -> f32 {
    let exponent = i32::from((bits >> 10) & 0x1f);
    let mantissa = f32::from(bits & 0x3ff);
    let value = match exponent {
        0 => mantissa * (-24.0f32).exp2(),
        31 => f32::INFINITY,
        e => (1.0 + mantissa / 1024.0) * ((e - 15) as f32).exp2(),
    };
    if bits & 0x8000 != 0 {
        -value
    } else {
        value
    }
}

/// A kind that lacquers what is drawn before it: a clear coat of full strength
/// and [`LACQUER_ROUGHNESS`] in the G-buffer's surface extensions.
struct Lacquer;

const LACQUER_ROUGHNESS: f32 = 0.15;

const LACQUER_WGSL: &str = "
//!use frame_surface
override ROUGHNESS: f32;
struct Extensions {
    // The flags, in the alpha (the pipeline masks the rest).
    @location(0) orm: vec4<f32>,
    @location(1) lobes: vec2<u32>,
}
@vertex
fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4<f32> {
    return vec4<f32>(f32(i & 1u) * 4.0 - 1.0, f32(i >> 1u) * 4.0 - 1.0, 0.0, 1.0);
}
@fragment
fn fs() -> Extensions {
    var coat = surface_data(vec3<f32>(0.0), vec3<f32>(0.0, 1.0, 0.0), 0.0, 0.0, vec3<f32>(0.0));
    coat.flags = SURFACE_FLAG_CLEARCOAT;
    coat.subsurface_color = vec3<f32>(1.0, 0.0, 0.0);
    coat.subsurface_radius = ROUGHNESS;
    let t = gbuffer_surface_texels(coat);
    return Extensions(t.orm, t.lobes);
}
";

/// The surface extensions the coat draws over.
#[derive(Clone, Copy)]
struct LacquerPorts {
    orm: Port<Texture>,
    lobes: Port<Texture>,
}

impl Ports for LacquerPorts {
    fn declare(io: &mut Io) -> Self {
        Self {
            orm: io.draw("orm", helio_frame_api::gbuffer::ORM),
            lobes: io.draw("lobes", helio_frame_api::gbuffer::LOBES),
        }
    }
}

impl helio_feature_api::Feature for Lacquer {
    fn id(&self) -> &'static str {
        "test.lacquer"
    }

    fn register(&self, registrar: &mut helio_feature_api::FeatureRegistrar<'_>) {
        use helio_frame_api::FrameNode;
        registrar.node(
            helio_feature_api::pass_node("lacquer", "Lacquer", "Test", "A clear coat.", |build| {
                let pass = LacquerPass::new(build.env.device);
                build.graph.add_pass(Box::new(pass));
                Ok(())
            })
            .drawer(helio_frame_api::Phase::GBuffer, 1000)
            .with_ports::<LacquerPorts>(),
        );
    }
}

struct LacquerPass {
    decls: Vec<PortDecl>,
    ports: LacquerPorts,
    pipeline: wgpu::RenderPipeline,
}

impl LacquerPass {
    fn new(device: &wgpu::Device) -> Self {
        let module = helio_core::shader::module_with(
            device,
            "Lacquer",
            LACQUER_WGSL,
            &[helio_frame_api::gbuffer::SURFACE_SNIPPET],
        );
        let targets = [
            Some(wgpu::ColorTargetState {
                format: helio_frame_api::gbuffer::ORM_FORMAT,
                blend: None,
                write_mask: wgpu::ColorWrites::ALPHA,
            }),
            Some(helio_frame_api::gbuffer::LOBES_FORMAT.into()),
        ];
        #[allow(clippy::disallowed_methods)] // a test's one-off pipeline, not a pass's
        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("Lacquer"),
            layout: None,
            vertex: wgpu::VertexState {
                module: &module,
                entry_point: Some("vs"),
                compilation_options: Default::default(),
                buffers: &[],
            },
            fragment: Some(wgpu::FragmentState {
                module: &module,
                entry_point: Some("fs"),
                compilation_options: wgpu::PipelineCompilationOptions {
                    constants: &[("ROUGHNESS", f64::from(LACQUER_ROUGHNESS))],
                    ..Default::default()
                },
                targets: &targets,
            }),
            primitive: Default::default(),
            depth_stencil: None,
            multisample: Default::default(),
            multiview_mask: None,
            cache: None,
        });
        let (decls, ports) = LacquerPorts::declared(Vec::new());
        Self {
            decls,
            ports,
            pipeline,
        }
    }
}

impl helio_core::RenderPass for LacquerPass {
    fn name(&self) -> &'static str {
        "Lacquer"
    }

    fn ports(&self) -> &[PortDecl] {
        &self.decls
    }

    fn execute(&mut self, ctx: &mut helio_core::PassContext) -> helio_core::Result<()> {
        let views = [ctx.view(self.ports.orm), ctx.view(self.ports.lobes)];
        let attachments = views.each_ref().map(|view| {
            Some(wgpu::RenderPassColorAttachment {
                view,
                resolve_target: None,
                depth_slice: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Load,
                    store: wgpu::StoreOp::Store,
                },
            })
        });
        let mut cmds = ctx.graphics_cmds();
        let mut pass = cmds.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("Lacquer"),
            color_attachments: &attachments,
            ..Default::default()
        });
        pass.set_pipeline(&self.pipeline);
        pass.draw(0..3, 0..1);
        Ok(())
    }
}

/// A lacquered floor shows each lamp above it as a highlight of its own, where
/// a mirror would show the lamp, as bright as the closed form's: the coat is
/// lit by the light sample, not by the mean direction of all the lamps' light
/// (which put one highlight between two of them).
#[test]
fn a_clear_coat_shows_each_lamp_where_it_is() {
    // Either side of the view's plane, far enough apart to tell on the image.
    let lamps = [Vec3::new(-1.3, 1.5, 0.0), Vec3::new(1.3, 1.5, 0.0)];
    let image = |quality, coated: bool| -> Option<Vec<[u8; 4]>> {
        let config = RendererConfig::new(SIZE, SIZE, wgpu::TextureFormat::Rgba8Unorm).with_feature(
            DirectSettings {
                enabled: true,
                quality,
                block: 1,
                ..resampled_settings()
            },
        );
        let mut extra = helio_feature_api::FeatureSet::new();
        if coated {
            extra = extra.with(Lacquer);
        }
        let mut run = Run::with_features(config, &extra, |world| {
            floor(world);
            for lamp in lamps {
                light(world, sphere_light(lamp, 0.15, 6.0, [1.0; 3]));
            }
        })?;
        if quality == helio_light_api::DirectQuality::Resampled {
            run.ready();
        }
        let start = Instant::now();
        while mean_luma(read_rgba8(&run.device, &run.queue, &run.target_tex).iter()) == 0.0 {
            assert!(start.elapsed() < GUARD, "the floor was never drawn");
            run.frame();
        }
        for _ in 0..64 {
            run.frame();
        }
        Some(read_rgba8(&run.device, &run.queue, &run.target_tex))
    };
    // The floor's top is y = 0: the eye's line to a lamp's mirror image.
    let eye = Vec3::new(0.0, 5.0, 4.0);
    let cam = camera();
    let at = |world: Vec3| -> [i32; 2] {
        let clip = cam.proj * cam.rotation * (world - eye).extend(1.0);
        let ndc = clip.truncate() / clip.w;
        [
            ((ndc.x * 0.5 + 0.5) * SIZE as f32) as i32,
            ((0.5 - ndc.y * 0.5) * SIZE as f32) as i32,
        ]
    };
    let highlight = |lamp: Vec3| {
        let image = Vec3::new(lamp.x, -lamp.y, lamp.z);
        at(eye + (image - eye) * (eye.y / (eye.y - image.y)))
    };
    let [left, right] = lamps.map(highlight);
    let between = [(left[0] + right[0]) / 2, (left[1] + right[1]) / 2];
    // The mean of the 3x3 pixels about each.
    let luma = |pixels: &[[u8; 4]], p: [i32; 2]| {
        let mut block = Vec::new();
        for y in p[1] - 1..=p[1] + 1 {
            for x in p[0] - 1..=p[0] + 1 {
                block.push(pixels[(y * SIZE as i32 + x) as usize]);
            }
        }
        mean_luma(block.iter())
    };
    let Some(resampled) = image(helio_light_api::DirectQuality::Resampled, true) else {
        return;
    };
    let plain = image(helio_light_api::DirectQuality::Resampled, false).unwrap();
    let closed = image(helio_light_api::DirectQuality::Analytic, true).unwrap();
    let at_points = |pixels: &[[u8; 4]]| [left, between, right].map(|p| luma(pixels, p));
    let (r, p, c) = (at_points(&resampled), at_points(&plain), at_points(&closed));
    eprintln!("left lamp, between, right lamp: {r:.1?}, uncoated {p:.1?}, closed form {c:.1?}");
    for k in [0, 2] {
        assert!(r[k] < 240.0, "the exposure tells nothing: {r:.1?}");
        assert!(
            r[k] - p[k] > 4.0 * (r[1] - p[1]).max(1.0),
            "the coat's highlight is not at its lamp: {r:.1?}, uncoated {p:.1?}"
        );
        assert!(
            (r[k] / c[k] - 1.0).abs() < 0.1,
            "the coat's highlight is not the closed form's: {r:.1?} against {c:.1?}"
        );
    }
}
