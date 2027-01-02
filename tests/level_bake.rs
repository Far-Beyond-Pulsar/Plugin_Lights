//! A level's baked lighting, from the bake to a game that loads it: a room of
//! stretched cubes, which have no lightmap UVs of their own, is baked as the
//! editor bakes the open level, saved, and loaded again by the runtime
//! loader. The path tracer behind the bake is the path tracer's own, tested in Helio.
//! Needs an adapter that traces rays (lavapipe does); skips without one.

#![cfg(feature = "gpu")]
#![expect(clippy::disallowed_methods)]

// What draws the room, linked as a game links it.
use default_pipelines_plugin as _;
use materials_plugin as _;
use post_plugin as _;

use std::sync::Arc;

use engine_backend::scene::{SceneWorldExt as _, SharedScene, attachments, pump_assets};
use engine_backend::services::render_runtimes;
use engine_backend::subsystems::render::helio_renderer::pipelines;
use engine_backend::subsystems::render::{
    DeviceOwner, FrameProjection, FrameView, SceneRenderer, SceneRendererOptions,
};
use glam::Vec3;
use lights_plugin::lights_bake::{bake, extract, file, loaded};
use lights_plugin::lights_component::ReflectionCaptureComponent;
use meshes_plugin::meshes_component::components::StaticMeshComponent;

#[path = "support/room.rs"]
mod room;
use room::{device, load};

const SIZE: u32 = 96;
const FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba8Unorm;
const LIGHT: &str = "lighting/room.bakedlight";

struct Screen {
    device: wgpu::Device,
    queue: wgpu::Queue,
    picture: wgpu::Texture,
}

impl Screen {
    fn new(device: &wgpu::Device, queue: &wgpu::Queue) -> Self {
        let picture = device.create_texture(&wgpu::TextureDescriptor {
            label: None,
            size: wgpu::Extent3d {
                width: SIZE,
                height: SIZE,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: FORMAT,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
            texture_binding_view_dimension: None,
        });
        Self {
            device: device.clone(),
            queue: queue.clone(),
            picture,
        }
    }

    /// Runs `scene` as a game does for some frames, until nothing in it
    /// loads, and gives what it shows.
    fn play(&self, scene: &SharedScene) -> Vec<u8> {
        let mut renderer = SceneRenderer::new(
            Arc::new(self.device.clone()),
            Arc::new(self.queue.clone()),
            scene,
            SIZE,
            SIZE,
            FORMAT,
            SceneRendererOptions {
                pipeline: pipelines::fallback_pipeline(),
                ..SceneRendererOptions::game(DeviceOwner::Host, false)
            },
        );
        let eye = Vec3::new(0.0, 2.5, 4.0);
        let camera = FrameView {
            coordinate_space: None,
            identity: None,
            eye: eye.as_dvec3(),
            forward: (Vec3::new(0.0, 0.3, 0.0) - eye).normalize(),
            up: Vec3::Y,
            aspect: 1.0,
            projection: FrameProjection::Perspective {
                fov_y: std::f32::consts::FRAC_PI_4,
                near: 0.1,
                far: 50.0,
            },
            crop: None,
            blend: Default::default(),
            cuts: 0,
        };
        let mut left = 8;
        for _ in 0..500 {
            pump_assets(scene);
            renderer.step_scene(&mut scene.write());
            let frame = renderer.prepare_frame(&camera, [SIZE; 2]);
            let view = self.picture.create_view(&Default::default());
            renderer.render(frame, &view).expect("render");
            self.device
                .poll(wgpu::PollType::wait_indefinitely())
                .unwrap();
            while helio_core::compile::in_flight() > 0 {
                std::thread::yield_now();
            }
            let world = &scene.read().world;
            if !world.asset_work_pending() && !loaded::is_settling(world) {
                left -= 1;
            }
            if left == 0 {
                return self.read();
            }
        }
        panic!("the level never settles");
    }

    fn read(&self) -> Vec<u8> {
        // 384 bytes a row, padded to 512.
        let row = (SIZE * 4).next_multiple_of(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT);
        let buffer = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: u64::from(row * SIZE),
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut encoder = self.device.create_command_encoder(&Default::default());
        encoder.copy_texture_to_buffer(
            self.picture.as_image_copy(),
            wgpu::TexelCopyBufferInfo {
                buffer: &buffer,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(row),
                    rows_per_image: None,
                },
            },
            self.picture.size(),
        );
        self.queue.submit([encoder.finish()]);
        buffer
            .slice(..)
            .map_async(wgpu::MapMode::Read, |r| r.unwrap());
        self.device
            .poll(wgpu::PollType::wait_indefinitely())
            .unwrap();
        let bytes = buffer.slice(..).get_mapped_range().unwrap();
        bytes
            .chunks_exact(row as usize)
            .flat_map(|line| line[..SIZE as usize * 4].to_vec())
            .collect()
    }
}

/// The mean of a picture's channel.
fn mean(picture: &[u8], channel: usize) -> f64 {
    let all = picture.iter().skip(channel).step_by(4);
    all.map(|x| f64::from(*x)).sum::<f64>() / f64::from(SIZE * SIZE)
}

/// The component of an object.
fn on<T: pulsar_scenedb::Component + Clone>(scene: &SharedScene, object: &str) -> T {
    let world = &scene.read().world;
    let object = world.entity_for(object).unwrap();
    let instance = attachments::instances(world, object)[0];
    world.get::<T>(instance).unwrap().clone()
}

/// A host that draws on demand steps the loader only while the level settles:
/// the level does, even once the file is read, until the loader took it.
fn waits_until_the_loader_has_it(scene: &SharedScene) {
    let mut loader = loaded::BakedLightLoader::default();
    let world = &mut scene.write().world;
    loader.step(world);
    // Time enough to read the file between two frames.
    std::thread::sleep(std::time::Duration::from_millis(500));
    let started = std::time::Instant::now();
    while loaded::is_settling(world) && started.elapsed().as_secs() < 60 {
        loader.step(world);
    }
    assert!(loaded::of(world).is_some(), "the level's bake stays unread");
}

#[test]
fn a_level_keeps_the_light_baked_for_it() {
    let Some((device, queue)) = device() else {
        eprintln!("skipping: no adapter that traces rays");
        return;
    };
    let project = tempfile::tempdir().unwrap();
    let project = project.path();
    room::write_project(project);
    render_runtimes::global().offer_device(device.clone(), queue.clone());

    let scene = load(project, "");
    let screen = Screen::new(&device, &queue);
    let unbaked = screen.play(&scene);

    let mut quality = {
        let world = &scene.read().world;
        let (_, held) = lights_plugin::lights_bake::of(world).unwrap();
        bake::quality(held)
    };
    quality.paths_per_texel = 32;
    quality.paths_per_look = 4;
    quality.cube_face = 16;
    let mut stages = Vec::new();
    let baked = bake::bake(&scene, quality, |stage| {
        stages.push(stage);
        true
    });
    let baked = baked.expect("bakes").expect("was not stopped");
    assert_eq!(stages.last(), Some(&bake::Stage::Finishing));
    assert_eq!(baked.light.skipped, []);
    assert_eq!(baked.light.surfaces().count(), 2, "the crate moves");
    // The floor and the wall are stretched otherwise.
    assert_eq!((baked.layouts.len(), baked.laid_out.len()), (2, 2));

    let stopped = bake::bake(&scene, quality, |_| false);
    assert_eq!(stopped, Ok(None));

    file::write(&project.join(LIGHT), &baked).unwrap();
    waits_until_the_loader_has_it(&load(project, LIGHT));
    let scene = load(project, LIGHT);
    let lit = screen.play(&scene);
    assert_eq!(**loaded::of(&scene.read().world).expect("is loaded"), baked);
    assert_eq!(extract::inputs(&scene.read().world), baked.inputs);
    let is_laid_out = |object| {
        let mesh: StaticMeshComponent = on(&scene, object);
        mesh.laid_out_from.is_some()
    };
    assert_eq!(
        ["floor", "wall", "crate"].map(is_laid_out),
        [true, true, false]
    );
    assert_ne!(on::<ReflectionCaptureComponent>(&scene, "mirror").layer, 0);

    let [before, after] = [&unbaked, &lit].map(|picture| [0, 1, 2].map(|c| mean(picture, c)));
    println!("mean colour unbaked {before:?}, baked {after:?}");
    let [red, green, _] = [0, 1, 2].map(|c| after[c] - before[c]);
    assert!(
        red > 2.0 && red > green * 2.0,
        "the red wall lights nothing"
    );

    // A bake over the baked level is one of its own geometry: the same.
    let again = bake::bake(&scene, quality, |_| true).unwrap().unwrap();
    assert_eq!(again.layouts, baked.layouts);
    assert_eq!(again.inputs, baked.inputs);
}
