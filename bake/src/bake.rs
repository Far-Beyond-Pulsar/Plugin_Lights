//! Bakes a level: a small renderer of its own, over the level as it is open,
//! traces the light, frame by frame between those of whatever else draws.

use std::sync::Arc;
use std::time::{Duration, Instant};

use engine_backend::scene::lock::SceneLockExt as _;
use engine_backend::scene::{SharedScene, pump_assets};
use engine_backend::services::render_runtimes;
use engine_backend::subsystems::render::helio_renderer::pipelines;
use engine_backend::subsystems::render::helio_renderer::{
    FrameProjection, FrameView, RenderHostPart,
};
use engine_backend::subsystems::render::{DeviceOwner, SceneRenderer, SceneRendererOptions};
use glam::Vec3;
use helio_pass_baked_light::{BakeJob, BakeQuality};
use helio_pass_reference::REFERENCE_HANDLE;

use crate::file::LevelBake;
use crate::host_part::BakedLightPart;
use crate::{BakedLightingComponent, LightingQuality, extract};

/// How long nothing may come of it (pipelines compile, meshes load and are
/// built into the rays' scene) before a bake is given up.
const PATIENCE: Duration = Duration::from_secs(300);
/// The frames are drawn for the paths traced beside them: as small as one
/// draws.
/// The frames a scene run here is drawn with nothing left to load before it
/// is taken as loaded.
const SETTLED: u32 = 8;
const SIZE: u32 = 64;

/// Where a bake is.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Stage {
    /// Meshes, textures and pipelines.
    Loading,
    /// This much of it, 0 to 1.
    Tracing(f32),
    Finishing,
}

/// What `held` asks a bake to spend.
pub fn quality(held: &BakedLightingComponent) -> BakeQuality {
    let quality = match held.quality {
        LightingQuality::Preview => BakeQuality::PREVIEW,
        LightingQuality::Medium => BakeQuality::MEDIUM,
        LightingQuality::High => BakeQuality::HIGH,
    };
    BakeQuality {
        texels_per_metre: quality.texels_per_metre * held.detail.clamp(0.1, 8.0),
        ..quality
    }
}

/// Bakes the level open as `scene`, on the calling thread, for as long as it
/// takes. `go_on` hears where it is and says whether to; `Ok(None)` when it
/// did not.
pub fn bake(
    scene: &SharedScene,
    quality: BakeQuality,
    mut go_on: impl FnMut(Stage) -> bool,
) -> Result<Option<LevelBake>, String> {
    traced(scene, quality, false, &mut go_on)
}

/// [`bake`] of a scene nothing else runs, one a process loaded to bake it: it
/// is stepped here, so that what it names loads.
pub(crate) fn bake_alone(
    scene: &SharedScene,
    quality: BakeQuality,
    mut go_on: impl FnMut(Stage) -> bool,
) -> Result<Option<LevelBake>, String> {
    traced(scene, quality, true, &mut go_on)
}

fn traced(
    scene: &SharedScene,
    quality: BakeQuality,
    alone: bool,
    go_on: &mut dyn FnMut(Stage) -> bool,
) -> Result<Option<LevelBake>, String> {
    let (device, queue) = render_runtimes::global()
        .device()
        .ok_or("there is no graphics card to bake with")?;
    if !device
        .features()
        .contains(wgpu::Features::EXPERIMENTAL_RAY_QUERY)
    {
        return Err("this graphics card does not trace rays, which a bake needs".into());
    }
    let mut tracer = Tracer::new(&device, &queue, scene, quality)?;
    tracer.steps = alone;
    let mut since = Instant::now();
    // A scene run here asks for what it names only as it is stepped.
    let mut quiet = if alone { SETTLED } else { 0 };
    loop {
        if scene.read_traced().world.asset_work_pending() {
            quiet = if alone { SETTLED } else { 0 };
        } else if quiet == 0 {
            break;
        } else {
            quiet -= 1;
        }
        if !go_on(Stage::Loading) {
            return Ok(None);
        }
        // Loads go on as frames ask for them.
        tracer.draw(glam::DVec3::ZERO)?;
        if since.elapsed() > PATIENCE {
            return Err("the level's meshes and textures do not finish loading".into());
        }
    }
    let (inputs, extracted) = {
        let world = &scene.read_traced().world;
        let extracted = extract::extract(world, quality.texels_per_metre);
        (extract::inputs(world), extracted)
    };
    let lit = extracted.scene;
    if lit.surfaces.is_empty() && lit.captures.is_empty() {
        return Err("the level has no surface that never moves and no reflection capture".into());
    }
    let mut job = BakeJob::new(&device, &queue, &lit, quality);
    drop(lit);
    let mut last = None;
    let mut is_tracing = false;
    since = Instant::now();
    while let Some(eye) = job.eye() {
        let stage = if is_tracing {
            Stage::Tracing(job.progress())
        } else {
            Stage::Loading
        };
        if !go_on(stage) {
            return Ok(None);
        }
        tracer.draw(eye)?;
        let traced = tracer.renderer.renderer.offered(REFERENCE_HANDLE);
        if let Some(traced) = &traced {
            job.advance(traced);
        }
        let paths = traced.and_then(|traced| traced.image()).map(|i| i.paths);
        if paths != last {
            (last, since) = (paths, Instant::now());
            is_tracing |= paths > Some(0);
        }
        if since.elapsed() > PATIENCE {
            return Err(tracer.why_nothing());
        }
    }
    if !go_on(Stage::Finishing) {
        return Ok(None);
    }
    drop(tracer);
    Ok(Some(LevelBake {
        inputs,
        light: job.finish()?,
        layouts: extracted.layouts,
        laid_out: extracted.laid_out,
    }))
}

struct Tracer {
    /// Whether it steps the scene, which nothing else runs.
    steps: bool,
    scene: SharedScene,
    renderer: SceneRenderer,
    device: wgpu::Device,
    view: wgpu::TextureView,
}

impl Tracer {
    fn new(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        scene: &SharedScene,
        quality: BakeQuality,
    ) -> Result<Self, String> {
        // The level's own may have no path tracer.
        let pipeline = pipelines::fallback_pipeline()
            .ok_or("no plugin offers a render pipeline to bake with")?;
        let format = wgpu::TextureFormat::Rgba8Unorm;
        let picture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("Bake frame"),
            size: wgpu::Extent3d {
                width: SIZE,
                height: SIZE,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
            texture_binding_view_dimension: None,
        });
        let options = SceneRendererOptions {
            pipeline: Some(pipeline),
            host_part_setups: vec![(
                "bake.quality",
                Arc::new(move |part: &mut dyn RenderHostPart| {
                    if let Some(part) = part.as_any_mut().downcast_mut::<BakedLightPart>() {
                        part.bake(quality);
                    }
                }),
            )],
            ..SceneRendererOptions::game(DeviceOwner::Host, false)
        };
        let _drawing = render_runtimes::global().drawing();
        Ok(Self {
            steps: false,
            scene: scene.clone(),
            renderer: SceneRenderer::new(
                Arc::new(device.clone()),
                Arc::new(queue.clone()),
                scene,
                SIZE,
                SIZE,
                format,
                options,
            ),
            device: device.clone(),
            view: picture.create_view(&Default::default()),
        })
    }

    /// Draws a frame from `eye`, in turn with whatever else draws, and waits
    /// for the GPU to have done it.
    fn draw(&mut self, eye: glam::DVec3) -> Result<(), String> {
        let view = FrameView {
            eye,
            coordinate_space: None,
            identity: None,
            forward: Vec3::NEG_Z,
            up: Vec3::Y,
            aspect: 1.0,
            projection: FrameProjection::Perspective {
                fov_y: 1.0,
                near: 0.1,
                far: 1000.0,
            },
            crop: None,
            blend: Default::default(),
            cuts: 0,
        };
        if self.steps {
            pump_assets(&self.scene);
            self.renderer.step_scene(&mut self.scene.write_traced());
        }
        let mut drawn = Ok(());
        {
            let _drawing = render_runtimes::global().drawing();
            let gate = render_runtimes::global().submit_gate();
            gate(false, &mut || {
                let turn = self.renderer.begin_frame();
                let frame = self.renderer.prepare_frame(&view, [SIZE; 2]);
                drop(turn);
                drawn = self.renderer.render(frame, &self.view);
            });
        }
        drawn.map_err(|error| format!("the renderer failed: {error}"))?;
        self.device
            .poll(wgpu::PollType::wait_indefinitely())
            .map(drop)
            .map_err(|error| format!("the graphics card stopped answering: {error}"))
    }

    /// Why no light is traced.
    fn why_nothing(&self) -> String {
        let (status, problem) = self.renderer.health();
        let why = match (status, problem) {
            (_, Some(problem)) => problem,
            (helio::PipelineStatus::Invalid { id, reason, .. }, _) => format!("{id}: {reason}"),
            _ => "the path tracer finds no rays to trace".into(),
        };
        format!("nothing was traced for five minutes: {why}")
    }
}
