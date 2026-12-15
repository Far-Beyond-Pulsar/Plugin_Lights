//! Many lights: a city 2 km across at night, lit only by its street lights.
//!
//! `HELIO_LIGHT_COUNT` lights (default 10,000; the regression cases take
//! 1,000, 10,000 and 50,000), half point lights on lamp posts along every
//! street and half spot lights over the pavements, placed by a fixed seed, the
//! lights' total power the same whatever their number (each one fainter as
//! there are more: thousands of faint lights must still sum to the light they
//! give). Blocks of buildings of seeded heights between the streets, no sun
//! by default (set `HELIO_SUN=1` to add an angled disc sun casting shadows
//! over the lit streets), no sky light. The lights' render regression cases
//! (`regression/cases.toml`)
//! capture it with `HELIO_CAPTURE` at a fixed step, the camera still, the rows
//! written once (so the reference path tracer's sum keeps accumulating), and
//! compare it with the reference path tracer (`HELIO_DEBUG_MODE=62`,
//! `HELIO_REFERENCE_MAX_DEPTH=1`: direct light, as the lighting gives it here
//! without GI).
//!
//! Light kinds: point and spot. Rect lights join [`KINDS`] once the lights
//! have shapes (`docs/architecture/rendering.md`, section 8, step 2).
//!
//! Controls: WASD / Space / Shift fly, the mouse (after a click) looks,
//! Escape releases the cursor or exits.

use lights_examples::{
    box_mesh, make_material, new_scene_db_with_gpu_mirror, plane_mesh, point_light,
    scene_db_handle, spawn_light, spawn_material, spawn_mesh, spawn_object, SurfaceCapture,
};
use pulsar_scenedb::SceneDb;

use helio::{Camera, Renderer, RendererBuilder, RendererConfig};
use helio_light_api::{GpuLight, LightType};

use std::collections::HashSet;
use std::sync::Arc;
use winit::{
    application::ApplicationHandler,
    event::*,
    event_loop::{ActiveEventLoop, EventLoop},
    keyboard::{KeyCode, PhysicalKey},
    window::{CursorGrabMode, Window, WindowId},
};

/// The city's side, metres.
const CITY_M: f32 = 2000.0;
/// A block's pitch (its buildings and one street), and the street's width.
const BLOCK_M: f32 = 100.0;
const STREET_M: f32 = 20.0;
/// The lights' kinds, alternating along the streets.
const KINDS: [LightType; 2] = [LightType::Point, LightType::Spot];
/// What every light together gives: a lamp's intensity (candela) at 1,000
/// lights, divided among however many there are.
const INTENSITY_AT_1000: f32 = 1200.0;
const LAMP_HEIGHT_M: f32 = 7.0;
const LAMP_RANGE_M: f32 = 30.0;

/// A seeded sequence (PCG's output function over a counter): the same city
/// and lights on every run.
struct Seeded(u32);

impl Seeded {
    fn next(&mut self) -> f32 {
        self.0 = self.0.wrapping_mul(747_796_405).wrapping_add(2_891_336_453);
        let h = ((self.0 >> ((self.0 >> 28) + 4)) ^ self.0).wrapping_mul(277_803_737);
        ((h >> 22) ^ h) as f32 / u32::MAX as f32
    }
}

/// A warm or cool lamp colour.
fn lamp_colour(r: f32) -> [f32; 3] {
    if r < 0.6 {
        [1.0, 0.72, 0.42]
    } else if r < 0.85 {
        [1.0, 0.9, 0.78]
    } else {
        [0.75, 0.85, 1.0]
    }
}

/// `count` lights along the city's streets (a street every `BLOCK_M`, both
/// directions): position, kind, colour.
fn city_lights(count: usize) -> Vec<GpuLight> {
    let mut rng = Seeded(0x5eed_1234);
    let streets = (CITY_M / BLOCK_M) as usize + 1;
    let intensity = INTENSITY_AT_1000 * 1000.0 / count.max(1) as f32;
    let half = CITY_M * 0.5;
    (0..count)
        .map(|i| {
            // A street, a side and a place along it.
            let street = (rng.next() * streets as f32) as usize % streets;
            let across = -half + street as f32 * BLOCK_M;
            let side = if rng.next() < 0.5 { -1.0 } else { 1.0 };
            let along = -half + rng.next() * CITY_M;
            let offset = across + side * (STREET_M * 0.5 - 1.0);
            let (x, z) = if i % 2 == 0 {
                (offset, along)
            } else {
                (along, offset)
            };
            let colour = lamp_colour(rng.next());
            let kind = KINDS[(i / 2) % KINDS.len()];
            let mut light = point_light(
                [x, LAMP_HEIGHT_M, z],
                colour,
                intensity * (0.6 + 0.8 * rng.next()),
                LAMP_RANGE_M,
            );
            if kind == LightType::Spot {
                // Down over the pavement, a 50-degree cone softening from 30.
                light.light_type = LightType::Spot as u32;
                light.direction_outer = [0.0, -1.0, 0.0, 50f32.to_radians().cos()];
                light.inner_angle = 30f32.to_radians().cos();
            }
            light
        })
        .collect()
}

fn light_count() -> usize {
    std::env::var("HELIO_LIGHT_COUNT")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(10_000)
}

fn main() {
    env_logger::init();
    log::info!("Starting the light benchmark ({} lights)", light_count());
    EventLoop::new()
        .expect("event loop")
        .run_app(&mut App { state: None })
        .expect("run");
}

struct App {
    state: Option<AppState>,
}

struct AppState {
    window: Arc<Window>,
    surface: wgpu::Surface<'static>,
    device: Arc<wgpu::Device>,
    queue: Arc<wgpu::Queue>,
    surface_format: wgpu::TextureFormat,
    renderer: Renderer,
    last_frame: std::time::Instant,
    scene_db: SceneDb,
    /// The city's meshes for ray queries (the reference path tracer's
    /// geometry), on a device that has them.
    rays: Option<helio_mesh_host::ray_tracing::SceneDbRayTracing>,
    capture: SurfaceCapture,
    cam_pos: glam::Vec3,
    cam_yaw: f32,
    cam_pitch: f32,
    keys: HashSet<KeyCode>,
    cursor_grabbed: bool,
    mouse_delta: (f32, f32),
}

impl ApplicationHandler for App {
    fn resumed(&mut self, event_loop: &ActiveEventLoop) {
        if self.state.is_some() {
            return;
        }
        let count = light_count();
        let w = std::env::var("HELIO_WINDOW_WIDTH")
            .ok()
            .and_then(|v| v.parse::<u32>().ok());
        let h = std::env::var("HELIO_WINDOW_HEIGHT")
            .ok()
            .and_then(|v| v.parse::<u32>().ok());
        let attrs =
            Window::default_attributes().with_title(format!("Helio: many lights ({count})"));
        let attrs = match (w, h) {
            (Some(w), Some(h)) => attrs.with_inner_size(winit::dpi::PhysicalSize::new(w, h)),
            _ => attrs.with_inner_size(winit::dpi::LogicalSize::new(1280u32, 720u32)),
        };
        let window = Arc::new(event_loop.create_window(attrs).expect("window"));
        let capture = SurfaceCapture::from_env();
        let size = window.inner_size();
        let hardware_ray_queries = !std::env::args().any(|a| a == "--no-ray-queries");
        let mut graphics = pollster::block_on(helio::HelioGraphicsContext::new(
            window.clone(),
            size.width.max(1),
            size.height.max(1),
            helio::HelioGraphicsConfig {
                vr_support: false,
                application_name: "Light Benchmark".into(),
                surface_usage: capture.usage(),
                hardware_ray_queries,
                ..Default::default()
            },
        ))
        .expect("Helio graphics context");
        let device = graphics.device.clone();
        let queue = graphics.queue.clone();
        let format = graphics.surface_config.format;
        // The direct pass's settings with the run's choices
        // (`HELIO_DIRECT_<KEY>`, `helio_light_api::DirectSettings::with_choices`).
        let direct = helio_light_api::DirectSettings::default().with_choices(|key| {
            std::env::var(format!("HELIO_DIRECT_{}", key.to_ascii_uppercase())).ok()
        });
        let config = RendererConfig::new(size.width, size.height, format)
            .with_hardware_ray_queries(hardware_ray_queries)
            .with_feature(helio_capture::reference_settings(
                helio_pass_reference::ReferenceSettings::default(),
            ))
            .with_feature(direct);
        let mut scene_db = new_scene_db_with_gpu_mirror(&device, &queue);
        let mut renderer = RendererBuilder::new(config, scene_db_handle(&scene_db))
            .with_pass_build_context(Box::new(helio_mesh_host::presets::deferred))
            .build_with_graphics_context(&mut graphics)
            .expect("Helio renderer");
        capture.configure(&mut renderer);
        let surface = graphics.surface;
        // Night: no sun, no sky light.
        renderer.set_feature_live(helio::AmbientLight {
            color: [0.0; 3],
            intensity: 0.0,
        });
        if let Some(mode) = std::env::var("HELIO_DEBUG_MODE")
            .ok()
            .and_then(|v| v.parse().ok())
        {
            renderer.set_debug_mode(mode);
        }

        let world = &mut scene_db.world;
        let ground = spawn_material(
            world,
            make_material([0.32, 0.31, 0.3, 1.0], 0.9, 0.0, [0.0; 3], 0.0),
        );
        let facade = spawn_material(
            world,
            make_material([0.55, 0.5, 0.45, 1.0], 0.75, 0.0, [0.0; 3], 0.0),
        );
        let floor = spawn_mesh(world, plane_mesh([0.0; 3], CITY_M * 0.5 + BLOCK_M));
        let _ = spawn_object(world, floor, ground, glam::Mat4::IDENTITY, CITY_M * 0.75);
        // Each block's buildings: two to four boxes of seeded footprints and
        // heights inside the block, one unit box mesh scaled.
        let unit = spawn_mesh(world, box_mesh([0.0; 3], [0.5; 3]));
        let mut rng = Seeded(0xc17e);
        let blocks = (CITY_M / BLOCK_M) as i32;
        let inner = BLOCK_M - STREET_M;
        for bx in 0..blocks {
            for bz in 0..blocks {
                let x0 = -CITY_M * 0.5 + bx as f32 * BLOCK_M + STREET_M * 0.5;
                let z0 = -CITY_M * 0.5 + bz as f32 * BLOCK_M + STREET_M * 0.5;
                let split = 2 + (rng.next() * 3.0) as usize;
                for k in 0..split {
                    let w = inner / split as f32;
                    let depth = inner * (0.5 + 0.5 * rng.next());
                    let height = 8.0 + 70.0 * rng.next() * rng.next();
                    let centre =
                        glam::Vec3::new(x0 + w * (k as f32 + 0.5), height * 0.5, z0 + depth * 0.5);
                    let scale = glam::Vec3::new(w * 0.9, height, depth);
                    let _ = spawn_object(
                        world,
                        unit,
                        facade,
                        glam::Mat4::from_scale_rotation_translation(
                            scale,
                            glam::Quat::IDENTITY,
                            centre,
                        ),
                        scale.length() * 0.5,
                    );
                }
            }
        }
        for light in city_lights(count) {
            spawn_light(world, light);
        }
        if std::env::var("HELIO_SUN").ok().as_deref() == Some("1") {
            let sun_dir = glam::Vec3::new(-0.55, -0.45, -0.70).normalize();
            spawn_light(
                world,
                GpuLight {
                    direction_outer: [sun_dir.x, sun_dir.y, sun_dir.z, 0.0],
                    color_intensity: [1.0, 0.92, 0.80, 1.8],
                    shadow_index: u32::MAX,
                    light_type: LightType::Directional as u32,
                    shape: [0.0, 0.004675, 0.0, 0.0],
                    ..Default::default()
                },
            );
        }
        let rays = device
            .features()
            .contains(wgpu::Features::EXPERIMENTAL_RAY_QUERY)
            .then(|| {
                helio_mesh_host::ray_tracing::SceneDbRayTracing::partial(
                    device.clone(),
                    queue.clone(),
                )
            });

        self.state = Some(AppState {
            window,
            surface,
            device,
            queue,
            surface_format: format,
            renderer,
            last_frame: std::time::Instant::now(),
            scene_db,
            rays,
            capture,
            // Over the city's south edge, 120 m up, looking north across it.
            cam_pos: glam::Vec3::new(0.0, 120.0, CITY_M * 0.5 + 150.0),
            cam_yaw: 0.0,
            cam_pitch: -0.32,
            keys: HashSet::new(),
            cursor_grabbed: false,
            mouse_delta: (0.0, 0.0),
        });
    }

    fn window_event(&mut self, event_loop: &ActiveEventLoop, _id: WindowId, event: WindowEvent) {
        let Some(state) = &mut self.state else { return };
        match event {
            WindowEvent::CloseRequested => event_loop.exit(),
            WindowEvent::KeyboardInput {
                event:
                    KeyEvent {
                        state: ElementState::Pressed,
                        physical_key: PhysicalKey::Code(KeyCode::Escape),
                        ..
                    },
                ..
            } => {
                if state.cursor_grabbed {
                    state.cursor_grabbed = false;
                    let _ = state.window.set_cursor_grab(CursorGrabMode::None);
                    state.window.set_cursor_visible(true);
                } else {
                    event_loop.exit();
                }
            }
            WindowEvent::KeyboardInput {
                event:
                    KeyEvent {
                        state: ks,
                        physical_key: PhysicalKey::Code(key),
                        ..
                    },
                ..
            } => match ks {
                ElementState::Pressed => {
                    state.keys.insert(key);
                }
                ElementState::Released => {
                    state.keys.remove(&key);
                }
            },
            WindowEvent::MouseInput {
                state: ElementState::Pressed,
                button: MouseButton::Left,
                ..
            } => {
                if !state.cursor_grabbed {
                    let ok = state
                        .window
                        .set_cursor_grab(CursorGrabMode::Confined)
                        .or_else(|_| state.window.set_cursor_grab(CursorGrabMode::Locked))
                        .is_ok();
                    if ok {
                        state.window.set_cursor_visible(false);
                        state.cursor_grabbed = true;
                    }
                }
            }
            WindowEvent::Resized(s) if s.width > 0 && s.height > 0 => {
                state.surface.configure(
                    &state.device,
                    &wgpu::SurfaceConfiguration {
                        usage: state.capture.usage(),
                        format: state.surface_format,
                        width: s.width,
                        height: s.height,
                        present_mode: wgpu::PresentMode::Fifo,
                        alpha_mode: wgpu::CompositeAlphaMode::Auto,
                        view_formats: vec![],
                        desired_maximum_frame_latency: 2,
                        color_space: wgpu::SurfaceColorSpace::Auto,
                    },
                );
                state.renderer.set_render_size(s.width, s.height);
            }
            WindowEvent::RedrawRequested => {
                let now = std::time::Instant::now();
                let dt = (now - state.last_frame).as_secs_f32();
                state.last_frame = now;
                state.render(dt);
                state.window.request_redraw();
            }
            _ => {}
        }
    }

    fn device_event(&mut self, _: &ActiveEventLoop, _: winit::event::DeviceId, event: DeviceEvent) {
        let Some(state) = &mut self.state else { return };
        if let DeviceEvent::MouseMotion { delta: (dx, dy) } = event {
            if state.cursor_grabbed {
                state.mouse_delta.0 += dx as f32;
                state.mouse_delta.1 += dy as f32;
            }
        }
    }

    fn about_to_wait(&mut self, _: &ActiveEventLoop) {
        if let Some(s) = &self.state {
            s.window.request_redraw();
        }
    }
}

impl AppState {
    fn render(&mut self, dt: f32) {
        const SPEED: f32 = 40.0;
        const SENS: f32 = 0.002;
        self.cam_yaw += self.mouse_delta.0 * SENS;
        self.cam_pitch = (self.cam_pitch - self.mouse_delta.1 * SENS).clamp(-1.5, 1.5);
        self.mouse_delta = (0.0, 0.0);
        let (sy, cy) = self.cam_yaw.sin_cos();
        let (sp, cp) = self.cam_pitch.sin_cos();
        let forward = glam::Vec3::new(sy * cp, sp, -cy * cp);
        let right = glam::Vec3::new(cy, 0.0, sy);
        for (key, along) in [
            (KeyCode::KeyW, forward),
            (KeyCode::KeyS, -forward),
            (KeyCode::KeyA, -right),
            (KeyCode::KeyD, right),
            (KeyCode::Space, glam::Vec3::Y),
            (KeyCode::ShiftLeft, -glam::Vec3::Y),
        ] {
            if self.keys.contains(&key) {
                self.cam_pos += along * SPEED * dt;
            }
        }
        let size = self.window.inner_size();
        let aspect = size.width as f32 / size.height.max(1) as f32;
        let camera = Camera::perspective_look_at(
            self.cam_pos,
            self.cam_pos + forward,
            glam::Vec3::Y,
            std::f32::consts::FRAC_PI_4,
            aspect,
            0.5,
            5000.0,
        );
        lights_examples::flush_scene_db(&self.scene_db, &self.queue);
        if let Some(rays) = &mut self.rays {
            match rays.prepare(&self.scene_db.world) {
                Ok(_) => rays.publish(&mut self.renderer),
                Err(error) => log::warn!("scene rays: {error}"),
            }
        }
        if let Err(e) = self
            .capture
            .render_window_frame(&mut self.renderer, &camera, &self.surface)
        {
            log::error!("Render error: {e:?}");
        }
    }
}
