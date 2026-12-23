//! Direct directional-disc penumbra smoke & regression scene: side-by-side
//! near-contact blocker (crisp contact shadow) vs elevated far blocker (wide
//! soft penumbra) under one directional disc sun, with no GI or sky ambient.
//!
//! `HELIO_GLASS=1` adds a thin and a thick slab of the same coloured glass and
//! shadows the sun from its maps; `HELIO_GLASS_THICKNESS=1` then turns on the
//! glass shadow thickness setting, so the thick slab's shadow is darker.

use std::sync::Arc;

use helio::{Camera, Renderer, RendererBuilder, RendererConfig};
use helio_capture::SurfaceCapture;
use helio_light_api::{DirectSettings, GpuLight, LightType, ShadowSettings, SunMode};
use helio_pass_reference::ReferenceSettings;
use lights_examples::{
    box_mesh, flush_scene_db, make_material, new_scene_db_with_gpu_mirror, plane_mesh,
    scene_db_handle, spawn_light, spawn_material, spawn_mesh, spawn_object,
};
use pulsar_scenedb::SceneDb;
use winit::application::ApplicationHandler;
use winit::event::{ElementState, KeyEvent, WindowEvent};
use winit::event_loop::{ActiveEventLoop, EventLoop};
use winit::keyboard::{KeyCode, PhysicalKey};
use winit::window::{Window, WindowId};

fn main() {
    env_logger::init();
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
    scene_db: SceneDb,
    rays: Option<helio_mesh_host::ray_tracing::SceneDbRayTracing>,
    capture: SurfaceCapture,
}

impl ApplicationHandler for App {
    fn resumed(&mut self, event_loop: &ActiveEventLoop) {
        if self.state.is_some() {
            return;
        }
        let w = std::env::var("HELIO_WINDOW_WIDTH")
            .ok()
            .and_then(|v| v.parse::<u32>().ok());
        let h = std::env::var("HELIO_WINDOW_HEIGHT")
            .ok()
            .and_then(|v| v.parse::<u32>().ok());
        let attrs = Window::default_attributes().with_title("Helio: sun penumbra");
        let attrs = match (w, h) {
            (Some(w), Some(h)) => attrs.with_inner_size(winit::dpi::PhysicalSize::new(w, h)),
            _ => attrs.with_inner_size(winit::dpi::LogicalSize::new(960u32, 640u32)),
        };
        let window = Arc::new(event_loop.create_window(attrs).expect("window"));
        let capture = SurfaceCapture::from_env();
        let size = window.inner_size();
        let mut graphics = pollster::block_on(helio::HelioGraphicsContext::new(
            window.clone(),
            size.width.max(1),
            size.height.max(1),
            helio::HelioGraphicsConfig {
                vr_support: false,
                application_name: "Sun Penumbra".into(),
                surface_usage: capture.usage(),
                ..Default::default()
            },
        ))
        .expect("Helio graphics context");
        let device = graphics.device.clone();
        let queue = graphics.queue.clone();
        let format = graphics.surface_config.format;
        let direct = DirectSettings::default().with_choices(|key| {
            std::env::var(format!("HELIO_DIRECT_{}", key.to_ascii_uppercase())).ok()
        });
        let config = RendererConfig::new(size.width, size.height, format)
            .with_feature(helio_capture::reference_settings(
                ReferenceSettings::default(),
            ))
            .with_feature(direct);
        let glass = std::env::var("HELIO_GLASS").is_ok_and(|v| v == "1");
        let config = if glass {
            config.with_feature(ShadowSettings {
                sun_mode: SunMode::Maps,
                glass_thickness: std::env::var("HELIO_GLASS_THICKNESS").is_ok_and(|v| v == "1"),
                ..Default::default()
            })
        } else {
            config
        };
        let mut scene_db = new_scene_db_with_gpu_mirror(&device, &queue);
        let mut renderer = RendererBuilder::new(config, scene_db_handle(&scene_db))
            .with_pass_build_context(Box::new(helio_mesh_host::presets::deferred))
            .build_with_graphics_context(&mut graphics)
            .expect("Helio renderer");
        capture.configure(&mut renderer);
        let surface = graphics.surface;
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
        let ground_mat = spawn_material(
            world,
            make_material([0.65, 0.65, 0.65, 1.0], 0.9, 0.0, [0.0; 3], 0.0),
        );
        let blocker_mat = spawn_material(
            world,
            make_material([0.45, 0.42, 0.38, 1.0], 0.75, 0.0, [0.0; 3], 0.0),
        );
        let floor = spawn_mesh(world, plane_mesh([0.0; 3], 12.0));
        let _ = spawn_object(world, floor, ground_mat, glam::Mat4::IDENTITY, 18.0);

        let unit = spawn_mesh(world, box_mesh([0.0; 3], [0.5; 3]));
        // Sun shining along (-0.35, -1.0, 0.15) from above-right-front.
        let sun_dir = glam::Vec3::new(-0.35, -1.0, 0.15).normalize();
        let to_sun = -sun_dir;

        // Left: near-contact pillar standing on the floor (sharp contact shadow).
        let near_scale = glam::Vec3::new(0.6, 1.4, 0.6);
        let near_centre = glam::Vec3::new(-2.0, near_scale.y * 0.5, 0.0);
        let _ = spawn_object(
            world,
            unit,
            blocker_mat,
            glam::Mat4::from_scale_rotation_translation(
                near_scale,
                glam::Quat::IDENTITY,
                near_centre,
            ),
            near_scale.length() * 0.5,
        );

        // Right: elevated blocker placed along `to_sun` from `[2.0, 0.0, 0.0]` at
        // height ~4.8 m so its shadow falls on the ground beside the pillar with
        // a wide, soft penumbra (`2 * d * tan(alpha)`).
        let far_centre = glam::Vec3::new(2.0, 0.0, 0.0) + to_sun * 5.0;
        let far_scale = glam::Vec3::new(0.8, 0.4, 0.8);
        let _ = spawn_object(
            world,
            unit,
            blocker_mat,
            glam::Mat4::from_scale_rotation_translation(
                far_scale,
                glam::Quat::IDENTITY,
                far_centre,
            ),
            far_scale.length() * 0.5,
        );

        if glass {
            // Green glass: the same surface, 5 cm and 1 m of it.
            let glass_mat = spawn_material(
                world,
                helio_mats::host_rows::MaterialComponent::from(
                    helio_mats::MaterialRow::from_surface(
                        [0.9, 0.95, 0.9],
                        0.5,
                        0.05,
                        0.0,
                        [0.0; 3],
                        0.0,
                    )
                    .with_glass(helio_mats::MaterialGlass {
                        weight: 1.0,
                        ior: 1.5,
                        thickness: 0.05,
                        absorption: [2.0, 0.3, 2.0],
                    }),
                ),
            );
            for (x, height) in [(-0.3, 0.05), (1.0, 1.0)] {
                let scale = glam::Vec3::new(0.9, height, 0.9);
                let centre = glam::Vec3::new(x, 1.6, 1.0);
                let _ = spawn_object(
                    world,
                    unit,
                    glass_mat,
                    glam::Mat4::from_scale_rotation_translation(
                        scale,
                        glam::Quat::IDENTITY,
                        centre,
                    ),
                    scale.length() * 0.5,
                );
            }
        }

        // One directional sun with a wide enough angular disc (0.045 rad) to
        // make near vs far penumbra width unmistakably distinct.
        let sun = GpuLight {
            direction_outer: [sun_dir.x, sun_dir.y, sun_dir.z, 0.0],
            color_intensity: [1.0, 0.96, 0.9, 4.0],
            shadow_index: u32::MAX,
            light_type: LightType::Directional as u32,
            shape: [0.0, 0.045, 0.0, 0.0],
            ..Default::default()
        };
        spawn_light(world, sun);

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
            scene_db,
            rays,
            capture,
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
            } => event_loop.exit(),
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
                let size = state.window.inner_size();
                let aspect = size.width as f32 / size.height.max(1) as f32;
                let camera = Camera::perspective_look_at(
                    glam::Vec3::new(0.0, 3.8, 7.5),
                    glam::Vec3::new(0.0, 0.1, 0.4),
                    glam::Vec3::Y,
                    std::f32::consts::FRAC_PI_4,
                    aspect,
                    0.1,
                    100.0,
                );
                flush_scene_db(&state.scene_db, &state.queue);
                if let Some(rays) = &mut state.rays {
                    match rays.prepare(&state.scene_db.world) {
                        Ok(_) => rays.publish(&mut state.renderer),
                        Err(error) => log::warn!("scene rays: {error}"),
                    }
                }
                if let Err(e) =
                    state
                        .capture
                        .render_window_frame(&mut state.renderer, &camera, &state.surface)
                {
                    log::error!("Render error: {e:?}");
                }
                state.window.request_redraw();
            }
            _ => {}
        }
    }

    fn about_to_wait(&mut self, _: &ActiveEventLoop) {
        if let Some(s) = &self.state {
            s.window.request_redraw();
        }
    }
}
