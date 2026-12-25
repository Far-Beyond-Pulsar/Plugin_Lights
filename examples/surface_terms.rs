//! Render regression scenes for surface terms only a material turns on, one a
//! run (`HELIO_SURFACE_TERM`), each under one directional sun with no sky
//! light:
//!
//! - `leaf`: thin cards with the sun behind them, one leaf's light through
//!   (the control for the two below);
//! - `broad_transmission`: the same cards as crowns
//!   (`SURFACE_FLAG_BROAD_TRANSMISSION`);
//! - `crown_sheen`: the crowns with their Fresnel sheen
//!   (`SURFACE_FLAG_CROWN_SHEEN`);
//! - `parallax`: a tiled floor seen at a slant whose relief a material graph
//!   reads by parallax (`material_parallax_uv`);
//! - `parallax_flat`: the same graph with no depth (the control).
//!
//! The terms are set by a material graph's body, the path a project's material
//! takes, so a term that stops reaching the lighting changes the picture.
//! Captured with `HELIO_CAPTURE` (`helio_capture::SurfaceCapture`).

use std::sync::{Arc, RwLock};

use glam::{Mat4, Quat, Vec3};
use helio::{Camera, Renderer, RendererBuilder, RendererConfig};
use helio_capture::SurfaceCapture;
use helio_core::texture_mips::{mip_chain, TexelKind};
use helio_light_api::{GpuLight, LightType};
use helio_mesh_api::{MeshUpload, PackedVertex};
use lights_examples::{
    flush_scene_db, make_material, new_scene_db_with_gpu_mirror, plane_mesh, scene_db_handle,
    spawn_graph_object, spawn_light, spawn_material, spawn_mesh, spawn_object,
};
use pulsar_scenedb::SceneDb;
use winit::application::ApplicationHandler;
use winit::event::WindowEvent;
use winit::event_loop::{ActiveEventLoop, EventLoop};
use winit::window::{Window, WindowId};

/// The side of the parallax floor's textures.
const TEXELS: u32 = 512;
/// Relief tiles across one texture.
const BLOCKS: u32 = 4;

#[derive(Clone, Copy, PartialEq, Eq)]
enum Term {
    Leaf,
    BroadTransmission,
    CrownSheen,
    Parallax,
    ParallaxFlat,
}

impl Term {
    fn from_env() -> Self {
        match std::env::var("HELIO_SURFACE_TERM").as_deref() {
            Ok("leaf") => Self::Leaf,
            Ok("broad_transmission") => Self::BroadTransmission,
            Ok("crown_sheen") => Self::CrownSheen,
            Ok("parallax") => Self::Parallax,
            Ok("parallax_flat") => Self::ParallaxFlat,
            other => panic!("HELIO_SURFACE_TERM: {other:?} is no surface term"),
        }
    }

    /// The graph's registry key.
    fn hash(self) -> u64 {
        0x5355_5246_0000_0001 + self as u64
    }

    fn is_parallax(self) -> bool {
        matches!(self, Self::Parallax | Self::ParallaxFlat)
    }
}

/// A crown card's surface: two-sided leaves, glossy, with the term's flags.
fn card_graph(term: Term) -> String {
    let flags = match term {
        Term::Leaf => "SURFACE_FLAG_TWO_SIDED",
        Term::BroadTransmission => "SURFACE_FLAG_TWO_SIDED | SURFACE_FLAG_BROAD_TRANSMISSION",
        _ => "SURFACE_FLAG_TWO_SIDED | SURFACE_FLAG_BROAD_TRANSMISSION | SURFACE_FLAG_CROWN_SHEEN",
    };
    format!(
        "surface_flags = surface_flags | {flags};\n\
         subsurface_color = vec3<f32>(0.3, 0.4, 0.08);\n\
         subsurface_radius = 0.0;\n\
         roughness = 0.3;\n"
    )
}

/// The floor's surface: its albedo read where the eye's ray meets the relief.
fn parallax_graph(term: Term, height: u32, albedo: u32) -> String {
    let depth = if term == Term::Parallax { 0.05 } else { 0.0 };
    format!(
        "material_graph_tangent = input.world_tangent;\n\
         material_graph_sign = input.bitangent_sign;\n\
         let relief_uv = material_parallax_uv({height}u, input.tex_coords * 6.0, input.world_normal, \
         normalize(input.view_position - input.world_position), {depth:?});\n\
         albedo = vec4<f32>(material_graph_sample({albedo}u, relief_uv).rgb, 1.0);\n\
         roughness = 0.9;\n"
    )
}

/// The relief's height map (red: 1 the top of a block, 0 the grooves, a short
/// slope between) and its albedo (a colour a block, pale in the grooves).
fn relief_textures() -> (Vec<u8>, Vec<u8>) {
    let block = TEXELS / BLOCKS;
    let mut height = Vec::with_capacity((TEXELS * TEXELS * 4) as usize);
    let mut albedo = Vec::with_capacity(height.capacity());
    for y in 0..TEXELS {
        for x in 0..TEXELS {
            let edge = |v: u32| (v % block).min(block - 1 - v % block);
            let top = (edge(x).min(edge(y)) as f32 / 12.0 - 0.5).clamp(0.0, 1.0);
            let h = (top * 255.0).round() as u8;
            height.extend_from_slice(&[h, h, h, 255]);
            let (i, j) = (x / block, y / block);
            albedo.extend_from_slice(&if top == 0.0 {
                [190, 186, 178, 255]
            } else {
                [60 + (i * 45) as u8, 70 + (j * 40) as u8, 90, 255]
            });
        }
    }
    (height, albedo)
}

fn upload(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    store: &mut pulsar_scenedb::gpu::TextureStore,
    rgba: &[u8],
    texels: TexelKind,
) -> u32 {
    let chain = mip_chain(rgba, TEXELS, TEXELS, texels);
    let mips: Vec<&[u8]> = chain.iter().map(|level| level.texels.as_slice()).collect();
    store
        .register_mips(
            device,
            queue,
            &wgpu::TextureDescriptor {
                label: Some("relief"),
                size: wgpu::Extent3d {
                    width: TEXELS,
                    height: TEXELS,
                    depth_or_array_layers: 1,
                },
                mip_level_count: mips.len() as u32,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: if texels.is_srgb() {
                    wgpu::TextureFormat::Rgba8UnormSrgb
                } else {
                    wgpu::TextureFormat::Rgba8Unorm
                },
                usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
                view_formats: &[],
                texture_binding_view_dimension: None,
            },
            &mips,
        )
        .expect("register relief texture")
}

/// An upright square of side `2 * half` facing +Z.
fn card_mesh(half: f32) -> MeshUpload {
    let corners = [
        ([-half, -half, 0.0], [0.0, 1.0]),
        ([half, -half, 0.0], [1.0, 1.0]),
        ([half, half, 0.0], [1.0, 0.0]),
        ([-half, half, 0.0], [0.0, 0.0]),
    ];
    MeshUpload {
        vertices: corners
            .into_iter()
            .map(|(position, uv)| {
                PackedVertex::from_components(position, [0.0, 0.0, 1.0], uv, [1.0, 0.0, 0.0], 1.0)
            })
            .collect(),
        indices: vec![0, 1, 2, 0, 2, 3],
    }
}

fn main() {
    env_logger::init();
    let term = Term::from_env();
    EventLoop::new()
        .expect("event loop")
        .run_app(&mut App { term, state: None })
        .expect("run");
}

struct App {
    term: Term,
    state: Option<AppState>,
}

struct AppState {
    window: Arc<Window>,
    surface: wgpu::Surface<'static>,
    queue: Arc<wgpu::Queue>,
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
        let term = self.term;
        let window = Arc::new(
            event_loop
                .create_window(
                    Window::default_attributes()
                        .with_title("Helio: surface terms")
                        .with_inner_size(winit::dpi::PhysicalSize::new(960u32, 640u32)),
                )
                .expect("window"),
        );
        let capture = SurfaceCapture::from_env();
        let size = window.inner_size();
        let mut graphics = pollster::block_on(helio::HelioGraphicsContext::new(
            window.clone(),
            size.width.max(1),
            size.height.max(1),
            helio::HelioGraphicsConfig {
                vr_support: false,
                application_name: "Surface terms".into(),
                surface_usage: capture.usage(),
                ..Default::default()
            },
        ))
        .expect("Helio graphics context");
        let device = graphics.device.clone();
        let queue = graphics.queue.clone();
        let config = RendererConfig::new(size.width, size.height, graphics.surface_config.format);
        let mut scene_db = new_scene_db_with_gpu_mirror(&device, &queue);

        let mut textures = pulsar_scenedb::gpu::TextureStore::new(3);
        let graph = if term.is_parallax() {
            let (height, albedo) = relief_textures();
            let height = upload(&device, &queue, &mut textures, &height, TexelKind::Data);
            let albedo = upload(&device, &queue, &mut textures, &albedo, TexelKind::Colour);
            parallax_graph(term, height, albedo)
        } else {
            card_graph(term)
        };
        helio_mats::register_graph_source(term.hash(), graph);

        let handle = scene_db_handle(&scene_db)
            .with_texture_store(Arc::new(RwLock::new(textures)))
            .expect("texture store");
        let mut renderer = RendererBuilder::new(config, handle)
            .with_pass_build_context(Box::new(helio_mesh_host::presets::deferred))
            .build_with_graphics_context(&mut graphics)
            .expect("Helio renderer");
        capture.configure(&mut renderer);
        let surface = graphics.surface;
        renderer.set_feature(helio_mats::MaterialSampler(wgpu::SamplerDescriptor {
            label: Some("Relief repeat trilinear sampler"),
            address_mode_u: wgpu::AddressMode::Repeat,
            address_mode_v: wgpu::AddressMode::Repeat,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::MipmapFilterMode::Linear,
            anisotropy_clamp: 8,
            ..Default::default()
        }));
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
            make_material([0.2, 0.2, 0.2, 1.0], 0.9, 0.0, [0.0; 3], 0.0),
        );
        let surfaced = spawn_material(
            world,
            make_material([0.08, 0.2, 0.05, 1.0], 0.3, 0.0, [0.0; 3], 0.0),
        );
        let floor = spawn_mesh(world, plane_mesh([0.0; 3], 6.0));
        let to_sun = if term.is_parallax() {
            spawn_graph_object(world, floor, surfaced, Mat4::IDENTITY, 9.0, term.hash())
                .expect("floor");
            Vec3::new(0.35, 1.0, -0.15)
        } else {
            spawn_object(world, floor, ground, Mat4::IDENTITY, 9.0).expect("floor");
            let card = spawn_mesh(world, card_mesh(0.45));
            // Turned every way the eye still sees, so a term that follows the
            // surface's normal and one that does not give different pictures.
            for (row, pitch) in [-35.0_f32, 0.0, 35.0].into_iter().enumerate() {
                for (column, yaw) in [-55.0_f32, -25.0, 0.0, 25.0, 55.0].into_iter().enumerate() {
                    let at = Vec3::new((column as f32 - 2.0) * 1.1, 0.6 + row as f32 * 1.1, 0.0);
                    let turn = Quat::from_rotation_y(yaw.to_radians())
                        * Quat::from_rotation_x(pitch.to_radians());
                    spawn_graph_object(
                        world,
                        card,
                        surfaced,
                        Mat4::from_rotation_translation(turn, at),
                        0.65,
                        term.hash(),
                    )
                    .expect("card");
                }
            }
            // Behind the cards, above: the light through them reaches the eye.
            Vec3::new(0.25, 0.5, -1.0)
        }
        .normalize();
        spawn_light(
            world,
            GpuLight {
                direction_outer: [-to_sun.x, -to_sun.y, -to_sun.z, 0.0],
                color_intensity: [1.0, 0.96, 0.9, 4.0],
                shadow_index: u32::MAX,
                light_type: LightType::Directional as u32,
                ..Default::default()
            },
        );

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
            queue,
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
            WindowEvent::RedrawRequested => {
                let size = state.window.inner_size();
                let (eye, target) = if self.term.is_parallax() {
                    (Vec3::new(0.0, 2.2, 4.0), Vec3::ZERO)
                } else {
                    (Vec3::new(0.0, 1.7, 6.0), Vec3::new(0.0, 1.6, 0.0))
                };
                let camera = Camera::perspective_look_at(
                    eye,
                    target,
                    Vec3::Y,
                    std::f32::consts::FRAC_PI_4,
                    size.width as f32 / size.height.max(1) as f32,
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
