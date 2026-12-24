//! The lights' shadow views and shadow atlas as a feature: before
//! `Phase::ShadowCasters`, computes view-projection matrices and residency
//! (`ShadowMatrixPass`), opens `Phase::ShadowCasters` owning the depth and
//! transmittance atlases (`ShadowAtlasPass`), and closes `Phase::ShadowCasters`
//! retiring serviced faces (`ShadowAtlasRetirePass`).
//!
//! Membership is conditional on the graph: on the ray tier with
//! `DirectQuality::Resampled` and no consumer demanding `SHADOW_ATLAS`, none
//! of the shadow atlas passes build (and caster drawers build nothing).

use std::sync::Arc;

use helio_feature_api::{pass_node, BuildEnv, Feature, FeatureRegistrar};
use helio_frame_api::lighting::sun_transmittance::{self, LOW_MEDIA_ORDER};
use helio_frame_api::rays::stream::RegisterRayTracer;
use helio_frame_api::{FrameNode, Phase, Slot};
use helio_light_api::{
    DirectQuality, DirectSettings, GpuShadowMatrix, LightDirtyFlags, ShadowAtlasControl,
    ShadowAtlasDemand, ShadowDirtyBuffers, ShadowSettings, SunMode, MAX_SHADOW_CASTERS,
    MAX_SHADOW_FACES,
};

use crate::{LowMediaPass, ShadowAtlasPass, ShadowAtlasRetirePass, ShadowMatrixPass};

/// The lights' shadow views and shadow atlas ([`crate`]).
pub struct ShadowViewsFeature;

/// The shadow settings this graph is built with.
fn shadow_settings(env: &BuildEnv<'_>) -> ShadowSettings {
    env.setting::<ShadowSettings>().copied().unwrap_or_default()
}

/// Whether this graph build requires the shadow atlas and shadow view passes.
///
/// Built only when:
/// - hardware ray queries are unavailable (`!ray_queries_supported(env)` — the
///   atlas occlusion tracer answers occlusion streams from the atlas), OR
/// - direct lighting uses the closed form (`DirectQuality::Analytic`) or is
///   disabled (`!DirectSettings::enabled`), OR
/// - sun shadows explicitly request cascaded shadow maps (`SunMode::Maps`), OR
/// - the graph uses the forward lighting model (`model::FORWARD`), OR
/// - the view is a secondary capture (`!is_primary()`) or secondary capture
///   views are enabled (`captures_enabled(env)`), OR
/// - a feature or host explicitly demanded the atlas via [`ShadowAtlasDemand`], OR
/// - the build is the render graph pin probe (`PinProbe`).
///
/// On the ray tier with `DirectQuality::Resampled` and no capture/explicit
/// demand, returns `false` so no shadow atlas VRAM or passes are scheduled.
pub fn shadow_atlas_needed(env: &mut BuildEnv<'_>) -> bool {
    // The pin probe reads the atlas passes' declarations on any device.
    if env.setting::<helio_feature_api::PinProbe>().is_some()
        || !helio_feature_api::ray_queries_supported(env)
    {
        return true;
    }
    let direct = env.setting::<DirectSettings>().copied().unwrap_or_default();
    if !direct.enabled || direct.quality == DirectQuality::Analytic {
        return true;
    }
    let shadows = shadow_settings(env);
    if shadows.sun_mode == SunMode::Maps {
        return true;
    }
    if helio_frame_api::lighting::lighting_model(env)
        == Some(helio_frame_api::lighting::model::FORWARD)
    {
        return true;
    }
    if !helio_frame_api::view::view_of(env).is_primary()
        || helio_frame_api::view::captures_enabled(env)
    {
        return true;
    }
    if env
        .shared_existing::<ShadowAtlasDemand>()
        .is_some_and(|d| d.is_demanded())
    {
        return true;
    }
    false
}

/// SceneDB's buffer under `key`, or an empty stand-in of `fallback_size`
/// bytes while the scene has none.
fn scene_buffer_or_dummy(
    scene_db: &pulsar_scenedb::gpu::GpuMirrorHandle,
    device: &wgpu::Device,
    key: pulsar_scenedb::gpu::BufferKey,
    label: &str,
    fallback_size: u64,
) -> pulsar_scenedb::gpu::BufferHandle {
    scene_db
        .store()
        .resolve_buffer_handle(key)
        .unwrap_or_else(|| pulsar_scenedb::gpu::BufferHandle {
            buffer: device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size: fallback_size.max(4),
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }),
            epoch: 0,
            row_bytes: 0,
            content_generation: 0,
        })
}

/// Shared holder between the `shadow_atlas` (opener) and `shadow_atlas_retire`
/// (closer) nodes in a single graph build.
struct PendingRetirePass(Option<ShadowAtlasRetirePass>);

impl Feature for ShadowViewsFeature {
    fn id(&self) -> &'static str {
        "helio.lights.shadow_views"
    }

    fn register(&self, registrar: &mut FeatureRegistrar<'_>) {
        registrar.consumes(helio_light_api::SCENE_LIGHTS);
        registrar.occlusion_tracer(crate::atlas_tracer::tracer());
        // Hot reload swaps the matrix pass, atlas pass, and retire pass with
        // every pass sharing the dirty flags / buffers.
        registrar.swappable::<LowMediaPass>();
        registrar.swap_shares::<LightDirtyFlags, ShadowMatrixPass>();
        registrar.swap_shares::<LightDirtyFlags, ShadowAtlasPass>();
        registrar.swap_shares::<LightDirtyFlags, ShadowAtlasRetirePass>();

        registrar.node(
            pass_node(
                "low_media",
                "Shadows: Media In The Scene",
                "Passes: Scene Prep",
                "Places the maps of what the media in the scene take from the sun, for the media to draw into.",
                |build| {
                    if !sun_transmittance::has_casters(build.env) {
                        return Ok(());
                    }
                    let maps = sun_transmittance::request(build.env);
                    let pass = LowMediaPass::new(build.env.device, maps);
                    build.graph.add_pass(Box::new(pass));
                    Ok(())
                },
            )
            .once_per_frame()
            .in_slot(Slot::Prepare, LOW_MEDIA_ORDER),
        );

        registrar.node(
            pass_node(
                "shadow_matrix",
                "Shadows: Light Matrices",
                "Passes: Scene Prep",
                "Computes view-depth cascade splits and view-projection matrices of every shadow-casting light face.",
                |build| {
                    if !shadow_atlas_needed(build.env) {
                        return Ok(());
                    }
                    let device = build.env.device;
                    let (budget, atlas_size) = shadow_settings(build.env)
                        .atlas(device.limits().max_texture_dimension_2d)?;
                    let scene_db = build
                        .env
                        .require::<pulsar_scenedb::gpu::GpuMirrorHandle>()?
                        .clone();
                    let lights = scene_buffer_or_dummy(
                        &scene_db,
                        device,
                        pulsar_scenedb::gpu::BufferKey::of(helio_light_api::LIGHT_LIST),
                        "SceneDB Lights",
                        96,
                    );
                    let matrices = device.create_buffer(&wgpu::BufferDescriptor {
                        label: Some("Shadow Matrices"),
                        size: MAX_SHADOW_FACES as u64
                            * std::mem::size_of::<GpuShadowMatrix>() as u64,
                        usage: wgpu::BufferUsages::STORAGE
                            | wgpu::BufferUsages::COPY_DST
                            | wgpu::BufferUsages::COPY_SRC,
                        mapped_at_creation: false,
                    });
                    let dirty = LightDirtyFlags::new(device);
                    let dirty_buffers = ShadowDirtyBuffers::new(device);
                    let control = ShadowAtlasControl::default();
                    let hashes = device.create_buffer(&wgpu::BufferDescriptor {
                        label: Some("Shadow Hashes"),
                        size: MAX_SHADOW_CASTERS as u64 * 6 * 4,
                        usage: wgpu::BufferUsages::STORAGE,
                        mapped_at_creation: false,
                    });
                    let direct = build
                        .env
                        .shared(helio_light_api::DirectBuilt::default)
                        .clone();
                    let demand = build.env.shared(ShadowAtlasDemand::default).clone();
                    build.graph.add_pass(Box::new(
                        ShadowMatrixPass::new(
                            device,
                            &lights.buffer,
                            &matrices,
                            build.env.camera_buffer,
                            &dirty.0,
                            &hashes,
                            atlas_size,
                        )
                        .with_budget(budget)
                        .with_direct(direct)
                        .with_demand(demand),
                    ));
                    build.env.shared(|| dirty);
                    build.env.shared(|| dirty_buffers);
                    build.env.shared(|| control);
                    Ok(())
                },
            )
            .once_per_frame()
            .before_phase(Phase::ShadowCasters, -100),
        );

        registrar.node(
            pass_node(
                "shadow_atlas",
                "Shadows: Atlas",
                "Passes: Scene Prep",
                "Owns the tiled shadow atlases, schedules dirty faces, clears stale pages, and publishes atlas targets for Phase::ShadowCasters drawers.",
                |build| {
                    let Some(dirty_buffers) = build
                        .env
                        .shared_existing::<ShadowDirtyBuffers>()
                        .cloned()
                    else {
                        return Ok(());
                    };
                    let control = build
                        .env
                        .shared(ShadowAtlasControl::default)
                        .clone();
                    let settings = shadow_settings(build.env);
                    let (_, atlas_size) =
                        settings.atlas(build.env.device.limits().max_texture_dimension_2d)?;
                    let (atlas_pass, retire_pass) = ShadowAtlasPass::new_pair(
                        build.env.device,
                        atlas_size,
                        dirty_buffers,
                        control,
                        settings.glass_thickness,
                    );
                    build.graph.add_pass(Box::new(atlas_pass));
                    build.env.shared(|| PendingRetirePass(None)).0 = Some(retire_pass);
                    Ok(())
                },
            )
            .once_per_frame()
            .opens(Phase::ShadowCasters, 0),
        );

        registrar.node(
            pass_node(
                "shadow_atlas_retire",
                "Shadows: Retire Atlas",
                "Passes: Scene Prep",
                "Swaps completed spread static redraws and publishes serviced shadow matrices after all Phase::ShadowCasters drawers finish.",
                |build| {
                    let Some(retire) = build
                        .env
                        .shared_existing::<PendingRetirePass>()
                        .and_then(|slot| slot.0.take())
                    else {
                        return Ok(());
                    };
                    build.graph.add_pass(Box::new(retire));
                    Ok(())
                },
            )
            .once_per_frame()
            .drawer(Phase::ShadowCasters, 100),
        );
    }
}

#[allow(dead_code)]
fn _assert_send_sync() {
    fn is_arc_ok<T: Send + Sync>() {}
    is_arc_ok::<Arc<ShadowAtlasControl>>();
}
