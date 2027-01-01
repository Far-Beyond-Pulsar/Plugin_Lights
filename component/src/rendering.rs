//! The GPU half of the lights: their join, the features and settings that draw with them, and their editor icon.

use super::*;

use engine_backend::scene::helio_bridge::ObjectJoinContext;
use helio_pass_light_cull::scene_rows::{LightJoin, LightJoinKeys};
use pulsar_scenedb::gpu::BufferKey;

/// The lights' join over the engine's rows: the light list from the light
/// instances' source rows ([`LIGHT_SOURCES_BUFFER`]), placed by their
/// owners; in the editor, a light icon a light.
pub fn light_join(
    device: &wgpu::Device,
    context: &ObjectJoinContext,
) -> Box<dyn helio_scene_join::SceneDerivation> {
    Box::new(LightJoin::new(
        device,
        LightJoinKeys {
            owners: context.owners,
            generations: context.generations,
            hidden: context.hidden,
            transforms: context.transforms,
            light_sources: BufferKey::of(LIGHT_SOURCES_BUFFER),
        },
        context.editor,
    ))
}

/// Registers the light source rows' SceneDB columns the join reads.
pub fn register_columns(
    store: &mut pulsar_scenedb::gpu::SceneGpuStore,
    device: &std::sync::Arc<wgpu::Device>,
) {
    LightSourceRow::register_gpu_columns_growable(store, 64, device);
}

/// The lights' features: the shadow views, the light binning, the light
/// sampler and deferred lighting. (The editor's light icons are drawn by the viewport
/// icon plugin: [`LIGHT_ICON_PNG`].)
pub fn render_features() -> helio_feature_api::FeatureSet {
    helio_feature_api::FeatureSet::new()
        .with(helio_pass_shadow_matrix::ShadowViewsFeature)
        .with(helio_pass_light_cull::LightCullFeature)
        .with(helio_pass_light_sampler::LightSamplerFeature)
        .with(helio_pass_deferred_light::DeferredLightingFeature)
        .with(helio_pass_light_direct::DirectLightFeature)
        // What the direct pass's signals are filtered by.
        .with(helio_pass_denoise::DenoiseFeature)
        .with(helio_pass_baked_light::BakedLightingFeature)
}

/// The editor's light icon.
pub const LIGHT_ICON_PNG: &[u8] = include_bytes!("../spotlight.png");

/// The buffer the lights' join publishes their icons under.
pub const LIGHT_ICON_ROWS: &str = view_icons_api::BILLBOARD_INSTANCES.name();

/// The light icon's pixel size, which fits it to its bounds.
pub fn light_icon_dimensions() -> [f32; 2] {
    static DIMENSIONS: std::sync::OnceLock<[f32; 2]> = std::sync::OnceLock::new();
    *DIMENSIONS.get_or_init(|| {
        image::load_from_memory(LIGHT_ICON_PNG)
            .map(|image| [image.width() as f32, image.height() as f32])
            .unwrap_or([1.0, 1.0])
    })
}

/// A light object's editor icon (its billboard, which picking tests): the
/// light image's aspect at the join's billboard size.
pub fn light_icon(world: &World, object: Entity) -> Option<[f32; 2]> {
    attachments::instances(world, object)
        .into_iter()
        .any(|instance| {
            world
                .get::<LightComponent>(instance)
                .is_some_and(|light| light.general.editor_icon)
        })
        .then(|| {
            let [width, height] = light_icon_dimensions();
            let scale = view_icons_api::ICON_SCREEN_SIZE / width.max(height);
            [width * scale, height * scale]
        })
}

/// The shadows', the direct pass's and the denoiser's settings from the
/// project's.
pub fn configure_renderer(config: helio::RendererConfig) -> helio::RendererConfig {
    use engine_backend::subsystems::render::helio_renderer::project_settings;
    config
        .with_feature(helio_light_api::ShadowSettings::from_settings(
            &project_settings::resolved(&helio_light_api::SHADOWS),
        ))
        .with_feature(helio_light_api::DirectSettings::from_settings(
            &project_settings::resolved(&helio_light_api::DIRECT),
        ))
        .with_feature(helio_pass_denoise::DenoiseSettings::from_settings(
            &project_settings::resolved(&helio::helio_settings::DENOISE),
        ))
}
