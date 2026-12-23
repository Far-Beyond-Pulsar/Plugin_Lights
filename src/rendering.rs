//! What the lights plugin registers for a game that draws (and the editor). A
//! dedicated server is built without it.

use engine_backend::scene::ObjectJoinRegistration;
use engine_backend::subsystems::render::RenderFeatureRegistration;
use engine_backend::subsystems::render::helio_renderer::{
    ViewIconImageRegistration, ViewIconRegistration,
};
use pulsar_settings::project::rendering::SettingsGroupRegistration;

pub(crate) fn build(p: &mut pulsar_plugins::PluginBuilder) {
    // The shadow views, the light binning, the light sampler, deferred
    // lighting and the billboards, configured from the project's shadow settings.
    p.add(RenderFeatureRegistration {
        origin: p.origin(),
        features: lights_component::render_features,
        configure: lights_component::configure_renderer,
    });

    // The project's `shadows` settings group.
    p.add(SettingsGroupRegistration {
        origin: p.origin(),
        group: &helio_light_api::SHADOWS,
    });

    // The project's `direct` settings group (the direct pass).
    p.add(SettingsGroupRegistration {
        origin: p.origin(),
        group: &helio_light_api::DIRECT,
    });

    // The lights' join: the light list, its directional light and the editor's
    // light icons, after the meshes' join (a light reads no mesh row, but the
    // meshes' join is the group's first by convention).
    p.add(ObjectJoinRegistration {
        origin: p.origin(),
        name: "lights",
        order: 100,
        owner_bounds: None,
        register_columns: lights_component::register_columns,
        derivation: lights_component::light_join,
    });

    // The light icons' image, drawn over the rows the lights' join publishes.
    p.add(ViewIconImageRegistration {
        origin: p.origin(),
        name: "lights.icon",
        rows: lights_component::LIGHT_ICON_ROWS,
        png: lights_component::LIGHT_ICON_PNG,
    });

    // A light object's billboard, which picking tests instead of a box.
    p.add(ViewIconRegistration {
        origin: p.origin(),
        name: "lights.icons",
        icon: lights_component::light_icon,
    });
}
