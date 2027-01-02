//! What the lights plugin registers for the editor (the `editor` feature):
//! its level editor entries and the lights of imported models.

use engine_backend::subsystems::render::EditorLinesRegistration;
use lights_editor::bake::{LightingMode, ai_tools};
use lights_editor::{labels, level_editor};
use ui_level_editor::extend::{
    AiToolNamespace, CreateEntry, EnvironmentListing, EnvironmentPreset, ObjectIconRegistration,
    ToolModeRegistration,
};

/// The Create menu's lights ([`level_editor::MENU_LIGHTS`]).
macro_rules! menu_lights {
    ($p:expr; $($index:literal),*) => {$(
        $p.add(CreateEntry {
            origin: $p.origin(),
            id: level_editor::MENU_LIGHTS[$index].id,
            menu_label: Some(level_editor::MENU_LIGHTS[$index].menu_label),
            environment_label: None,
            quick_add: None,
            offered: None,
            order: level_editor::MENU_LIGHTS[$index].order,
            create: level_editor::MENU_LIGHTS[$index].create,
        });
    )*};
}

/// Everything the plugin registers for the editor.
pub(crate) fn build(p: &mut pulsar_plugins::PluginBuilder) {
    // ── Baking ──────────────────────────────────────────────────────────────

    p.add(ToolModeRegistration {
        origin: p.origin(),
        id: "lights.baking",
        order: 40,
        make: || Box::new(LightingMode),
    });
    p.add(AiToolNamespace {
        origin: p.origin(),
        namespace: ai_tools::AI_TOOL_NAMESPACE,
    });

    p.add(EditorLinesRegistration {
        origin: p.origin(),
        name: "lights.selection_guides",
        new: |_| Box::new(lights_editor::selection_guides::SelectionGuides::default()),
    });

    // ── Import ──────────────────────────────────────────────────────────────

    // Lights for the lamps of an imported model.
    p.add(asset_import::ImportCompanionRegistration {
        origin: p.origin(),
        companion: &lights_editor::model_lights::LightsOfModel,
    });

    // ── Hierarchy ───────────────────────────────────────────────────────────

    // An object holding a light shows as one.
    p.add(ObjectIconRegistration {
        origin: p.origin(),
        id: "lights",
        order: 100,
        icon: level_editor::object_icon,
    });

    // ── Create menu ─────────────────────────────────────────────────────────

    menu_lights!(p; 0, 1, 2, 3);

    // ── Environment mixer ───────────────────────────────────────────────────

    p.add(CreateEntry {
        origin: p.origin(),
        id: "environment_point_light",
        menu_label: None,
        environment_label: Some(labels::point_light),
        quick_add: None,
        offered: None,
        order: 400,
        create: level_editor::add_environment_point_light,
    });

    p.add(CreateEntry {
        origin: p.origin(),
        id: "environment_spot_light",
        menu_label: None,
        environment_label: Some(labels::spot_light),
        quick_add: None,
        offered: None,
        order: 401,
        create: level_editor::add_environment_spot_light,
    });

    // Offered while the level has no sun.
    p.add(CreateEntry {
        origin: p.origin(),
        id: "environment_directional_light",
        menu_label: None,
        environment_label: Some(labels::directional_light),
        quick_add: None,
        offered: Some(level_editor::no_sun),
        order: 402,
        create: level_editor::add_environment_directional_light,
    });

    p.add(CreateEntry {
        origin: p.origin(),
        id: "environment_reflection_capture",
        menu_label: None,
        environment_label: Some(labels::reflection_capture),
        quick_add: None,
        offered: None,
        order: 440,
        create: level_editor::add_reflection_capture,
    });

    // The mixer lists the level's lights and reflection captures.
    p.add(EnvironmentListing {
        origin: p.origin(),
        class_name: "LightComponent",
        label: labels::light,
        order: 0,
        create_entry: Some("environment_point_light"),
    });

    p.add(EnvironmentListing {
        origin: p.origin(),
        class_name: "ReflectionCaptureComponent",
        label: labels::reflection_capture,
        order: 40,
        create_entry: Some("environment_reflection_capture"),
    });

    // A time of day is added to the object it stands the sun of.
    p.add(EnvironmentListing {
        origin: p.origin(),
        class_name: "TimeOfDayComponent",
        label: labels::time_of_day,
        order: 42,
        create_entry: None,
    });

    // ── Starter setups ──────────────────────────────────────────────────────

    // A sky rig (a sky, when the project has one to add, with a sun and a moon)
    // and a tuned sun.
    p.add(EnvironmentPreset {
        origin: p.origin(),
        id: "clear_day",
        label: labels::clear_day,
        order: 0,
        apply: level_editor::apply_clear_day,
    });

    p.add(EnvironmentPreset {
        origin: p.origin(),
        id: "golden_hour",
        label: labels::golden_hour,
        order: 10,
        apply: level_editor::apply_golden_hour,
    });

    p.add(EnvironmentPreset {
        origin: p.origin(),
        id: "overcast",
        label: labels::overcast,
        order: 20,
        apply: level_editor::apply_overcast,
    });
}
