//! Lights in the level editor: the hierarchy icon, the Create menu's
//! lights, the environment mixer's lights and reflection captures, and its
//! starter setups (a sky and a tuned sun), which the plugin's root registers
//! through the level editor's extension points (`ui_level_editor::extend`).
//! Every add is one undoable command through the editor's commands; the
//! components are this plugin's.

use engine_backend::scene::SceneWorldExt as _;
use lights_component::{LightComponent, LightType as Shape, ReflectionCaptureComponent};
use pulsar_scenedb::World;
use ui_level_editor::LevelEditorState;
use ui_level_editor::commands::{CommandResult, SceneCommand, TypedComponent, execute_command};
use ui_level_editor::extend::{add_object, create};
use ui_level_editor::scene_edit::{ObjectType, Transform};

// ── Hierarchy ───────────────────────────────────────────────────────────────

/// The hierarchy's icon for an object holding a light.
pub fn object_icon(
    world: &World,
    object: pulsar_scenedb::Entity,
) -> Option<(ui::IconName, gpui::Hsla)> {
    engine_backend::scene::attachments::instances(world, object)
        .iter()
        .any(|instance| world.get::<LightComponent>(*instance).is_some())
        .then_some((
            ui::IconName::LightBulb,
            ui::hierarchical_tree::tree_colors::SPECIAL_YELLOW,
        ))
}

// ── Create menu ─────────────────────────────────────────────────────────────

/// A new light of `shape` as the editor adds it. A directional light reads its
/// intensity as lux, where the component's default of 1000 whites out the view:
/// it starts at 2, a usable sun.
fn new_light(shape: Shape) -> LightComponent {
    let mut light = LightComponent::default();
    light.general.light_type = shape;
    if shape == Shape::Directional {
        light.intensity.intensity = 2.0;
    }
    light
}

/// The Create menu's light of `shape`: enabled, at the origin.
fn menu_light(state: &mut LevelEditorState, name: &str, shape: Shape) -> CommandResult {
    let mut light = new_light(shape);
    light.general.enabled = true;
    add_object(
        state,
        name,
        ObjectType::Empty,
        Transform::default(),
        vec![TypedComponent::new(light)],
    )
}

/// One of the Create menu's lights.
pub struct MenuLight {
    /// The entry's stable id.
    pub id: &'static str,
    /// The Create menu's text.
    pub menu_label: fn() -> String,
    /// Its place in the menu (lights are the 100s).
    pub order: i32,
    /// Add it as one undoable command.
    pub create: fn(&mut LevelEditorState) -> CommandResult,
}

/// The Create menu's lights.
pub const MENU_LIGHTS: [MenuLight; 4] = [
    MenuLight {
        id: "light_point",
        menu_label: || rust_i18n::t!("LevelEditor.Create.PointLight").to_string(),
        order: 100,
        create: |state| menu_light(state, "Point Light", Shape::Point),
    },
    MenuLight {
        id: "light_spot",
        menu_label: || rust_i18n::t!("LevelEditor.Create.SpotLight").to_string(),
        order: 110,
        create: |state| menu_light(state, "Spot Light", Shape::Spot),
    },
    MenuLight {
        id: "light_directional",
        menu_label: || rust_i18n::t!("LevelEditor.Create.DirectionalLight").to_string(),
        order: 120,
        create: |state| menu_light(state, "Directional Light", Shape::Directional),
    },
    MenuLight {
        id: "light_rect",
        menu_label: || rust_i18n::t!("LevelEditor.Create.RectLight").to_string(),
        order: 130,
        create: add_rect_light,
    },
];

/// The Create menu's rect light: a one-sided metre square, enabled, at the
/// origin.
fn add_rect_light(state: &mut LevelEditorState) -> CommandResult {
    let mut light = LightComponent::default();
    light.general.enabled = true;
    light.general.light_type = Shape::Area;
    light.attenuation.area_shape = lights_component::AreaShape::Rect;
    add_object(
        state,
        "Rect Light",
        ObjectType::Empty,
        Transform::default(),
        vec![TypedComponent::new(light)],
    )
}

// ── Environment mixer ───────────────────────────────────────────────────────

/// The mixer's light of `shape`.
fn environment_light(state: &mut LevelEditorState, name: &str, shape: Shape) -> CommandResult {
    let light = new_light(shape);
    add_object(
        state,
        name,
        ObjectType::Empty,
        Transform::default(),
        vec![TypedComponent::new(light)],
    )
}

/// The level has no sun yet (several directional lights are allowed; the
/// mixer offers the first).
pub fn no_sun(world: &World) -> bool {
    lights_component::directional_lights(world).is_empty()
}

/// The mixer's point light: a default light.
pub fn add_environment_point_light(state: &mut LevelEditorState) -> CommandResult {
    add_object(
        state,
        "Point Light",
        ObjectType::Empty,
        Transform::default(),
        vec![TypedComponent::new(LightComponent::default())],
    )
}

/// The mixer's spot light.
pub fn add_environment_spot_light(state: &mut LevelEditorState) -> CommandResult {
    environment_light(state, "Spot Light", Shape::Spot)
}

/// The mixer's directional light (offered while the level has no sun,
/// [`no_sun`]).
pub fn add_environment_directional_light(state: &mut LevelEditorState) -> CommandResult {
    environment_light(state, "Directional Light", Shape::Directional)
}

/// The mixer's reflection capture: a default capture.
pub fn add_reflection_capture(state: &mut LevelEditorState) -> CommandResult {
    add_object(
        state,
        "Reflection Capture",
        ObjectType::Empty,
        Transform::default(),
        vec![TypedComponent::new(ReflectionCaptureComponent::default())],
    )
}

// ── Starter setups ──────────────────────────────────────────────────────────

/// A starter sun: colour, intensity and rotation (degrees).
struct Sun {
    color: [f32; 4],
    intensity: f32,
    rotation: [f32; 3],
}

/// The sky object's class (the sky plugin's, named, not linked): the sky
/// rig's lights sit on the object that holds it.
const SKY_CLASS: &str = "AtmosphereComponent";

/// The object holding the level's sky (`SKY_CLASS`), by its stable id.
fn sky_object(world: &World) -> Option<String> {
    let instance = world
        .query::<&engine_backend::scene::attachments::ComponentMeta>()
        .find(|(_, meta)| meta.class_name == SKY_CLASS)
        .map(|(instance, _)| instance)?;
    let owner = engine_backend::scene::attachments::owner_of(world, instance)?;
    world.stable_id_of(owner).map(str::to_string)
}

/// The `ordinal`th enabled directional light on the sky object, as its
/// selection address (object id, component index).
fn sky_directional_light(world: &World, ordinal: usize) -> Option<(String, usize)> {
    let object_id = sky_object(world)?;
    let owner = world.entity_for(&object_id)?;
    engine_backend::scene::attachments::instances(world, owner)
        .into_iter()
        .enumerate()
        .filter(|(_, instance)| {
            world
                .get::<LightComponent>(*instance)
                .is_some_and(lights_component::is_directional)
                && engine_backend::scene::attachments::is_enabled(world, *instance)
        })
        .nth(ordinal)
        .map(|(component_index, _)| (object_id.clone(), component_index))
}

/// The sky rig's sun: directional, 2 lux·sr, 35° up.
pub fn default_sun_light() -> LightComponent {
    let mut sun = LightComponent::default();
    sun.general.light_type = Shape::Directional;
    sun.intensity.intensity = 2.0;
    sun.advanced.rotation_offset = [35.0, 0.0, 0.0];
    sun
}

/// The sky rig's moon: a dim, cool directional light drawn as a textured
/// disk.
pub fn default_moon_light() -> LightComponent {
    let mut moon = LightComponent::default();
    moon.general.light_type = Shape::Directional;
    moon.color.color = [0.68, 0.76, 1.0, 1.0];
    moon.intensity.intensity = 0.025;
    moon.advanced.rotation_offset = [18.0, 0.0, 112.0];
    moon.emitter_disk.disk_enabled = true;
    moon.emitter_disk.texture = lights_component::EmitterDiskTexture::MoonSolarSystemScopeCCBY40;
    moon.emitter_disk.angular_radius_degrees = 2.5;
    moon
}

/// The sky rig's lights: a sun and a moon on the sky object, each added
/// when missing.
fn ensure_sky_lights(state: &mut LevelEditorState) -> bool {
    let Some(sky) = sky_object(&state.scene.world()) else {
        return false;
    };
    let mut changed = false;
    for (ordinal, light) in [default_sun_light(), default_moon_light()]
        .into_iter()
        .enumerate()
    {
        if sky_directional_light(&state.scene.world(), ordinal).is_some() {
            continue;
        }
        changed |= execute_command(
            state,
            SceneCommand::AddComponent {
                id: sky.clone(),
                class_name: "LightComponent".into(),
                value: Some(Box::new(light)),
            },
        )
        .changed;
    }
    changed
}

/// Ensure the sky rig (a sky, when the project has one to add, with its sun
/// and moon) exists, then tune the sun through normal undoable component
/// commands. Without a sky plugin, the sun is a directional light of its own.
fn apply_sun(state: &mut LevelEditorState, sun: Sun) -> CommandResult {
    // The sky plugin's entry, when enabled: refused when the level has one.
    let mut changed = create(state, "sky").changed;
    changed |= ensure_sky_lights(state);

    let rigged = sky_directional_light(&state.scene.world(), 0);
    let (object_id, component_index) = match rigged {
        Some(sun) => sun,
        None => {
            let existing = lights_component::directional_lights(&state.scene.world())
                .first()
                .and_then(|instance| {
                    let world = state.scene.world();
                    let owner = engine_backend::scene::attachments::owner_of(&world, *instance)?;
                    let id = world.stable_id_of(owner)?.to_string();
                    let index = engine_backend::scene::attachments::instances(&world, owner)
                        .iter()
                        .position(|candidate| candidate == instance)?;
                    Some((id, index))
                });
            match existing {
                Some(sun) => sun,
                None => {
                    let result = create(state, "light_directional");
                    changed |= result.changed;
                    let Some(id) = result.affected_ids.first().cloned() else {
                        return result;
                    };
                    let index = ui_level_editor::scene_edit::components::get_component_class_names(
                        &state.scene.world(),
                        &id,
                    )
                    .iter()
                    .position(|name| name == "LightComponent")
                    .unwrap_or(0);
                    (id, index)
                }
            }
        }
    };

    let set = |state: &mut LevelEditorState, prop: &str, value: Box<dyn std::any::Any + Send>| {
        execute_command(
            state,
            SceneCommand::SetComponentProperty {
                id: object_id.clone(),
                class_name: "LightComponent".into(),
                component_index,
                prop_name: prop.into(),
                value,
            },
        )
        .changed
    };
    changed |= set(state, "color.color", Box::new(sun.color));
    changed |= set(state, "intensity.intensity", Box::new(sun.intensity));
    // The light's own direction (the rig's lights share the sky object's
    // transform).
    changed |= set(state, "advanced.rotation_offset", Box::new(sun.rotation));

    if changed {
        CommandResult::ok(vec![])
    } else {
        CommandResult::noop("This environment preset is already applied")
    }
}

/// The clear-day starter setup: the sky rig with a high, warm-white sun.
pub fn apply_clear_day(state: &mut LevelEditorState) -> CommandResult {
    apply_sun(
        state,
        Sun {
            color: [1.0, 0.96, 0.88, 1.0],
            intensity: 2.0,
            rotation: [35.0, 25.0, 0.0],
        },
    )
}

/// The golden-hour starter setup: the sky rig with a low, orange sun.
pub fn apply_golden_hour(state: &mut LevelEditorState) -> CommandResult {
    apply_sun(
        state,
        Sun {
            color: [1.0, 0.58, 0.32, 1.0],
            intensity: 2.0,
            rotation: [8.0, 285.0, 0.0],
        },
    )
}

/// The overcast starter setup: the sky rig with a steep, cool sun.
pub fn apply_overcast(state: &mut LevelEditorState) -> CommandResult {
    apply_sun(
        state,
        Sun {
            color: [0.72, 0.82, 1.0, 1.0],
            intensity: 2.0,
            rotation: [55.0, 20.0, 0.0],
        },
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_new_sun_does_not_start_at_the_local_lights_intensity() {
        assert_eq!(new_light(Shape::Directional).intensity.intensity, 2.0);
        assert_eq!(
            new_light(Shape::Point).intensity.intensity,
            LightComponent::default().intensity.intensity
        );
    }
}
