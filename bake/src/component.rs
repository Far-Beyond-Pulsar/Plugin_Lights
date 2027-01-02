use engine_class_derive::{engine_class, world_component};
use pulsar_reflection::Reflectable;
use pulsar_scene_model::attachments;
use pulsar_scenedb::{Entity, World};
use serde::{Deserialize, Serialize};

pub const BAKED_LIGHTING_CLASS_NAME: &str = "BakedLightingComponent";

/// Why a level has one bake.
pub const ONE_BAKE: &str = "The level already has baked lighting. A level has one bake.";

pulsar_world_registry::asset_path_type! {
    /// A level's baked light, project-relative. The packager follows
    /// properties whose names end in `_asset`.
    pub BakedLightingPath, empty = "Not baked yet", extensions = ["bakedlight"]
}

/// What a bake spends.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize, Reflectable)]
pub enum LightingQuality {
    /// To see where the light goes.
    Preview,
    /// To work with.
    #[default]
    Medium,
    /// To ship.
    High,
}

/// Holds the level's baked light: the light that bounces, on every surface
/// that never moves, and the picture each reflection capture mirrors. The
/// editor's Lighting mode bakes it.
#[engine_class(category = "Rendering", clone, debug, serialize, deserialize)]
#[serde(default)]
pub struct BakedLightingComponent {
    /// Better takes longer: a step up is several times the work.
    #[property]
    pub quality: LightingQuality,
    /// How fine the shadows and glows of the baked light are, times the
    /// quality's own. Twice as fine takes four times the memory and time.
    #[property(min = 0.1, max = 8.0, step = 0.1)]
    pub detail: f32,
    /// The baked light, relative to the project. The editor names and writes
    /// the file.
    #[property]
    pub light_asset: BakedLightingPath,
}

impl Default for BakedLightingComponent {
    fn default() -> Self {
        Self {
            quality: LightingQuality::default(),
            detail: 1.0,
            light_asset: BakedLightingPath::default(),
        }
    }
}

#[world_component]
impl BakedLightingComponent {}

/// The instance that holds the level's bake, and its value.
pub fn of(world: &World) -> Option<(Entity, &BakedLightingComponent)> {
    attachments::enabled_components::<BakedLightingComponent>(world)
        .next()
        .map(|(instance, _, held)| (instance, held))
}
