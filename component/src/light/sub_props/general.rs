use engine_class_derive::engine_class;
use serde_json::Value;

use super::super::{LightType, light_type_to_gpu_u32};
use helio_component::components::ObjectMovability;

#[engine_class(no_register, clone, debug, serialize, deserialize)]
#[category("General", category_color = "#F4C542")]
// Fields added later load from levels saved before them.
#[serde(default)]
pub struct GeneralLightProps {
    /// Uploaded as 0/1: a disabled light keeps its GPU row, marked absent,
    /// so its presence is data rather than whether a row exists.
    #[property(category = "General", replicated)]
    #[gpu(as = u32, with = enabled_to_gpu_u32)]
    pub enabled: bool,
    /// Whether the editor's viewports mark the light with its icon (which
    /// also selects it on a click). Off, it lights the scene and nothing else.
    #[property(category = "General")]
    pub editor_icon: bool,
    // `helio_light_api::LightType`'s number (`light_type_to_gpu_u32`),
    // computed once at mirror-build time.
    #[property(category = "General")]
    #[gpu(as = u32, with = light_type_to_gpu_u32)]
    pub light_type: LightType,
    /// See [`ObjectMovability`] (Pulsar-Native#837); read through
    /// [`helio_component::components::object_movability`].
    #[property(category = "General")]
    #[serde(default)]
    pub movability: ObjectMovability,
}

impl Default for GeneralLightProps {
    fn default() -> Self {
        Self {
            enabled: true,
            editor_icon: true,
            light_type: LightType::Point,
            movability: ObjectMovability::Static,
        }
    }
}

fn enabled_to_gpu_u32(enabled: bool) -> u32 {
    u32::from(enabled)
}

impl GeneralLightProps {
    pub(crate) fn apply_from_component_data(&mut self, obj: &serde_json::Map<String, Value>) {
        if let Some(v) = obj.get("enabled").and_then(|v| v.as_bool()) {
            self.enabled = v;
        }
        if let Some(v) = obj.get("editor_icon").and_then(|v| v.as_bool()) {
            self.editor_icon = v;
        }
        if let Some(ix) = obj.get("light_type").and_then(|v| v.as_u64()) {
            self.light_type = match ix {
                0 => LightType::Directional,
                1 => LightType::Point,
                2 => LightType::Spot,
                3 => LightType::Area,
                _ => self.light_type,
            };
        }
        if let Some(v) = obj
            .get("movability")
            .and_then(|v| serde_json::from_value::<ObjectMovability>(v.clone()).ok())
        {
            self.movability = v;
        }
    }
}
