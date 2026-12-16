use engine_class_derive::engine_class;
use serde_json::Value;

pulsar_world_registry::asset_path_type! {
    /// A material asset a light projects.
    pub LightFunctionMaterialPath, empty = "No material", extensions = ["mat"]
}

pulsar_world_registry::asset_path_type! {
    /// An IESNA LM-63 photometric profile (`.ies`) shaping a light's angular emission.
    pub IesProfilePath, empty = "No IES profile", extensions = ["ies"]
}

#[engine_class(no_register, clone, debug, serialize, deserialize)]
#[category("Light Function", category_color = "#22D3EE", default_collapsed = true)]
// Fields added later load from levels saved before them.
#[serde(default)]
pub struct LightFunctionProps {
    #[property(category = "Light Function")]
    pub light_function_material: LightFunctionMaterialPath,
    #[property(category = "Light Function")]
    pub ies_profile: IesProfilePath,
    #[property(min = 0.05, max = 10.0, step = 0.05, category = "Light Function")]
    pub ies_angle_scale: f32,
    #[property(min = -360.0, max = 360.0, step = 1.0, category = "Light Function")]
    pub ies_angle_offset: f32,
    #[property(category = "Light Function")]
    pub light_function_scale: [f32; 3],
    #[property(min = 0.0, max = 100000.0, step = 10.0, category = "Light Function")]
    pub light_function_fade_distance: f32,
    #[property(min = 0.0, max = 10.0, step = 0.01, category = "Light Function")]
    pub light_function_disabled_brightness: f32,
}

impl Default for LightFunctionProps {
    fn default() -> Self {
        Self {
            light_function_material: LightFunctionMaterialPath::default(),
            ies_profile: IesProfilePath::default(),
            ies_angle_scale: 1.0,
            ies_angle_offset: 0.0,
            light_function_scale: [1.0, 1.0, 1.0],
            light_function_fade_distance: 0.0,
            light_function_disabled_brightness: 0.0,
        }
    }
}

impl LightFunctionProps {
    pub(crate) fn apply_from_component_data(&mut self, obj: &serde_json::Map<String, Value>) {
        if let Some(v) = obj.get("light_function_material").and_then(|v| v.as_str()) {
            self.light_function_material = v.into();
        }
        if let Some(v) = obj.get("ies_profile").and_then(|v| v.as_str()) {
            self.ies_profile = v.into();
        }
        if let Some(v) = obj.get("ies_angle_scale").and_then(|v| v.as_f64()) {
            self.ies_angle_scale = v as f32;
        }
        if let Some(v) = obj.get("ies_angle_offset").and_then(|v| v.as_f64()) {
            self.ies_angle_offset = v as f32;
        }
        if let Some(arr) = obj.get("light_function_scale").and_then(|v| v.as_array())
            && arr.len() >= 3
        {
            self.light_function_scale = [
                arr[0].as_f64().unwrap_or(1.0) as f32,
                arr[1].as_f64().unwrap_or(1.0) as f32,
                arr[2].as_f64().unwrap_or(1.0) as f32,
            ];
        }
        if let Some(v) = obj
            .get("light_function_fade_distance")
            .and_then(|v| v.as_f64())
        {
            self.light_function_fade_distance = v as f32;
        }
        if let Some(v) = obj
            .get("light_function_disabled_brightness")
            .and_then(|v| v.as_f64())
        {
            self.light_function_disabled_brightness = v as f32;
        }
    }
}
