use engine_class_derive::engine_class;
use serde_json::Value;

#[engine_class(no_register, clone, debug, serialize, deserialize)]
#[category("Color", category_color = "#FF8AAE")]
// Fields added later load from levels saved before them.
#[serde(default)]
pub struct ColorLightProps {
    #[property(category = "Color", replicated)]
    #[gpu]
    pub color: [f32; 4],
    /// Tint `color` by the light of a body as hot as `temperature_kelvin`.
    #[property(category = "Color")]
    pub use_temperature: bool,
    /// A candle is 1900, a warm bulb 2700, noon daylight about 5500 and a blue sky
    /// 10000 and up. The brightness stays what the intensity says.
    #[property(min = 1000.0, max = 20000.0, step = 50.0, category = "Color")]
    pub temperature_kelvin: f32,
    /// Toward green (-1) or magenta (1) of the temperature's own colour. Read with
    /// `use_temperature`.
    #[property(min = -1.0, max = 1.0, step = 0.01, category = "Color")]
    pub temperature_tint: f32,
}

impl Default for ColorLightProps {
    fn default() -> Self {
        Self {
            color: [1.0, 1.0, 1.0, 1.0],
            use_temperature: false,
            temperature_kelvin: 6500.0,
            temperature_tint: 0.0,
        }
    }
}

impl ColorLightProps {
    pub(crate) fn apply_from_component_data(&mut self, obj: &serde_json::Map<String, Value>) {
        if let Some(arr) = obj.get("color").and_then(|v| v.as_array())
            && arr.len() >= 4
        {
            self.color = [
                arr[0].as_f64().unwrap_or(1.0) as f32,
                arr[1].as_f64().unwrap_or(1.0) as f32,
                arr[2].as_f64().unwrap_or(1.0) as f32,
                arr[3].as_f64().unwrap_or(1.0) as f32,
            ];
        }
        if let Some(v) = obj.get("use_temperature").and_then(|v| v.as_bool()) {
            self.use_temperature = v;
        }
        if let Some(v) = obj.get("temperature_kelvin").and_then(|v| v.as_f64()) {
            self.temperature_kelvin = v as f32;
        }
        if let Some(v) = obj.get("temperature_tint").and_then(|v| v.as_f64()) {
            self.temperature_tint = v as f32;
        }
    }
}
