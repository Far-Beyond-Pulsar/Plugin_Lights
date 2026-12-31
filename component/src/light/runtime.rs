use engine_class_derive::world_component;

use super::{LightComponent, LightType};

/// `LightComponent`'s JSON boundary decoder. Levels authored before the
/// sub-props migration store the flat property shape the editor once used
/// (`intensity` as a bare number); the Rust representation groups those same
/// properties into sub-props (`general`, `intensity`, etc.). Accept both, so
/// those projects load, and decode once into the typed value.
///
/// Nothing else is light-specific about storing one: the decoded value is
/// inserted through SceneDB's erased insert, and its generated
/// `LightComponentGpuMirror` row (including `general.enabled`) follows every
/// write through SceneDB's mirror dispatch.
fn decode_light_component(data: &serde_json::Value) -> Result<LightComponent, String> {
    if data.get("general").is_some() {
        pulsar_world_registry::decode_json(data)
    } else {
        Ok(LightComponent::from_component_data(data))
    }
}

impl LightComponent {
    /// A light from the flat property shape.
    pub fn from_component_data(data: &serde_json::Value) -> Self {
        let mut light = Self::default();
        if let Some(obj) = data.as_object() {
            light.general.apply_from_component_data(obj);
            light.intensity.apply_from_component_data(obj);
            light.color.apply_from_component_data(obj);
            light.attenuation.apply_from_component_data(obj);
            light.shadows.apply_from_component_data(obj);
            light.volumetrics.apply_from_component_data(obj);
            light.emitter_disk.apply_from_component_data(obj);
            light.advanced.apply_from_component_data(obj);
        }
        light
    }
}

// Helio holds no light actor: the light's derived `LightSourceRow` follows
// every write through SceneDB, removing the component clears it, and a
// disabled light's row says so (`general.enabled` is part of it). The
// plugin's root crate registers the class.
#[world_component(decode = decode_light_component)]
impl LightComponent {}

impl LightComponent {
    /// How far a light matters around its object, for a level that streams
    /// (`ClassSpec::streams`). A directional light reaches everything, so it
    /// stays in the world.
    pub fn streaming_reach(light: &dyn std::any::Any) -> Option<f32> {
        let light = light.downcast_ref::<Self>()?;
        (light.general.light_type != LightType::Directional).then_some(light.attenuation.range)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_directional_light_reaches_everything_and_others_their_range() {
        let mut light = LightComponent::default();
        light.attenuation.range = 12.0;
        assert_eq!(LightComponent::streaming_reach(&light), Some(12.0));
        light.general.light_type = LightType::Directional;
        assert_eq!(LightComponent::streaming_reach(&light), None);
        assert_eq!(LightComponent::streaming_reach(&0_u32), None);
    }

    #[test]
    fn players_see_the_servers_switch_brightness_and_color() {
        use pulsar_reflection::EngineClass as _;
        let mut replicated: Vec<_> = LightComponent::default()
            .get_properties()
            .into_iter()
            .filter(|property| property.replicated)
            .map(|property| property.name)
            .collect();
        replicated.sort_unstable();
        assert_eq!(replicated, ["color", "enabled", "intensity"]);
    }

    #[test]
    fn decodes_the_nested_shape() {
        let mut light = LightComponent::default();
        light.general.enabled = false;
        light.intensity.intensity = 77.0;
        let json = serde_json::to_value(&light).expect("LightComponent must serialize");

        let decoded = decode_light_component(&json).unwrap();
        assert!(!decoded.general.enabled);
        assert_eq!(decoded.intensity.intensity, 77.0);
    }

    #[test]
    fn decodes_lights_saved_before_newer_fields() {
        // A sun saved before `shadows.shadow_priority` and
        // `shadow_max_resolution` existed failed to load, so the scene had
        // no sun and the sky and terrain rendered black.
        let mut json = serde_json::to_value(LightComponent::default()).unwrap();
        let shadows = json["shadows"].as_object_mut().unwrap();
        shadows.remove("shadow_priority");
        shadows.remove("shadow_max_resolution");
        shadows.insert("shadow_softness".into(), serde_json::json!(0.25));
        let decoded = decode_light_component(&json).unwrap();
        assert_eq!(
            decoded.shadows.shadow_priority,
            LightComponent::default().shadows.shadow_priority
        );
        assert_eq!(
            decoded.shadows.shadow_max_resolution,
            LightComponent::default().shadows.shadow_max_resolution
        );
        assert_eq!(decoded.shadows.shadow_softness, 0.25);
        // A whole sub-group missing loads too.
        json.as_object_mut().unwrap().remove("volumetrics");
        assert!(decode_light_component(&json).is_ok());
    }

    #[test]
    fn decodes_lights_saved_with_settings_that_are_gone() {
        let mut json = serde_json::to_value(LightComponent::default()).unwrap();
        json["general"]["affects_world"] = serde_json::json!(false);
        json["attenuation"]["falloff_start"] = serde_json::json!(3.0);
        json["intensity"]["intensity"] = serde_json::json!(77.0);
        json["light_function"] = serde_json::json!({ "ies_profile": "lamps/a.ies" });
        json["performance"] = serde_json::json!({ "shadow_cache_mode": "Auto" });
        let decoded = decode_light_component(&json).unwrap();
        assert_eq!(decoded.intensity.intensity, 77.0);

        let flat = serde_json::json!({ "intensity": 5.0, "specular_scale": 2.0 });
        assert_eq!(
            decode_light_component(&flat).unwrap().intensity.intensity,
            5.0
        );
    }

    #[test]
    fn decodes_the_legacy_flat_shape() {
        // The shape that failed to hydrate in the 2026-10-04 editor log.
        let json = serde_json::json!({ "enabled": true, "intensity": 1002.0 });
        let decoded = decode_light_component(&json).unwrap();
        assert!(decoded.general.enabled);
        assert_eq!(decoded.intensity.intensity, 1002.0);
    }
}
