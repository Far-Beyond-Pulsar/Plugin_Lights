//! The lights of an imported model: a [`LightComponent`] for each lamp of its
//! source, offered beside the import. The import writes them, with the model,
//! as a class to place (`asset_import::model_class`).

use glam::{Mat3, Quat, Vec3};
use lights_component::{AreaShape, IntensityUnits, LightComponent, LightType, live};
use plugin_editor_api::{
    CompanionOutput, ImportCompanion, ImportCompanionContext, ImportOffer, ImportProbe,
    ModelComponent, ModelPlace, SourceLamp, SourceLampKind,
};

/// The companion that makes the lights.
pub struct LightsOfModel;

/// Its id, which import records keep.
pub const COMPANION_ID: &str = "pulsar.lights.from_model";

impl ImportCompanion for LightsOfModel {
    fn id(&self) -> &'static str {
        COMPANION_ID
    }

    fn offer(&self, probe: &ImportProbe) -> Option<ImportOffer> {
        // An OBJ cannot hold a lamp. Whether another source does is known once
        // it is read.
        let may_have_lamps = probe.sources.iter().any(|source| {
            !source
                .extension()
                .is_some_and(|ext| ext.eq_ignore_ascii_case("obj"))
        });
        (probe.importer == "mesh" && may_have_lamps).then(|| ImportOffer {
            label: rust_i18n::t!("Lights.Import.Offer").to_string(),
            description: rust_i18n::t!("Lights.Import.OfferDetail").to_string(),
            default_enabled: true,
        })
    }

    /// It writes no file of its own.
    fn run(&self, _: &ImportCompanionContext) -> Result<Vec<CompanionOutput>, String> {
        Ok(Vec::new())
    }

    fn components(&self, lamps: &[SourceLamp]) -> Result<Vec<ModelComponent>, String> {
        lamps
            .iter()
            .map(|light| {
                Ok(ModelComponent {
                    key: light.key.clone(),
                    class_name: "LightComponent".to_owned(),
                    data: serde_json::to_value(component(light))
                        .map_err(|error| format!("{}: {error}", light.key))?,
                    place: Some(ModelPlace {
                        position: light.position.map(f64::from),
                        rotation: rotation(light).to_array(),
                    }),
                })
            })
            .collect()
    }
}

/// `light` as a component, in the units its source gives.
fn component(light: &SourceLamp) -> LightComponent {
    let mut made = LightComponent::default();
    let [red, green, blue] = light.color;
    made.color.color = [red, green, blue, 1.0];
    made.intensity.intensity = light.intensity;
    made.intensity.intensity_units = IntensityUnits::Candelas;
    if light.kind != SourceLampKind::Directional {
        made.attenuation.range = light.range.unwrap_or_else(|| live::reach(light.intensity));
    }
    match light.kind {
        SourceLampKind::Directional => {
            made.general.light_type = LightType::Directional;
            made.intensity.intensity_units = IntensityUnits::Lux;
        }
        SourceLampKind::Point => made.general.light_type = LightType::Point,
        SourceLampKind::Spot { inner, outer } => {
            made.general.light_type = LightType::Spot;
            made.attenuation.inner_cone_angle = inner.to_degrees();
            made.attenuation.outer_cone_angle = outer.to_degrees();
        }
        SourceLampKind::Area { width, height } => {
            made.general.light_type = LightType::Area;
            made.attenuation.area_shape = AreaShape::Rect;
            made.attenuation.source_width = width;
            made.attenuation.source_height = height;
        }
    }
    made
}

/// The rotation of an object whose light shines along `light.direction` with
/// its width along `light.across`: a light shines down its object's Y, with its
/// width along X (`lights_component::LOCAL_LIGHT_DIRECTION`).
fn rotation(light: &SourceLamp) -> Quat {
    let x = Vec3::from_array(light.across);
    let y = -Vec3::from_array(light.direction);
    Quat::from_mat3(&Mat3::from_cols(x, y, x.cross(y))).normalize()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn light(kind: SourceLampKind) -> SourceLamp {
        SourceLamp {
            key: "Room/Lamp".into(),
            kind,
            color: [1.0, 0.5, 0.25],
            intensity: 80.0,
            range: None,
            position: [1.0, 2.0, 3.0],
            direction: [-1.0, 0.0, 0.0],
            across: [0.0, 0.0, 1.0],
        }
    }

    #[test]
    fn a_lamp_keeps_its_units_and_ends_where_it_is_too_dim_to_see() {
        let point = component(&light(SourceLampKind::Point));
        assert_eq!(point.intensity.intensity, 80.0);
        assert_eq!(point.intensity.intensity_units, IntensityUnits::Candelas);
        assert_eq!(point.attenuation.range, 40.0);
        let mut near = light(SourceLampKind::Point);
        near.range = Some(6.0);
        assert_eq!(component(&near).attenuation.range, 6.0);
        let sun = component(&light(SourceLampKind::Directional));
        assert_eq!(sun.intensity.intensity_units, IntensityUnits::Lux);
        assert_eq!(sun.general.light_type, LightType::Directional);
    }

    #[test]
    fn a_light_is_turned_to_shine_and_lie_as_the_lamp_does() {
        let lamp = light(SourceLampKind::Area {
            width: 2.0,
            height: 0.5,
        });
        let turned = rotation(&lamp);
        let down = Vec3::from_array(lights_component::LOCAL_LIGHT_DIRECTION);
        assert!((turned * down).distance(Vec3::from_array(lamp.direction)) < 1e-5);
        assert!((turned * Vec3::X).distance(Vec3::from_array(lamp.across)) < 1e-5);
        let made = component(&lamp).attenuation;
        assert_eq!(made.area_shape, AreaShape::Rect);
        assert_eq!([made.source_width, made.source_height], [2.0, 0.5]);
    }
}
