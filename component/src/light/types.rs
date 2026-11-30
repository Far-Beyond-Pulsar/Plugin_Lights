use pulsar_reflection::Reflectable;
use serde::{Deserialize, Serialize};

#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq, Eq, Reflectable)]
pub enum IntensityUnits {
    Unitless,
    Lumens,
    Candelas,
    Lux,
    Nits,
}

impl Default for IntensityUnits {
    fn default() -> Self {
        Self::Lumens
    }
}

#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq, Eq, Reflectable)]
pub enum MobileQualityLevel {
    Low,
    Medium,
    High,
    Epic,
}

impl Default for MobileQualityLevel {
    fn default() -> Self {
        Self::High
    }
}

#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq, Eq, Reflectable)]
pub enum ShadowCacheMode {
    Auto,
    StaticOnly,
    DynamicOnly,
    Disabled,
}

impl Default for ShadowCacheMode {
    fn default() -> Self {
        Self::Auto
    }
}

#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq, Eq, Reflectable)]
pub enum LightType {
    Directional,
    Point,
    Spot,
    Area,
}

impl Default for LightType {
    fn default() -> Self {
        Self::Point
    }
}

/// The shape of an area light ([`LightType::Area`]): what emits, centred on
/// the light and facing its axis. Sphere by default, so a level saved before
/// area lights had shapes renders its area lights as it did (a sphere of
/// `source_radius`, a point at 0).
#[derive(Clone, Copy, Debug, Default, Serialize, Deserialize, PartialEq, Eq, Reflectable)]
pub enum AreaShape {
    /// `source_width` by `source_height`, the width along the light's
    /// tangent (its object's X).
    Rect,
    /// `source_radius` across.
    Disk,
    /// A sphere of `source_radius`.
    #[default]
    Sphere,
    /// A capsule of `source_radius` and `source_length` along the light's
    /// tangent.
    Tube,
}

/// `#[gpu(as = u32, with = ...)]` target for `general.rs`'s `light_type`
/// field: the light's kind as `helio_light_api::LightType` numbers it
/// (`GpuLight::light_type`), computed once at GPU-mirror-build time
/// (`LightComponentGpuMirror::to_gpu_mirror`). An area light is Helio's
/// `Area`, its shape in the row's `shape` (`area_shape_to_gpu_u32`).
pub fn light_type_to_gpu_u32(kind: LightType) -> u32 {
    let helio_type = match kind {
        LightType::Directional => helio_light_api::LightType::Directional,
        LightType::Point => helio_light_api::LightType::Point,
        LightType::Spot => helio_light_api::LightType::Spot,
        LightType::Area => helio_light_api::LightType::Area,
    };
    helio_type as u32
}

/// `#[gpu(as = u32, with = ...)]` target for the attenuation's `area_shape`:
/// `helio_light_api::LightShape`'s number.
pub fn area_shape_to_gpu_u32(shape: AreaShape) -> u32 {
    let helio_shape = match shape {
        AreaShape::Rect => helio_light_api::LightShape::Rect,
        AreaShape::Disk => helio_light_api::LightShape::Disk,
        AreaShape::Sphere => helio_light_api::LightShape::Sphere,
        AreaShape::Tube => helio_light_api::LightShape::Tube,
    };
    helio_shape as u32
}
