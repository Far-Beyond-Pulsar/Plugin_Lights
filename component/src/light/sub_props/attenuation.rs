use engine_class_derive::engine_class;
use serde_json::Value;

use super::super::{AreaShape, area_shape_to_gpu_u32};

#[engine_class(no_register, clone, debug, serialize, deserialize)]
#[category("Attenuation", category_color = "#6EC5FF")]
// Fields added later load from levels saved before them.
#[serde(default)]
pub struct AttenuationLightProps {
    #[property(min = 0.0, max = 5000.0, step = 1.0, category = "Attenuation")]
    #[gpu]
    pub range: f32,
    #[property(min = 0.0, max = 5000.0, step = 1.0, category = "Attenuation")]
    pub falloff_start: f32,
    #[property(min = 0.1, max = 16.0, step = 0.1, category = "Attenuation")]
    pub attenuation_exponent: f32,
    /// The emitter's size. A point or spot light: its radius in metres (the
    /// selection guide; with `source_length`, its tube). A directional light:
    /// the angular radius of its disk in degrees (the sun is 0.27), which sizes
    /// its shadow's penumbra (widening with the distance from the caster,
    /// `shadow_softness` scales it); 0 is the real sun's 0.27 degrees
    /// (`shadow_softness` 0 is a hard edge). A sun that shows its Emitter Disk
    /// is as wide as the disk instead.
    #[property(min = 0.0, max = 100.0, step = 0.01, category = "Attenuation")]
    #[gpu]
    pub source_radius: f32,
    /// A tube's length (m) along the light's tangent (its object's X): a
    /// point or spot light of nonzero length is a tube, as is an area light
    /// of shape `Tube`.
    #[property(min = 0.0, max = 200.0, step = 0.01, category = "Attenuation")]
    #[gpu]
    pub source_length: f32,
    /// An area light's shape.
    #[property(category = "Attenuation")]
    #[gpu(as = u32, with = area_shape_to_gpu_u32)]
    pub area_shape: AreaShape,
    /// A rect light's width (m) along the light's tangent.
    #[property(min = 0.0, max = 200.0, step = 0.01, category = "Attenuation")]
    #[gpu]
    pub source_width: f32,
    /// A rect light's height (m).
    #[property(min = 0.0, max = 200.0, step = 0.01, category = "Attenuation")]
    #[gpu]
    pub source_height: f32,
    /// A rect or disk light emits from both faces (else along its axis
    /// only).
    #[property(category = "Attenuation")]
    #[gpu(as = u32, with = two_sided_to_gpu_u32)]
    pub two_sided: bool,
    // `as = f32, with = cone_degrees_to_cosine`: the properties panel edits
    // degrees (human-friendly); the GPU mirror holds the COSINE of the
    // angle -- what `GpuLight`'s contract actually specifies for these two
    // fields (`direction_outer.w` = spot outer-cos, `inner_angle` = spot
    // inner-cos: every lighting shader smoothsteps them against
    // `dot(-L, direction)` directly). Uploading raw radians instead made
    // that smoothstep run reversed (edge0 > edge1) -- a dark disc at the
    // spot's center with the bright ring outside it (#172). Computed once
    // here, at mirror-build time, not by a hand-written post-mirror
    // translation function. See `pulsar_world_registry`'s `GpuMirrored` doc
    // / `engine_class_derive`'s `GpuFieldOverride` doc for why this belongs
    // on the field itself.
    #[property(min = 0.0, max = 90.0, step = 1.0, category = "Attenuation")]
    #[gpu(as = f32, with = cone_degrees_to_cosine)]
    pub inner_cone_angle: f32,
    #[property(min = 0.0, max = 90.0, step = 1.0, category = "Attenuation")]
    #[gpu(as = f32, with = cone_degrees_to_cosine)]
    pub outer_cone_angle: f32,
}

/// `#[gpu(with = ...)]` target for both cone-angle fields -- degrees as the
/// human edits them to cosines as `GpuLight` stores them (see the fields'
/// own comment for why the cosine is the right upload shape).
fn cone_degrees_to_cosine(degrees: f32) -> f32 {
    degrees.to_radians().cos()
}

fn two_sided_to_gpu_u32(two_sided: bool) -> u32 {
    u32::from(two_sided)
}

impl Default for AttenuationLightProps {
    fn default() -> Self {
        Self {
            range: 1000.0,
            falloff_start: 0.0,
            attenuation_exponent: 2.0,
            source_radius: 0.0,
            source_length: 0.0,
            area_shape: AreaShape::Sphere,
            source_width: 1.0,
            source_height: 1.0,
            two_sided: false,
            inner_cone_angle: 30.0,
            outer_cone_angle: 45.0,
        }
    }
}

impl AttenuationLightProps {
    pub(crate) fn apply_from_component_data(&mut self, obj: &serde_json::Map<String, Value>) {
        if let Some(v) = obj.get("range").and_then(|v| v.as_f64()) {
            self.range = v as f32;
        }
        if let Some(v) = obj.get("falloff_start").and_then(|v| v.as_f64()) {
            self.falloff_start = v as f32;
        }
        if let Some(v) = obj.get("attenuation_exponent").and_then(|v| v.as_f64()) {
            self.attenuation_exponent = v as f32;
        }
        if let Some(v) = obj.get("source_radius").and_then(|v| v.as_f64()) {
            self.source_radius = v as f32;
        }
        if let Some(v) = obj.get("source_length").and_then(|v| v.as_f64()) {
            self.source_length = v as f32;
        }
        if let Some(v) = obj.get("source_width").and_then(|v| v.as_f64()) {
            self.source_width = v as f32;
        }
        if let Some(v) = obj.get("source_height").and_then(|v| v.as_f64()) {
            self.source_height = v as f32;
        }
        if let Some(v) = obj.get("two_sided").and_then(|v| v.as_bool()) {
            self.two_sided = v;
        }
        if let Some(shape) = obj
            .get("area_shape")
            .and_then(|v| serde_json::from_value::<AreaShape>(v.clone()).ok())
        {
            self.area_shape = shape;
        }
        if let Some(v) = obj.get("inner_cone_angle").and_then(|v| v.as_f64()) {
            self.inner_cone_angle = v as f32;
        }
        if let Some(v) = obj.get("outer_cone_angle").and_then(|v| v.as_f64()) {
            self.outer_cone_angle = v as f32;
        }
    }
}
