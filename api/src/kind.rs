//! The kinds of light and of light shape, as the light list numbers them.

/// GPU light type discriminant.
#[repr(u32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LightType {
    Directional = 0,
    Point = 1,
    Spot = 2,
    Area = 3,
}

/// The kinds of [`GpuLight::shape`] (WGSL `LIGHT_SHAPE_*`). Which kinds a
/// light may take: a point or spot light a sphere or a tube, an area light
/// any; a directional light's shape is its disc (the radius only).
#[repr(u32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LightShape {
    /// A sphere of radius `shape.y` (0: a point).
    Sphere = 0,
    /// A rectangle `shape.z` wide along `tangent` and `shape.w` high.
    Rect = 1,
    /// A disk of radius `shape.y` facing the light's axis.
    Disk = 2,
    /// A capsule of radius `shape.y` and length `shape.z` along `tangent`.
    Tube = 3,
}
