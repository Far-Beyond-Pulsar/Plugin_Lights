mod component;
#[cfg(feature = "gpu")]
mod mapping;
mod runtime;
mod scene_props;
#[cfg(feature = "gpu")]
mod source_row;
mod sub_props;
mod types;

pub use component::LightComponent;
#[cfg(feature = "gpu")]
pub use component::LightComponentGpuMirror;
#[cfg(feature = "gpu")]
pub use source_row::{
    LIGHT_SOURCE_ENABLED_BIT, LIGHT_SOURCE_NO_ICON_BIT, LIGHT_SOURCES_BUFFER, LightSourceRow,
    MAX_SUN_ANGULAR_RADIUS_DEGREES, sun_angular_radius,
};
pub use sub_props::{EmitterDiskTexture, IesProfilePath, LightFunctionMaterialPath};

/// The light's emission axis before its owner's world rotation.
pub const LOCAL_LIGHT_DIRECTION: [f32; 3] = [0.0, -1.0, 0.0];
pub use types::{
    AreaShape, IntensityUnits, LightType, MobileQualityLevel, ShadowCacheMode,
    area_shape_to_gpu_u32, light_type_to_gpu_u32,
};
