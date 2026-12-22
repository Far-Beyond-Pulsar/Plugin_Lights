mod component;
mod mapping;
mod runtime;
mod scene_props;
mod source_row;
mod sub_props;
mod types;

pub use component::{LightComponent, LightComponentGpuMirror};
pub use source_row::{
    sun_angular_radius, LightSourceRow, LIGHT_SOURCES_BUFFER, LIGHT_SOURCE_ENABLED_BIT,
    MAX_SUN_ANGULAR_RADIUS_DEGREES,
};
pub use sub_props::{EmitterDiskTexture, IesProfilePath, LightFunctionMaterialPath};

/// The light's emission axis before its owner's world rotation.
pub const LOCAL_LIGHT_DIRECTION: [f32; 3] = [0.0, -1.0, 0.0];
pub use types::{
    area_shape_to_gpu_u32, light_type_to_gpu_u32, AreaShape, IntensityUnits, LightType,
    MobileQualityLevel, ShadowCacheMode,
};
