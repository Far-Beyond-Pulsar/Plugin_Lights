//! SceneDB-owned reflection capture records.
//!
//! `ReflectionCaptureRow` is field-for-field identical to
//! `crate::GpuReflectionCapture`'s ABI: one placed capture volume (sphere
//! or oriented box), its parallax transform, and which cube-array layer its
//! baked cubemap lives in.
//!
//! The rows need no order: `deferred_lighting.wgsl`'s
//! `sample_reflection_environment` takes the captures that cover a point
//! smallest first, so a small one inside a large one covers it.

#[derive(bytemuck::Pod, bytemuck::Zeroable, Clone, Copy, Debug, PartialEq)]
#[repr(C)]
pub struct ReflectionCaptureRow {
    pub position_radius: [f32; 4],
    pub extents_transition: [f32; 4],
    pub world_to_local: [[f32; 4]; 4],
    pub cubemap_index: i32,
    pub shape: u32,
    pub _pad: u32,
    pub brightness: f32,
}

// SAFETY: a `#[repr(C)]` bytemuck `Pod` row: no padding bytes, any bit
// pattern valid. Lets an engine's SceneDB component embed it.
unsafe impl pulsar_scenedb::Pod for ReflectionCaptureRow {}

/// The buffer the renderer reads [`ReflectionCaptureRow`]s from. Engines produce it
/// (a SceneDB component stored under this key, or a scene derivation).
pub const REFLECTION_CAPTURES: helio_core::BufferContract<ReflectionCaptureRow> =
    helio_core::BufferContract::new(helio_frame_api::lighting::ENVIRONMENT_PROBES.name);

impl From<crate::GpuReflectionCapture> for ReflectionCaptureRow {
    fn from(v: crate::GpuReflectionCapture) -> Self {
        bytemuck::cast(v)
    }
}
impl From<ReflectionCaptureRow> for crate::GpuReflectionCapture {
    fn from(v: ReflectionCaptureRow) -> Self {
        bytemuck::cast(v)
    }
}

/// Rows deferred lighting reads of [`REFLECTION_CAPTURES`]; placed captures
/// beyond these are not drawn.
pub const MAX_REFLECTION_CAPTURES: u32 = 64;

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn layout_matches_gpu_abi() {
        assert_eq!(
            std::mem::size_of::<ReflectionCaptureRow>(),
            std::mem::size_of::<crate::GpuReflectionCapture>()
        );
    }
}
