//! GPU reflection capture types.

use bytemuck::{Pod, Zeroable};

/// Influence volume shape for a reflection capture.
///
/// Both shapes are parallax-corrected: the reflection ray is intersected
/// against the volume so the cubemap appears anchored to the room rather
/// than infinitely far away.
#[repr(u32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ReflectionCaptureShape {
    /// Radial influence, faded over the outer 10% of `influence_radius`.
    Sphere = 0,
    /// Oriented box influence, faded over `transition_distance` from each face.
    Box = 1,
}

/// Per-capture GPU data. 112 bytes.
///
/// Where captures overlap, the shader blends them front-to-back, smallest
/// influence first, so a small capture covers the larger one it sits inside.
///
/// # WGSL equivalent
/// ```wgsl
/// struct GpuReflectionCapture {
///     position_radius:    vec4<f32>,   // xyz = world position, w = influence radius
///     extents_transition: vec4<f32>,   // xyz = local half-extents (box), w = transition distance
///     world_to_local:     mat4x4<f32>, // box parallax; identity for spheres
///     cubemap_index:      i32,         // cube array layer, < 1 = no cubemap
///     shape:              u32,         // ReflectionCaptureShape
///     _pad:               u32,
///     brightness:         f32,
/// }
/// ```
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct GpuReflectionCapture {
    /// xyz = world position, w = influence radius.
    pub position_radius: [f32; 4],
    /// xyz = local half-extents (box only), w = transition distance.
    pub extents_transition: [f32; 4],
    /// World → capture-local transform, used for oriented-box parallax.
    /// Identity for spheres, which parallax-correct in world space.
    pub world_to_local: [[f32; 4]; 4],
    /// Layer in the reflection cube array, from 1 (layer 0 is the sky's);
    /// below it, no cubemap is resident.
    pub cubemap_index: i32,
    /// [`ReflectionCaptureShape`] as u32.
    pub shape: u32,
    pub _pad: u32,
    /// Linear multiplier applied to the sampled radiance.
    pub brightness: f32,
}

impl GpuReflectionCapture {
    /// A capture that contributes nothing, used to pad unused slots.
    pub fn disabled() -> Self {
        Self {
            position_radius: [0.0; 4],
            extents_transition: [0.0; 4],
            world_to_local: [[0.0; 4]; 4],
            cubemap_index: -1,
            shape: ReflectionCaptureShape::Sphere as u32,
            _pad: 0,
            brightness: 0.0,
        }
    }
}
