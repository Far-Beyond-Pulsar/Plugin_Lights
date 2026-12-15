//! GPU shadow-matrix and shadow-quality-configuration types.
//!
//! Shadow matrices are this pass's own per-frame output; shadow quality
//! configuration is consumed by every pass that shades against shadows
//! (deferred-light, forward-lit, transparent) while view-depth cascade splits
//! live inside the directional light's shadow-matrix block (`shadow_index + 4`).

use bytemuck::{Pod, Zeroable};

/// Per-light shadow matrix for the shadow map atlas.
/// Layout: a 64-byte matrix plus 32 bytes of atlas metadata, matching WGSL.
/// 6 consecutive entries per light (indices light_idx*6 .. light_idx*6+5):
/// - Point / Area lights: 6 cube-face view-projection matrices (+X/-X/+Y/-Y/+Z/-Z)
/// - Spot lights: face 0 = perspective view-proj, faces 1-5 = identity (unused)
/// - Directional: faces 0-3 = view-depth PSSM cascades, face 4 `mat[0]` = live
///   `[split0, split1, split2, split3]` (m), face 5 = identity (unused)
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct GpuShadowMatrix {
    /// Light-space view-projection matrix (64 bytes, matches `LightMatrix { mat: mat4x4<f32> }`)
    pub light_view_proj: [f32; 16],
    /// Atlas offset, scale and faded visibility strength.
    pub atlas: [f32; 4],
    /// Physical layer, author flags, tile resolution, mode (0 legacy, 1 invalid, 2 resident).
    pub policy: [u32; 4],
}

/// Default fallback depth range `(near, far)` in metres used for PSSM cascade
/// splits when no Hi-Z depth pyramid is available yet (first frame, captures,
/// or CPU-side proxy bounds).
pub const DEFAULT_CASCADE_RANGE: (f32, f32) = (0.5, 1400.0);

/// Practical Split Scheme blend factor (`lambda = 0.92`: 92% logarithmic, 8% uniform),
/// keeping the near cascade sharp on kilometre-scale outdoor views while smoothly
/// adapting down to metre-scale indoor rooms from the live Hi-Z depth range.
pub const CSM_PSSM_LAMBDA: f32 = 0.92;

/// Fallback PSSM cascade split distances computed from [`DEFAULT_CASCADE_RANGE`].
pub fn default_pssm_splits() -> [f32; 4] {
    ShadowConfig::pssm_splits(
        DEFAULT_CASCADE_RANGE.0,
        DEFAULT_CASCADE_RANGE.1,
        CSM_PSSM_LAMBDA,
    )
}

/// Fraction of a split distance over which receivers cross-fade between
/// adjacent cascades (`SHADOW_CSM_BLEND_ZONE` of the lookup).
pub const CSM_BLEND_ZONE: f32 = 0.1;

/// The nearest distance from the eye at which a receiver reads sun cascade
/// `cascade` (`shadow_csm_select`) for the given cascade split distances:
/// `0.0` for cascade 0.
pub fn csm_nearest_receiver(cascade: usize, splits: [f32; 4]) -> f32 {
    match cascade {
        1..=3 => splits[cascade - 1] * (1.0 - 0.5 * CSM_BLEND_ZONE),
        _ => 0.0,
    }
}

#[cfg(test)]
mod csm_tests {
    #[test]
    fn the_lookup_blends_over_the_same_zone() {
        let lookup = include_str!("../shaders/shadow_lookup.wgsl");
        let line = format!(
            "const SHADOW_CSM_BLEND_ZONE: f32 = {:?};",
            super::CSM_BLEND_ZONE
        );
        assert!(lookup.contains(&line));
    }

    #[test]
    fn default_pssm_splits_are_strictly_ascending() {
        let s = super::default_pssm_splits();
        assert!(s[0] > 0.0 && s[1] > s[0] && s[2] > s[1] && s[3] > s[2]);
        assert!((s[3] - super::DEFAULT_CASCADE_RANGE.1).abs() < 1e-3);
    }

    #[test]
    fn shadow_config_is_16_bytes() {
        assert_eq!(std::mem::size_of::<super::ShadowConfig>(), 16);
    }
}

/// Shadow quality presets for runtime configuration.
///
/// The Vogel disk uses a stable per-pixel hash so noise is static across
/// frames and TAA can accumulate it effectively.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ShadowQuality {
    /// 8-sample PCF for delta local lights, 4 blocker / 4 filter taps for PCSS.
    Low,
    /// 12-sample PCF, 8 blocker / 8 filter taps: mid-tier default.
    Medium,
    /// 12-sample PCF, 8 blocker / 16 filter taps: high-end PC.
    High,
    /// 16-sample PCF, 16 blocker / 32 filter taps: cinematic.
    Ultra,
}

/// Global shadow filtering configuration (16 bytes, GPU uniform).
///
/// Penumbra widths and blocker search radii come physically from each light's
/// `GpuLight::shape` and analytical texel size; only quality tap counts live here.
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct ShadowConfig {
    /// PCSS blocker search sample count (4-16).
    pub pcss_blocker_samples: u32,
    /// PCSS penumbra filter sample count (4-32).
    pub pcss_filter_samples: u32,
    /// Delta point and spot light PCF sample count (8-16).
    pub pcf_sample_count: u32,
    pub _pad: u32,
}

impl Default for ShadowConfig {
    fn default() -> Self {
        Self::from_quality(ShadowQuality::Medium)
    }
}

impl ShadowConfig {
    /// Create shadow configuration from a quality preset.
    pub fn from_quality(quality: ShadowQuality) -> Self {
        match quality {
            ShadowQuality::Low => Self {
                pcss_blocker_samples: 4,
                pcss_filter_samples: 4,
                pcf_sample_count: 8,
                _pad: 0,
            },
            ShadowQuality::Medium => Self {
                pcss_blocker_samples: 8,
                pcss_filter_samples: 8,
                pcf_sample_count: 12,
                _pad: 0,
            },
            ShadowQuality::High => Self {
                pcss_blocker_samples: 8,
                pcss_filter_samples: 16,
                pcf_sample_count: 12,
                _pad: 0,
            },
            ShadowQuality::Ultra => Self {
                pcss_blocker_samples: 16,
                pcss_filter_samples: 32,
                pcf_sample_count: 16,
                _pad: 0,
            },
        }
    }

    /// PSSM (Practical Split Scheme) cascade distribution.
    pub fn pssm_splits(near: f32, far: f32, lambda: f32) -> [f32; 4] {
        let near = near.max(1e-3);
        let far = far.max(near + 1.0);
        let mut splits = [0.0; 4];
        for (i, slot) in splits.iter_mut().enumerate() {
            let ratio = (i as f32 + 1.0) / 4.0;
            let c_uniform = near + (far - near) * ratio;
            let c_log = near * (far / near).powf(ratio);
            *slot = lambda * c_log + (1.0 - lambda) * c_uniform;
        }
        splits
    }
}

/// Published by ShadowMatrixPass. Desired matrices are used for rendering;
/// committed matrices and metadata are sampled by lighting after tile updates.
#[derive(Clone, Copy)]
pub struct ShadowMatricesFrameData<'a> {
    pub shadow_matrices: &'a wgpu::Buffer,
    pub desired_matrices: Option<&'a wgpu::Buffer>,
    pub residency: Option<&'a crate::ResidencyTable>,
    pub budget: crate::ShadowBudget,
    /// Live shadow-face count this frame.
    pub shadow_count: u32,
    /// Per-resident (256 max) dirty generation counters.
    pub per_caster_dirty_gen: [u64; crate::MAX_SHADOW_CASTERS],
    /// Increments whenever any movable object moves.
    pub movable_objects_generation: u64,
    /// Which atlas faces are actually in use, read back from the GPU caster allocation.
    pub caster_layout: Option<CasterLayout>,
}

/// The GPU caster allocation as the CPU sees it: how many casters hold
/// atlas slots and each one's light type. Every caster reserves six faces
/// (`shadow_index = 6 * slot`) but only uses some of them.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CasterLayout {
    pub caster_count: u32,
    /// `light_type` per slot (0 directional, 1 point, 2 spot); only the
    /// first `caster_count` entries are meaningful.
    pub light_types: [u32; crate::MAX_SHADOW_CASTERS],
}

impl CasterLayout {
    pub fn faces_used(&self, slot: usize) -> usize {
        match self.light_types.get(slot).copied() {
            Some(0) => 4,
            Some(2) => 1,
            _ => 6,
        }
    }

    pub fn follows_camera(&self, slot: usize) -> bool {
        self.light_types.get(slot).copied() == Some(0)
    }

    pub fn active_faces(&self, face_count: usize) -> impl Iterator<Item = usize> + '_ {
        (0..(self.caster_count as usize).min(crate::MAX_SHADOW_CASTERS)).flat_map(move |slot| {
            (0..self.faces_used(slot))
                .map(move |face| slot * 6 + face)
                .filter(move |&face| face < face_count)
        })
    }
}
