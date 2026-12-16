//! The light list's row: the GPU light ABI ([`GpuLight`], which SceneDB
//! stores as is under [`SCENE_LIGHTS`]), its shapes ([`LightShape`]), and the
//! directional lights published with it ([`DirectionalLights`]).
//!
//! Every pass that shades against lights (the lights' own lighting models
//! and shadow views, the meshes' forward and transparent drawers, the voxel
//! terrain, GI's tracers, the fog's shafts, the lens flare) reads the shape
//! from here; in WGSL, [`crate::LIGHT_LIST_SNIPPET`].

use pulsar_scenedb::gpu::world_mirror::DEFAULT_AUTO_REGISTER_CAPACITY;

/// The scene's lights: SceneDB rows ([`GpuLight`]), whatever kinds of light
/// are published (the lights' join, or a standalone host's rows).
pub const LIGHT_LIST: &str = "scene_lights";

/// Initial capacity of the light list ([`SCENE_LIGHTS`]): `World`'s own
/// auto-registration capacity, and the capacity frontends register it with.
/// The buffer grows past it; passes iterate its live
/// `BufferHandle::row_capacity()`, never this constant.
pub const MAX_LIGHTS: u32 = DEFAULT_AUTO_REGISTER_CAPACITY;

/// The lights' directional lights, published with the light list: one
/// [`DirectionalLights`] row (zero, or absent: none). A level may hold any
/// number of directional lights (a sky rig's sun and moon, a second sun);
/// the lights pick them once, in list order, so no reader scans the list.
/// The first is the primary sun: the one a reader that wants one sun (water,
/// media, GI without an atmosphere, the sky's angular tables) uses.
pub const DIRECTIONAL_LIGHTS: &str = "directional_lights";

/// The most directional lights [`DIRECTIONAL_LIGHTS`] carries; later ones
/// are left out.
pub const MAX_DIRECTIONAL_LIGHTS: usize = 32;

/// One directional light of [`DIRECTIONAL_LIGHTS`].
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct DirectionalLight {
    /// Unit direction toward the light (xyz), and 1.
    pub toward: [f32; 4],
    /// Linear RGB colour times intensity (xyz), and the light's 1-based
    /// scene light-list row (`bitcast<u32>(radiance[3])`: `row + 1`, `0` = none).
    pub radiance: [f32; 4],
    /// Its emitter disk (the light's flare words): angular radius, brightness,
    /// texture kind, enabled.
    pub disk: [f32; 4],
}

impl DirectionalLight {
    /// Zero-based light-list row of this directional light (`None` when
    /// unset or synthetic).
    pub fn light_row(&self) -> Option<u32> {
        let bits = self.radiance[3].to_bits();
        (bits != 0).then_some(bits - 1)
    }

    /// Stores the zero-based light-list row (`None` clears it to `0`).
    pub fn set_light_row(&mut self, row: Option<u32>) {
        self.radiance[3] = f32::from_bits(row.map_or(0, |r| r + 1));
    }
}

/// [`DIRECTIONAL_LIGHTS`]'s row (WGSL `DirectionalLights`, light list
/// snippet). The lights come first, so the row starts with the primary sun's
/// `toward` (w 1; 0 without one) for readers that bind it as
/// `array<vec4<f32>>`.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct DirectionalLights {
    pub lights: [DirectionalLight; MAX_DIRECTIONAL_LIGHTS],
    /// x: how many of `lights` are live.
    pub count: [u32; 4],
}

impl Default for DirectionalLights {
    fn default() -> Self {
        bytemuck::Zeroable::zeroed()
    }
}

/// [`DIRECTIONAL_LIGHTS`] as a contract: what the lights publish and the
/// sky, water and GI features read.
pub const DIRECTIONAL_LIGHTS_ROW: helio_core::BufferContract<DirectionalLights> =
    helio_core::BufferContract::new(DIRECTIONAL_LIGHTS);
use bytemuck::{Pod, Zeroable};

/// GPU light type discriminant.
#[repr(u32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LightType {
    Directional = 0,
    Point = 1,
    Spot = 2,
    Area = 3,
}

/// The light list's row: one light, 160 bytes (WGSL `GpuLight`,
/// `//!use light_list`, field for field; `tests/layouts.rs` checks every
/// offset). The one definition: SceneDB stores it as is ([`LightRow`]), a
/// component that derives it asserts its layout against it, and every shader
/// reads it through the snippet.
///
/// A local light's intensity (`color_intensity.w`) is its intensity along its
/// axis in candela, whatever its shape: a shaped light's radiance is that
/// over its area projected along the axis ([`GpuLight::shape`]), so far from
/// it any shape lights like the point it shrinks to.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Pod, Zeroable)]
pub struct GpuLight {
    /// World-space position (xyz) + effective range (w)
    pub position_range: [f32; 4],
    /// Direction (xyz, normalized) + spot outer cos angle (w)
    pub direction_outer: [f32; 4],
    /// Linear RGB color (xyz) + intensity (w: candela for a local light,
    /// along its axis for a shaped one; lux for a directional light)
    pub color_intensity: [f32; 4],
    /// As authored: `u32::MAX` for no shadow map, anything else (0 by
    /// convention) to request one. On the GPU, `ShadowMatrixPass`'s caster
    /// allocation replaces it with the assigned first atlas face (`6 × slot`)
    /// or `u32::MAX` if the light lost the budget (Helio#246).
    pub shadow_index: u32,
    /// LightType discriminant
    pub light_type: u32,
    /// Spot inner cos angle. A directional light has no cone: it carries the
    /// tangent of its disk's angular radius here (0 is a point source), which
    /// sizes its shadow's penumbra (`sun_penumbra`, shadow filter snippet).
    pub inner_angle: f32,
    /// Shadow-intent flags (name retained for source/ABI compatibility).
    /// Bit 0 marks explicit RT intent; bit 1 enables RT shadows. When bit 0 is
    /// clear, legacy lights derive intent from shadow_index before atlas admission.
    /// Bits 2-3 belong to the GPU caster allocation: bit 3 marks a row it has
    /// rewritten, bit 2 the shadow-map request it replaced. Authors leave
    /// them clear; a SceneDB re-upload of the row clears them.
    /// Bits 23–30 carry the originating coordinate-space slot, set by the
    /// scene join (zero for standalone/ordinary world-space rows).
    pub _pad: u32,

    // ── Light shafts / god rays (volumetric fog pass) ──
    /// Non-zero to accumulate light shafts for this light in the volumetric fog pass.
    pub god_rays_enabled: u32,
    /// Participating-media density along the shaft, independent of scene fog density.
    pub god_rays_density: f32,
    /// Per-step in-scattering weight.
    pub god_rays_weight: f32,
    /// Per-step attenuation (< 1.0 shortens the shaft).
    pub god_rays_decay: f32,
    /// Final scale applied to the accumulated shaft radiance.
    pub god_rays_exposure: f32,
    // ── Lens flare ──
    /// Non-zero to enable lens flare for this light.
    pub flare_enabled: u32,
    /// 0=none, 1=ghost, 2=anamorphic, 3=simple
    pub flare_type: u32,
    /// Overall intensity multiplier for the flare.
    pub flare_intensity: f32,
    /// Overall size multiplier for the flare.
    pub flare_scale: f32,
    /// Flare tint (RGB).
    pub flare_tint_r: f32,
    pub flare_tint_g: f32,
    pub flare_tint_b: f32,
    // ── IES light profiles / light functions ──
    pub ies_profile_index: i32, // -1 = no IES profile, 0+ = index into IES texture array
    pub light_function_index: i32, // -1 = no gobo, 0+ = index into light function texture array
    pub ies_angle_scale: f32,   // Angular scale for the IES profile
    pub ies_angle_offset: f32,  // Angular rotation offset for the IES profile (degrees)
    // ── The emitter's shape ──
    /// x: the shape ([`LightShape`] as a number); y: the radius (a sphere's,
    /// a disk's, a tube's; a directional light's: its disc's angular radius,
    /// radians); z: a tube's length or a rect's width; w: a rect's height.
    /// A sphere of radius 0 (all zero) is a point: a delta light, as is a
    /// directional light of angular radius 0. Lengths in metres.
    pub shape: [f32; 4],
    /// xyz: a rect's width axis or a tube's axis (unit, perpendicular to the
    /// light's axis `direction_outer`; a rect's height axis is
    /// `cross(axis, tangent)`); w: 1 for a rect or disk that emits from both
    /// faces, 0 for one that emits along its axis only.
    pub tangent: [f32; 4],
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

/// The bytes of one [`GpuLight`]: the light list's row stride.
pub const GPU_LIGHT_BYTES: usize = 160;

// A storage-buffer array of GpuLight strides by size_of::<GpuLight>(), so any
// drift shifts every light after index 0 (`tests/layouts.rs` checks the WGSL
// side).
const _: () = assert!(std::mem::size_of::<GpuLight>() == GPU_LIGHT_BYTES);
// WGSL rounds the array stride up to the struct's alignment, which is 16 here
// (vec4<f32> members). If the Rust size were not a multiple of 16 the two sides
// would stride differently even at identical field counts.
const _: () = assert!(std::mem::size_of::<GpuLight>().is_multiple_of(16));

impl GpuLight {
    /// Encode author policy in the shadow-intent word (`_pad`).
    /// Priority is quantized in sixteenths; zero encoding means the default 1.
    pub fn shadow_policy_bits(
        priority: f32,
        max_resolution: u32,
        static_shadows: bool,
        dynamic_shadows: bool,
        contact_shadows: bool,
    ) -> u32 {
        let priority = if priority.is_finite() {
            (priority.clamp(0.0625, 15.9375) * 16.0).round() as u32
        } else {
            16
        };
        let resolution = max_resolution.clamp(128, 2048).ilog2();
        (u32::from(!static_shadows) << 4)
            | (u32::from(!dynamic_shadows) << 5)
            | (u32::from(!contact_shadows) << 6)
            | (priority << 8)
            | (resolution << 16)
    }

    pub fn set_shadow_policy(
        &mut self,
        priority: f32,
        max_resolution: u32,
        static_shadows: bool,
        dynamic_shadows: bool,
        contact_shadows: bool,
    ) {
        self._pad = (self._pad & 15)
            | Self::shadow_policy_bits(
                priority,
                max_resolution,
                static_shadows,
                dynamic_shadows,
                contact_shadows,
            );
    }

    /// Set ray-traced shadow intent independently of shadow-map allocation.
    /// External GPU light writers must encode the same low two bits in `_pad`.
    pub fn set_ray_traced_shadows(&mut self, enabled: bool) {
        self._pad = (self._pad & !3) | 1 | (u32::from(enabled) << 1);
    }

    pub fn ray_traced_shadows(&self) -> bool {
        if self._pad & 1 != 0 {
            self._pad & 2 != 0
        } else {
            self.shadow_index != u32::MAX
        }
    }
}

impl Default for GpuLight {
    fn default() -> Self {
        Self {
            position_range: [0.0, 0.0, 0.0, 0.0],
            direction_outer: [0.0, -1.0, 0.0, 0.0],
            color_intensity: [1.0, 1.0, 1.0, 1.0],
            shadow_index: u32::MAX,
            light_type: LightType::Point as u32,
            inner_angle: 0.0,
            _pad: 0,

            // Off by default, but with usable values behind the switch: the fog
            // pass multiplies by density, weight and exposure, so leaving those at
            // 0.0 would make `god_rays_enabled = 1` render nothing and look broken.
            god_rays_enabled: 0,
            god_rays_density: 1.0,
            god_rays_weight: 0.6,
            god_rays_decay: 1.0,
            god_rays_exposure: 0.7,
            // Off by default — only explicitly marked lights produce flares.
            flare_enabled: 0,
            flare_type: 0,
            flare_intensity: 1.0,
            flare_scale: 1.0,
            flare_tint_r: 1.0,
            flare_tint_g: 1.0,
            flare_tint_b: 1.0,
            ies_profile_index: -1,
            light_function_index: -1,
            ies_angle_scale: 1.0,
            ies_angle_offset: 0.0,
            shape: [0.0; 4],
            tangent: [1.0, 0.0, 0.0, 0.0],
        }
    }
}
#[cfg(test)]
mod ray_shadow_tests {
    use super::*;
    #[test]
    fn explicit_shadow_intent_survives_atlas_assignment() {
        let mut light = GpuLight::default();
        light.shadow_index = 0;
        assert!(light.ray_traced_shadows());
        light.set_ray_traced_shadows(true);
        light.shadow_index = u32::MAX;
        assert!(light.ray_traced_shadows());
        light.set_ray_traced_shadows(false);
        light.shadow_index = 0;
        assert!(!light.ray_traced_shadows());
    }
}

// ── The authored row ──────────────────────────────────────────────────────

/// The light list's row as SceneDB stores it: [`GpuLight`] itself, so no
/// second layout exists. A component that derives the row (the lights'
/// `LightSourceRow`, the standalone hosts' `host_rows::LightComponent`)
/// asserts its layout against it.
pub type LightRow = GpuLight;

// SAFETY: a `#[repr(C)]` bytemuck `Pod` row: no padding bytes, any bit
// pattern valid. Lets an engine's SceneDB component embed it.
unsafe impl pulsar_scenedb::Pod for GpuLight {}

/// The buffer the renderer reads [`GpuLight`]s from. Engines produce it
/// (a SceneDB component stored under this key, or a scene derivation).
pub const SCENE_LIGHTS: helio_core::BufferContract<LightRow> =
    helio_core::BufferContract::new(LIGHT_LIST);
