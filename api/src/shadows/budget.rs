//! Bounded shadow residency and atlas configuration. CPU loops are bounded by
//! the resident pool, never by SceneDB's light count.
use bytemuck::{Pod, Zeroable};

pub const MAX_SHADOW_CASTERS: usize = 256;
pub const MAX_SHADOW_FACES: usize = MAX_SHADOW_CASTERS * 6;
pub const MIN_TILE_SIZE: u32 = 128;

#[derive(Debug, Clone, Copy)]
pub struct ShadowBudget {
    /// Both Depth32Float atlases and half-resolution RGBA16F transmission.
    pub memory_bytes: u64,
    /// Maximum atlas face updates in one frame.
    pub updates_per_frame: u32,
    /// Sum of updated tile areas. Static and dynamic updates each count.
    pub update_texels_per_frame: u32,
    /// Caster triangles one frame redraws of a face's cached static layer. A
    /// face whose casters hold more is redrawn over several frames while its
    /// old shadow stays in use, so the cost of a frame does not grow with the
    /// world; the new shadow appears that many frames later. 0: every face is
    /// redrawn whole, in one frame. Needs a GPU draw count.
    pub static_triangles_per_frame: u32,
    pub max_resolution: u32,
    pub fade_frames: u32,
    pub max_distance: f32,
    pub hysteresis: f32,
    /// Page-level invalidation (a quality tier). A moving shadow caster dirties
    /// only the 8x8 pages of a face's dynamic layer that its old and new
    /// bounds touch; the dynamic layer clears and redraws just those pages,
    /// and casters that touch none of them are skipped. Off, a moved caster
    /// redraws every page of each face it reaches. Cheap to track, so on by
    /// default; turn it off for targets where the extra vertex work per
    /// caster is not worth the saved fill.
    pub page_invalidation: bool,
}
impl Default for ShadowBudget {
    fn default() -> Self {
        Self {
            memory_bytes: 160 * 1024 * 1024,
            updates_per_frame: 32,
            update_texels_per_frame: 4 * 1024 * 1024,
            static_triangles_per_frame: 150_000_000,
            max_resolution: 2048,
            fade_frames: 12,
            max_distance: 500.0,
            hysteresis: 0.2,
            page_invalidation: true,
        }
    }
}
impl ShadowBudget {
    /// The largest tile side, no more than `wanted`, whose face (three
    /// layers: static depth, dynamic depth, transmission) one frame's update
    /// budget can redraw.
    pub fn largest_face(self, mut wanted: u32) -> u32 {
        while wanted > MIN_TILE_SIZE
            && u64::from(wanted).pow(2) * 3 > u64::from(self.update_texels_per_frame)
        {
            wanted /= 2;
        }
        wanted
    }
    pub fn atlas_size(self, device_limit: u32) -> u32 {
        // Eight depth bytes plus two amortized transmission bytes per texel.
        let mut size = MIN_TILE_SIZE;
        while size * 2 <= device_limit.min(8192)
            && u64::from(size * 2).pow(2) * 10 <= self.memory_bytes
        {
            size *= 2;
        }
        size.min(device_limit).max(1)
    }
    pub fn validate(self) -> std::result::Result<Self, &'static str> {
        if self.memory_bytes < 10 * u64::from(MIN_TILE_SIZE).pow(2) {
            return Err("shadow memory budget must hold a 128px tile in each atlas");
        }
        if self.updates_per_frame < 3
            || self.update_texels_per_frame < 3 * MIN_TILE_SIZE * MIN_TILE_SIZE
        {
            return Err("shadow update budget must allow at least one 128px tile across depth and transmission");
        }
        if !self.max_resolution.is_power_of_two() || !(128..=2048).contains(&self.max_resolution) {
            return Err("shadow maximum resolution must be a power of two from 128 through 2048");
        }
        if !self.max_distance.is_finite() || self.max_distance <= 0.0 {
            return Err("shadow distance must be finite and positive");
        }
        if !self.hysteresis.is_finite() || !(0.0..=1.0).contains(&self.hysteresis) {
            return Err("shadow hysteresis must be between zero and one");
        }
        Ok(self)
    }
}

/// Coordinates in the shared depth atlas. A zero size means no residency.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Pod, Zeroable)]
pub struct ShadowTile {
    pub x: u32,
    pub y: u32,
    pub size: u32,
    pub valid: u32,
}
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Pod, Zeroable)]
pub struct ShadowResident {
    /// SceneDB row plus one; zero is vacant.
    pub owner: u32,
    pub light_type: u32,
    pub flags: u32,
    pub target: u32,
    pub score: f32,
    pub strength: f32,
    pub resolution: u32,
    pub hash: u32,
    pub tiles: [ShadowTile; 6],
}
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub struct ResidencyTable {
    pub header: [u32; 4],
    pub residents: [ShadowResident; MAX_SHADOW_CASTERS],
}
impl Default for ResidencyTable {
    fn default() -> Self {
        Self::zeroed()
    }
}

/// The lights' shadow settings (a renderer config's `features`): the atlas
/// budget the shadow views are fitted into and the filtering quality.
#[derive(Clone, Copy, Debug)]
pub struct ShadowSettings {
    pub budget: ShadowBudget,
    pub quality: crate::ShadowQuality,
    /// How far screen-space contact shadows march toward a light that casts
    /// them (m; 0: none).
    pub contact_distance: f32,
    /// What decides the primary sun's shadow ([`SunMode`]).
    pub sun_mode: SunMode,
    /// Shadow rays a pixel sends a frame towards the sun's disk in
    /// [`SunMode::Rays`] (their frames' average is the penumbra).
    pub sun_ray_samples: u32,
    /// Cut-outs (leaves, grass, fences) a sun ray alpha-tests at most in
    /// [`SunMode::Rays`]; past them the ray counts as blocked. Fewer is
    /// cheaper in foliage and darker under dense canopies; 0 takes every
    /// cut-out as solid.
    pub sun_ray_cut_outs: u32,
}

/// What decides the primary sun's shadow.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum SunMode {
    /// The cascaded shadow maps ([`ShadowSettings::budget`]).
    Maps,
    /// Rays traced from each pixel to the sun's disk against the frame's
    /// acceleration structure (hardware ray queries), with no bias and the
    /// penumbra of the disk's angular size at every distance; the maps stay
    /// the sun's shadow where the device has no ray queries or the frame
    /// has no acceleration structure.
    #[default]
    Rays,
}

impl SunMode {
    /// The most rays a pixel sends a frame.
    pub const MAX_SAMPLES: u32 = 16;
    /// The most cut-outs a sun ray tests (the meshes' `MAX_CUT_OUTS`).
    pub const MAX_CUT_OUTS: u32 = 16;

    /// Whether a graph built on `device` traces the sun: the mode asks for it
    /// and the device has ray queries (the shadow maps' feature and the
    /// lighting that reads its result both ask this, so they agree).
    pub fn traces(self, device: &wgpu::Device) -> bool {
        self == Self::Rays
            && device
                .features()
                .contains(wgpu::Features::EXPERIMENTAL_RAY_QUERY)
            && device.limits().max_tlas_instance_count > 0
    }
}

impl Default for ShadowSettings {
    fn default() -> Self {
        Self {
            budget: ShadowBudget::default(),
            quality: crate::ShadowQuality::Medium,
            contact_distance: 0.5,
            sun_mode: SunMode::default(),
            sun_ray_samples: 4,
            sun_ray_cut_outs: SunMode::MAX_CUT_OUTS,
        }
    }
}

impl ShadowSettings {
    /// The validated budget and the atlas side it gives on a device whose
    /// largest 2D texture is `device_limit` texels.
    pub fn atlas(&self, device_limit: u32) -> Result<(ShadowBudget, u32), String> {
        let budget = self
            .budget
            .validate()
            .map_err(|_| "invalid shadow budget".to_string())?;
        Ok((budget, budget.atlas_size(device_limit)))
    }
}
