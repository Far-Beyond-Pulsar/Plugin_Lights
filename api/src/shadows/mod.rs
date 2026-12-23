//! The shadow views' contract: the per-face matrices the views publish
//! ([`SHADOW_MATRICES`], [`GpuShadowMatrix`]), the atlas budget and its
//! residency ([`ShadowSettings`], [`ShadowBudget`], [`ResidencyTable`]),
//! the filtering quality, and the per-caster dirty flags what casts into
//! the views reads ([`LightDirtyFlags`]). The views are the lights' shadow
//! views feature; the casters are any kind's drawers.

mod budget;
mod gpu_types;
pub use budget::*;
pub use gpu_types::*;

/// Graph key of the dynamic casters' shadow atlas (`Depth32Float`, a
/// `D2Array`): what casts into the views draws it, every reader samples it
/// through the views' rows (`//!use shadow_atlas`).
pub const SHADOW_ATLAS: &str = "shadow_atlas";
/// Graph key of the static casters' cached atlas (same form).
pub const STATIC_SHADOW_ATLAS: &str = "static_shadow_atlas";
/// Graph key of the casters' coloured transmittance (`Rgba16Float`
/// `D2Array`). Layer 0: rgb the surfaces' absorption, a the depth of the
/// nearest translucent caster. With [`ShadowSettings::glass_thickness`] a
/// second layer holds rgb the signed optical depth of the casters' volumes
/// (`|rgb|` is the absorption per metre times the metres crossed).
pub const SHADOW_TRANSMITTANCE: &str = "shadow_transmittance";
/// Graph key of the atlas's comparison sampler.
pub const SHADOW_SAMPLER: &str = "shadow_sampler";
/// Graph key of the casters' per-face counts.
pub const SHADOW_CASTER_COUNTS: &str = "shadow_caster_counts";
/// Graph key of the frame's shadow atlas render targets and face schedule
/// ([`ShadowAtlasFrameData`]), published by `ShadowAtlasPass` for shadow
/// caster drawers in `Phase::ShadowCasters`.
pub const SHADOW_ATLAS_TARGET: &str = "shadow_atlas_target";
/// Format of [`SHADOW_TRANSMITTANCE`].
pub const SHADOW_TRANSMITTANCE_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;

/// Regions of [`ShadowDirtyBuffers::face_geom_count`], each
/// [`MAX_SHADOW_FACES`] `u32`s: movable, static, and transmissive casters.
pub const FACE_GEOM_COUNT_REGIONS: usize = 3;
pub const MOVABLE_COUNTS_REGION: usize = 0;
pub const STATIC_COUNTS_REGION: usize = 1;
pub const TRANSMISSIVE_COUNTS_REGION: usize = 2;

/// [`SHADOW_ATLAS_TARGET`] as a typed key.
#[inline]
pub const fn shadow_atlas_target<T>() -> helio_core::ResourceKey<T> {
    helio_core::ResourceKey::new(SHADOW_ATLAS_TARGET)
}

/// Frame demand (`helio_core::FrameDemands`): some pass samples the sun's
/// shadow maps this frame. While rays shadow the sun and nobody demands this,
/// the sun is given no map faces, so **every pass that samples a directional
/// light's maps must declare it** in `declare_frame_demands`.
pub const SUN_SHADOW_MAPS: &str = "sun_shadow_maps";

/// Graph key of the shadow views' matrices
/// ([`ShadowMatricesFrameData`]).
pub const SHADOW_MATRICES: &str = "shadow_matrices";

/// [`SHADOW_MATRICES`] as a typed key.
#[inline]
pub const fn shadow_matrices<T>() -> helio_core::ResourceKey<T> {
    helio_core::ResourceKey::new(SHADOW_MATRICES)
}

/// Opt-in demand for the shadow atlas at graph build time (either supplied as a
/// renderer feature setting or shared via `BuildEnv::shared` by a feature
/// preparer whose pass requires `SHADOW_ATLAS` even on the ray tier with
/// `DirectQuality::Resampled`).
///
/// A reader that samples the maps in mid-air (a participating medium) also
/// says how far from the eye it samples ([`Self::media_reader`]): the sun's
/// cascades are otherwise fitted to the visible surfaces only, and every
/// sample past the farthest of them would read as lit.
#[derive(Clone, Default)]
pub struct ShadowAtlasDemand {
    demanded: std::sync::Arc<std::sync::atomic::AtomicBool>,
    /// One entry a media reader, gone when its [`MediaReach`] is.
    media_readers:
        std::sync::Arc<std::sync::Mutex<Vec<std::sync::Weak<std::sync::atomic::AtomicU32>>>>,
}

/// The farthest a media reader's reach counts, metres: the surfaces' cascades
/// end here too (`view_depth_bounds.wgsl`, `MAX_FAR`).
pub const MAX_MEDIA_REACH: f32 = 2000.0;

/// One medium's say in how far the sun's cascades reach
/// ([`ShadowAtlasDemand::media_reader`]). It says so each frame, and zero while
/// it has nothing to light, so an absent medium costs the cascades nothing.
pub struct MediaReach(
    /// The bits of an `f32`, metres.
    std::sync::Arc<std::sync::atomic::AtomicU32>,
);

impl MediaReach {
    /// The medium samples the maps `metres` from the eye this frame (0: not at all).
    pub fn set(&self, metres: f32) {
        let metres = if metres.is_finite() {
            metres.clamp(0.0, MAX_MEDIA_REACH)
        } else {
            0.0
        };
        self.0
            .store(metres.to_bits(), std::sync::atomic::Ordering::Relaxed);
    }
}

impl ShadowAtlasDemand {
    /// A demand that is already active (suitable for `RendererConfig::with_feature`).
    pub fn required() -> Self {
        let demand = Self::default();
        demand.request();
        demand
    }

    pub fn request(&self) {
        self.demanded
            .store(true, std::sync::atomic::Ordering::Relaxed);
    }

    pub fn is_demanded(&self) -> bool {
        self.demanded.load(std::sync::atomic::Ordering::Relaxed)
    }

    /// A new media reader, asking for nothing until it sets a reach.
    pub fn media_reader(&self) -> MediaReach {
        let value = std::sync::Arc::new(std::sync::atomic::AtomicU32::new(0));
        let mut readers = self.media_readers.lock().unwrap_or_else(|e| e.into_inner());
        readers.retain(|r| r.strong_count() > 0);
        readers.push(std::sync::Arc::downgrade(&value));
        MediaReach(value)
    }

    /// How far the sun's cascades must reach for the media this frame, metres:
    /// the farthest any living reader set (0: none).
    pub fn media_reach(&self) -> f32 {
        let readers = self.media_readers.lock().unwrap_or_else(|e| e.into_inner());
        readers
            .iter()
            .filter_map(std::sync::Weak::upgrade)
            .map(|v| f32::from_bits(v.load(std::sync::atomic::Ordering::Relaxed)))
            .fold(0.0, f32::max)
    }
}

/// Whether the graph being built draws shadow maps: the shadow views' node has
/// run, and built them ([`ShadowDirtyBuffers`] is their graph's). For a node
/// after them.
pub fn shadow_maps_built(env: &mut helio_feature_api::BuildEnv<'_>) -> bool {
    env.shared_existing::<ShadowDirtyBuffers>().is_some()
}

/// Whether a pass that lights points no ray stream stands for (a glass
/// layer's fragment, fog) traces their shadows inline in the graph being
/// built: there are ray queries, and no shadow maps to read, since the ray
/// tier draws none for its opaque surfaces. With maps it reads them, which a
/// graph without ray queries always builds. For a node after the shadow
/// views' ([`shadow_maps_built`]).
pub fn shadows_traced(env: &mut helio_feature_api::BuildEnv<'_>) -> bool {
    helio_feature_api::ray_queries_supported(env) && !shadow_maps_built(env)
}

/// The shadow views' dirty flags, one word a caster: the shadow views set bit
/// `f` of it when the matrix of the caster's face `f` changes, and whatever draws into
/// the shadow casters reads them to know which faces to redraw (the meshes'
/// caster invalidation, which also dirties faces its own moved casters
/// touch). One per graph: the node that builds the matrix pass shares it
/// (`BuildEnv::shared`), the casters' nodes take it from there.
pub struct LightDirtyFlags(pub std::sync::Arc<wgpu::Buffer>);

impl LightDirtyFlags {
    pub fn new(device: &wgpu::Device) -> Self {
        Self(std::sync::Arc::new(device.create_buffer(
            &wgpu::BufferDescriptor {
                label: Some("Shadow Dirty Flags"),
                size: MAX_SHADOW_CASTERS as u64 * 4,
                usage: wgpu::BufferUsages::STORAGE
                    | wgpu::BufferUsages::COPY_SRC
                    | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            },
        )))
    }
}

/// Per-face GPU dirty tracking buffers owned by the lights plugin's shadow
/// atlas and shared via `BuildEnv::shared` with caster invalidation and drawer
/// passes (`ShadowDirtyPass`, `MeshShadowDrawer`).
#[derive(Clone)]
pub struct ShadowDirtyBuffers {
    /// `array<u32, MAX_SHADOW_FACES>`: bit 0 = dynamic dirty, bit 1 = static dirty.
    pub face_dirty: std::sync::Arc<wgpu::Buffer>,
    /// `array<u32, 3 * MAX_SHADOW_FACES>`: per-face indirect draw counts for
    /// movable, static, and transmissive regions.
    pub face_geom_count: std::sync::Arc<wgpu::Buffer>,
    /// `array<vec2<u32>, MAX_SHADOW_FACES>`: 8x8 dynamic dirty page masks.
    pub face_pages: std::sync::Arc<wgpu::Buffer>,
}

impl ShadowDirtyBuffers {
    pub fn new(device: &wgpu::Device) -> Self {
        let face_dirty = std::sync::Arc::new(device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("ShadowAtlas/FaceDirty"),
            size: (MAX_SHADOW_FACES * 4) as u64,
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::INDIRECT
                | wgpu::BufferUsages::COPY_SRC
                | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        }));
        let face_geom_count = std::sync::Arc::new(device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("ShadowAtlas/FaceGeomCount"),
            size: (FACE_GEOM_COUNT_REGIONS * MAX_SHADOW_FACES * 4) as u64,
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::INDIRECT
                | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        }));
        let face_pages = std::sync::Arc::new(device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("ShadowAtlas/FacePages"),
            size: (MAX_SHADOW_FACES * 8) as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        }));
        Self {
            face_dirty,
            face_geom_count,
            face_pages,
        }
    }
}

/// How a serviced face is drawn this frame, matching `retire.wgsl`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub enum ShadowFaceMode {
    /// Drawn in place against the light's desired matrix.
    InPlace = 0,
    /// Static layer is being rebuilt across frames into the spread back tile;
    /// only the dynamic layer draws in place against the published matrix.
    Held = 1,
    /// Final slice of a spread static rebuild reaches the atlas; dynamic layer
    /// and transmittance draw against the spread frozen matrix.
    Swapped = 2,
}

/// One serviced shadow face scheduled by `ShadowAtlasPass` for the current frame.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ShadowFaceService {
    pub face: usize,
    pub static_dirty: bool,
    pub mode: ShadowFaceMode,
}

/// Active multi-frame spread redraw job for one static shadow face.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ShadowSpreadJob {
    pub face: usize,
    pub tile: ShadowTile,
    pub next: u32,
    pub slices: u32,
    pub swap: bool,
}

/// Frame-scoped targets and schedule published by `ShadowAtlasPass` under
/// [`SHADOW_ATLAS_TARGET`] for shadow caster drawers in `Phase::ShadowCasters`.
#[derive(Clone, Copy)]
pub struct ShadowAtlasFrameData<'a> {
    pub atlas_size: u32,
    pub dynamic_face_view: &'a wgpu::TextureView,
    pub static_face_view: &'a wgpu::TextureView,
    pub static_array_view: &'a wgpu::TextureView,
    pub transmittance_face_view: &'a wgpu::TextureView,
    /// The optical depth layer (same size as [`Self::transmittance_face_view`],
    /// cleared with it); `None` while [`ShadowSettings::glass_thickness`] is off.
    pub transmittance_thickness_view: Option<&'a wgpu::TextureView>,
    pub spread_back_view: Option<&'a wgpu::TextureView>,
    pub spread_matrices: Option<&'a wgpu::Buffer>,
    pub spread: Option<ShadowSpreadJob>,
    pub selected: &'a [ShadowFaceService],
    pub pending_bits: &'a [u32],
    pub static_work: bool,
    pub static_jobs: u32,
    pub has_transmissive: bool,
}

/// Snapshot of caster-supplied hints read by `ShadowAtlasPass` each frame.
#[derive(Clone, Debug)]
pub struct ShadowAtlasHints {
    pub static_generation: u64,
    pub has_transmissive: bool,
    pub spread_capable: bool,
    pub invalidate_static: bool,
    pub textures_changed: bool,
    pub triangles: Vec<u64>,
}

struct ShadowAtlasControlState {
    static_generation: u64,
    has_transmissive: bool,
    spread_capable: bool,
    invalidate_static: bool,
    textures_changed: bool,
    triangles: Vec<u64>,
}

impl Default for ShadowAtlasControlState {
    fn default() -> Self {
        Self {
            static_generation: 0,
            has_transmissive: false,
            spread_capable: false,
            invalidate_static: false,
            textures_changed: false,
            triangles: vec![0; MAX_SHADOW_FACES],
        }
    }
}

/// Kind-neutral control channel shared via `BuildEnv::shared` between
/// `ShadowAtlasPass` (owner) and caster invalidation / drawer passes.
#[derive(Clone, Default)]
pub struct ShadowAtlasControl(std::sync::Arc<std::sync::Mutex<ShadowAtlasControlState>>);

impl ShadowAtlasControl {
    pub fn set_static_generation(&self, generation: u64) {
        self.0.lock().unwrap().static_generation = generation;
    }

    pub fn set_has_transmissive(&self, has: bool) {
        self.0.lock().unwrap().has_transmissive = has;
    }

    pub fn set_spread_capable(&self, capable: bool) {
        self.0.lock().unwrap().spread_capable = capable;
    }

    pub fn invalidate_static(&self) {
        self.0.lock().unwrap().invalidate_static = true;
    }

    pub fn notify_textures_changed(&self) {
        self.0.lock().unwrap().textures_changed = true;
    }

    pub fn set_face_triangles(&self, face: usize, triangles: u64) {
        let mut s = self.0.lock().unwrap();
        if face < s.triangles.len() {
            s.triangles[face] = triangles;
        }
    }

    pub fn take_hints(&self) -> ShadowAtlasHints {
        let mut s = self.0.lock().unwrap();
        let invalidate_static = std::mem::take(&mut s.invalidate_static);
        let textures_changed = std::mem::take(&mut s.textures_changed);
        ShadowAtlasHints {
            static_generation: s.static_generation,
            has_transmissive: s.has_transmissive,
            spread_capable: s.spread_capable,
            invalidate_static,
            textures_changed,
            triangles: s.triangles.clone(),
        }
    }
}

#[cfg(test)]
mod media_reach_tests {
    use super::*;

    #[test]
    fn the_farthest_living_reader_sets_the_reach() {
        let demand = ShadowAtlasDemand::default();
        assert_eq!(demand.media_reach(), 0.0);
        let near = demand.media_reader();
        let far = demand.clone().media_reader();
        near.set(120.0);
        far.set(1000.0);
        assert_eq!(demand.media_reach(), 1000.0);
        // A medium that went quiet, or a pass that was dropped, asks for nothing.
        far.set(0.0);
        assert_eq!(demand.media_reach(), 120.0);
        drop(near);
        assert_eq!(demand.media_reach(), 0.0);
        far.set(f32::INFINITY);
        assert_eq!(demand.media_reach(), 0.0);
        far.set(20_000.0);
        assert_eq!(demand.media_reach(), MAX_MEDIA_REACH);
    }
}
