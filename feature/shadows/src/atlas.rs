//! Shadow atlas owner (`ShadowAtlasPass` + `ShadowAtlasRetirePass`): owns the
//! dynamic and static depth atlases, the coloured transmittance atlas, the
//! comparison sampler, the per-face dirty buffers, the face scheduler, the
//! page-masked clears, the multi-frame spread back-tile/swap, and the
//! post-draw matrix retirement.
//!
//! Shadow caster drawers (`MeshShadowDrawer`, etc.) draw into
//! `Phase::ShadowCasters` against the [`ShadowAtlasFrameData`] published under
//! [`SHADOW_ATLAS_TARGET`] with `LoadOp::Load`, owning no atlas textures,
//! samplers, clears, or retire dispatches.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

use helio_core::graph::ports::{Buffer, Io, Opt, Port, PortDecl, Ports, Texture, Value};
use helio_core::{
    Demands, PassContext, PassIo, PortReads, PrepareContext, RenderPass, Result as HelioResult,
};
use helio_light_api::{
    ShadowAtlasControl, ShadowAtlasFrameData, ShadowDirtyBuffers, ShadowFaceMode,
    ShadowFaceService, ShadowSpreadJob, ShadowTile, FACE_GEOM_COUNT_REGIONS, MAX_SHADOW_FACES,
    SHADOW_ATLAS, SHADOW_ATLAS_CONTROL, SHADOW_ATLAS_TARGET, SHADOW_ATLAS_WORK, SHADOW_DIRTY,
    SHADOW_DIRTY_BUFFERS, SHADOW_SAMPLER, SHADOW_TRANSMITTANCE, SHADOW_TRANSMITTANCE_FORMAT,
    SHADOW_VIEWS, STATIC_SHADOW_ATLAS, SUN_SHADOW_MAPS,
};

use crate::material_refresh::MaterialRefresh;

const MAX_UNMETERED_FACES_PER_FRAME: usize = 192;
const DIRTY_LINGER_FRAMES: u8 = 4;
const PAGES_PER_FACE: u32 = 64;
const RETIRE_WORKGROUP: u32 = 64;
const STATIC_DIRTY_BIT: u32 = 2;
const CLEAR_JOB_BYTES: u64 = 16;
const CLEAR_JOB_CAPACITY: u64 = 1 + 2 * MAX_SHADOW_FACES as u64;
const RETIRE_WORD_CAPACITY: u64 = 2 + MAX_SHADOW_FACES as u64;
const MAX_SPREAD_SLICES: u32 = 64;
const MATRIX_ROW_BYTES: u64 = 96;
const SYNC_SPLITS_BIT: u32 = 0x0100_0000;

fn spread_slices(triangles: u64, limit: u64) -> u32 {
    if limit == 0 {
        return 1;
    }
    triangles
        .div_ceil(limit)
        .clamp(1, u64::from(MAX_SPREAD_SLICES)) as u32
}

/// How much a face needs its visit, least first: the faces that are known to
/// be dirty take the frame's slots and budget before those that may be clean.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
enum Need {
    /// The CPU knows of nothing: only the GPU knows whether a caster changed here.
    Idle,
    /// It was dirty a few frames ago.
    Lingering,
    /// The CPU knows it to be dirty, or it is a cascade following the camera.
    Dirty,
}

/// What the CPU knows of a face when it plans the frame.
#[derive(Clone, Copy, Debug, Default)]
struct FaceState {
    /// Its static layer must be rebuilt whatever the GPU's bits say.
    static_dirty: bool,
    /// A sun cascade in a frame the camera moves.
    cascade_live: bool,
    /// The dirty bits last read back.
    pending_bits: u32,
    lingering: bool,
    /// It has a drawn map and the GPU gates its draws, so a visit costs no
    /// more than a look at its dirty words.
    idle: bool,
}

impl FaceState {
    /// `None`: the face is not visited.
    fn need(&self) -> Option<Need> {
        let visited = self.lingering || self.idle;
        if self.static_dirty || self.cascade_live || (visited && self.pending_bits != 0) {
            Some(Need::Dirty)
        } else if self.lingering {
            Some(Need::Lingering)
        } else {
            self.idle.then_some(Need::Idle)
        }
    }

    /// Whether the visit opens the static layer. Some casters of that layer are
    /// listed on the CPU, only for the faces it knows to need them: a face the
    /// GPU alone knows to have moved keeps its layer and its matrix until its
    /// bits are read back.
    fn opens_static(&self) -> bool {
        self.static_dirty || self.cascade_live || self.pending_bits & STATIC_DIRTY_BIT != 0
    }
}

/// A face that wants a visit this frame.
#[derive(Clone, Copy, Debug)]
struct Candidate {
    face: usize,
    static_dirty: bool,
    opens_static: bool,
    /// Its static layer is redrawn over several frames.
    spread: bool,
    /// While its static layer waits, its movable casters are drawn over the one
    /// it has: it has one, drawn for the light as it is, and they may have
    /// changed.
    holds: bool,
    need: Need,
    urgency: f32,
}

/// Puts `candidates` in the order they take the frame's slots and budget.
fn rank(candidates: &mut [Candidate]) {
    candidates.sort_by(|a, b| {
        b.need
            .cmp(&a.need)
            .then(b.urgency.total_cmp(&a.urgency))
            .then(a.face.cmp(&b.face))
    });
}

struct DirtyReadback {
    frame: u64,
    buffer: helio_core::gpu_cache::PooledBuffer,
    ready: Arc<AtomicBool>,
    mapping: bool,
}

#[derive(Clone, Copy)]
struct SpreadBegan {
    face: usize,
    owner: u32,
    tile: ShadowTile,
    static_generation: u64,
    light_generation: u64,
    material_epoch: u64,
}

#[derive(Clone, Copy)]
struct SpreadRedraw {
    began: SpreadBegan,
    slices: u32,
    next: u32,
}

struct SpreadBack {
    view: wgpu::TextureView,
    group: wgpu::BindGroup,
    extent: [u32; 2],
}

/// Frame handoff between `ShadowAtlasPass` (opens `Phase::ShadowCasters`) and
/// `ShadowAtlasRetirePass` (closes `Phase::ShadowCasters` after all drawers).
struct RetireHandoff {
    selected: Vec<ShadowFaceService>,
    directional_caster_mask: Vec<bool>,
    spread_swap: Option<(SpreadBegan, wgpu::BindGroup)>,
    schedule_frame: u64,
    static_generation: u64,
    material_epoch: u64,
    desired_matrices: Option<wgpu::Buffer>,
    published_matrices: Option<wgpu::Buffer>,
    frozen_matrices: Option<wgpu::Buffer>,
    per_caster_dirty_gen: Vec<u64>,
    // Post-retire state updates read back by `ShadowAtlasPass` next frame:
    retired_faces: Vec<RetiredFaceUpdate>,
}

#[derive(Clone, Copy)]
struct RetiredFaceUpdate {
    face: usize,
    static_dirty: bool,
    mode: ShadowFaceMode,
    began: Option<SpreadBegan>,
    schedule_frame: u64,
    static_generation: u64,
    light_generation: u64,
    material_epoch: u64,
}

impl Default for RetireHandoff {
    fn default() -> Self {
        Self {
            selected: Vec::new(),
            directional_caster_mask: vec![false; MAX_SHADOW_FACES],
            spread_swap: None,
            schedule_frame: 0,
            static_generation: 0,
            material_epoch: 0,
            desired_matrices: None,
            published_matrices: None,
            frozen_matrices: None,
            per_caster_dirty_gen: Vec::new(),
            retired_faces: Vec::new(),
        }
    }
}

/// Opens `Phase::ShadowCasters`, owning all shadow atlas textures, the
/// comparison sampler, page-masked clears, spread back-tile allocation, and
/// face scheduling.
/// The shadow atlas pass's pins.
#[derive(Clone, Copy)]
pub struct ShadowAtlasPorts {
    pub views: Opt<Value<helio_light_api::ShadowMatricesFrameData>>,
    /// Ordering only: whatever writes the frame's dirty words runs first.
    pub dirty: Opt<Buffer>,
    pub atlas: Port<Texture>,
    pub static_atlas: Port<Texture>,
    pub transmittance: Port<Texture>,
    pub sampler: Port<Value<wgpu::Sampler>>,
    pub target: Port<Value<ShadowAtlasFrameData>>,
    pub sun_maps: Port<Value<()>>,
    pub dirty_buffers: Port<Value<ShadowDirtyBuffers>>,
    pub control: Port<Value<ShadowAtlasControl>>,
    pub work: Port<Value<helio_light_api::ShadowAtlasWork>>,
}

impl Ports for ShadowAtlasPorts {
    fn declare(io: &mut Io) -> Self {
        Self {
            views: io.maybe("shadow_views", SHADOW_VIEWS),
            dirty: io.maybe("shadow_dirty", SHADOW_DIRTY),
            atlas: io.publish("shadow_atlas", SHADOW_ATLAS),
            static_atlas: io.publish("static_shadow_atlas", STATIC_SHADOW_ATLAS),
            transmittance: io.publish("shadow_transmittance", SHADOW_TRANSMITTANCE),
            sampler: io.publish("shadow_sampler", SHADOW_SAMPLER),
            target: io.publish("shadow_atlas_target", SHADOW_ATLAS_TARGET),
            sun_maps: io.optional("sun_shadow_maps", SUN_SHADOW_MAPS),
            dirty_buffers: io.offer("shadow_dirty_buffers", SHADOW_DIRTY_BUFFERS),
            control: io.offer("shadow_atlas_control", SHADOW_ATLAS_CONTROL),
            work: io.offer("shadow_atlas_work", SHADOW_ATLAS_WORK),
        }
    }
}

pub struct ShadowAtlasPass {
    decls: Vec<PortDecl>,
    io: ShadowAtlasPorts,
    atlas_size: u32,
    supports_multi_draw_count: bool,
    dynamic_array_view: wgpu::TextureView,
    dynamic_face_view: wgpu::TextureView,
    static_array_view: wgpu::TextureView,
    static_face_view: wgpu::TextureView,
    transmittance_array_view: wgpu::TextureView,
    transmittance_face_view: wgpu::TextureView,
    /// The optical depth layer, with the glass thickness setting.
    thickness_face_view: Option<wgpu::TextureView>,
    pub compare_sampler: wgpu::Sampler,

    depth_clear_pipeline: helio_core::shader::DeferredRender,
    transmittance_clear_pipeline: helio_core::shader::DeferredRender,
    clear_jobs: wgpu::Buffer,
    clear_group: wgpu::BindGroup,
    transmittance_clear_group: wgpu::BindGroup,

    dirty_buffers: ShadowDirtyBuffers,
    control: ShadowAtlasControl,
    handoff: Arc<Mutex<RetireHandoff>>,

    // Spread redraw state
    spread_enabled: bool,
    spread_active: Option<SpreadRedraw>,
    spread_matrices: wgpu::Buffer,
    spread_back: Option<SpreadBack>,
    spread_blit_layout: wgpu::BindGroupLayout,

    // Scheduling state
    face_static_gen: Vec<u64>,
    material_refresh: MaterialRefresh,
    face_light_gen: Vec<u64>,
    face_last_update: Vec<u64>,
    /// The frame a face's static rebuild last found no room in the budget.
    face_deferred: Vec<u64>,
    face_strength: Vec<f32>,
    face_strength_written: Vec<(f32, u64)>,
    face_ownership: Vec<(u32, ShadowTile)>,
    face_swapped: Vec<u64>,
    schedule_frame: u64,
    work: helio_light_api::ShadowAtlasWork,
    last_visits: (usize, usize),

    readbacks: helio_core::gpu_cache::ReadbackPool,
    dirty_readback: Option<DirtyReadback>,
    recently_dirty: Vec<u8>,
    pending_bits: Vec<u32>,
    pending_frame: u64,
    last_camera_view_proj: [f32; 16],
    camera_moved: bool,
    camera_moved_prev: bool,

    // Published per-frame plan (`publish` hands out the shared copies)
    selected: Vec<ShadowFaceService>,
    published_selected: std::sync::Arc<[ShadowFaceService]>,
    published_pending: std::sync::Arc<[u32]>,
    static_work: bool,
    static_jobs: u32,
    pub(crate) has_transmissive: bool,
    active_spread_job: Option<ShadowSpreadJob>,

    /// Whether the last frame left a face redraw or a fade to finish
    /// (`needs_frame`).
    unfinished: bool,

    // Reusable scratch
    candidates: Vec<Candidate>,
    clear_scratch: Vec<[u32; 4]>,
    transmittance_clear_scratch: Vec<[u32; 4]>,
}

/// Whether a face still needs frames: its static depth is stale (waiting for
/// the budget or a spread redraw, or drawn now and retired next frame, after
/// which its fade starts), or its fade is under way.
fn face_unfinished(static_dirty: bool, strength: f32, target: f32) -> bool {
    static_dirty || strength != target
}

/// The retire pass's pins: ordering after the atlas's targets and views.
#[derive(Clone, Copy)]
pub struct ShadowAtlasRetirePorts {
    pub target: Port<Value<ShadowAtlasFrameData>>,
    pub views: Port<Value<helio_light_api::ShadowMatricesFrameData>>,
}

impl Ports for ShadowAtlasRetirePorts {
    fn declare(io: &mut Io) -> Self {
        Self {
            target: io.read("shadow_atlas_target", SHADOW_ATLAS_TARGET),
            views: io.read("shadow_views", SHADOW_VIEWS),
        }
    }
}

/// Closes `Phase::ShadowCasters` after all caster drawers: swaps any completed
/// spread redraw into the static atlas and dispatches `retire.wgsl` to publish
/// matrices and clear dirty state.
pub struct ShadowAtlasRetirePass {
    decls: Vec<PortDecl>,
    dirty_buffers: ShadowDirtyBuffers,
    static_face_view: wgpu::TextureView,
    handoff: Arc<Mutex<RetireHandoff>>,
    retire_pipeline: helio_core::shader::DeferredCompute,
    retire_layout: wgpu::BindGroupLayout,
    retire_jobs: wgpu::Buffer,
    retire_group: Option<wgpu::BindGroup>,
    retire_group_key: Option<[wgpu::Buffer; 3]>,
    retire_scratch: Vec<u32>,
    spread_blit: helio_core::shader::DeferredRender,
}

impl ShadowAtlasPass {
    /// Creates the paired `(ShadowAtlasPass, ShadowAtlasRetirePass)` sharing
    /// atlas targets, dirty buffers, and retirement handoff.
    pub fn new_pair(
        device: &wgpu::Device,
        atlas_size: u32,
        dirty_buffers: ShadowDirtyBuffers,
        control: ShadowAtlasControl,
        glass_thickness: bool,
    ) -> (Self, ShadowAtlasRetirePass) {
        let atlas_size = atlas_size.max(256);
        let supports_multi_draw_count = device
            .features()
            .contains(wgpu::Features::MULTI_DRAW_INDIRECT_COUNT);

        let make_depth_atlas = |label: &str| {
            let texture = device.create_texture(&wgpu::TextureDescriptor {
                label: Some(label),
                size: wgpu::Extent3d {
                    width: atlas_size,
                    height: atlas_size,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::Depth32Float,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT
                    | wgpu::TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
                texture_binding_view_dimension: None,
            });
            let array_view = texture.create_view(&wgpu::TextureViewDescriptor {
                label: Some(label),
                format: Some(wgpu::TextureFormat::Depth32Float),
                dimension: Some(wgpu::TextureViewDimension::D2Array),
                base_array_layer: 0,
                array_layer_count: Some(1),
                ..Default::default()
            });
            let face_view = texture.create_view(&wgpu::TextureViewDescriptor {
                label: Some(label),
                format: Some(wgpu::TextureFormat::Depth32Float),
                dimension: Some(wgpu::TextureViewDimension::D2),
                base_array_layer: 0,
                array_layer_count: Some(1),
                ..Default::default()
            });
            (array_view, face_view)
        };

        let (dynamic_array_view, dynamic_face_view) = make_depth_atlas("ShadowAtlas/Dynamic");
        let (static_array_view, static_face_view) = make_depth_atlas("ShadowAtlas/Static");

        let trans_size = (atlas_size / 2).max(1);
        let trans_layers = if glass_thickness { 2 } else { 1 };
        let trans_tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("ShadowAtlas/Transmittance"),
            size: wgpu::Extent3d {
                width: trans_size,
                height: trans_size,
                depth_or_array_layers: trans_layers,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: SHADOW_TRANSMITTANCE_FORMAT,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
            texture_binding_view_dimension: None,
        });
        let transmittance_array_view = trans_tex.create_view(&wgpu::TextureViewDescriptor {
            label: Some("ShadowAtlas/Transmittance Array"),
            dimension: Some(wgpu::TextureViewDimension::D2Array),
            base_array_layer: 0,
            array_layer_count: Some(trans_layers),
            ..Default::default()
        });
        let transmittance_face_view = trans_tex.create_view(&wgpu::TextureViewDescriptor {
            label: Some("ShadowAtlas/Transmittance Face"),
            dimension: Some(wgpu::TextureViewDimension::D2),
            base_array_layer: 0,
            array_layer_count: Some(1),
            ..Default::default()
        });

        let thickness_face_view = glass_thickness.then(|| {
            trans_tex.create_view(&wgpu::TextureViewDescriptor {
                label: Some("ShadowAtlas/Thickness Face"),
                dimension: Some(wgpu::TextureViewDimension::D2),
                base_array_layer: 1,
                array_layer_count: Some(1),
                ..Default::default()
            })
        });

        let compare_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("ShadowAtlas/CompareSampler"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            address_mode_w: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::MipmapFilterMode::Nearest,
            compare: Some(wgpu::CompareFunction::LessEqual),
            ..Default::default()
        });

        // ── Clear jobs & pipelines ──────────────────────────────────────────
        let clear_jobs = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("ShadowAtlas/ClearJobs"),
            size: CLEAR_JOB_CAPACITY * CLEAR_JOB_BYTES,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let ro_storage =
            |binding: u32, visibility: wgpu::ShaderStages| wgpu::BindGroupLayoutEntry {
                binding,
                visibility,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage { read_only: true },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            };
        let depth_clear_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("ShadowAtlas/DepthClear BGL"),
            entries: &[
                ro_storage(0, wgpu::ShaderStages::VERTEX),
                ro_storage(1, wgpu::ShaderStages::VERTEX),
                ro_storage(2, wgpu::ShaderStages::VERTEX),
            ],
        });
        let clear_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("ShadowAtlas/DepthClear BG"),
            layout: &depth_clear_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: clear_jobs.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: dirty_buffers.face_dirty.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: dirty_buffers.face_pages.as_entire_binding(),
                },
            ],
        });
        let depth_clear_shader = helio_core::shader::module(
            device,
            "ShadowAtlas/DepthClear",
            helio_core::include_wgsl!("../shaders/depth_clear.wgsl"),
        );
        let depth_clear_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("ShadowAtlas/DepthClear PL"),
            bind_group_layouts: &[Some(&depth_clear_bgl)],
            immediate_size: 0,
        });
        let depth_clear_pipeline = helio_core::shader::create_render_pipeline_deferred(
            device,
            wgpu::RenderPipelineDescriptor {
                label: Some("ShadowAtlas/DepthClear Pipeline"),
                layout: Some(&depth_clear_pl),
                vertex: wgpu::VertexState {
                    module: &depth_clear_shader,
                    entry_point: Some("vs_main"),
                    compilation_options: Default::default(),
                    buffers: &[],
                },
                fragment: None,
                primitive: wgpu::PrimitiveState {
                    topology: wgpu::PrimitiveTopology::TriangleList,
                    cull_mode: None,
                    ..Default::default()
                },
                depth_stencil: Some(wgpu::DepthStencilState {
                    format: wgpu::TextureFormat::Depth32Float,
                    depth_write_enabled: Some(true),
                    depth_compare: Some(wgpu::CompareFunction::Always),
                    stencil: wgpu::StencilState::default(),
                    bias: wgpu::DepthBiasState::default(),
                }),
                multisample: wgpu::MultisampleState::default(),
                multiview_mask: None,
                cache: None,
            },
        );

        let trans_clear_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("ShadowAtlas/TransClear BGL"),
            entries: &[
                ro_storage(0, wgpu::ShaderStages::VERTEX),
                ro_storage(1, wgpu::ShaderStages::VERTEX),
            ],
        });
        let transmittance_clear_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("ShadowAtlas/TransClear BG"),
            layout: &trans_clear_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: clear_jobs.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: dirty_buffers.face_dirty.as_entire_binding(),
                },
            ],
        });
        let trans_clear_shader = helio_core::shader::module(
            device,
            "ShadowAtlas/TransClear",
            helio_core::include_wgsl!("../shaders/transmittance_clear.wgsl"),
        );
        let trans_clear_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("ShadowAtlas/TransClear PL"),
            bind_group_layouts: &[Some(&trans_clear_bgl)],
            immediate_size: 0,
        });
        let transmittance_clear_pipeline = helio_core::shader::create_render_pipeline_deferred(
            device,
            wgpu::RenderPipelineDescriptor {
                label: Some("ShadowAtlas/TransClear Pipeline"),
                layout: Some(&trans_clear_pl),
                vertex: wgpu::VertexState {
                    module: &trans_clear_shader,
                    entry_point: Some("vs_main"),
                    compilation_options: Default::default(),
                    buffers: &[],
                },
                fragment: Some(wgpu::FragmentState {
                    module: &trans_clear_shader,
                    entry_point: Some("fs_main"),
                    compilation_options: Default::default(),
                    targets: &[Some(wgpu::ColorTargetState {
                        format: SHADOW_TRANSMITTANCE_FORMAT,
                        blend: None,
                        write_mask: wgpu::ColorWrites::ALL,
                    })],
                }),
                primitive: wgpu::PrimitiveState {
                    topology: wgpu::PrimitiveTopology::TriangleList,
                    cull_mode: None,
                    ..Default::default()
                },
                depth_stencil: None,
                multisample: wgpu::MultisampleState::default(),
                multiview_mask: None,
                cache: None,
            },
        );

        // ── Spread matrices & blit pipeline ─────────────────────────────────
        let spread_matrices = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("ShadowAtlas/SpreadMatrices"),
            size: MAX_SHADOW_FACES as u64 * MATRIX_ROW_BYTES,
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_DST
                | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let spread_blit_layout =
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("ShadowAtlas/SpreadBlit BGL"),
                entries: &[wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Depth,
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                }],
            });
        let spread_blit_shader = helio_core::shader::module(
            device,
            "ShadowAtlas/SpreadBlit",
            helio_core::include_wgsl!("../shaders/spread_blit.wgsl"),
        );
        let spread_blit_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("ShadowAtlas/SpreadBlit PL"),
            bind_group_layouts: &[Some(&spread_blit_layout)],
            immediate_size: 0,
        });
        let spread_blit = helio_core::shader::create_render_pipeline_deferred(
            device,
            wgpu::RenderPipelineDescriptor {
                label: Some("ShadowAtlas/SpreadBlit Pipeline"),
                layout: Some(&spread_blit_pl),
                vertex: wgpu::VertexState {
                    module: &spread_blit_shader,
                    entry_point: Some("vs_main"),
                    compilation_options: Default::default(),
                    buffers: &[],
                },
                fragment: Some(wgpu::FragmentState {
                    module: &spread_blit_shader,
                    entry_point: Some("fs_main"),
                    compilation_options: Default::default(),
                    targets: &[],
                }),
                primitive: wgpu::PrimitiveState::default(),
                depth_stencil: Some(wgpu::DepthStencilState {
                    format: wgpu::TextureFormat::Depth32Float,
                    depth_write_enabled: Some(true),
                    depth_compare: Some(wgpu::CompareFunction::Always),
                    stencil: wgpu::StencilState::default(),
                    bias: wgpu::DepthBiasState::default(),
                }),
                multisample: wgpu::MultisampleState::default(),
                multiview_mask: None,
                cache: None,
            },
        );

        // ── Retire pipeline ─────────────────────────────────────────────────
        let rw_storage = |binding: u32| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Storage { read_only: false },
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        };
        let retire_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("ShadowAtlas/Retire BGL"),
            entries: &[
                ro_storage(0, wgpu::ShaderStages::COMPUTE),
                ro_storage(1, wgpu::ShaderStages::COMPUTE),
                rw_storage(2),
                rw_storage(3),
                rw_storage(4),
                rw_storage(5),
                ro_storage(6, wgpu::ShaderStages::COMPUTE),
            ],
        });
        let retire_shader = helio_core::shader::module(
            device,
            "ShadowAtlas/Retire",
            helio_core::include_wgsl!("../shaders/retire.wgsl"),
        );
        let retire_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("ShadowAtlas/Retire PL"),
            bind_group_layouts: &[Some(&retire_layout)],
            immediate_size: 0,
        });
        let retire_pipeline = helio_core::shader::create_compute_pipeline_deferred(
            device,
            wgpu::ComputePipelineDescriptor {
                label: Some("ShadowAtlas/Retire Pipeline"),
                layout: Some(&retire_pl),
                module: &retire_shader,
                entry_point: Some("retire"),
                compilation_options: Default::default(),
                cache: None,
            },
        );
        let retire_jobs = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("ShadowAtlas/RetireJobs"),
            size: RETIRE_WORD_CAPACITY * 4,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let handoff = Arc::new(Mutex::new(RetireHandoff::default()));
        let (retire_decls, _) = ShadowAtlasRetirePorts::declared(Vec::new());
        let (decls, io) = ShadowAtlasPorts::declared(Vec::new());
        let retire_pass = ShadowAtlasRetirePass {
            decls: retire_decls,
            dirty_buffers: dirty_buffers.clone(),
            static_face_view: static_face_view.clone(),
            handoff: Arc::clone(&handoff),
            retire_pipeline,
            retire_layout,
            retire_jobs,
            retire_group: None,
            retire_group_key: None,
            retire_scratch: Vec::new(),
            spread_blit,
        };

        let atlas_pass = Self {
            decls,
            io,
            published_selected: Default::default(),
            published_pending: vec![0u32; MAX_SHADOW_FACES].into(),
            atlas_size,
            supports_multi_draw_count,
            dynamic_array_view,
            dynamic_face_view,
            static_array_view,
            static_face_view,
            transmittance_array_view,
            transmittance_face_view,
            thickness_face_view,
            compare_sampler,
            depth_clear_pipeline,
            transmittance_clear_pipeline,
            clear_jobs,
            clear_group,
            transmittance_clear_group,
            dirty_buffers,
            control,
            handoff,
            spread_enabled: supports_multi_draw_count,
            spread_active: None,
            spread_matrices,
            spread_back: None,
            spread_blit_layout,
            face_static_gen: vec![u64::MAX; MAX_SHADOW_FACES],
            material_refresh: MaterialRefresh::new(MAX_SHADOW_FACES),
            face_light_gen: vec![u64::MAX; MAX_SHADOW_FACES],
            face_last_update: vec![0; MAX_SHADOW_FACES],
            face_deferred: vec![0; MAX_SHADOW_FACES],
            face_strength: vec![0.0; MAX_SHADOW_FACES],
            face_strength_written: vec![(-1.0, u64::MAX); MAX_SHADOW_FACES],
            face_ownership: vec![(0, ShadowTile::default()); MAX_SHADOW_FACES],
            face_swapped: vec![0; MAX_SHADOW_FACES],
            schedule_frame: 0,
            work: Default::default(),
            last_visits: (0, 0),
            readbacks: helio_core::gpu_cache::ReadbackPool::new("ShadowAtlas"),
            dirty_readback: None,
            recently_dirty: vec![0; MAX_SHADOW_FACES],
            pending_bits: vec![0; MAX_SHADOW_FACES],
            pending_frame: 0,
            last_camera_view_proj: [0.0; 16],
            camera_moved: true,
            camera_moved_prev: true,
            selected: Vec::new(),
            static_work: false,
            static_jobs: 0,
            has_transmissive: false,
            active_spread_job: None,
            unfinished: false,
            candidates: Vec::new(),
            idle: Vec::new(),
            clear_scratch: Vec::new(),
            transmittance_clear_scratch: Vec::new(),
        };

        (atlas_pass, retire_pass)
    }

    /// Faces serviced last frame: `(metered_by_budget, unmetered_gpu_gated)`.
    pub fn last_face_visits(&self) -> (usize, usize) {
        self.last_visits
    }

    /// The movable casters' depth atlas, one layer.
    pub fn dynamic_atlas(&self) -> &wgpu::TextureView {
        &self.dynamic_array_view
    }

    /// The cached static layer's depth atlas, one layer.
    pub fn static_atlas(&self) -> &wgpu::TextureView {
        &self.static_array_view
    }

    /// The spread redraw in progress: `(face, slices_drawn, total_slices)`.
    pub fn spreading(&self) -> Option<(usize, u32, u32)> {
        let redraw = self.spread_active?;
        Some((redraw.began.face, redraw.next, redraw.slices))
    }

    fn ensure_spread_back(&mut self, device: &wgpu::Device, tile: ShadowTile) -> &SpreadBack {
        let needed = [tile.x + tile.size, tile.y + tile.size];
        if self
            .spread_back
            .as_ref()
            .is_none_or(|b| b.extent[0] < needed[0] || b.extent[1] < needed[1])
        {
            let held = self.spread_back.as_ref().map_or([0; 2], |b| b.extent);
            let extent = [needed[0].max(held[0]), needed[1].max(held[1])];
            let view = device
                .create_texture(&wgpu::TextureDescriptor {
                    label: Some("ShadowAtlas/SpreadBack"),
                    size: wgpu::Extent3d {
                        width: extent[0],
                        height: extent[1],
                        depth_or_array_layers: 1,
                    },
                    mip_level_count: 1,
                    sample_count: 1,
                    dimension: wgpu::TextureDimension::D2,
                    format: wgpu::TextureFormat::Depth32Float,
                    usage: wgpu::TextureUsages::RENDER_ATTACHMENT
                        | wgpu::TextureUsages::TEXTURE_BINDING,
                    view_formats: &[],
                    texture_binding_view_dimension: None,
                })
                .create_view(&Default::default());
            let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("ShadowAtlas/SpreadBlit BG"),
                layout: &self.spread_blit_layout,
                entries: &[wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(&view),
                }],
            });
            self.spread_back = Some(SpreadBack {
                view,
                group,
                extent,
            });
        }
        self.spread_back.as_ref().expect("just created")
    }

    fn apply_previous_retirements(&mut self) {
        let retired = {
            let mut h = self.handoff.lock().unwrap();
            std::mem::take(&mut h.retired_faces)
        };
        for u in retired {
            if u.mode == ShadowFaceMode::Held {
                // A deferred face keeps its age, or it would never reach its turn.
                if self.face_deferred[u.face] != u.schedule_frame {
                    self.face_last_update[u.face] = u.schedule_frame;
                }
                continue;
            }
            if u.static_dirty {
                let epoch = u.began.map_or(u.material_epoch, |b| b.material_epoch);
                self.material_refresh.drawn(u.face, u.schedule_frame, epoch);
            }
            if u.began.is_some() {
                self.face_swapped[u.face] = u.schedule_frame;
            }
            self.face_static_gen[u.face] =
                u.began.map_or(u.static_generation, |b| b.static_generation);
            self.face_light_gen[u.face] =
                u.began.map_or(u.light_generation, |b| b.light_generation);
            self.face_last_update[u.face] = u.schedule_frame;
        }
    }
}

impl RenderPass for ShadowAtlasPass {
    fn name(&self) -> &'static str {
        "ShadowAtlas"
    }

    /// The update budget and a spread redraw leave faces for later frames,
    /// and a new map fades in over several: a still view must draw until
    /// they are done.
    fn needs_frame(&self) -> bool {
        self.unfinished
    }

    fn declare_frame_demands(&mut self, _ctx: &PrepareContext, demands: &mut Demands<'_>) {
        if self.has_transmissive {
            demands.demand(self.io.sun_maps);
        }
    }

    fn ports(&self) -> &[PortDecl] {
        &self.decls
    }

    fn offer(&self, ports: &mut PassIo<'_>) {
        ports.publish(self.io.dirty_buffers, self.dirty_buffers.clone());
        ports.publish(self.io.control, self.control.clone());
        ports.publish(self.io.work, self.work.clone());
    }

    fn publish(&self, ports: &mut PassIo<'_>) {
        ports.publish_view(self.io.atlas, &self.dynamic_array_view);
        ports.publish_view(self.io.static_atlas, &self.static_array_view);
        if self.has_transmissive {
            ports.publish_view(self.io.transmittance, &self.transmittance_array_view);
        }
        ports.publish(self.io.sampler, self.compare_sampler.clone());
        ports.publish(
            self.io.target,
            ShadowAtlasFrameData {
                atlas_size: self.atlas_size,
                dynamic_face_view: self.dynamic_face_view.clone(),
                static_face_view: self.static_face_view.clone(),
                static_array_view: self.static_array_view.clone(),
                transmittance_face_view: self.transmittance_face_view.clone(),
                transmittance_thickness_view: self.thickness_face_view.clone(),
                spread_back_view: self.spread_back.as_ref().map(|b| b.view.clone()),
                spread_matrices: self.spread_enabled.then(|| self.spread_matrices.clone()),
                spread: self.active_spread_job,
                selected: self.published_selected.clone(),
                pending_bits: self.published_pending.clone(),
                static_work: self.static_work,
                static_jobs: self.static_jobs,
                has_transmissive: self.has_transmissive,
            },
        );
    }

    fn prepare(&mut self, ctx: &PrepareContext) -> HelioResult<()> {
        helio_core::cpu_scope!("ShadowAtlas: prepare");
        self.apply_previous_retirements();
        let view_proj = ctx.camera_data.view_proj;
        let moved = view_proj
            .iter()
            .zip(self.last_camera_view_proj)
            .any(|(a, b)| (*a - b).abs() > 1e-6);
        self.camera_moved_prev = self.camera_moved;
        self.camera_moved = moved;
        if moved {
            self.last_camera_view_proj = view_proj;
        }
        if let Some(readback) = self.dirty_readback.as_mut() {
            if !readback.mapping {
                readback.buffer.map_read(Arc::clone(&readback.ready));
                readback.mapping = true;
            } else if readback.ready.load(Ordering::Acquire) {
                {
                    let view = readback
                        .buffer
                        .slice(..MAX_SHADOW_FACES as u64 * 4)
                        .get_mapped_range();
                    if let Ok(bytes) = view.map(|bytes| bytes.to_vec()) {
                        self.pending_frame = readback.frame;
                        for (face, &word) in bytes.as_chunks::<4>().0.iter().enumerate() {
                            let bits = u32::from_le_bytes(word);
                            self.pending_bits[face] = bits;
                            if bits != 0 {
                                self.recently_dirty[face] = DIRTY_LINGER_FRAMES;
                            }
                        }
                        self.published_pending = self.pending_bits.as_slice().into();
                    }
                }
                readback.buffer.unmap();
                self.dirty_readback = None;
            }
        }
        Ok(())
    }

    fn execute(&mut self, ctx: &mut PassContext) -> HelioResult<()> {
        helio_core::cpu_scope!("ShadowAtlas: execute");
        self.work.set(0, 0);
        self.unfinished = false;
        self.last_visits = (0, 0);
        self.selected.clear();
        self.static_work = false;
        self.static_jobs = 0;
        self.active_spread_job = None;

        let hints = self.control.take_hints();
        self.has_transmissive = hints.has_transmissive;
        if hints.textures_changed {
            self.material_refresh
                .textures_changed(self.schedule_frame + 1);
        }
        if hints.invalidate_static {
            self.face_static_gen.fill(u64::MAX);
            self.spread_active = None;
        }
        for &face in &hints.redraw_static {
            if let Some(generation) = self.face_static_gen.get_mut(face) {
                *generation = u64::MAX;
            }
            self.spread_active = self
                .spread_active
                .filter(|redraw| redraw.began.face != face);
        }

        self.published_selected = Default::default();
        let Some(data) = ctx.try_value(self.io.views) else {
            let mut h = self.handoff.lock().unwrap();
            h.selected.clear();
            h.spread_swap = None;
            return Ok(());
        };
        let Some(residency) = data.residency.as_deref() else {
            let mut h = self.handoff.lock().unwrap();
            h.selected.clear();
            h.spread_swap = None;
            return Ok(());
        };
        let desired = data
            .desired_matrices
            .as_ref()
            .unwrap_or(&data.shadow_matrices);

        let limit =
            if self.spread_enabled && data.desired_matrices.is_some() && hints.spread_capable {
                u64::from(data.budget.static_triangles_per_frame)
            } else {
                0
            };
        if let Some(redraw) = self.spread_active {
            let r = &residency.residents[redraw.began.face / 6];
            if limit == 0
                || r.owner != redraw.began.owner
                || r.tiles[redraw.began.face % 6] != redraw.began.tile
                || self.face_light_gen[redraw.began.face]
                    != data.per_caster_dirty_gen[redraw.began.face / 6]
            {
                self.spread_active = None;
            }
        }

        self.schedule_frame += 1;
        for frames in &mut self.recently_dirty {
            *frames = frames.saturating_sub(1);
        }

        let mut candidates = std::mem::take(&mut self.candidates);
        candidates.clear();
        let fade_step = 1.0 / data.budget.fade_frames.max(1) as f32;
        for (slot, r) in residency.residents.iter().enumerate() {
            for (f, t) in r.tiles.iter().enumerate() {
                let face = slot * 6 + f;
                if r.owner == 0 || t.size == 0 {
                    self.face_strength[face] = 0.0;
                    continue;
                }
                if self.face_ownership[face] != (r.owner, *t) {
                    self.face_strength[face] = 0.0;
                    self.face_last_update[face] = 0;
                    self.face_ownership[face] = (r.owner, *t);
                }
                let changed = self.face_light_gen[face] != data.per_caster_dirty_gen[slot];

                let target = if self.face_last_update[face] == 0 {
                    0.0
                } else {
                    r.strength
                };
                self.face_strength[face] +=
                    (target - self.face_strength[face]).clamp(-fade_step, fade_step);
                let written = (self.face_strength[face], data.per_caster_dirty_gen[slot]);
                if self.face_strength_written[face] != written {
                    ctx.write_buffer(
                        &data.shadow_matrices,
                        face as u64 * MATRIX_ROW_BYTES + 76,
                        bytemuck::bytes_of(&self.face_strength[face]),
                    );
                    self.face_strength_written[face] = written;
                }
                let static_dirty = changed
                    || self.face_static_gen[face] != hints.static_generation
                    || self.material_refresh.due(face, self.schedule_frame);
                self.unfinished |= face_unfinished(static_dirty, self.face_strength[face], target);
                let tris = hints.triangles.get(face).copied().unwrap_or(0);
                let cached = !changed && self.face_last_update[face] != 0;
                let spread = cached && r.flags & 16 == 0 && spread_slices(tris, limit) > 1;
                // Directional cascades follow the camera (and the 1-frame-lagged
                // HiZ view-depth bounds) on the GPU in `ShadowMatrixPass` ->
                // `ShadowDirty` BEFORE `dirty_readback` returns on the CPU. Keep
                // them eligible for GPU-predicated `InPlace` service on frames
                // where the camera moved (or just stopped) so cascades update on
                // the same frame instead of popping 1-2 frames later.
                let directional_cascade_live =
                    r.light_type == 0 && f < 4 && (self.camera_moved || self.camera_moved_prev);
                if directional_cascade_live {
                    self.recently_dirty[face] = self.recently_dirty[face].max(1);
                }
                // The sun's splits are in the row of its face 4, which has no tile:
                // cascade 0 publishes them, so it is visited for that row's bits too.
                let splits_changed =
                    r.light_type == 0 && f == 0 && self.recently_dirty[face + 4] > 0;
                // A caster that spawned, moved or despawned this frame dirties
                // the faces that see it on the GPU, which the CPU hears of
                // frames later. So every drawn face is visited every frame, and
                // the dirty words pick what is cleared and drawn. Without a GPU
                // draw count nothing gates the draws, and a face waits for its
                // words there.
                let gated = self.supports_multi_draw_count && self.face_last_update[face] != 0;
                let state = FaceState {
                    static_dirty,
                    cascade_live: directional_cascade_live,
                    pending_bits: self.pending_bits[face],
                    lingering: self.recently_dirty[face] > 0 || splits_changed,
                    idle: gated,
                };
                let Some(need) = state.need() else {
                    continue;
                };
                // Idle faces go by score alone: when not all fit, the ones that
                // matter most are looked at every frame, and the others wait
                // for their dirty words.
                let age = self
                    .schedule_frame
                    .saturating_sub(self.face_last_update[face]) as f32;
                let urgency = match need {
                    _ if changed => 1.0e6,
                    Need::Idle => r.score,
                    _ => r.score + age * 0.01,
                };
                candidates.push(Candidate {
                    face,
                    static_dirty,
                    opens_static: state.opens_static(),
                    spread,
                    holds: cached && (state.idle || state.lingering),
                    need,
                    urgency,
                });
            }
        }
        rank(&mut candidates);

        let mut updates = 0u32;
        let mut texels = 0u32;
        let mut free_visits = 0usize;

        if self.spread_enabled && self.spread_active.is_none() {
            let next = candidates
                .iter()
                .filter(|c| {
                    c.spread
                        && (c.static_dirty
                            || (self.pending_bits[c.face] & STATIC_DIRTY_BIT != 0
                                && self.pending_frame > self.face_swapped[c.face]))
                })
                .min_by_key(|c| self.face_swapped[c.face]);
            if let Some(&Candidate { face, .. }) = next {
                let r = &residency.residents[face / 6];
                let tris = hints.triangles.get(face).copied().unwrap_or(0);
                self.spread_active = Some(SpreadRedraw {
                    began: SpreadBegan {
                        face,
                        owner: r.owner,
                        tile: r.tiles[face % 6],
                        static_generation: hints.static_generation,
                        light_generation: data.per_caster_dirty_gen[face / 6],
                        material_epoch: self.material_refresh.epoch(),
                    },
                    slices: spread_slices(tris, limit),
                    next: 0,
                });
            }
        }

        let redraw = self.spread_active;
        let swap = redraw.filter(|r| r.next + 1 == r.slices).map(|r| r.began);

        for &Candidate {
            face,
            static_dirty,
            opens_static,
            spread,
            holds,
            ..
        } in &candidates
        {
            let held = ShadowFaceService {
                face,
                static_dirty: false,
                mode: ShadowFaceMode::Held,
            };
            if spread || redraw.is_some_and(|r| r.began.face == face) {
                if holds
                    && swap.is_none_or(|s| s.face != face)
                    && free_visits < MAX_UNMETERED_FACES_PER_FRAME
                {
                    free_visits += 1;
                    self.selected.push(held);
                }
                continue;
            }
            let r = &residency.residents[face / 6];
            let tile = r.tiles[face % 6];
            let layers = if opens_static { 3 } else { 1 };
            let cost = tile.size * tile.size * layers;
            if static_dirty || !self.supports_multi_draw_count {
                if updates + layers > data.budget.updates_per_frame
                    || texels + cost > data.budget.update_texels_per_frame
                {
                    // Without a GPU draw count the held draws are not
                    // gated, and the budget is what bounds them.
                    if holds
                        && self.supports_multi_draw_count
                        && free_visits < MAX_UNMETERED_FACES_PER_FRAME
                    {
                        free_visits += 1;
                        self.face_deferred[face] = self.schedule_frame;
                        self.selected.push(held);
                    }
                    continue;
                }
                updates += layers;
                texels += cost;
            } else {
                if free_visits >= MAX_UNMETERED_FACES_PER_FRAME {
                    continue;
                }
                free_visits += 1;
            }
            self.selected.push(ShadowFaceService {
                face,
                static_dirty,
                mode: if opens_static {
                    ShadowFaceMode::InPlace
                } else {
                    ShadowFaceMode::Held
                },
            });
        }
        self.last_visits = (self.selected.len().saturating_sub(free_visits), free_visits);
        if let Some(began) = swap {
            self.selected.push(ShadowFaceService {
                face: began.face,
                static_dirty: true,
                mode: ShadowFaceMode::Swapped,
            });
        }
        self.published_selected = self.selected.as_slice().into();
        self.candidates = candidates;

        let serviced = self.selected.len() as u32;
        let mut clear_jobs = std::mem::take(&mut self.clear_scratch);
        clear_jobs.clear();
        clear_jobs.push([self.atlas_size, 0, 0, 0]);
        let mut static_jobs = 0u32;
        for is_static in [true, false] {
            for svc in &self.selected {
                if is_static {
                    if svc.mode != ShadowFaceMode::InPlace {
                        continue;
                    }
                    static_jobs += 1;
                }
                let tile = residency.residents[svc.face / 6].tiles[svc.face % 6];
                let gate = if svc.static_dirty {
                    0
                } else if is_static {
                    2
                } else {
                    1
                };
                clear_jobs.push([svc.face as u32, gate, tile.x | (tile.y << 16), tile.size]);
            }
        }
        if serviced > 0 {
            ctx.write_buffer(&self.clear_jobs, 0, bytemuck::cast_slice(&clear_jobs));
        }
        self.clear_scratch = clear_jobs;

        let static_work = static_jobs > 0;
        self.static_work = static_work;
        self.static_jobs = static_jobs;

        let mut cmds = ctx.graphics_cmds();
        if self.dirty_readback.is_none() {
            let buffer = self.readbacks.get(ctx.device, MAX_SHADOW_FACES as u64 * 4);
            cmds.copy_buffer_to_buffer(
                &self.dirty_buffers.face_dirty,
                0,
                &buffer,
                0,
                MAX_SHADOW_FACES as u64 * 4,
            );
            self.dirty_readback = Some(DirtyReadback {
                frame: self.schedule_frame,
                buffer,
                ready: Arc::new(AtomicBool::new(false)),
                mapping: false,
            });
        }

        // Prepare spread back-tile on slice 0 and record spread job for drawers.
        let mut spread_swap_handoff: Option<(SpreadBegan, wgpu::BindGroup)> = None;
        if let Some(r) = redraw {
            let tile = r.began.tile;
            if r.next == 0 {
                let row = r.began.face as u64 * MATRIX_ROW_BYTES;
                cmds.copy_buffer_to_buffer(
                    desired,
                    row,
                    &self.spread_matrices,
                    row,
                    MATRIX_ROW_BYTES,
                );
                // Also freeze cascade splits in slot 4 when spreading directional cascade 0.
                if r.began.face % 6 == 0 && residency.residents[r.began.face / 6].tiles[4].size == 0
                {
                    let splits_row = (r.began.face + 4) as u64 * MATRIX_ROW_BYTES;
                    cmds.copy_buffer_to_buffer(
                        desired,
                        splits_row,
                        &self.spread_matrices,
                        splits_row,
                        MATRIX_ROW_BYTES,
                    );
                }
            }
            let back = self.ensure_spread_back(ctx.device, tile);
            if r.next == 0 {
                let _clear = cmds.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("ShadowAtlas: clear spread back"),
                    color_attachments: &[],
                    depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                        view: &back.view,
                        depth_ops: Some(wgpu::Operations {
                            load: wgpu::LoadOp::Clear(1.0),
                            store: wgpu::StoreOp::Store,
                        }),
                        stencil_ops: None,
                    }),
                    timestamp_writes: None,
                    occlusion_query_set: None,
                    multiview_mask: None,
                });
            }
            let is_swap = swap.is_some();
            if is_swap {
                spread_swap_handoff = Some((r.began, back.group.clone()));
                self.spread_active = None;
            } else if let Some(active) = self.spread_active.as_mut() {
                active.next += 1;
            }
            self.active_spread_job = Some(ShadowSpreadJob {
                face: r.began.face,
                tile,
                next: r.next,
                slices: r.slices,
                swap: is_swap,
            });
        }

        // Clear serviced static and dynamic depth pages before drawers run.
        if serviced > 0 {
            if static_work {
                ctx.begin_gpu_scope(&mut cmds, "ShadowAtlas: clear static");
                let mut pass = cmds.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("ShadowAtlas: clear static"),
                    color_attachments: &[],
                    depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                        view: &self.static_face_view,
                        depth_ops: Some(wgpu::Operations {
                            load: wgpu::LoadOp::Load,
                            store: wgpu::StoreOp::Store,
                        }),
                        stencil_ops: None,
                    }),
                    timestamp_writes: None,
                    occlusion_query_set: None,
                    multiview_mask: None,
                });
                pass.set_pipeline(&self.depth_clear_pipeline);
                pass.set_bind_group(0, &self.clear_group, &[]);
                pass.draw(0..6, 0..static_jobs * PAGES_PER_FACE);
                drop(pass);
                ctx.end_gpu_scope(&mut cmds, "ShadowAtlas: clear static");
            }

            ctx.begin_gpu_scope(&mut cmds, "ShadowAtlas: clear dynamic");
            let first = static_jobs * PAGES_PER_FACE;
            let mut pass = cmds.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("ShadowAtlas: clear dynamic"),
                color_attachments: &[],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &self.dynamic_face_view,
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Load,
                        store: wgpu::StoreOp::Store,
                    }),
                    stencil_ops: None,
                }),
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            pass.set_pipeline(&self.depth_clear_pipeline);
            pass.set_bind_group(0, &self.clear_group, &[]);
            pass.draw(0..6, first..first + serviced * PAGES_PER_FACE);
            drop(pass);
            ctx.end_gpu_scope(&mut cmds, "ShadowAtlas: clear dynamic");

            // Clear transmittance tiles for any serviced static/swapped face
            // that is rebuilding or when translucent casters exist.
            let mut trans_jobs = std::mem::take(&mut self.transmittance_clear_scratch);
            trans_jobs.clear();
            let mut has_trans_clears = false;
            for svc in &self.selected {
                if svc.mode != ShadowFaceMode::Held && (svc.static_dirty || self.has_transmissive) {
                    has_trans_clears = true;
                    break;
                }
            }
            if has_trans_clears {
                // Note: `clear_jobs` already holds all static `InPlace` faces at indices `1..=static_jobs`.
                // If a face is `Swapped`, its clear job is in the dynamic half (with gate=0 because `static_dirty = true`).
                // Clear all static InPlace jobs in one draw, plus any Swapped face at the tail of `clear_jobs`.
                ctx.begin_gpu_scope(&mut cmds, "ShadowAtlas: clear transmittance");
                // The optical depth layer, when it exists, is cleared with the
                // colour: both accumulate over the same faces.
                for view in std::iter::once(&self.transmittance_face_view)
                    .chain(self.thickness_face_view.as_ref())
                {
                    let mut pass = cmds.begin_render_pass(&wgpu::RenderPassDescriptor {
                        label: Some("ShadowAtlas: clear transmittance"),
                        color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                            view,
                            depth_slice: None,
                            resolve_target: None,
                            ops: wgpu::Operations {
                                load: wgpu::LoadOp::Load,
                                store: wgpu::StoreOp::Store,
                            },
                        })],
                        depth_stencil_attachment: None,
                        timestamp_writes: None,
                        occlusion_query_set: None,
                        multiview_mask: None,
                    });
                    pass.set_pipeline(&self.transmittance_clear_pipeline);
                    pass.set_bind_group(0, &self.transmittance_clear_group, &[]);
                    if static_jobs > 0 {
                        pass.draw(0..6, 0..static_jobs);
                    }
                    if swap.is_some() {
                        // The swapped face is the last entry of `self.selected`, so its dynamic
                        // job sits at index `static_jobs + serviced - 1`.
                        let swap_job = static_jobs + serviced - 1;
                        pass.draw(0..6, swap_job..swap_job + 1);
                    }
                    drop(pass);
                }
                ctx.end_gpu_scope(&mut cmds, "ShadowAtlas: clear transmittance");
            }
            self.transmittance_clear_scratch = trans_jobs;
        }

        // Fill retire handoff for `ShadowAtlasRetirePass`.
        {
            let mut h = self.handoff.lock().unwrap();
            h.selected.clear();
            h.selected.extend_from_slice(&self.selected);
            for (slot, r) in residency.residents.iter().enumerate() {
                // Directional lights use faces 0..3 and leave face 4 unallocated.
                let is_dir = r.owner != 0 && r.tiles[0].size > 0 && r.tiles[4].size == 0;
                h.directional_caster_mask[slot * 6] = is_dir;
            }
            h.spread_swap = spread_swap_handoff;
            h.schedule_frame = self.schedule_frame;
            h.static_generation = hints.static_generation;
            h.material_epoch = self.material_refresh.epoch();
            h.desired_matrices = Some(desired.clone());
            h.published_matrices = Some(data.shadow_matrices.clone());
            h.frozen_matrices = Some(if self.spread_enabled {
                self.spread_matrices.clone()
            } else {
                desired.clone()
            });
            h.per_caster_dirty_gen.clear();
            h.per_caster_dirty_gen
                .extend_from_slice(&data.per_caster_dirty_gen);
        }

        // A spread redraw moves one slice a frame.
        self.unfinished |= self.spread_active.is_some();
        self.work.set(updates, texels);
        Ok(())
    }
}

impl RenderPass for ShadowAtlasRetirePass {
    fn name(&self) -> &'static str {
        "ShadowAtlasRetire"
    }

    fn ports(&self) -> &[PortDecl] {
        &self.decls
    }

    fn execute(&mut self, ctx: &mut PassContext) -> HelioResult<()> {
        helio_core::cpu_scope!("ShadowAtlasRetire: execute");
        let (
            selected,
            dir_mask,
            spread_swap,
            schedule_frame,
            static_generation,
            material_epoch,
            desired,
            published,
            frozen,
            dirty_gens,
        ) = {
            let mut h = self.handoff.lock().unwrap();
            if h.selected.is_empty() && h.spread_swap.is_none() {
                return Ok(());
            }
            (
                h.selected.clone(),
                h.directional_caster_mask.clone(),
                h.spread_swap.take(),
                h.schedule_frame,
                h.static_generation,
                h.material_epoch,
                h.desired_matrices.clone(),
                h.published_matrices.clone(),
                h.frozen_matrices.clone(),
                h.per_caster_dirty_gen.clone(),
            )
        };

        let (Some(desired), Some(published), Some(frozen)) = (desired, published, frozen) else {
            return Ok(());
        };

        let mut cmds = ctx.graphics_cmds();

        // If a multi-frame spread static redraw finished this frame, blit its back tile into static atlas.
        let swapped_began = if let Some((began, back_group)) = spread_swap {
            ctx.begin_gpu_scope(&mut cmds, "ShadowAtlas: spread swap");
            let mut pass = cmds.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("ShadowAtlas/SpreadSwap"),
                color_attachments: &[],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &self.static_face_view,
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Load,
                        store: wgpu::StoreOp::Store,
                    }),
                    stencil_ops: None,
                }),
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            pass.set_viewport(
                began.tile.x as f32,
                began.tile.y as f32,
                began.tile.size as f32,
                began.tile.size as f32,
                0.0,
                1.0,
            );
            pass.set_pipeline(&self.spread_blit);
            pass.set_bind_group(0, &back_group, &[]);
            pass.draw(0..3, 0..1);
            drop(pass);
            ctx.end_gpu_scope(&mut cmds, "ShadowAtlas: spread swap");
            Some(began)
        } else {
            None
        };

        let serviced = selected.len() as u32;
        if serviced > 0 {
            let mut retire = std::mem::take(&mut self.retire_scratch);
            retire.clear();
            retire.push(serviced);
            retire.push(MAX_SHADOW_FACES as u32);
            retire.extend(selected.iter().map(|svc| {
                let sync = if svc.face % 6 == 0 && dir_mask.get(svc.face).copied().unwrap_or(false)
                {
                    SYNC_SPLITS_BIT
                } else {
                    0
                };
                svc.face as u32 | ((svc.mode as u32) << 16) | sync
            }));
            ctx.write_buffer(&self.retire_jobs, 0, bytemuck::cast_slice(&retire));
            self.retire_scratch = retire;

            let key = [desired.clone(), published.clone(), frozen.clone()];
            if self.retire_group_key.as_ref() != Some(&key) {
                self.retire_group =
                    Some(ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
                        label: Some("ShadowAtlas/Retire BG"),
                        layout: &self.retire_layout,
                        entries: &[
                            wgpu::BindGroupEntry {
                                binding: 0,
                                resource: self.retire_jobs.as_entire_binding(),
                            },
                            wgpu::BindGroupEntry {
                                binding: 1,
                                resource: desired.as_entire_binding(),
                            },
                            wgpu::BindGroupEntry {
                                binding: 2,
                                resource: published.as_entire_binding(),
                            },
                            wgpu::BindGroupEntry {
                                binding: 3,
                                resource: self.dirty_buffers.face_dirty.as_entire_binding(),
                            },
                            wgpu::BindGroupEntry {
                                binding: 4,
                                resource: self.dirty_buffers.face_pages.as_entire_binding(),
                            },
                            wgpu::BindGroupEntry {
                                binding: 5,
                                resource: self.dirty_buffers.face_geom_count.as_entire_binding(),
                            },
                            wgpu::BindGroupEntry {
                                binding: 6,
                                resource: frozen.as_entire_binding(),
                            },
                        ],
                    }));
                self.retire_group_key = Some(key);
            }

            ctx.begin_gpu_scope(&mut cmds, "ShadowAtlas: retire faces");
            {
                let mut pass = cmds.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("ShadowAtlas/Retire"),
                    timestamp_writes: None,
                });
                pass.set_pipeline(&self.retire_pipeline);
                pass.set_bind_group(0, self.retire_group.as_ref().unwrap(), &[]);
                pass.dispatch_workgroups(serviced.div_ceil(RETIRE_WORKGROUP), 1, 1);
            }
            ctx.end_gpu_scope(&mut cmds, "ShadowAtlas: retire faces");
        }

        // Write `ready = 2` markers and record updates for `ShadowAtlasPass` next frame.
        let mut updates = Vec::with_capacity(selected.len());
        for svc in &selected {
            if svc.mode != ShadowFaceMode::Held {
                // Always write `ready = 2` on retire of static rebuild or first draw.
                ctx.write_buffer(
                    &published,
                    svc.face as u64 * MATRIX_ROW_BYTES + 92,
                    bytemuck::bytes_of(&2u32),
                );
            }
            let began = swapped_began.filter(|_| svc.mode == ShadowFaceMode::Swapped);
            updates.push(RetiredFaceUpdate {
                face: svc.face,
                static_dirty: svc.static_dirty,
                mode: svc.mode,
                began,
                schedule_frame,
                static_generation,
                light_generation: dirty_gens.get(svc.face / 6).copied().unwrap_or(0),
                material_epoch,
            });
        }
        {
            let mut h = self.handoff.lock().unwrap();
            h.retired_faces = updates;
        }
        let _ = FACE_GEOM_COUNT_REGIONS;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_face_keeps_frames_coming_until_it_is_drawn_and_faded_in() {
        // Skipped by the budget, or drawn and not yet retired.
        assert!(face_unfinished(true, 0.0, 0.0));
        // Fading in.
        assert!(face_unfinished(false, 0.5, 1.0));
        // Drawn and at its strength: nothing more to draw.
        assert!(!face_unfinished(false, 1.0, 1.0));
    }

    #[test]
    fn spread_slices_follow_the_budget() {
        assert_eq!(spread_slices(1000, 0), 1);
        assert_eq!(spread_slices(0, 100), 1);
        assert_eq!(spread_slices(100, 100), 1);
        assert_eq!(spread_slices(101, 100), 2);
        assert_eq!(spread_slices(u64::MAX, 100), MAX_SPREAD_SLICES);
    }

    fn candidate(face: usize, state: FaceState, urgency: f32) -> Candidate {
        Candidate {
            face,
            static_dirty: state.static_dirty,
            opens_static: state.opens_static(),
            spread: false,
            holds: false,
            need: state.need().expect("visited"),
            urgency,
        }
    }

    #[test]
    fn a_face_opens_its_static_layer_only_when_the_cpu_knows_to() {
        let idle = FaceState {
            idle: true,
            ..Default::default()
        };
        let lingering = FaceState {
            lingering: true,
            ..Default::default()
        };
        assert_eq!(FaceState::default().need(), None);
        assert_eq!(idle.need(), Some(Need::Idle));
        assert_eq!(lingering.need(), Some(Need::Lingering));
        assert!(!idle.opens_static() && !lingering.opens_static());
        for visited in [idle, lingering] {
            let moved_caster = FaceState {
                pending_bits: 1,
                ..visited
            };
            assert_eq!(moved_caster.need(), Some(Need::Dirty));
            assert!(!moved_caster.opens_static());
            let moved_light = FaceState {
                pending_bits: 3,
                ..visited
            };
            assert_eq!(moved_light.need(), Some(Need::Dirty));
            assert!(moved_light.opens_static());
        }
        let rebuilt = FaceState {
            static_dirty: true,
            ..Default::default()
        };
        let cascade = FaceState {
            cascade_live: true,
            ..Default::default()
        };
        for known in [rebuilt, cascade] {
            assert_eq!(known.need(), Some(Need::Dirty));
            assert!(known.opens_static());
        }
    }

    #[test]
    fn dirty_faces_come_before_clean_ones_however_urgent() {
        let idle = FaceState {
            idle: true,
            ..Default::default()
        };
        let lingering = FaceState {
            lingering: true,
            ..idle
        };
        let dirty = FaceState {
            pending_bits: 1,
            ..lingering
        };
        // More clean faces than there are slots, all of them more urgent.
        let clean = MAX_UNMETERED_FACES_PER_FRAME + 10;
        let mut candidates: Vec<_> = (0..clean)
            .map(|face| candidate(face, idle, 100.0 + face as f32))
            .collect();
        candidates.push(candidate(clean, lingering, 2.0));
        candidates.push(candidate(clean + 1, dirty, 0.5));
        candidates.push(candidate(clean + 2, dirty, 1.0));
        rank(&mut candidates);
        let faces: Vec<_> = candidates.iter().take(4).map(|c| c.face).collect();
        assert_eq!(faces, [clean + 2, clean + 1, clean, clean - 1]);
    }

    #[test]
    fn atlas_shaders_validate() {
        for (name, source) in [
            ("depth_clear", include_str!("../shaders/depth_clear.wgsl")),
            ("retire", include_str!("../shaders/retire.wgsl")),
            (
                "transmittance_clear",
                include_str!("../shaders/transmittance_clear.wgsl"),
            ),
            ("spread_blit", include_str!("../shaders/spread_blit.wgsl")),
        ] {
            let module = naga::front::wgsl::parse_str(source)
                .unwrap_or_else(|e| panic!("{name}: {}", e.emit_to_string(source)));
            naga::valid::Validator::new(
                naga::valid::ValidationFlags::all(),
                naga::valid::Capabilities::all(),
            )
            .validate(&module)
            .unwrap_or_else(|e| panic!("{name}: {e:?}"));
        }
    }
}
