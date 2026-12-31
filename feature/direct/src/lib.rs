//! The lights' direct pass: direct light at the pixels from every local
//! light and emitter, by ReSTIR DI over the frame's light contract
//! (Helio's `docs/architecture/rendering.md`, section 8 part 5, "As built:
//! step 6"). It names no light kind: the frame's light tree chooses among
//! every kind's lights and each kind's sampler evaluates its own, a kept
//! sample is asked for again by an "at" query (its light and its point in
//! the light's own coordinates), visibility is an occlusion stream every
//! tracer answers, the receivers are the G-buffer's, reuse goes through the
//! frame's history and resampling (`frame_reservoir`).
//!
//! A frame, a traced texel (`shaders/direct.wgsl`), four passes with the
//! frame's answers between them:
//!
//! 1. [`Stage::Candidates`]: notes what each 8x8 traced screen tile's
//!    surfaces span (`direct_tile_bounds`), then presamples a set of 32 light
//!    candidates per depth bucket a tile (`direct_tile_presample`: 32 unsplit
//!    on warp 0, 32 + 32 across warps 0 and 1 on depth-split sets) over the
//!    box(es) holding every surface of the tiles within `DIRECT_SHARE_TILES`,
//!    with no normal culling (`light_tree_choose_box`), each a light and the
//!    part of it to draw on (a mesh's triangle, `light_evaluate_part`: its
//!    tree is walked 32 times a tile, not `C` times a pixel). Each pixel then
//!    draws `C` candidates, each from the set of a tile picked at random
//!    within that reach, evaluates them inline (`light_evaluate_draw_part`)
//!    over `//!use frame_light_evaluate` and resamples them into 1 kept
//!    candidate by what the surface reflects of each. A set read by its own
//!    tile alone lights the tile's texels together by its rare bright
//!    samples (square clumps that reuse holds). It
//!    evaluates the previous reservoir's light at `x` (`light_evaluate_at`),
//!    and writes visibility stream `direct_visibility` (2 rays/traced pixel).
//! 2. [`Stage::Reuse`]: evaluates temporal "at" answers inline, combines
//!    candidate + temporal into `current`, selects `k` spatial neighbours for
//!    a texel whose reservoir rests on fewer samples than a settled estimate
//!    (`denoise::SETTLED_SAMPLES`), and writes their visibility stream
//!    `direct_spatial` (`2k` rays such a texel, compacted).
//! 3. [`Stage::Combine`]: evaluates spatial "at" answers inline, combines `own`
//!    with its neighbours, and writes 1 exact-emission "at" row per traced
//!    pixel into light batch `direct_exact` (`light_samples::sample`).
//! 4. [`Stage::Shade`]: shades the diffuse and specular denoiser signals from
//!    `direct_exact`.
//!
//! `direct_temporal` and `direct_combine` run twice (`DIRECT_LAYERS`): without
//! the BSDF's sheen and clear coat for every texel whose surfaces have none,
//! and with them, dispatched indirectly, for the rest. Their code costs time
//! where no surface uses it.
//!
//! **What scales with what.** Between stages, a traced texel transfers only
//! `2` occlusion rays (`2 + 2k` until it settles) and 1 `"at"` row (`direct_exact`: 64 bytes/texel)
//! regardless of `C` (`4, 8, 16`); candidates and resampling work stay in
//! registers over `//!use frame_light_evaluate`. Memory: two 36-byte
//! reservoirs, picks (16 B), texels (16 B), neighbours (16 B), 6 visibility
//! rays at `k = 2` (288 B), and 1 `direct_exact` row (64 B) = 472 bytes per
//! traced texel, plus signals.
//!
//! **Membership.** The node builds where a sampler answers light batches
//! and the frame publishes its history, for the primary view; its passes are
//! members while any sampler holds a light in the scene
//! (`light_samples::content`).

pub mod infinite;

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

use bytemuck::{Pod, Zeroable};
use glam::DVec3;
use helio_core::graph::ports::{Buffer, Contract, Io, Layout, Opt, Port, PortDecl, Ports, Texture};
use helio_core::{
    PassContext, PassIo, PortReads, PrepareContext, RenderPass, Result as HelioResult,
};
use helio_feature_api::{
    BuildEnv, Feature, FeatureRegistrar, NodeBuild, NodeDescriptor, ParamDesc,
};
use helio_frame_api::denoise::{self, Signal, TraceBlock};
use helio_frame_api::gbuffer::{GBufferReads, DEPTH};
use helio_frame_api::history::{self, Need};
use helio_frame_api::lighting::traced_specular::{self, TracedSpecular};
use helio_frame_api::lighting::{
    lighting_model, model, DIRECTIONAL_VISIBILITY, DIRECTIONAL_VISIBILITY_LIGHTS,
};
use helio_frame_api::rays::light_samples::LightBatchPorts;
use helio_frame_api::rays::light_samples::{
    self, LightBatch, LightEvaluation, ShaderResourceCounts,
};
use helio_frame_api::rays::stream::StreamPorts;
use helio_frame_api::rays::stream::{self, RayClass, Stream, StreamHeader};
use helio_frame_api::sampling::HASH_SNIPPET;
use helio_frame_api::view::view_of;
use helio_frame_api::{FrameNode, Slot};
use helio_light_api::DirectSettings;

/// The snippets `direct.wgsl` is built with.
pub const SNIPPETS: [helio_core::shader::ShaderSnippet; 10] = [
    HASH_SNIPPET,
    stream::SNIPPET,
    light_samples::SNIPPET,
    helio_frame_api::gbuffer::SURFACE_SNIPPET,
    helio_frame_api::gbuffer::BSDF_SNIPPET,
    history::SNIPPET,
    history::SURFACE_STOPS_SNIPPET,
    history::SURFACE_SEEN_SNIPPET,
    denoise::IRRADIANCE_SNIPPET,
    helio_frame_api::reservoir::SNIPPET,
];

/// A reservoir's bytes (`DirectReservoir`).
pub const RESERVOIR_BYTES: u64 = 36;
/// The most neighbours a texel's spatial reuse takes (`DIRECT_MAX_NEIGHBOURS`).
pub const MAX_NEIGHBOURS: u32 = 4;
/// The spatial neighbours' radius (traced texels): within the denoiser's
/// own reach at full history, as GI's gather (its `SPATIAL_RADIUS`).
pub const SPATIAL_RADIUS: f32 = 3.0;
/// Traced texels per screen tile side for presampled candidate sets (`DIRECT_TILE_SIDE`).
pub const TILE_SIDE: u32 = 8;
/// Entries per screen tile in `tile_samples` (`DIRECT_TILE_STRIDE`: 1 header, the
/// set's depth split and the change of the tile's light, + what the tile's own
/// surfaces span + 64 presampled lights).
pub const TILE_STRIDE: u64 = 70;
/// Bytes of one entry (`TileSample`: light, part, probability).
const TILE_SAMPLE_BYTES: u64 = 12;

pub use helio_light_api::{diffuse_signal, specular_signal};

const HAS_PREVIOUS: u32 = 1;
const REUSE: u32 = 2;

/// `DirectFrame` (`direct.wgsl`).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
struct GpuDirectFrame {
    size: [u32; 4],
    info: [u32; 4],
    reuse: [f32; 4],
    forward: [f32; 4],
    eye: [f32; 4],
    previous_eye: [f32; 4],
}

const FRAME_BYTES: u64 = std::mem::size_of::<GpuDirectFrame>() as u64;

/// How the pass runs, from [`DirectSettings`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DirectConfig {
    pub block: TraceBlock,
    pub candidates: u32,
    pub reuse: bool,
    pub neighbours: u32,
    pub history: u32,
    pub infinite_budget: u32,
    pub sun_block: TraceBlock,
    pub sun_slots_follow_scene: bool,
}

impl DirectConfig {
    pub fn of(settings: &DirectSettings) -> Self {
        Self {
            block: TraceBlock::of_pixels(settings.block).unwrap_or(TraceBlock::One),
            candidates: settings.candidates.clamp(1, 32),
            reuse: settings.reuse,
            neighbours: settings.neighbours.min(MAX_NEIGHBOURS),
            history: settings.history.max(1),
            infinite_budget: settings
                .infinite_budget
                .min(helio_light_api::MAX_DIRECTIONAL_LIGHTS as u32),
            sun_block: TraceBlock::of_pixels(settings.sun_block).unwrap_or(TraceBlock::One),
            sun_slots_follow_scene: settings.sun_slots_follow_scene,
        }
    }

    /// Rays a texel: the visibility stream, the spatial one.
    fn rays(&self) -> [u32; 2] {
        [2, 2 * self.neighbours.max(1)]
    }
}

/// The pass's exact-emission batch and visibility streams.
#[derive(Clone, Copy)]
struct Names {
    exact: LightBatch,
    streams: [Stream; 2],
    diffuse: Signal,
    specular: Signal,
}

impl Names {
    fn new(config: &DirectConfig, traced: u32) -> Self {
        let rays = config.rays();
        Self {
            exact: LightBatch::new("direct_exact", traced),
            streams: [
                Stream::new("direct_visibility", RayClass::Occlusion, traced * rays[0]),
                Stream::new("direct_spatial", RayClass::Occlusion, traced * rays[1]),
            ],
            diffuse: diffuse_signal(config.block),
            specular: specular_signal(config.block),
        }
    }
}

/// The buffers of one traced size. Persistent buffers stay allocated across
/// frames; intra-frame buffers are leased per stage port and released by the graph
/// once their last reader has recorded.
struct Buffers {
    traced: [u32; 2],
    /// The two reservoir sets: this frame's is `latest`.
    reservoirs: [wgpu::Buffer; 2],
    latest: usize,
    exact_header: wgpu::Buffer,
    stream_headers: [wgpu::Buffer; 2],
    picks: Option<wgpu::Buffer>,
    texels: Option<wgpu::Buffer>,
    neighbours: Option<wgpu::Buffer>,
    /// The dispatch of the stages built with a surface's layers, as the
    /// candidates stage found it needed.
    layers_dispatch: wgpu::Buffer,
    tile_samples: Option<wgpu::Buffer>,
    exact_queries: Option<wgpu::Buffer>,
    exact_samples: Option<wgpu::Buffer>,
    v1_rays: Option<wgpu::Buffer>,
    v1_hits: Option<wgpu::Buffer>,
    v2_rays: Option<wgpu::Buffer>,
    v2_hits: Option<wgpu::Buffer>,
    signals: [wgpu::Texture; 4],
    views: [wgpu::TextureView; 4],
    /// The reservoirs hold the previous frame's.
    primed: bool,
}

fn storage_buffer(device: &wgpu::Device, label: &str, bytes: u64) -> wgpu::Buffer {
    device.create_buffer(&wgpu::BufferDescriptor {
        label: Some(label),
        size: bytes.max(16),
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    })
}

fn header_buffer(device: &wgpu::Device, label: &str) -> wgpu::Buffer {
    device.create_buffer(&wgpu::BufferDescriptor {
        label: Some(label),
        size: StreamHeader::BYTES,
        usage: wgpu::BufferUsages::STORAGE
            | wgpu::BufferUsages::COPY_DST
            | wgpu::BufferUsages::INDIRECT,
        mapped_at_creation: false,
    })
}

impl Buffers {
    fn new(
        device: &wgpu::Device,
        _names: &Names,
        _config: &DirectConfig,
        traced: [u32; 2],
    ) -> Self {
        let n = u64::from(traced[0].max(1) * traced[1].max(1));
        let signals = [0, 1, 2, 3].map(|_| {
            device.create_texture(&wgpu::TextureDescriptor {
                label: Some("Direct signal"),
                size: wgpu::Extent3d {
                    width: traced[0].max(1),
                    height: traced[1].max(1),
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::Rgba16Float,
                usage: wgpu::TextureUsages::STORAGE_BINDING
                    | wgpu::TextureUsages::TEXTURE_BINDING
                    | wgpu::TextureUsages::COPY_SRC,
                view_formats: &[],
                texture_binding_view_dimension: None,
            })
        });
        let views = [0, 1, 2, 3].map(|i| signals[i].create_view(&Default::default()));
        Self {
            traced,
            reservoirs: [0, 1]
                .map(|_| storage_buffer(device, "Direct reservoirs", n * RESERVOIR_BYTES)),
            latest: 0,
            exact_header: header_buffer(device, "Direct exact light header"),
            stream_headers: [
                header_buffer(device, "Direct visibility ray header"),
                header_buffer(device, "Direct spatial ray header"),
            ],
            picks: None,
            texels: None,
            neighbours: None,
            layers_dispatch: header_buffer(device, "Direct layers dispatch"),
            tile_samples: None,
            exact_queries: None,
            exact_samples: None,
            v1_rays: None,
            v1_hits: None,
            v2_rays: None,
            v2_hits: None,
            signals,
            views,
            primed: false,
        }
    }

    fn traced_count(&self) -> u64 {
        u64::from(self.traced[0].max(1) * self.traced[1].max(1))
    }

    fn tile_count(&self) -> u64 {
        u64::from(
            self.traced[0].max(1).div_ceil(TILE_SIDE) * self.traced[1].max(1).div_ceil(TILE_SIDE),
        )
    }
}

/// What the stages hand each other, leased from the graph's transient pool
/// until the last stage that reads it has recorded.
const fn stage_buffer(name: &'static str, id: &'static str, stride: u64) -> Contract<Buffer> {
    Contract::buffer(name, Layout { id, stride })
}
const PICKS: Contract<Buffer> = stage_buffer("direct_picks", "helio.direct_picks", 16);
const TEXELS: Contract<Buffer> = stage_buffer("direct_state", "helio.direct_texels", 16);
const NEIGHBOURS: Contract<Buffer> = stage_buffer("direct_neighbours", "helio.u32", 4);
const TILE_SAMPLES: Contract<Buffer> = stage_buffer(
    "direct_tile_samples",
    "helio.direct_tile_samples",
    TILE_SAMPLE_BYTES,
);
pub const RESERVOIRS: Contract<Buffer> = stage_buffer(
    "direct_reservoirs",
    "helio.direct_reservoirs",
    RESERVOIR_BYTES,
);

/// One stage's pins (the graph's `eval` pins are declared first, so their
/// handles are the same for every stage that evaluates lights).
struct StageIo {
    gbuffer: GBufferReads,
    depth: Port<Texture>,
    pixels: Port<Texture>,
    face: Port<Texture>,
    tile_samples: Option<Port<Buffer>>,
    picks: Option<Port<Buffer>>,
    texels: Option<Port<Buffer>>,
    neighbours: Option<Port<Buffer>>,
    reservoirs: Option<Port<Buffer>>,
    streams: [Option<StreamPorts>; 2],
    exact: Option<LightBatchPorts>,
    signals: Option<[Port<Texture>; 4]>,
}

impl StageIo {
    /// The pins of `stage`; `eval` is declared first where the stage
    /// evaluates lights.
    fn declare(io: &mut Io, stage: Stage, names: &Names) -> Self {
        let gbuffer = GBufferReads::declare(io);
        let mut ports = Self {
            gbuffer,
            depth: io.read("depth", DEPTH),
            pixels: io.read("history_pixels", history::PIXELS),
            face: io.read(history::FACE.name, history::FACE),
            tile_samples: None,
            picks: None,
            texels: None,
            neighbours: None,
            reservoirs: None,
            streams: [None, None],
            exact: None,
            signals: None,
        };
        let [v1, v2] = names.streams;
        match stage {
            Stage::Candidates => {
                ports.tile_samples = Some(io.publish("tile_samples", TILE_SAMPLES));
                ports.picks = Some(io.publish("picks", PICKS));
                ports.texels = Some(io.publish("texels", TEXELS));
                ports.streams[0] = Some(v1.declare_owner(io));
            }
            Stage::Reuse => {
                ports.tile_samples = Some(io.read("tile_samples", TILE_SAMPLES));
                ports.picks = Some(io.read("picks", PICKS));
                ports.texels = Some(io.read("texels", TEXELS));
                ports.streams[0] = Some(v1.declare_reader(io));
                ports.neighbours = Some(io.publish("neighbours", NEIGHBOURS));
                ports.reservoirs = Some(io.publish("reservoirs", RESERVOIRS));
                ports.streams[1] = Some(v2.declare_owner(io));
            }
            Stage::Combine => {
                ports.picks = Some(io.read("picks", PICKS));
                ports.texels = Some(io.read("texels", TEXELS));
                ports.neighbours = Some(io.read("neighbours", NEIGHBOURS));
                ports.reservoirs = Some(io.read("reservoirs", RESERVOIRS));
                ports.streams[1] = Some(v2.declare_reader(io));
                ports.exact = Some(names.exact.declare_owner(io));
            }
            Stage::Shade => {
                ports.tile_samples = Some(io.read("tile_samples", TILE_SAMPLES));
                ports.picks = Some(io.read("picks", PICKS));
                ports.texels = Some(io.read("texels", TEXELS));
                ports.reservoirs = Some(io.read("reservoirs", RESERVOIRS));
                ports.exact = Some(names.exact.declare_reader(io));
                ports.signals = Some([
                    io.publish("diffuse_signal_0", names.diffuse.input(0)),
                    io.publish("diffuse_signal_1", names.diffuse.input(1)),
                    io.publish("specular_signal_0", names.specular.input(0)),
                    io.publish("specular_signal_1", names.specular.input(1)),
                ]);
            }
        }
        ports
    }
}

/// What the stages share: the buffers, the frame's uniform, the bindings.
struct State {
    config: DirectConfig,
    names: Names,
    buffers: Option<Buffers>,
    frame: wgpu::Buffer,
    gpu: GpuDirectFrame,
    layouts: [wgpu::BindGroupLayout; 7],
    evaluation: LightEvaluation,
    pipelines: [helio_core::shader::DeferredCompute; 7],
    /// [`LAYERED`]'s stages, built with a surface's layers.
    layered: [helio_core::shader::DeferredCompute; LAYERED.len()],
    stand_in: wgpu::TextureView,
    cache: helio_core::gpu_cache::GpuCache,
    /// The frame's origin when the view last rendered, its eye then.
    origin: DVec3,
    eye: glam::Vec3,
    /// The indirect-specular layer whose rays meet lights this pass samples
    /// (e.g. GI's reflections; it may build after this pass).
    traced_specular: TracedSpecular,
    stats: helio_core::FrameStats,
    /// The visibility rays' counter.
    stat: helio_core::StatSlot,
}

/// `direct.wgsl`'s entry points, in the order of [`State::pipelines`].
const ENTRIES: [&str; 7] = [
    "direct_tile_bounds",
    "direct_tile_presample",
    "direct_candidates",
    "direct_temporal",
    "direct_spatial_rows",
    "direct_combine",
    "direct_shade",
];

/// The stages of [`ENTRIES`] built twice (`DIRECT_LAYERS` in the shader): with
/// a surface's sheen and clear coat for where a surface has any, and without
/// for everywhere else.
const LAYERED: [usize; 2] = [3, 5];

/// Stage-scoped `@group(0)` bind-group layout entries matching each entry
/// point's static accesses (cuts live storage-buffer bindings from 13 to 2–7
/// for Metal/WebGPU slot headroom without renumbering WGSL bindings).
fn layout_entries_for(stage: usize) -> Vec<wgpu::BindGroupLayoutEntry> {
    let compute = wgpu::ShaderStages::COMPUTE;
    let buffer = |binding, ty| wgpu::BindGroupLayoutEntry {
        binding,
        visibility: compute,
        ty: wgpu::BindingType::Buffer {
            ty,
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    };
    let storage =
        |binding, read_only| buffer(binding, wgpu::BufferBindingType::Storage { read_only });
    let texture = |binding, sample_type| wgpu::BindGroupLayoutEntry {
        binding,
        visibility: compute,
        ty: wgpu::BindingType::Texture {
            sample_type,
            view_dimension: wgpu::TextureViewDimension::D2,
            multisampled: false,
        },
        count: None,
    };
    let stex = |binding| wgpu::BindGroupLayoutEntry {
        binding,
        visibility: compute,
        ty: wgpu::BindingType::StorageTexture {
            access: wgpu::StorageTextureAccess::WriteOnly,
            format: wgpu::TextureFormat::Rgba16Float,
            view_dimension: wgpu::TextureViewDimension::D2,
        },
        count: None,
    };
    let float = wgpu::TextureSampleType::Float { filterable: false };
    // What `surface_at` loads: albedo, normal, ORM, F0, lobes.
    let gbuffer = [
        (3, float),
        (4, wgpu::TextureSampleType::Uint),
        (5, float),
        (6, wgpu::TextureSampleType::Uint),
        (7, wgpu::TextureSampleType::Uint),
    ];
    let mut entries = vec![
        buffer(0, wgpu::BufferBindingType::Uniform),
        storage(1, true),
        texture(2, wgpu::TextureSampleType::Depth),
    ];
    match stage {
        0 | 1 => {
            // direct_tile_bounds, direct_tile_presample
            entries.push(storage(25, false));
        }
        2 => {
            // direct_candidates
            entries.extend(gbuffer.map(|(b, ty)| texture(b, ty)));
            entries.push(texture(9, float));
            entries.push(texture(27, wgpu::TextureSampleType::Uint));
            entries.extend([
                storage(10, false),
                storage(12, false),
                storage(13, false),
                storage(17, false),
                storage(18, false),
                storage(25, false),
                storage(26, false),
            ]);
        }
        3 => {
            // direct_temporal
            entries.extend(gbuffer.map(|(b, ty)| texture(b, ty)));
            entries.extend([
                storage(10, false),
                storage(11, false),
                storage(12, false),
                storage(13, false),
                storage(18, false),
                storage(25, false),
            ]);
        }
        4 => {
            // direct_spatial_rows
            entries.extend(gbuffer.map(|(b, ty)| texture(b, ty)));
            entries.extend([
                storage(11, false),
                storage(12, false),
                storage(13, false),
                storage(14, false),
                storage(19, false),
                storage(20, false),
                storage(28, false),
                storage(29, false),
            ]);
        }
        5 => {
            // direct_combine
            entries.extend(gbuffer.map(|(b, ty)| texture(b, ty)));
            entries.extend([
                storage(11, false),
                storage(12, false),
                storage(13, false),
                storage(14, false),
                storage(15, false),
                storage(20, false),
            ]);
        }
        _ => {
            // direct_shade
            entries.extend(gbuffer.map(|(b, ty)| texture(b, ty)));
            entries.extend([
                storage(11, false),
                storage(12, false),
                storage(13, false),
                storage(16, true),
                storage(25, false),
            ]);
            entries.extend((21..25).map(stex));
        }
    }
    entries
}

impl State {
    fn new(
        env: &mut BuildEnv<'_>,
        config: DirectConfig,
        names: Names,
        evaluation: LightEvaluation,
    ) -> Result<Self, String> {
        evaluation.check_limits(
            env.device,
            ShaderResourceCounts {
                bind_groups: 2,
                storage_buffers: 8,
                uniform_buffers: 1,
                sampled_textures: 8,
                storage_textures: 4,
                samplers: 0,
            },
        )?;
        let traced_specular = traced_specular::of(env);
        let surface_met = light_samples::surface_met_samplers(env);
        let device = env.device;
        let stats = &env.stats;
        let layouts: [wgpu::BindGroupLayout; 7] = std::array::from_fn(|i| {
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some(ENTRIES[i]),
                entries: &layout_entries_for(i),
            })
        });
        let source = helio_core::shader::source_text(
            "Direct light",
            helio_core::include_wgsl!("../shaders/direct.wgsl"),
        );
        let resolved = evaluation.resolve(&source, &SNIPPETS);
        let module = helio_core::shader::module(device, "Direct light", resolved.as_str());
        let shade_constants = [
            ("DIRECT_SURFACE_MET", f64::from(surface_met)),
            (
                "DIRECT_TRACED_SPECULAR_BLEND_FROM",
                f64::from(traced_specular::BLEND_FROM),
            ),
        ];
        let spatial_constants = [(
            "DIRECT_SPATIAL_STAT",
            f64::from(names.streams[1].stat(stats).index()),
        )];
        let build = |i: usize, layers: bool| {
            let entry = ENTRIES[i];
            let layer_constants = [("DIRECT_LAYERS", f64::from(u8::from(layers)))];
            let lights: &[_] = &[Some(&layouts[i]), Some(evaluation.layout())];
            let (bind_group_layouts, constants): (&[Option<&wgpu::BindGroupLayout>], &[_]) =
                match entry {
                    "direct_shade" => (&[Some(&layouts[i])], &shade_constants),
                    "direct_spatial_rows" => (lights, &spatial_constants),
                    _ => (
                        lights,
                        &layer_constants[..usize::from(LAYERED.contains(&i))],
                    ),
                };
            let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some(entry),
                bind_group_layouts,
                immediate_size: 0,
            });
            helio_core::shader::create_compute_pipeline_deferred(
                device,
                wgpu::ComputePipelineDescriptor {
                    label: Some(entry),
                    layout: Some(&pipeline_layout),
                    module: &module,
                    entry_point: Some(entry),
                    compilation_options: wgpu::PipelineCompilationOptions {
                        constants,
                        ..Default::default()
                    },
                    cache: None,
                },
            )
        };
        let pipelines = std::array::from_fn(|i| build(i, false));
        let layered = LAYERED.map(|i| build(i, true));
        let stand_in = device
            .create_texture(&wgpu::TextureDescriptor {
                label: Some("Direct light no G-buffer target"),
                size: wgpu::Extent3d {
                    width: 1,
                    height: 1,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::Rgba16Float,
                usage: wgpu::TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
                texture_binding_view_dimension: None,
            })
            .create_view(&Default::default());
        Ok(Self {
            stat: names.streams[0].stat(stats),
            config,
            names,
            buffers: None,
            frame: device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("Direct frame"),
                size: FRAME_BYTES,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }),
            gpu: GpuDirectFrame::default(),
            layouts,
            evaluation,
            pipelines,
            layered,
            stand_in,
            cache: helio_core::gpu_cache::GpuCache::new(),
            origin: DVec3::ZERO,
            eye: glam::Vec3::ZERO,
            traced_specular,
            stats: env.stats.clone(),
        })
    }

    /// The frame's sizes, buffers, uniform and the batch's and streams'
    /// counts (the first stage's `prepare`).
    fn prepare(&mut self, ctx: &PrepareContext) {
        self.evaluation.prepare(ctx);
        let size = [ctx.width.max(1), ctx.height.max(1)];
        let traced = self.names.diffuse.traced_size(size);
        if self.buffers.as_ref().is_none_or(|b| b.traced != traced) {
            self.buffers = Some(Buffers::new(ctx.device, &self.names, &self.config, traced));
        }
        let Some(buffers) = self.buffers.as_mut() else {
            return;
        };
        let has_previous = buffers.primed;
        if has_previous {
            buffers.latest ^= 1;
        }
        // A point of the previous frame's space is this frame's plus the
        // origin's move back (whole 1024 m steps: exact in f32).
        let eye = glam::Vec3::from_slice(&ctx.camera_data.position_near[..3]);
        let previous_eye = if has_previous {
            self.eye + (self.origin - ctx.world_origin).as_vec3()
        } else {
            eye
        };
        self.origin = ctx.world_origin;
        self.eye = eye;
        let n = traced[0] * traced[1];
        helio_core::upload::write_buffer(
            ctx.queue,
            &buffers.exact_header,
            0,
            bytemuck::bytes_of(&StreamHeader::of(n)),
        );
        // The spatial rays are counted as `direct_spatial_rows` writes them.
        let visibility = n * self.config.rays()[0];
        for (header, rays) in buffers.stream_headers.iter().zip([visibility, 0]) {
            helio_core::upload::write_buffer(
                ctx.queue,
                header,
                0,
                bytemuck::bytes_of(&StreamHeader::of(rays)),
            );
        }
        self.stats.add(self.stat, u64::from(visibility));
        let config = &self.config;
        let flags = (u32::from(has_previous) * HAS_PREVIOUS) | (u32::from(config.reuse) * REUSE);
        let p = ctx.camera_data.proj;
        let forward = ctx.camera_data.forward_far;
        self.gpu = GpuDirectFrame {
            size: [size[0], size[1], traced[0], traced[1]],
            info: [
                config.block.side(),
                ctx.frame_num as u32,
                flags,
                ctx.camera_data.view_info[3],
            ],
            reuse: [
                config.candidates as f32,
                config.neighbours as f32,
                config.history as f32,
                SPATIAL_RADIUS,
            ],
            forward: [
                forward[0],
                forward[1],
                forward[2],
                2.0 / (p[5].abs().max(1e-12) * size[1] as f32),
            ],
            eye: [eye.x, eye.y, eye.z, self.traced_specular.roughness()],
            previous_eye: [
                previous_eye.x,
                previous_eye.y,
                previous_eye.z,
                f32::from(config.infinite_budget > 0),
            ],
        };
        helio_core::upload::write_buffer(ctx.queue, &self.frame, 0, bytemuck::bytes_of(&self.gpu));
    }

    /// The stage's `@group(0)` bind group for `pipeline_idx`.
    fn bind_pipeline(
        &mut self,
        ctx: &PassContext,
        io: &StageIo,
        pipeline_idx: usize,
    ) -> Option<wgpu::BindGroup> {
        let buffers = self.buffers.as_ref()?;
        let gbuffer = [
            ctx.view(io.gbuffer.albedo),
            ctx.view(io.gbuffer.normal),
            ctx.view(io.gbuffer.orm),
            ctx.view(io.gbuffer.specular),
            ctx.view(io.gbuffer.lobes),
        ];
        let depth = ctx.view(io.depth);
        let pixels = ctx.view(io.pixels);
        let face = ctx.view(io.face);
        let view = |binding, view| wgpu::BindGroupEntry {
            binding,
            resource: wgpu::BindingResource::TextureView(view),
        };
        let bg = match pipeline_idx {
            0 | 1 => {
                let entries = [
                    entry(0, &self.frame),
                    entry(1, ctx.camera),
                    view(2, &depth),
                    entry(25, buffers.tile_samples.as_ref()?),
                ];
                self.cache.bind_group(
                    ctx.device,
                    &wgpu::BindGroupDescriptor {
                        label: Some(ENTRIES[pipeline_idx]),
                        layout: &self.layouts[pipeline_idx],
                        entries: &entries,
                    },
                )
            }
            2 => {
                let entries = [
                    entry(0, &self.frame),
                    entry(1, ctx.camera),
                    view(2, &depth),
                    view(3, &gbuffer[0]),
                    view(4, &gbuffer[1]),
                    view(5, &gbuffer[2]),
                    view(6, &gbuffer[3]),
                    view(7, &gbuffer[4]),
                    view(9, &pixels),
                    view(27, &face),
                    entry(10, &buffers.reservoirs[buffers.latest ^ 1]),
                    entry(12, buffers.picks.as_ref()?),
                    entry(13, buffers.texels.as_ref()?),
                    entry(17, buffers.v1_rays.as_ref()?),
                    entry(18, buffers.v1_hits.as_ref()?),
                    entry(25, buffers.tile_samples.as_ref()?),
                    entry(26, &buffers.layers_dispatch),
                ];
                self.cache.bind_group(
                    ctx.device,
                    &wgpu::BindGroupDescriptor {
                        label: Some(ENTRIES[2]),
                        layout: &self.layouts[2],
                        entries: &entries,
                    },
                )
            }
            3 => {
                let entries = [
                    entry(0, &self.frame),
                    entry(1, ctx.camera),
                    view(2, &depth),
                    view(3, &gbuffer[0]),
                    view(4, &gbuffer[1]),
                    view(5, &gbuffer[2]),
                    view(6, &gbuffer[3]),
                    view(7, &gbuffer[4]),
                    entry(10, &buffers.reservoirs[buffers.latest ^ 1]),
                    entry(11, &buffers.reservoirs[buffers.latest]),
                    entry(12, buffers.picks.as_ref()?),
                    entry(13, buffers.texels.as_ref()?),
                    entry(18, buffers.v1_hits.as_ref()?),
                    entry(25, buffers.tile_samples.as_ref()?),
                ];
                self.cache.bind_group(
                    ctx.device,
                    &wgpu::BindGroupDescriptor {
                        label: Some(ENTRIES[3]),
                        layout: &self.layouts[3],
                        entries: &entries,
                    },
                )
            }
            4 => {
                let entries = [
                    entry(0, &self.frame),
                    entry(1, ctx.camera),
                    view(2, &depth),
                    view(3, &gbuffer[0]),
                    view(4, &gbuffer[1]),
                    view(5, &gbuffer[2]),
                    view(6, &gbuffer[3]),
                    view(7, &gbuffer[4]),
                    entry(11, &buffers.reservoirs[buffers.latest]),
                    entry(12, buffers.picks.as_ref()?),
                    entry(13, buffers.texels.as_ref()?),
                    entry(14, buffers.neighbours.as_ref()?),
                    entry(19, buffers.v2_rays.as_ref()?),
                    entry(20, buffers.v2_hits.as_ref()?),
                    entry(28, &buffers.stream_headers[1]),
                    entry(29, self.stats.buffer()),
                ];
                self.cache.bind_group(
                    ctx.device,
                    &wgpu::BindGroupDescriptor {
                        label: Some(ENTRIES[4]),
                        layout: &self.layouts[4],
                        entries: &entries,
                    },
                )
            }
            5 => {
                let entries = [
                    entry(0, &self.frame),
                    entry(1, ctx.camera),
                    view(2, &depth),
                    view(3, &gbuffer[0]),
                    view(4, &gbuffer[1]),
                    view(5, &gbuffer[2]),
                    view(6, &gbuffer[3]),
                    view(7, &gbuffer[4]),
                    entry(11, &buffers.reservoirs[buffers.latest]),
                    entry(12, buffers.picks.as_ref()?),
                    entry(13, buffers.texels.as_ref()?),
                    entry(14, buffers.neighbours.as_ref()?),
                    entry(15, buffers.exact_queries.as_ref()?),
                    entry(20, buffers.v2_hits.as_ref()?),
                ];
                self.cache.bind_group(
                    ctx.device,
                    &wgpu::BindGroupDescriptor {
                        label: Some(ENTRIES[5]),
                        layout: &self.layouts[5],
                        entries: &entries,
                    },
                )
            }
            _ => {
                let entries = [
                    entry(0, &self.frame),
                    entry(1, ctx.camera),
                    view(2, &depth),
                    view(3, &gbuffer[0]),
                    view(4, &gbuffer[1]),
                    view(5, &gbuffer[2]),
                    view(6, &gbuffer[3]),
                    view(7, &gbuffer[4]),
                    entry(11, &buffers.reservoirs[buffers.latest]),
                    entry(12, buffers.picks.as_ref()?),
                    entry(13, buffers.texels.as_ref()?),
                    entry(16, buffers.exact_samples.as_ref()?),
                    entry(25, buffers.tile_samples.as_ref()?),
                    view(21, &buffers.views[0]),
                    view(22, &buffers.views[1]),
                    view(23, &buffers.views[2]),
                    view(24, &buffers.views[3]),
                ];
                self.cache.bind_group(
                    ctx.device,
                    &wgpu::BindGroupDescriptor {
                        label: Some(ENTRIES[6]),
                        layout: &self.layouts[6],
                        entries: &entries,
                    },
                )
            }
        };
        Some(bg)
    }
}

/// The pass's stages (module docs).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Stage {
    Candidates,
    Reuse,
    Combine,
    Shade,
}

/// One stage of the direct pass.
pub struct DirectPass {
    stage: Stage,
    state: Arc<Mutex<State>>,
    /// Whether any sampler holds a light (set by the first stage's
    /// membership, read by the other stages' member gate).
    present: Arc<AtomicBool>,
    /// Whether the light list holds any light (the infinite passes' gate
    /// with `present`).
    lit: Arc<AtomicBool>,
    content: light_samples::ContentFn,
    decls: Vec<PortDecl>,
    io: StageIo,
}

impl DirectPass {
    /// The stage's GPU scope name and pipeline indices.
    fn scopes(&self) -> &'static [(&'static str, usize)] {
        match self.stage {
            Stage::Candidates => &[
                ("Direct: tile bounds", 0),
                ("Direct: tile presample", 1),
                ("Direct: candidates", 2),
            ],
            Stage::Reuse => &[("Direct: temporal", 3), ("Direct: spatial rows", 4)],
            Stage::Combine => &[("Direct: combine", 5)],
            Stage::Shade => &[("Direct: shade", 6)],
        }
    }

    /// The signals' four textures as the last frame wrote them (diffuse 0
    /// and 1, specular 0 and 1), a texel a traced block: for tests and tools
    /// that read them back.
    pub fn signal_textures(&self) -> Option<[wgpu::Texture; 4]> {
        let state = self.state.lock().unwrap();
        state.buffers.as_ref().map(|b| b.signals.clone())
    }

    /// This frame's reservoirs (`DirectReservoir` rows), for tests.
    pub fn reservoirs(&self) -> Option<wgpu::Buffer> {
        let state = self.state.lock().unwrap();
        state
            .buffers
            .as_ref()
            .map(|b| b.reservoirs[b.latest].clone())
    }

    pub fn stage(&self) -> Stage {
        self.stage
    }
}

impl RenderPass for DirectPass {
    fn name(&self) -> &'static str {
        match self.stage {
            Stage::Candidates => "DirectCandidates",
            Stage::Reuse => "DirectReuse",
            Stage::Combine => "DirectCombine",
            Stage::Shade => "DirectShade",
        }
    }

    fn ports(&self) -> &[PortDecl] {
        &self.decls
    }

    fn is_member(&mut self, scene: &mut helio_core::SceneContent<'_>) -> bool {
        if self.stage == Stage::Candidates {
            let holds = (self.content)(scene);
            self.present.store(holds, Ordering::Relaxed);
            let lit = scene.holds_rows(helio_light_api::LIGHT_LIST);
            self.lit.store(lit, Ordering::Relaxed);
            return holds;
        }
        true
    }

    fn on_resize(&mut self, _device: &wgpu::Device, _size: helio_core::graph::RenderSize) {
        if self.stage == Stage::Candidates {
            if let Some(buffers) = self.state.lock().unwrap().buffers.as_mut() {
                buffers.primed = false;
            }
        }
    }

    fn on_leave(&mut self, _device: &wgpu::Device) {
        if self.stage == Stage::Candidates {
            let mut state = self.state.lock().unwrap();
            state.buffers = None;
        }
    }

    fn prepare(&mut self, ctx: &PrepareContext) -> HelioResult<()> {
        if self.stage == Stage::Candidates {
            self.state.lock().unwrap().prepare(ctx);
        }
        Ok(())
    }

    fn execute(&mut self, ctx: &mut PassContext) -> HelioResult<()> {
        let mut state = self.state.lock().unwrap();
        if self.stage == Stage::Candidates {
            state.cache.end_frame();
        }
        let rays = state.config.rays();
        let Some(buffers) = state.buffers.as_mut() else {
            return Ok(());
        };
        let n = buffers.traced_count();
        let tiles = buffers.tile_count();
        let traced = buffers.traced;
        let io = &self.io;
        let lease = |port: Option<Port<Buffer>>, label: &'static str, size: u64| {
            port.map(|port| ctx.lease_buffer(port, label, size.max(16)))
        };
        let [v1, v2] = &io.streams;
        match self.stage {
            Stage::Candidates => {
                buffers.tile_samples = lease(
                    io.tile_samples,
                    "Direct tile samples",
                    tiles * TILE_STRIDE * TILE_SAMPLE_BYTES,
                );
                buffers.picks = lease(io.picks, "Direct picks", n * 16);
                buffers.texels = lease(io.texels, "Direct texels", n * 16);
                buffers.v1_rays = lease(
                    v1.as_ref().map(|s| s.rays),
                    "Direct v1 rays",
                    n * u64::from(rays[0]) * stream::SceneRay::BYTES,
                );
                buffers.v1_hits = lease(
                    v1.as_ref().map(|s| s.hits),
                    "Direct v1 hits",
                    n * u64::from(rays[0]) * stream::SceneHit::BYTES,
                );
            }
            Stage::Reuse => {
                buffers.neighbours = lease(
                    io.neighbours,
                    "Direct neighbours",
                    n * 4 * u64::from(MAX_NEIGHBOURS),
                );
                buffers.v2_rays = lease(
                    v2.as_ref().map(|s| s.rays),
                    "Direct v2 rays",
                    n * u64::from(rays[1]) * stream::SceneRay::BYTES,
                );
                buffers.v2_hits = lease(
                    v2.as_ref().map(|s| s.hits),
                    "Direct v2 hits",
                    n * u64::from(rays[1]) * stream::SceneHit::BYTES,
                );
            }
            Stage::Combine => {
                buffers.exact_queries = lease(
                    io.exact.as_ref().map(|e| e.queries),
                    "Direct exact queries",
                    n * light_samples::LightQuery::BYTES,
                );
                buffers.exact_samples = lease(
                    io.exact.as_ref().map(|e| e.samples),
                    "Direct exact samples",
                    n * light_samples::LightSample::BYTES,
                );
            }
            Stage::Shade => {}
        }
        let g1 = (self.stage != Stage::Shade).then(|| state.evaluation.bind_group(ctx));
        let groups = [traced[0].div_ceil(8), traced[1].div_ceil(8)];
        let tile_groups = [traced[0].div_ceil(TILE_SIDE), traced[1].div_ceil(TILE_SIDE)];
        let scopes = self.scopes();
        let mut cmds = ctx.graphics_cmds();
        if self.stage == Stage::Candidates {
            if let Some(buffers) = state.buffers.as_ref() {
                cmds.clear_buffer(&buffers.layers_dispatch, 0, None);
            }
        }
        for &(scope, pipeline) in scopes {
            let Some(group0) = state.bind_pipeline(ctx, &self.io, pipeline) else {
                continue;
            };
            // The first two stages are a group a tile.
            let dispatch = if pipeline < 2 { tile_groups } else { groups };
            ctx.begin_gpu_scope(&mut cmds, scope);
            {
                let mut pass = cmds.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some(scope),
                    timestamp_writes: None,
                });
                pass.set_bind_group(0, Some(&group0), &[]);
                if let Some(group1) = g1.as_ref() {
                    pass.set_bind_group(1, Some(group1), &[]);
                }
                pass.set_pipeline(&state.pipelines[pipeline]);
                pass.dispatch_workgroups(dispatch[0], dispatch[1], 1);
                let layered = LAYERED.iter().position(|&stage| stage == pipeline);
                if let (Some(i), Some(buffers)) = (layered, state.buffers.as_ref()) {
                    pass.set_pipeline(&state.layered[i]);
                    pass.dispatch_workgroups_indirect(&buffers.layers_dispatch, 0);
                }
            }
            ctx.end_gpu_scope(&mut cmds, scope);
        }
        drop(cmds);
        if self.stage == Stage::Shade {
            if let Some(buffers) = state.buffers.as_mut() {
                buffers.primed = true;
            }
        }
        Ok(())
    }

    fn publish(&self, ports: &mut PassIo<'_>) {
        let state = self.state.lock().unwrap();
        let Some(buffers) = state.buffers.as_ref() else {
            return;
        };
        let io = &self.io;
        let mut buffer = |port: Option<Port<Buffer>>, buffer: Option<&wgpu::Buffer>| {
            if let (Some(port), Some(buffer)) = (port, buffer) {
                ports.publish_buffer(port, buffer);
            }
        };
        match self.stage {
            Stage::Candidates => {
                let v1 = io.streams[0].as_ref();
                buffer(io.tile_samples, buffers.tile_samples.as_ref());
                buffer(v1.map(|s| s.header), Some(&buffers.stream_headers[0]));
                buffer(v1.map(|s| s.rays), buffers.v1_rays.as_ref());
                buffer(v1.map(|s| s.hits), buffers.v1_hits.as_ref());
                buffer(io.picks, buffers.picks.as_ref());
                buffer(io.texels, buffers.texels.as_ref());
            }
            Stage::Reuse => {
                let v2 = io.streams[1].as_ref();
                buffer(v2.map(|s| s.header), Some(&buffers.stream_headers[1]));
                buffer(v2.map(|s| s.rays), buffers.v2_rays.as_ref());
                buffer(v2.map(|s| s.hits), buffers.v2_hits.as_ref());
                buffer(io.neighbours, buffers.neighbours.as_ref());
                buffer(io.reservoirs, Some(&buffers.reservoirs[buffers.latest]));
            }
            Stage::Combine => {
                let exact = io.exact.as_ref();
                buffer(exact.map(|e| e.header), Some(&buffers.exact_header));
                buffer(exact.map(|e| e.queries), buffers.exact_queries.as_ref());
                buffer(exact.map(|e| e.samples), buffers.exact_samples.as_ref());
            }
            Stage::Shade => {
                for (port, view) in io.signals.iter().flatten().zip(&buffers.views) {
                    ports.publish_view(*port, view);
                }
            }
        }
    }
}

fn entry(binding: u32, buffer: &wgpu::Buffer) -> wgpu::BindGroupEntry<'_> {
    wgpu::BindGroupEntry {
        binding,
        resource: buffer.as_entire_binding(),
    }
}

/// Adds the direct pass's stages, the occlusion traces, and the final exact-emission
/// resolve between them (module docs). Builds nothing where no sampler answers or
/// the frame publishes no history.
///
/// Without ray queries the lights are not resampled (software marches cost
/// several times the closed form). The infinite lights' visibility is still
/// traced there when a kind's own tracer answers: that kind (terrain) draws no
/// shadow map, so its rays are its only way into the sun's shadow. A graph
/// whose casters are all in the shadow atlas is lit from the atlas.
///
/// The forward model takes nothing from here: its surfaces are lit as they are
/// drawn, from the shadow maps, and there is no G-buffer to trace from.
pub fn build(build: &mut NodeBuild<'_, '_>, settings: &DirectSettings) -> Result<(), String> {
    if !settings.enabled
        || lighting_model(build.env) == Some(model::FORWARD)
        || !view_of(build.env).is_primary()
        || stream::traced_occlusion(build.env) == 0
    {
        return Ok(());
    }
    let quality = if helio_feature_api::ray_queries_supported(build.env) {
        settings.quality
    } else if stream::traced(build.env) > 0 {
        helio_light_api::DirectQuality::Analytic
    } else {
        return Ok(());
    };
    let Some(evaluation) = light_samples::evaluation(build.env, 1) else {
        return Ok(());
    };
    if !history::request(build, Need::Pixels)? {
        log::warn!("the direct pass needs the frame's history, which nothing publishes: off");
        return Ok(());
    }
    let config = DirectConfig::of(settings);
    if quality == helio_light_api::DirectQuality::Analytic {
        infinite::build(build, &config)?;
        build
            .env
            .shared(helio_light_api::DirectBuilt::default)
            .set(quality);
        return Ok(());
    }
    let frame = build.env.frame;
    let signal = diffuse_signal(config.block);
    let traced = signal.traced_size([frame.internal_width.max(1), frame.internal_height.max(1)]);
    let names = Names::new(&config, traced[0] * traced[1]);
    let state = Arc::new(Mutex::new(State::new(
        build.env, config, names, evaluation,
    )?));
    let present = Arc::new(AtomicBool::new(false));
    let lit = Arc::new(AtomicBool::new(false));
    let content = light_samples::content(build.env);
    let exact = names.exact;
    let [v1, v2] = names.streams;
    let stage = |stage: Stage| {
        let mut io = Io::default();
        if stage != Stage::Shade {
            state.lock().unwrap().evaluation.declare(&mut io);
        }
        let ports = StageIo::declare(&mut io, stage, &names);
        Box::new(DirectPass {
            stage,
            state: state.clone(),
            present: present.clone(),
            lit: lit.clone(),
            content: content.clone(),
            decls: io.into_ports(),
            io: ports,
        })
    };
    let candidates = stage(Stage::Candidates);
    let reuse = stage(Stage::Reuse);
    let combine = stage(Stage::Combine);
    let shade = stage(Stage::Shade);
    // Ensure the frame's light tree builds before `DirectCandidates` reads it.
    light_samples::tree(build)?;
    build.graph.add_pass(candidates);
    let outer = build.graph.member_gate();
    let inner = outer.clone();
    let sampled = present.clone();
    let gate: helio_core::MemberGate = Arc::new(move || {
        sampled.load(Ordering::Relaxed) && inner.as_ref().is_none_or(|open| open())
    });
    // The sun's passes stay while there is any light, sampled or not, and
    // whenever the sampled passes run (the composite reads their output).
    let inner = outer.clone();
    let sun_gate: helio_core::MemberGate = Arc::new(move || {
        (lit.load(Ordering::Relaxed) || present.load(Ordering::Relaxed))
            && inner.as_ref().is_none_or(|open| open())
    });
    build.graph.set_member_gate(Some(gate));
    let built = (|| {
        stream::trace(build, &v1)?;
        build.graph.add_pass(reuse);
        stream::trace(build, &v2)?;
        build.graph.add_pass(combine);
        light_samples::sample(build, &exact)?;
        build.graph.add_pass(shade);
        denoise::filter(build, &names.diffuse)?;
        denoise::filter(build, &names.specular)?;
        build.graph.set_member_gate(Some(sun_gate));
        infinite::build(build, &config)?;
        light_samples::pixels_sampled(build.env).set();
        build
            .env
            .shared(helio_light_api::DirectBuilt::default)
            .set(quality);
        Ok::<(), String>(())
    })();
    build.graph.set_member_gate(outer);
    built
}

/// The pins of the direct light node: what of the frame its passes read and
/// what the lighting reads of them.
#[derive(Clone, Copy)]
pub struct DirectNodePorts {
    pub gbuffer: GBufferReads,
    pub depth: Port<Texture>,
    pub pixels: Port<Texture>,
    pub diffuse: [Port<Texture>; 2],
    pub specular: Port<Texture>,
    pub visibility: Port<Texture>,
    pub visibility_lights: Port<Buffer>,
}

impl Ports for DirectNodePorts {
    fn declare(io: &mut Io) -> Self {
        let diffuse = helio_light_api::diffuse_signal(TraceBlock::One);
        let specular = helio_light_api::specular_signal(TraceBlock::One);
        Self {
            gbuffer: GBufferReads::declare(io),
            depth: io.read("depth", DEPTH),
            pixels: io.read("history_pixels", history::PIXELS),
            diffuse: [
                io.publish("direct_diffuse_0", diffuse.output(0)),
                io.publish("direct_diffuse_1", diffuse.output(1)),
            ],
            specular: io.publish("direct_specular_0", specular.output(0)),
            visibility: io.publish("directional_visibility", DIRECTIONAL_VISIBILITY),
            visibility_lights: io.publish(
                "directional_visibility_lights",
                DIRECTIONAL_VISIBILITY_LIGHTS,
            ),
        }
    }
}

/// The lights' direct pass as a feature (module docs).
pub struct DirectLightFeature;

impl Feature for DirectLightFeature {
    fn id(&self) -> &'static str {
        "helio.lights.direct"
    }

    fn register(&self, registrar: &mut FeatureRegistrar<'_>) {
        registrar.node(
            NodeDescriptor::new(
                "helio.pass.lights_direct",
                "Lights: Direct Light",
                "Passes: Lighting",
                "Direct light at the pixels from every local light and emitter: light samples \
                 drawn through the frame's light tree, resampled, reused across frames and \
                 neighbours and traced for visibility through every kind's tracer (ReSTIR DI), \
                 written as the frame's denoiser's diffuse and specular signals. Builds nothing \
                 where no kind samples lights, the frame has no history or forward lights the surfaces; \
                 the primary view only.",
                |build| {
                    if !view_of(build.env).is_primary() {
                        return Ok(());
                    }
                    let settings = build
                        .env
                        .setting::<DirectSettings>()
                        .copied()
                        .unwrap_or_default();
                    // Every pass it adds declares ports of its own (streams,
                    // signals, the samplers'): the node shows the frame's.
                    build.hidden(|build| self::build(build, &settings))
                },
            )
            .with_param(ParamDesc::boolean("enabled", "Enabled", true))
            .with_ports::<DirectNodePorts>()
            .main_only()
            .in_slot(Slot::LightingInputs, 1),
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The shader parses and validates as the passes compose it, reflects all
    /// entry points cleanly, and its rows have the sizes the Rust side gives them.
    #[test]
    fn the_shader_validates_and_its_rows_have_their_sizes() {
        let noop_eval = light_samples::SamplerEvaluation {
            prefix: "noop",
            parts: false,
            source: "fn noop_draw(q: LightQuery, light: u32) -> LightDraw { return light_draw_none(); }\n\
                     fn noop_at(q: LightQuery, light: u32, point: u32) -> LightDraw { return light_draw_none(); }\n\
                     fn noop_density(q: LightQuery, light: u32, point: u32) -> f32 { return 0.0; }\n",
            snippets: &[],
            bindings: &[],
            make_binder: Arc::new(|_, _| panic!("unused in shader validation")),
        };
        let text = light_samples::resolve_evaluation_for_test(
            1,
            &[(light_samples::SamplerId(1), "noop", &noop_eval)],
            include_str!("../shaders/direct.wgsl"),
            &SNIPPETS,
        );
        let module = wgpu::naga::front::wgsl::parse_str(&text)
            .unwrap_or_else(|e| panic!("{}", e.emit_to_string(&text)));
        wgpu::naga::valid::Validator::new(
            wgpu::naga::valid::ValidationFlags::all(),
            wgpu::naga::valid::Capabilities::all(),
        )
        .validate(&module)
        .unwrap_or_else(|e| panic!("{}", e.emit_to_string(&text)));
        let copies = helio_core::shader::value_array_copies(&text).unwrap();
        assert!(copies.is_empty(), "{copies:#?}");
        let reservoir = module
            .types
            .iter()
            .find(|(_, t)| t.name.as_deref() == Some("DirectReservoir"))
            .map(|(_, t)| t.inner.size(module.to_ctx()))
            .unwrap();
        assert_eq!(u64::from(reservoir), RESERVOIR_BYTES);
        let frame = module
            .types
            .iter()
            .find(|(_, t)| t.name.as_deref() == Some("DirectFrame"))
            .map(|(_, t)| t.inner.size(module.to_ctx()))
            .unwrap();
        assert_eq!(u64::from(frame), FRAME_BYTES);
        assert_eq!(text.matches("@compute").count(), ENTRIES.len());
        for (stage, entry) in ENTRIES.into_iter().enumerate() {
            assert!(text.contains(&format!("fn {entry}(")), "{entry}");
            // Each stage's own layout holds what its entry reads (group 1 is
            // the samplers' evaluation's).
            let layout = layout_entries_for(stage);
            for used in helio_core::shader::reflection::reflect_entry(&text, entry)
                .unwrap_or_else(|e| panic!("{entry}: {e}"))
                .iter()
                .filter(|used| used.group == 0)
            {
                assert!(
                    layout.iter().any(|e| e.binding == used.binding),
                    "{entry} reads `{}` ({}), which its layout lacks",
                    used.name,
                    used.binding
                );
            }
        }
        assert!(text.contains(&format!(
            "const DIRECT_MAX_NEIGHBOURS: u32 = {MAX_NEIGHBOURS}u;"
        )));
        assert!(text.contains(&format!("const DIRECT_TILE_SIDE: u32 = {TILE_SIDE}u;")));
        assert!(text.contains(&format!("const DIRECT_TILE_STRIDE: u32 = {TILE_STRIDE}u;")));
    }

    #[test]
    fn the_rows_follow_the_settings() {
        let config = DirectConfig::of(&DirectSettings::default());
        assert_eq!(config.rays(), [2, 4]);
        let names = Names::new(&config, 64);
        assert_eq!(names.exact.capacity, 64);
    }
}
