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
//! A frame, a traced texel (`shaders/direct.wgsl`), five passes with the
//! frame's answers between them:
//!
//! 1. [`Stage::Candidates`]: light batch `direct_a` (the candidates' draws,
//!    the previous reservoir's sample at this receiver and at its own); the
//!    tree's choice and the samplers answer.
//! 2. [`Stage::Pick`]: resampling over the candidates; the visibility stream
//!    `direct_visibility` and light batch `direct_b` (the kept candidate in
//!    the light's own measure); the tracers and the samplers answer.
//! 3. [`Stage::Reuse`]: temporal reuse (kept as next frame's reservoir), the
//!    spatial neighbours and light batch `direct_c`; the samplers answer.
//! 4. [`Stage::SpatialRays`]: the stream `direct_spatial` (each neighbour's
//!    sample from here, this texel's from each neighbour); the tracers
//!    answer.
//! 5. [`Stage::Shade`]: the spatial combine, the two signals of the frame's
//!    denoiser contract (`direct_diffuse`, irradiance; `direct_specular`,
//!    the estimate over the pixel's own lobe, demodulated by its split-sum
//!    albedo, with the light's distance as its hit distance).
//!
//! **What scales with what.** A traced texel costs `C + 2`, 2 and `2k`
//! light rows (each a record walk and one evaluation, the draws a tree
//! descent of O(log lights)), `2 + 2k` occlusion rays and one temporal and
//! `k` spatial combines, whatever the number of lights. Memory: two 36-byte
//! reservoirs a traced texel, the rows and rays above, the signals.
//!
//! **Membership.** The node builds where a sampler answers light batches
//! and the frame publishes its history, for the primary view; its passes are
//! members while any sampler holds a light in the scene
//! (`light_samples::content`).

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

use bytemuck::{Pod, Zeroable};
use glam::DVec3;
use helio_core::graph::ResourceBuilder;
use helio_core::{PassContext, PrepareContext, RenderPass, ResourceKey, Result as HelioResult};
use helio_feature_api::{Feature, FeatureRegistrar, NodeBuild, NodeDescriptor, ParamDesc};
use helio_frame_api::denoise::{self, Signal, TraceBlock};
use helio_frame_api::history::{self, Need};
use helio_frame_api::rays::light_samples::{self, LightBatch, LightBatchBuffers};
use helio_frame_api::rays::stream::{self, RayClass, Stream, StreamBuffers, StreamHeader};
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

const HAS_PREVIOUS: u32 = 1;
const REUSE: u32 = 2;

/// Graph keys between the pass's stages.
const STATE: &str = "direct_state";
const PICKS: &str = "direct_picks";
const RESERVOIRS: &str = "direct_reservoirs";

/// The direct pass's diffuse signal (irradiance, with a confidence).
pub fn diffuse_signal(block: TraceBlock) -> Signal {
    Signal::irradiance("direct_diffuse", block).with_confidence()
}

/// The direct pass's specular signal: a radiance signal's textures holding
/// the estimate over the pixel's own lobe (input 0: rgb demodulated by the
/// lobe's split-sum albedo, the light's distance; input 1: the light's
/// direction, the confidence). The radiance kind's form for such an
/// estimate is the denoiser's next step (rendering.md, "As built: step 6").
pub fn specular_signal(block: TraceBlock) -> Signal {
    Signal::radiance("direct_specular", block).with_confidence()
}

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
}

impl DirectConfig {
    pub fn of(settings: &DirectSettings) -> Self {
        Self {
            block: TraceBlock::of_pixels(settings.block).unwrap_or(TraceBlock::One),
            candidates: settings.candidates.clamp(1, 32),
            reuse: settings.reuse,
            neighbours: settings.neighbours.min(MAX_NEIGHBOURS),
            history: settings.history.max(1),
        }
    }

    /// Light rows a texel: batch A, B, C.
    fn rows(&self) -> [u32; 3] {
        [self.candidates + 2, 2, 2 * self.neighbours.max(1)]
    }

    /// Rays a texel: the visibility stream, the spatial one.
    fn rays(&self) -> [u32; 2] {
        [2, 2 * self.neighbours.max(1)]
    }
}

/// The pass's batches and streams.
#[derive(Clone, Copy)]
struct Names {
    batches: [LightBatch; 3],
    streams: [Stream; 2],
    diffuse: Signal,
    specular: Signal,
}

impl Names {
    fn new(config: &DirectConfig, traced: u32) -> Self {
        let rows = config.rows();
        let rays = config.rays();
        Self {
            batches: [
                LightBatch::new("direct_a", traced * rows[0]),
                LightBatch::new("direct_b", traced * rows[1]),
                LightBatch::new("direct_c", traced * rows[2]),
            ],
            streams: [
                Stream::new("direct_visibility", RayClass::Occlusion, traced * rays[0]),
                Stream::new("direct_spatial", RayClass::Occlusion, traced * rays[1]),
            ],
            diffuse: diffuse_signal(config.block),
            specular: specular_signal(config.block),
        }
    }
}

/// The buffers of one traced size.
struct Buffers {
    traced: [u32; 2],
    /// The two reservoir sets: this frame's is `latest`.
    reservoirs: [wgpu::Buffer; 2],
    latest: usize,
    picks: wgpu::Buffer,
    texels: wgpu::Buffer,
    neighbours: wgpu::Buffer,
    batches: [LightBatchBuffers; 3],
    streams: [StreamBuffers; 2],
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

impl Buffers {
    fn new(device: &wgpu::Device, names: &Names, config: &DirectConfig, traced: [u32; 2]) -> Self {
        let n = traced[0].max(1) * traced[1].max(1);
        let rows = config.rows();
        let rays = config.rays();
        let batch = |k: usize| {
            LightBatchBuffers::new(
                device,
                &LightBatch {
                    capacity: n * rows[k],
                    ..names.batches[k]
                },
            )
        };
        let stream = |k: usize| {
            StreamBuffers::new(
                device,
                &Stream {
                    capacity: n * rays[k],
                    ..names.streams[k]
                },
            )
        };
        let n = u64::from(n);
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
            })
        });
        let views = [0, 1, 2, 3].map(|i| signals[i].create_view(&Default::default()));
        Self {
            traced,
            reservoirs: [0, 1]
                .map(|_| storage_buffer(device, "Direct reservoirs", n * RESERVOIR_BYTES)),
            latest: 0,
            picks: storage_buffer(device, "Direct picks", n * 32),
            texels: storage_buffer(device, "Direct texels", n * 48),
            neighbours: storage_buffer(
                device,
                "Direct neighbours",
                n * 4 * u64::from(MAX_NEIGHBOURS),
            ),
            batches: [batch(0), batch(1), batch(2)],
            streams: [stream(0), stream(1)],
            signals,
            views,
            primed: false,
        }
    }
}

/// What the stages share: the buffers, the frame's uniform, the bindings.
struct State {
    config: DirectConfig,
    names: Names,
    buffers: Option<Buffers>,
    frame: wgpu::Buffer,
    gpu: GpuDirectFrame,
    layout: wgpu::BindGroupLayout,
    pipelines: [helio_core::shader::DeferredCompute; 6],
    stand_in: wgpu::TextureView,
    cache: helio_core::gpu_cache::GpuCache,
    /// The frame's origin when the view last rendered, its eye then.
    origin: DVec3,
    eye: glam::Vec3,
    stats: helio_core::FrameStats,
    stat: [helio_core::StatSlot; 2],
}

/// `direct.wgsl`'s entry points, in the order of [`State::pipelines`].
const ENTRIES: [&str; 6] = [
    "direct_candidates",
    "direct_pick",
    "direct_temporal",
    "direct_spatial_rows",
    "direct_spatial_rays",
    "direct_shade",
];

fn layout_entries() -> Vec<wgpu::BindGroupLayoutEntry> {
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
    let float = wgpu::TextureSampleType::Float { filterable: false };
    let mut entries = vec![
        buffer(0, wgpu::BufferBindingType::Uniform),
        storage(1, true),
        texture(2, wgpu::TextureSampleType::Depth),
    ];
    entries.extend((3..10).map(|b| texture(b, float)));
    entries.extend((10..25).map(|b| storage(b, matches!(b, 16 | 18 | 20))));
    entries.extend((25..29).map(|binding| wgpu::BindGroupLayoutEntry {
        binding,
        visibility: compute,
        ty: wgpu::BindingType::StorageTexture {
            access: wgpu::StorageTextureAccess::WriteOnly,
            format: wgpu::TextureFormat::Rgba16Float,
            view_dimension: wgpu::TextureViewDimension::D2,
        },
        count: None,
    }));
    entries
}

impl State {
    fn new(
        device: &wgpu::Device,
        config: DirectConfig,
        names: Names,
        stats: &helio_core::FrameStats,
    ) -> Self {
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("Direct light"),
            entries: &layout_entries(),
        });
        let module = helio_core::shader::module_with(
            device,
            "Direct light",
            helio_core::include_wgsl!("../shaders/direct.wgsl"),
            &SNIPPETS,
        );
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("Direct light"),
            bind_group_layouts: &[Some(&layout)],
            immediate_size: 0,
        });
        let pipelines = ENTRIES.map(|entry| {
            helio_core::shader::create_compute_pipeline_deferred(
                device,
                wgpu::ComputePipelineDescriptor {
                    label: Some(entry),
                    layout: Some(&pipeline_layout),
                    module: &module,
                    entry_point: Some(entry),
                    compilation_options: Default::default(),
                    cache: None,
                },
            )
        });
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
            })
            .create_view(&Default::default());
        Self {
            stat: names.streams.map(|s| s.stat(stats)),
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
            layout,
            pipelines,
            stand_in,
            cache: helio_core::gpu_cache::GpuCache::new(),
            origin: DVec3::ZERO,
            eye: glam::Vec3::ZERO,
            stats: stats.clone(),
        }
    }

    /// The frame's sizes, buffers, uniform and the batches' and streams'
    /// counts (the first stage's `prepare`).
    fn prepare(&mut self, ctx: &PrepareContext) {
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
        let rows = self.config.rows();
        for (batch, rows) in buffers.batches.iter().zip(rows) {
            helio_core::upload::write_buffer(
                ctx.queue,
                &batch.header,
                0,
                bytemuck::bytes_of(&StreamHeader::of(n * rows)),
            );
        }
        for ((stream, rays), stat) in buffers
            .streams
            .iter()
            .zip(self.config.rays())
            .zip(self.stat)
        {
            stream.set_count(ctx.queue, n * rays);
            self.stats.add(stat, u64::from(n * rays));
        }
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
            eye: [eye.x, eye.y, eye.z, 0.0],
            previous_eye: [previous_eye.x, previous_eye.y, previous_eye.z, 0.0],
        };
        helio_core::upload::write_buffer(ctx.queue, &self.frame, 0, bytemuck::bytes_of(&self.gpu));
    }

    /// The stages' one bind group this frame, or `None` before the G-buffer
    /// and the history are there.
    fn bind(&mut self, ctx: &PassContext) -> Option<wgpu::BindGroup> {
        let buffers = self.buffers.as_ref()?;
        let group = ctx
            .registry
            .get::<helio_core::ViewGroup<'_, 4>>(ResourceKey::new(
                helio_frame_api::gbuffer::GROUP,
            ))?;
        let pixels = ctx
            .registry
            .texture_view(ResourceKey::new(history::PIXELS))?;
        let optional = |name: &'static str| {
            ctx.registry
                .texture_view(ResourceKey::new(name))
                .unwrap_or(&self.stand_in)
        };
        let sss = optional(helio_frame_api::gbuffer::SSS);
        let extra = optional(helio_frame_api::gbuffer::EXTRA);
        let view = |binding, view| wgpu::BindGroupEntry {
            binding,
            resource: wgpu::BindingResource::TextureView(view),
        };
        let [a, b, c] = &buffers.batches;
        let [v1, v2] = &buffers.streams;
        let entries = [
            entry(0, &self.frame),
            entry(1, ctx.camera),
            view(2, ctx.depth),
            view(3, group.views[0]),
            view(4, group.views[1]),
            view(5, group.views[2]),
            view(6, group.views[3]),
            view(7, sss),
            view(8, extra),
            view(9, pixels),
            entry(10, &buffers.reservoirs[buffers.latest ^ 1]),
            entry(11, &buffers.reservoirs[buffers.latest]),
            entry(12, &buffers.picks),
            entry(13, &buffers.texels),
            entry(14, &buffers.neighbours),
            entry(15, &a.queries),
            entry(16, &a.samples),
            entry(17, &b.queries),
            entry(18, &b.samples),
            entry(19, &c.queries),
            entry(20, &c.samples),
            entry(21, &v1.rays),
            entry(22, &v1.hits),
            entry(23, &v2.rays),
            entry(24, &v2.hits),
            view(25, &buffers.views[0]),
            view(26, &buffers.views[1]),
            view(27, &buffers.views[2]),
            view(28, &buffers.views[3]),
        ];
        Some(self.cache.bind_group(
            ctx.device,
            &wgpu::BindGroupDescriptor {
                label: Some("Direct light"),
                layout: &self.layout,
                entries: &entries,
            },
        ))
    }
}

/// The pass's stages (module docs).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Stage {
    Candidates,
    Pick,
    Reuse,
    SpatialRays,
    Shade,
}

/// One stage of the direct pass.
pub struct DirectPass {
    stage: Stage,
    state: Arc<Mutex<State>>,
    /// Whether any sampler holds a light (set by the first stage's
    /// membership, read by the other stages' member gate).
    present: Arc<AtomicBool>,
    content: light_samples::ContentFn,
    reads: &'static [&'static str],
    writes: &'static [&'static str],
}

impl DirectPass {
    /// The stage's GPU scope name.
    fn scopes(&self) -> &'static [(&'static str, usize)] {
        match self.stage {
            Stage::Candidates => &[("Direct: candidates", 0)],
            Stage::Pick => &[("Direct: pick", 1)],
            Stage::Reuse => &[("Direct: temporal", 2), ("Direct: spatial rows", 3)],
            Stage::SpatialRays => &[("Direct: spatial rays", 4)],
            Stage::Shade => &[("Direct: shade", 5)],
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
            Stage::Pick => "DirectPick",
            Stage::Reuse => "DirectReuse",
            Stage::SpatialRays => "DirectSpatialRays",
            Stage::Shade => "DirectShade",
        }
    }

    fn reads(&self) -> &'static [&'static str] {
        self.reads
    }

    fn writes(&self) -> &'static [&'static str] {
        self.writes
    }

    fn declare_resources(&self, builder: &mut ResourceBuilder) {
        builder.read(helio_frame_api::gbuffer::GROUP);
        builder.read_optional(helio_frame_api::gbuffer::SSS);
        builder.read_optional(helio_frame_api::gbuffer::EXTRA);
    }

    fn is_member(&mut self, scene: &mut helio_core::SceneContent<'_>) -> bool {
        if self.stage == Stage::Candidates {
            let holds = (self.content)(scene);
            self.present.store(holds, Ordering::Relaxed);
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
        let Some(group) = state.bind(ctx) else {
            return Ok(());
        };
        let Some(buffers) = state.buffers.as_ref() else {
            return Ok(());
        };
        let traced = buffers.traced;
        let groups = [traced[0].div_ceil(8), traced[1].div_ceil(8)];
        let mut cmds = ctx.graphics_cmds();
        // No answers yet for the batch this stage asks.
        match self.stage {
            Stage::Candidates => buffers.batches[0].clear(&mut cmds),
            Stage::Pick => buffers.batches[1].clear(&mut cmds),
            Stage::Reuse => buffers.batches[2].clear(&mut cmds),
            Stage::SpatialRays | Stage::Shade => {}
        }
        for &(scope, pipeline) in self.scopes() {
            ctx.begin_gpu_scope(&mut cmds, scope);
            {
                let mut pass = cmds.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some(scope),
                    timestamp_writes: None,
                });
                pass.set_bind_group(0, Some(&group), &[]);
                pass.set_pipeline(&state.pipelines[pipeline]);
                pass.dispatch_workgroups(groups[0], groups[1], 1);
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

    fn publish<'a>(&self, frame: &mut helio_core::ResourceRegistry<'a>) {
        let state = self.state.lock().unwrap();
        let Some(buffers) = state.buffers.as_ref() else {
            return;
        };
        let names = &state.names;
        let writer = self.name();
        match self.stage {
            Stage::Candidates => {
                buffers.batches[0].publish(&names.batches[0], frame, writer);
                frame.write_buffer_binding(STATE, &buffers.texels, writer);
            }
            Stage::Pick => {
                buffers.batches[1].publish(&names.batches[1], frame, writer);
                buffers.streams[0].publish(&names.streams[0], frame, writer);
                frame.write_buffer_binding(PICKS, &buffers.picks, writer);
            }
            Stage::Reuse => {
                buffers.batches[2].publish(&names.batches[2], frame, writer);
                frame.write_buffer_binding(RESERVOIRS, &buffers.reservoirs[buffers.latest], writer);
            }
            Stage::SpatialRays => buffers.streams[1].publish(&names.streams[1], frame, writer),
            Stage::Shade => {
                let inputs = names.diffuse.inputs.iter().chain(&names.specular.inputs);
                for (name, view) in inputs.zip(&buffers.views) {
                    frame.write_texture_binding(*name, view, writer);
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

fn batch_names(batch: &LightBatch) -> [&'static str; 3] {
    [batch.header, batch.queries, batch.samples]
}

fn stream_names(stream: &Stream) -> [&'static str; 3] {
    [stream.header, stream.rays, stream.hits]
}

/// Adds the direct pass's stages, the samplers' answers and the tracers'
/// between them (module docs). Builds nothing where no sampler answers or
/// the frame publishes no history.
pub fn build(build: &mut NodeBuild<'_, '_>, settings: &DirectSettings) -> Result<(), String> {
    if !settings.enabled || light_samples::sampled(build.env) == 0 {
        return Ok(());
    }
    if !history::request(build, Need::Pixels)? {
        log::warn!("the direct pass needs the frame's history, which nothing publishes: off");
        return Ok(());
    }
    let config = DirectConfig::of(settings);
    let frame = build.env.frame;
    let signal = diffuse_signal(config.block);
    let traced = signal.traced_size([frame.internal_width.max(1), frame.internal_height.max(1)]);
    let names = Names::new(&config, traced[0] * traced[1]);
    let device = build.env.device.clone();
    let stats = build.env.stats.clone();
    let state = Arc::new(Mutex::new(State::new(&device, config, names, &stats)));
    let present = Arc::new(AtomicBool::new(false));
    let content = light_samples::content(build.env);
    let [a, b, c] = names.batches;
    let [v1, v2] = names.streams;
    let gbuffer = [
        helio_frame_api::gbuffer::GROUP,
        helio_frame_api::gbuffer::DEPTH,
        history::PIXELS,
    ];
    let stage = |stage: Stage, reads: &[&'static str], writes: &[&'static str]| {
        let mut all = gbuffer.to_vec();
        all.extend_from_slice(reads);
        Box::new(DirectPass {
            stage,
            state: state.clone(),
            present: present.clone(),
            content: content.clone(),
            reads: helio_frame_api::static_names(&all),
            writes: helio_frame_api::static_names(writes),
        })
    };
    let candidates = stage(
        Stage::Candidates,
        &[],
        &[&batch_names(&a)[..], &[STATE]].concat(),
    );
    let pick = stage(
        Stage::Pick,
        &[a.samples, STATE],
        &[&batch_names(&b)[..], &stream_names(&v1), &[PICKS]].concat(),
    );
    let reuse = stage(
        Stage::Reuse,
        &[b.samples, v1.hits, PICKS, STATE],
        &[&batch_names(&c)[..], &[RESERVOIRS]].concat(),
    );
    let spatial = stage(
        Stage::SpatialRays,
        &[c.samples, RESERVOIRS, STATE],
        &stream_names(&v2),
    );
    let outputs: Vec<&'static str> = names
        .diffuse
        .inputs
        .iter()
        .chain(&names.specular.inputs)
        .copied()
        .collect();
    let shade = stage(Stage::Shade, &[v2.hits, RESERVOIRS, STATE, PICKS], &outputs);
    // The first stage decides membership; everything after it, the
    // samplers' and tracers' passes for its batches and streams included,
    // is a member only with it.
    build.graph.add_pass(candidates);
    let outer = build.graph.member_gate();
    let inner = outer.clone();
    let gate: helio_core::MemberGate = Arc::new(move || {
        present.load(Ordering::Relaxed) && inner.as_ref().is_none_or(|open| open())
    });
    build.graph.set_member_gate(Some(gate));
    let built = (|| {
        light_samples::sample(build, &a)?;
        build.graph.add_pass(pick);
        light_samples::sample(build, &b)?;
        stream::trace(build, &v1)?;
        build.graph.add_pass(reuse);
        light_samples::sample(build, &c)?;
        build.graph.add_pass(spatial);
        stream::trace(build, &v2)?;
        build.graph.add_pass(shade);
        Ok::<(), String>(())
    })();
    build.graph.set_member_gate(outer);
    built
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
                 where no kind samples lights or the frame has no history; the primary view only.",
                |build| {
                    if !view_of(build.env).is_primary() {
                        return Ok(());
                    }
                    let settings = build
                        .env
                        .setting::<DirectSettings>()
                        .copied()
                        .unwrap_or_default();
                    self::build(build, &settings)
                },
            )
            .with_param(ParamDesc::boolean("enabled", "Enabled", true))
            .with_generated_pins()
            .in_slot(Slot::LightingInputs, 1),
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The shader parses and validates as the passes compose it, and its
    /// rows have the sizes the Rust side gives them.
    #[test]
    fn the_shader_validates_and_its_rows_have_their_sizes() {
        let text =
            helio_core::shader::resolve_with(include_str!("../shaders/direct.wgsl"), &SNIPPETS);
        let module = wgpu::naga::front::wgsl::parse_str(&text)
            .unwrap_or_else(|e| panic!("{}", e.emit_to_string(&text)));
        let info = wgpu::naga::valid::Validator::new(
            wgpu::naga::valid::ValidationFlags::all(),
            wgpu::naga::valid::Capabilities::all(),
        )
        .validate(&module)
        .unwrap_or_else(|e| panic!("{}", e.emit_to_string(&text)));
        let _ = info;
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
        for entry in ENTRIES {
            assert!(text.contains(&format!("fn {entry}(")), "{entry}");
        }
        assert!(text.contains(&format!(
            "const DIRECT_MAX_NEIGHBOURS: u32 = {MAX_NEIGHBOURS}u;"
        )));
    }

    #[test]
    fn the_rows_follow_the_settings() {
        let config = DirectConfig::of(&DirectSettings::default());
        assert_eq!(config.rows(), [10, 2, 4]);
        assert_eq!(config.rays(), [2, 4]);
        let none = DirectConfig {
            neighbours: 0,
            ..config
        };
        assert_eq!(none.rows()[2], 2);
    }
}
