//! Infinite (directional) light visibility for the direct pass (`helio-pass-light-direct`):
//! selects the top `infinite_budget` live `DIRECTIONAL_LIGHTS` by irradiance
//! bound descending (`light_luminance`, tie-break ascending light-list row),
//! traces 1 disc sample + 1 occlusion ray per pixel (`RayClass::Occlusion`,
//! carrying blocker distance), denoises each active slot via
//! `SignalKind::Visibility`, and packs [`DIRECTIONAL_VISIBILITY`]
//! (`texture_2d_array<f32>`) and [`DIRECTIONAL_VISIBILITY_LIGHTS`] before
//! `CloudTracePass`. A term an earlier occluder published for the same
//! direction multiplies into its layer, and so does the canopy's cover grid
//! past the reach of the traced crowns (`ShadowSettings::sun_far_cover`). With
//! `SunMode::Maps` the stream is answered from the shadow maps for every kind
//! that draws into them (`Stream::from_shadow_maps`). There is no other sun
//! shadow on surfaces of the primary view.

use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use std::sync::{Arc, Mutex};

use bytemuck::{Pod, Zeroable};
use helio_core::gpu_cache::{PooledBuffer, ReadbackPool};
use helio_core::graph::ResourceBuilder;
use helio_core::BufferKey;
use helio_core::{PassContext, PrepareContext, RenderPass, ResourceKey, Result as HelioResult};
use helio_feature_api::{BuildEnv, NodeBuild};
use helio_frame_api::denoise::{self, Filtered, Signal, TraceBlock};
use helio_frame_api::history;
use helio_frame_api::lighting::{
    DIRECTIONAL_VISIBILITY, DIRECTIONAL_VISIBILITY_LIGHTS, DIRECTIONAL_VISIBILITY_LIGHTS_BYTES,
    DIRECTIONAL_VISIBILITY_MAX_LIGHTS,
};
use helio_frame_api::rays::light_samples::{self, LightEvaluation, ShaderResourceCounts};
use helio_frame_api::rays::stream::{self, RayClass, Stream, StreamHeader};
use helio_frame_api::sampling::{self, HASH_SNIPPET};
use helio_light_api::{
    DirectionalLights, ShadowSettings, SunMode, DIRECTIONAL_LIGHTS, LIGHT_LIST, LIGHT_LIST_SNIPPET,
    MAX_DIRECTIONAL_LIGHTS,
};

use crate::{entry, DirectConfig};

/// Default solar angular half-angle (radians) used as the static initial
/// radius for [`Signal::visibility`]; live frames override it on GPU from
/// `DirectionalLight::disk[0]`.
const DEFAULT_SUN_ANGULAR_RADIUS: f32 = 0.004_675;

const SELECTION_BYTES: u64 = 16 + (MAX_DIRECTIONAL_LIGHTS as u64) * 32;

/// Snippets `direct_infinite.wgsl` is built with.
pub const INFINITE_SNIPPETS: [helio_core::shader::ShaderSnippet; 9] = [
    HASH_SNIPPET,
    sampling::SNIPPET,
    stream::SNIPPET,
    light_samples::SNIPPET,
    helio_frame_api::gbuffer::SURFACE_SNIPPET,
    denoise::IRRADIANCE_SNIPPET,
    denoise::VISIBILITY_SNIPPET,
    LIGHT_LIST_SNIPPET,
    history::SNIPPET,
];

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
struct GpuInfiniteFrame {
    size: [u32; 4],
    info: [u32; 4],
    budget: [u32; 4],
    forward: [f32; 4],
    eye: [f32; 4],
}

const INF_FRAME_BYTES: u64 = std::mem::size_of::<GpuInfiniteFrame>() as u64;

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
struct GpuPackParams {
    size: [u32; 2],
    slot: u32,
    src_scale: u32,
    cover_from: f32,
    /// 1 once the frame's rays are answered: a pixel without a sample then
    /// takes its surroundings' light, before that the light in full.
    answered: u32,
    _pad: [u32; 2],
}

const PACK_PARAMS_BYTES: u64 = std::mem::size_of::<GpuPackParams>() as u64;

/// Snippets `direct_infinite_pack.wgsl` is built with.
const PACK_SNIPPETS: [helio_core::shader::ShaderSnippet; 6] = [
    denoise::VISIBILITY_SNIPPET,
    HASH_SNIPPET,
    stream::SNIPPET,
    light_samples::SNIPPET,
    LIGHT_LIST_SNIPPET,
    helio_mesh_api::CANOPY_COVER_SNIPPET,
];

fn storage_buffer(device: &wgpu::Device, label: &str, bytes: u64) -> wgpu::Buffer {
    device.create_buffer(&wgpu::BufferDescriptor {
        label: Some(label),
        size: bytes.max(16),
        usage: wgpu::BufferUsages::STORAGE
            | wgpu::BufferUsages::COPY_DST
            | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    })
}

/// A texel that says nothing of its light (`DENOISE_VISIBILITY_NONE`; as a
/// layer of [`DIRECTIONAL_VISIBILITY`], no term), in half floats: 0, 0, 0, -1.
const NO_VISIBILITY: [u16; 4] = [0, 0, 0, 0xbc00];

/// Writes the one texel of a 1x1 `Rgba16Float` texture.
fn write_texel(queue: &wgpu::Queue, texture: &wgpu::Texture, texel: [u16; 4]) {
    queue.write_texture(
        texture.as_image_copy(),
        bytemuck::cast_slice(&texel),
        wgpu::TexelCopyBufferLayout {
            offset: 0,
            bytes_per_row: Some(8),
            rows_per_image: Some(1),
        },
        texture.size(),
    );
}

fn create_d2_array(
    device: &wgpu::Device,
    label: &str,
    size: [u32; 2],
    layers: u32,
    usage: wgpu::TextureUsages,
) -> (wgpu::Texture, wgpu::TextureView, Vec<wgpu::TextureView>) {
    let layers = layers.max(1);
    let tex = device.create_texture(&wgpu::TextureDescriptor {
        label: Some(label),
        size: wgpu::Extent3d {
            width: size[0].max(1),
            height: size[1].max(1),
            depth_or_array_layers: layers,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba16Float,
        usage,
        view_formats: &[],
        texture_binding_view_dimension: None,
    });
    let array_view = tex.create_view(&wgpu::TextureViewDescriptor {
        dimension: Some(wgpu::TextureViewDimension::D2Array),
        ..Default::default()
    });
    let layer_views = (0..layers)
        .map(|layer| {
            tex.create_view(&wgpu::TextureViewDescriptor {
                dimension: Some(wgpu::TextureViewDimension::D2),
                base_array_layer: layer,
                array_layer_count: Some(1),
                ..Default::default()
            })
        })
        .collect();
    (tex, array_view, layer_views)
}

/// Uniform usage for all intra-frame transient buffers so the frame graph's
/// `TransientBufferPool` aliases `DirectInfinite`'s ray stream and metadata
/// against `DirectPass`'s released buffers.
const TRANSIENT_USAGE: wgpu::BufferUsages = wgpu::BufferUsages::STORAGE
    .union(wgpu::BufferUsages::COPY_DST)
    .union(wgpu::BufferUsages::COPY_SRC);

const TB_INF_RAYS: &str = "direct_inf_rays";
const TB_INF_HITS: &str = "direct_inf_hits";
const TB_INF_META: &str = "direct_inf_meta";

struct InfiniteBuffers {
    traced: [u32; 2],
    layers: u32,
    header: wgpu::Buffer,
    rays: Option<wgpu::Buffer>,
    hits: Option<wgpu::Buffer>,
    meta: Option<wgpu::Buffer>,
    vis_signal_layers: Vec<wgpu::TextureView>,
    vis_signal_array: wgpu::TextureView,
}

impl InfiniteBuffers {
    fn new(device: &wgpu::Device, traced: [u32; 2], layers: u32) -> Self {
        let layers = layers.max(1);
        let header = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Direct infinite ray header"),
            size: StreamHeader::BYTES,
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_DST
                | wgpu::BufferUsages::INDIRECT,
            mapped_at_creation: false,
        });
        let (_, vis_signal_array, vis_signal_layers) = create_d2_array(
            device,
            "Direct infinite visibility signals",
            traced,
            layers,
            wgpu::TextureUsages::STORAGE_BINDING
                | wgpu::TextureUsages::TEXTURE_BINDING
                | wgpu::TextureUsages::COPY_SRC,
        );
        Self {
            traced,
            layers,
            header,
            rays: None,
            hits: None,
            meta: None,
            vis_signal_layers,
            vis_signal_array,
        }
    }

    fn capacity(&self) -> u64 {
        u64::from(self.traced[0].max(1) * self.traced[1].max(1) * self.layers.max(1))
    }
}

struct PackedOutput {
    size: [u32; 2],
    layers: u32,
    texture: wgpu::Texture,
    array_view: wgpu::TextureView,
    layer_views: Vec<wgpu::TextureView>,
}

struct InfiniteState {
    budget: u32,
    block: TraceBlock,
    /// `direct.sun_slots_follow_scene`.
    slots_follow_scene: bool,
    /// `GpuPackParams::cover_from`.
    cover_from: f32,
    lights_sampler_id: u32,
    signals: Vec<Signal>,
    filtered: Vec<Filtered>,
    stream: Stream,
    buffers: Option<InfiniteBuffers>,
    packed: Option<PackedOutput>,
    frame_buf: wgpu::Buffer,
    resolve_frame_buf: wgpu::Buffer,
    frame_data: GpuInfiniteFrame,
    answers: Arc<stream::Answers>,
    selection: wgpu::Buffer,
    dir_vis_lights: wgpu::Buffer,
    no_dir_lights: wgpu::Buffer,
    /// One zeroed light, and one zeroed cover row (no grid).
    no_rows: wgpu::Buffer,
    vis_scales_layers: Vec<wgpu::TextureView>,
    vis_scales_array: wgpu::TextureView,
    stand_in_d2: wgpu::TextureView,
    stand_in_array: wgpu::TextureView,
    pack_uniforms: Vec<wgpu::Buffer>,
    layout: wgpu::BindGroupLayout,
    pack_layout: wgpu::BindGroupLayout,
    evaluation: LightEvaluation,
    select_pipeline: helio_core::shader::DeferredCompute,
    prepare_pipeline: helio_core::shader::DeferredCompute,
    resolve_pipeline: helio_core::shader::DeferredCompute,
    pack_pipeline: helio_core::shader::DeferredCompute,
    cache: helio_core::gpu_cache::GpuCache,
    pack_cache: helio_core::gpu_cache::GpuCache,
    /// Non-blocking tracking of live directional light count so idle sun
    /// slots skip tracing & denoiser allocation after frame 0.
    dir_gen: Option<(u64, u64)>,
    read_suns: Option<u32>,
    active_slots: u32,
    /// Shared with per-slot denoiser `MemberGate`s so unused visibility
    /// denoisers stay dormant (zero VRAM, zero dispatches, zero barriers).
    active_slots_gate: Arc<AtomicU32>,
    need_readback: bool,
    readbacks: ReadbackPool,
    pending_readback: Option<(PooledBuffer, bool, Arc<AtomicBool>)>,
    internal_size: [u32; 2],
    /// Stats slot for `direct_infinite` ray stream.
    stat: helio_core::StatSlot,
    stats: helio_core::FrameStats,
}

fn main_layout_entries() -> Vec<wgpu::BindGroupLayoutEntry> {
    let compute = wgpu::ShaderStages::COMPUTE;
    let buf = |binding, ty| wgpu::BindGroupLayoutEntry {
        binding,
        visibility: compute,
        ty: wgpu::BindingType::Buffer {
            ty,
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    };
    let storage = |binding, read_only| buf(binding, wgpu::BufferBindingType::Storage { read_only });
    let tex_2d = |binding, sample_type| wgpu::BindGroupLayoutEntry {
        binding,
        visibility: compute,
        ty: wgpu::BindingType::Texture {
            sample_type,
            view_dimension: wgpu::TextureViewDimension::D2,
            multisampled: false,
        },
        count: None,
    };
    let storage_array = |binding| wgpu::BindGroupLayoutEntry {
        binding,
        visibility: compute,
        ty: wgpu::BindingType::StorageTexture {
            access: wgpu::StorageTextureAccess::WriteOnly,
            format: wgpu::TextureFormat::Rgba16Float,
            view_dimension: wgpu::TextureViewDimension::D2Array,
        },
        count: None,
    };
    let float = wgpu::TextureSampleType::Float { filterable: false };
    let mut entries = vec![
        buf(0, wgpu::BufferBindingType::Uniform),
        storage(1, true),
        tex_2d(2, wgpu::TextureSampleType::Depth),
    ];
    entries.extend((3..=8).map(|b| tex_2d(b, float)));
    entries.push(storage(9, true));
    entries.push(storage(10, false));
    entries.push(storage(11, false));
    entries.push(storage(12, false));
    entries.push(storage(13, false));
    entries.push(storage(14, false));
    entries.push(storage_array(15));
    entries.push(storage_array(16));
    let uint_array = |binding| wgpu::BindGroupLayoutEntry {
        binding,
        visibility: compute,
        ty: wgpu::BindingType::Texture {
            sample_type: wgpu::TextureSampleType::Uint,
            view_dimension: wgpu::TextureViewDimension::D2Array,
            multisampled: false,
        },
        count: None,
    };
    entries.push(uint_array(17));
    entries.push(uint_array(18));
    entries.push(tex_2d(19, wgpu::TextureSampleType::Uint));
    entries
}

fn pack_layout_entries() -> Vec<wgpu::BindGroupLayoutEntry> {
    let compute = wgpu::ShaderStages::COMPUTE;
    let rows = |binding| wgpu::BindGroupLayoutEntry {
        binding,
        visibility: compute,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Storage { read_only: true },
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    };
    vec![
        wgpu::BindGroupLayoutEntry {
            binding: 0,
            visibility: compute,
            ty: wgpu::BindingType::Texture {
                sample_type: wgpu::TextureSampleType::Float { filterable: false },
                view_dimension: wgpu::TextureViewDimension::D2,
                multisampled: false,
            },
            count: None,
        },
        wgpu::BindGroupLayoutEntry {
            binding: 1,
            visibility: compute,
            ty: wgpu::BindingType::StorageTexture {
                access: wgpu::StorageTextureAccess::WriteOnly,
                format: wgpu::TextureFormat::Rgba16Float,
                view_dimension: wgpu::TextureViewDimension::D2,
            },
            count: None,
        },
        wgpu::BindGroupLayoutEntry {
            binding: 2,
            visibility: compute,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Uniform,
                has_dynamic_offset: false,
                min_binding_size: std::num::NonZeroU64::new(PACK_PARAMS_BYTES),
            },
            count: None,
        },
        wgpu::BindGroupLayoutEntry {
            binding: 3,
            visibility: compute,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Storage { read_only: true },
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        },
        wgpu::BindGroupLayoutEntry {
            binding: 4,
            visibility: compute,
            ty: wgpu::BindingType::Texture {
                sample_type: wgpu::TextureSampleType::Float { filterable: false },
                view_dimension: wgpu::TextureViewDimension::D2Array,
                multisampled: false,
            },
            count: None,
        },
        wgpu::BindGroupLayoutEntry {
            binding: 5,
            visibility: compute,
            ty: wgpu::BindingType::Texture {
                sample_type: wgpu::TextureSampleType::Depth,
                view_dimension: wgpu::TextureViewDimension::D2,
                multisampled: false,
            },
            count: None,
        },
        rows(6),
        rows(7),
        rows(8),
        rows(9),
    ]
}

impl InfiniteState {
    fn new(
        env: &mut BuildEnv<'_>,
        config: &DirectConfig,
        signals: Vec<Signal>,
        stream: Stream,
        answers: Arc<stream::Answers>,
        evaluation: LightEvaluation,
        active_slots_gate: Arc<AtomicU32>,
    ) -> Result<Self, String> {
        let shadows = env.setting::<ShadowSettings>().copied().unwrap_or_default();
        let lights_sampler_id = light_samples::id_of(env, "lights").map_or(1, |s| s.0);
        let budget = config
            .infinite_budget
            .min(DIRECTIONAL_VISIBILITY_MAX_LIGHTS as u32);
        evaluation.check_limits(
            env.device,
            ShaderResourceCounts {
                bind_groups: 2,
                storage_buffers: 7,
                uniform_buffers: 1,
                sampled_textures: 10,
                storage_textures: 2,
                samplers: 0,
            },
        )?;
        let device = env.device;
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("Direct infinite"),
            entries: &main_layout_entries(),
        });
        let pack_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("Direct infinite pack"),
            entries: &pack_layout_entries(),
        });
        let source = helio_core::shader::source_text(
            "Direct infinite",
            helio_core::include_wgsl!("../shaders/direct_infinite.wgsl"),
        );
        let resolved = evaluation.resolve(&source, &INFINITE_SNIPPETS);
        let module = helio_core::shader::module(device, "Direct infinite", resolved.as_str());
        let no_eval_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("Direct infinite"),
            bind_group_layouts: &[Some(&layout)],
            immediate_size: 0,
        });
        let eval_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("Direct infinite eval"),
            bind_group_layouts: &[Some(&layout), Some(evaluation.layout())],
            immediate_size: 0,
        });
        let make_compute = |entry_name: &str, pl: &wgpu::PipelineLayout| {
            helio_core::shader::create_compute_pipeline_deferred(
                device,
                wgpu::ComputePipelineDescriptor {
                    label: Some(entry_name),
                    layout: Some(pl),
                    module: &module,
                    entry_point: Some(entry_name),
                    compilation_options: Default::default(),
                    cache: None,
                },
            )
        };
        let pack_module = helio_core::shader::module_with(
            device,
            "Direct infinite pack",
            helio_core::include_wgsl!("../shaders/direct_infinite_pack.wgsl"),
            &PACK_SNIPPETS,
        );
        let pack_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("Direct infinite pack"),
            bind_group_layouts: &[Some(&pack_layout)],
            immediate_size: 0,
        });
        let pack_pipeline = helio_core::shader::create_compute_pipeline_deferred(
            device,
            wgpu::ComputePipelineDescriptor {
                label: Some("direct_infinite_pack"),
                layout: Some(&pack_pl),
                module: &pack_module,
                entry_point: Some("direct_infinite_pack"),
                compilation_options: Default::default(),
                cache: None,
            },
        );
        let (_, vis_scales_array, vis_scales_layers) = create_d2_array(
            device,
            "Direct infinite scales",
            [1, 1],
            budget.max(1),
            wgpu::TextureUsages::STORAGE_BINDING | wgpu::TextureUsages::TEXTURE_BINDING,
        );
        let (stand_in, stand_in_array, mut stand_in_layers) = create_d2_array(
            device,
            "Direct infinite stand-in",
            [1, 1],
            1,
            wgpu::TextureUsages::STORAGE_BINDING
                | wgpu::TextureUsages::TEXTURE_BINDING
                | wgpu::TextureUsages::COPY_DST,
        );
        write_texel(env.queue, &stand_in, NO_VISIBILITY);
        let stand_in_d2 = stand_in_layers.pop().unwrap();
        let pack_uniforms = (0..budget.max(1))
            .map(|_| {
                device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("Direct infinite pack params"),
                    size: PACK_PARAMS_BYTES,
                    usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                })
            })
            .collect();
        let stat = stream.stat(env.stats);
        Ok(Self {
            budget,
            block: config.sun_block,
            slots_follow_scene: config.sun_slots_follow_scene,
            cover_from: if shadows.sun_far_cover {
                shadows.sun_far_cover_from
            } else {
                -1.0
            },
            lights_sampler_id,
            signals,
            filtered: Vec::new(),
            stream,
            buffers: None,
            packed: None,
            frame_buf: device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("Direct infinite frame"),
                size: INF_FRAME_BYTES,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }),
            resolve_frame_buf: device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("Direct infinite resolve frame"),
                size: INF_FRAME_BYTES,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }),
            frame_data: GpuInfiniteFrame::default(),
            answers,
            selection: storage_buffer(device, "Direct infinite selection", SELECTION_BYTES),
            dir_vis_lights: device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("Directional visibility lights"),
                size: DIRECTIONAL_VISIBILITY_LIGHTS_BYTES,
                usage: wgpu::BufferUsages::STORAGE
                    | wgpu::BufferUsages::UNIFORM
                    | wgpu::BufferUsages::COPY_DST
                    | wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            }),
            no_dir_lights: storage_buffer(
                device,
                "No directional lights",
                std::mem::size_of::<DirectionalLights>() as u64,
            ),
            no_rows: storage_buffer(
                device,
                "Direct infinite no rows",
                helio_light_api::GPU_LIGHT_BYTES as u64,
            ),
            vis_scales_layers,
            vis_scales_array,
            stand_in_d2,
            stand_in_array,
            pack_uniforms,
            layout,
            pack_layout,
            evaluation,
            select_pipeline: make_compute("direct_infinite_select", &no_eval_layout),
            prepare_pipeline: make_compute("direct_infinite_prepare", &eval_layout),
            resolve_pipeline: make_compute("direct_infinite_resolve", &no_eval_layout),
            pack_pipeline,
            cache: helio_core::gpu_cache::GpuCache::new(),
            pack_cache: helio_core::gpu_cache::GpuCache::new(),
            dir_gen: None,
            read_suns: None,
            active_slots: 0,
            active_slots_gate,
            need_readback: false,
            readbacks: ReadbackPool::new("Direct directional count"),
            pending_readback: None,
            internal_size: [1, 1],
            stat,
            stats: env.stats.clone(),
        })
    }

    fn poll_readback(&mut self) {
        let Some((buffer, mapping, ready)) = self.pending_readback.as_mut() else {
            return;
        };
        if !*mapping {
            buffer.map_read(ready.clone());
            *mapping = true;
            return;
        }
        if !ready.load(Ordering::Acquire) {
            return;
        }
        if let Ok(mapped) = buffer.slice(..).get_mapped_range() {
            let count = bytemuck::pod_read_unaligned::<u32>(&mapped[..4]);
            self.read_suns = Some(count);
        }
        buffer.unmap();
        self.pending_readback = None;
    }

    fn prepare(&mut self, ctx: &PrepareContext) {
        self.poll_readback();
        self.evaluation.prepare(ctx);
        let size = [ctx.width.max(1), ctx.height.max(1)];
        self.internal_size = size;
        let ref_sig = Signal::visibility("direct_vis_0", self.block, DEFAULT_SUN_ANGULAR_RADIUS);
        let traced = ref_sig.traced_size(size);
        let dir_handle = ctx.scene_buffers.get(BufferKey::of(DIRECTIONAL_LIGHTS));
        let gen = dir_handle.map(|h| (h.epoch, h.content_generation));
        if gen != self.dir_gen {
            self.dir_gen = gen;
            // Keep the previous known sun count while re-polling when
            // `slots_follow_scene` is on so edits never spike allocation up
            // to `self.budget`; readback runs even at `active_slots == 0`, so
            // newly added suns wake up cleanly within 1-2 frames.
            if !self.slots_follow_scene || gen.is_none() {
                self.read_suns = None;
            }
            self.need_readback = gen.is_some();
        }
        self.active_slots = if self.budget == 0 || gen.is_none() {
            0
        } else {
            // Assume 1 primary sun slot while the first count readback is in
            // flight so single-sun scenes avoid a frame-0 unlit sun pop and
            // match slot 0's `sun_gate` membership with zero reschedule churn.
            self.read_suns.unwrap_or(1).min(self.budget)
        };
        self.active_slots_gate
            .store(self.active_slots, Ordering::Relaxed);
        if self.active_slots == 0 {
            self.buffers = None;
            self.packed = None;
        } else if self
            .buffers
            .as_ref()
            .is_none_or(|b| b.traced != traced || b.layers != self.active_slots)
        {
            self.buffers = Some(InfiniteBuffers::new(ctx.device, traced, self.active_slots));
        }
        if let Some(buffers) = self.buffers.as_ref() {
            let ray_count = traced[0] * traced[1] * self.active_slots;
            helio_core::upload::write_buffer(
                ctx.queue,
                &buffers.header,
                0,
                bytemuck::bytes_of(&StreamHeader::of(ray_count)),
            );
            self.stats.add(self.stat, u64::from(ray_count));
        }
        let p = ctx.camera_data.proj;
        let forward = ctx.camera_data.forward_far;
        let eye = ctx.camera_data.position_near;
        let frame = GpuInfiniteFrame {
            size: [size[0], size[1], traced[0], traced[1]],
            info: [
                self.block.side(),
                ctx.frame_num as u32,
                self.active_slots,
                ctx.camera_data.view_info[3],
            ],
            budget: [self.budget, self.lights_sampler_id, 0, 0],
            forward: [
                forward[0],
                forward[1],
                forward[2],
                2.0 / (p[5].abs().max(1e-12) * size[1] as f32),
            ],
            eye: [eye[0], eye[1], eye[2], 0.0],
        };
        self.frame_data = frame;
        helio_core::upload::write_buffer(ctx.queue, &self.frame_buf, 0, bytemuck::bytes_of(&frame));
    }

    fn bind_main(
        &mut self,
        ctx: &PassContext,
        with_eval: bool,
        frame_buf: &wgpu::Buffer,
    ) -> Option<(wgpu::BindGroup, Option<wgpu::BindGroup>)> {
        let buffers = self.buffers.as_ref()?;
        let rays = buffers.rays.as_ref()?;
        let hits = buffers.hits.as_ref()?;
        let meta = buffers.meta.as_ref()?;
        let (sampling_scalar, sampling_vec2) = sampling::bound(ctx.registry).ok()?;
        let group = ctx
            .registry
            .get::<helio_core::ViewGroup<'_, 4>>(ResourceKey::new(
                helio_frame_api::gbuffer::GROUP,
            ))?;
        let optional = |name: &'static str| {
            ctx.registry
                .texture_view(ResourceKey::new(name))
                .unwrap_or(&self.stand_in_d2)
        };
        let sss = optional(helio_frame_api::gbuffer::SSS);
        let extra = optional(helio_frame_api::gbuffer::EXTRA);
        let face = ctx.registry.texture_view(ResourceKey::new(history::FACE))?;
        let dir_lights = ctx
            .scene_buffers
            .get(BufferKey::of(DIRECTIONAL_LIGHTS))
            .map_or(&self.no_dir_lights, |h| &h.buffer);
        let tex_entry = |binding, view| wgpu::BindGroupEntry {
            binding,
            resource: wgpu::BindingResource::TextureView(view),
        };
        let entries = [
            entry(0, frame_buf),
            entry(1, ctx.camera),
            tex_entry(2, ctx.depth),
            tex_entry(3, group.views[0]),
            tex_entry(4, group.views[1]),
            tex_entry(5, group.views[2]),
            tex_entry(6, group.views[3]),
            tex_entry(7, sss),
            tex_entry(8, extra),
            entry(9, dir_lights),
            entry(10, &self.selection),
            entry(11, &self.dir_vis_lights),
            entry(12, rays),
            entry(13, hits),
            entry(14, meta),
            tex_entry(15, &buffers.vis_signal_array),
            tex_entry(16, &self.vis_scales_array),
            tex_entry(17, sampling_scalar),
            tex_entry(18, sampling_vec2),
            tex_entry(19, face),
        ];
        let g0 = self.cache.bind_group(
            ctx.device,
            &wgpu::BindGroupDescriptor {
                label: Some("Direct infinite"),
                layout: &self.layout,
                entries: &entries,
            },
        );
        let g1 = with_eval.then(|| self.evaluation.bind_group(ctx));
        Some((g0, g1))
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum InfiniteStage {
    Prepare,
    Resolve,
    Pack,
}

pub struct DirectInfinitePass {
    stage: InfiniteStage,
    state: Arc<Mutex<InfiniteState>>,
    reads: &'static [&'static str],
    writes: &'static [&'static str],
    optional_reads: &'static [&'static str],
    scene_buffers: &'static [&'static str],
}

impl DirectInfinitePass {
    pub fn stage(&self) -> InfiniteStage {
        self.stage
    }

    /// Packed `DIRECTIONAL_VISIBILITY` (`D2Array`) texture for tests/tools.
    pub fn visibility_texture(&self) -> Option<wgpu::Texture> {
        self.state
            .lock()
            .unwrap()
            .packed
            .as_ref()
            .map(|p| p.texture.clone())
    }

    /// `DIRECTIONAL_VISIBILITY_LIGHTS` storage buffer for tests/tools.
    pub fn visibility_lights(&self) -> wgpu::Buffer {
        self.state.lock().unwrap().dir_vis_lights.clone()
    }
}

impl RenderPass for DirectInfinitePass {
    fn name(&self) -> &'static str {
        match self.stage {
            InfiniteStage::Prepare => "DirectInfinitePrepare",
            InfiniteStage::Resolve => "DirectInfiniteResolve",
            InfiniteStage::Pack => "DirectInfinitePack",
        }
    }

    fn reads(&self) -> &'static [&'static str] {
        self.reads
    }

    fn writes(&self) -> &'static [&'static str] {
        self.writes
    }

    fn scene_buffers(&self) -> &'static [&'static str] {
        self.scene_buffers
    }

    fn declare_resources(&self, builder: &mut ResourceBuilder) {
        match self.stage {
            InfiniteStage::Prepare => {
                builder.read(helio_frame_api::gbuffer::GROUP);
                builder.read_optional(helio_frame_api::gbuffer::SSS);
                builder.read_optional(helio_frame_api::gbuffer::EXTRA);
                for &r in self.optional_reads {
                    builder.read_optional(r);
                }
            }
            InfiniteStage::Resolve => {
                builder.read_optional(helio_frame_api::gbuffer::SSS);
                builder.read_optional(helio_frame_api::gbuffer::EXTRA);
            }
            InfiniteStage::Pack => {
                for &r in self.optional_reads {
                    builder.read_optional(r);
                }
                // An earlier occluder's term, which the packed layers multiply.
                builder.read_optional(DIRECTIONAL_VISIBILITY);
                builder.read_optional(DIRECTIONAL_VISIBILITY_LIGHTS);
                builder.read_optional(helio_mesh_api::RAY_CANOPY_COVER);
            }
        }
    }

    fn on_leave(&mut self, _device: &wgpu::Device) {
        if self.stage == InfiniteStage::Prepare {
            let mut state = self.state.lock().unwrap();
            state.buffers = None;
            state.packed = None;
            state.active_slots = 0;
            state.active_slots_gate.store(0, Ordering::Relaxed);
        }
    }

    fn prepare(&mut self, ctx: &PrepareContext) -> HelioResult<()> {
        if self.stage == InfiniteStage::Prepare {
            self.state.lock().unwrap().prepare(ctx);
        }
        Ok(())
    }

    fn execute(&mut self, ctx: &mut PassContext) -> HelioResult<()> {
        let mut state = self.state.lock().unwrap();
        match self.stage {
            InfiniteStage::Prepare => {
                state.answers.begin();
                state.cache.end_frame();
                if state.need_readback && state.pending_readback.is_none() {
                    if let Some(handle) = ctx.scene_buffers.get(BufferKey::of(DIRECTIONAL_LIGHTS)) {
                        let offset = std::mem::offset_of!(DirectionalLights, count) as u64;
                        if handle.buffer.size() >= offset + 16 {
                            let staging = state.readbacks.get(ctx.device, 16);
                            let mut cmds = ctx.graphics_cmds();
                            cmds.copy_buffer_to_buffer(&handle.buffer, offset, &staging, 0, 16);
                            state.need_readback = false;
                            state.pending_readback =
                                Some((staging, false, Arc::new(AtomicBool::new(false))));
                        }
                    }
                }
                let active = state.active_slots;
                if active == 0 {
                    let mut cmds = ctx.graphics_cmds();
                    cmds.clear_buffer(&state.dir_vis_lights, 0, Some(16));
                    cmds.clear_buffer(&state.selection, 0, Some(16));
                    return Ok(());
                }
                if ctx
                    .registry
                    .get::<helio_core::ViewGroup<'_, 4>>(ResourceKey::new(
                        helio_frame_api::gbuffer::GROUP,
                    ))
                    .is_none()
                    || sampling::bound(ctx.registry).is_err()
                {
                    return Ok(());
                }
                let Some(buffers) = state.buffers.as_mut() else {
                    return Ok(());
                };
                let cap = buffers.capacity();
                let traced = buffers.traced;
                buffers.rays = Some(ctx.transient_buffers.acquire(
                    ctx.device,
                    TB_INF_RAYS,
                    helio_core::graph::TransientBufferDesc {
                        label: "Direct infinite rays",
                        size: (cap * stream::SceneRay::BYTES).max(16),
                        usage: TRANSIENT_USAGE,
                    },
                ));
                buffers.hits = Some(ctx.transient_buffers.acquire(
                    ctx.device,
                    TB_INF_HITS,
                    helio_core::graph::TransientBufferDesc {
                        label: "Direct infinite hits",
                        size: (cap * stream::SceneHit::BYTES).max(16),
                        usage: TRANSIENT_USAGE,
                    },
                ));
                buffers.meta = Some(ctx.transient_buffers.acquire(
                    ctx.device,
                    TB_INF_META,
                    helio_core::graph::TransientBufferDesc {
                        label: "Direct infinite meta",
                        size: (cap * 16).max(16),
                        usage: TRANSIENT_USAGE,
                    },
                ));
                let frame_buf = state.frame_buf.clone();
                let Some((g0, g1)) = state.bind_main(ctx, true, &frame_buf) else {
                    return Ok(());
                };
                let mut cmds = ctx.graphics_cmds();
                ctx.begin_gpu_scope(&mut cmds, "Direct infinite: select & prepare");
                {
                    let mut pass = cmds.begin_compute_pass(&wgpu::ComputePassDescriptor {
                        label: Some("Direct infinite: select"),
                        timestamp_writes: None,
                    });
                    pass.set_bind_group(0, Some(&g0), &[]);
                    pass.set_pipeline(&state.select_pipeline);
                    pass.dispatch_workgroups(1, 1, 1);
                }
                {
                    let mut pass = cmds.begin_compute_pass(&wgpu::ComputePassDescriptor {
                        label: Some("Direct infinite: prepare"),
                        timestamp_writes: None,
                    });
                    pass.set_bind_group(0, Some(&g0), &[]);
                    if let Some(g1) = g1.as_ref() {
                        pass.set_bind_group(1, Some(g1), &[]);
                    }
                    pass.set_pipeline(&state.prepare_pipeline);
                    pass.dispatch_workgroups(traced[0].div_ceil(8), traced[1].div_ceil(8), active);
                }
                ctx.end_gpu_scope(&mut cmds, "Direct infinite: select & prepare");
            }
            InfiniteStage::Resolve => {
                let active = state.active_slots;
                if active == 0 {
                    return Ok(());
                }
                let mut resolve_frame = state.frame_data;
                resolve_frame.budget[2] = u32::from(state.answers.complete());
                helio_core::upload::write_buffer(
                    ctx.queue,
                    &state.resolve_frame_buf,
                    0,
                    bytemuck::bytes_of(&resolve_frame),
                );
                let frame_buf = state.resolve_frame_buf.clone();
                let Some((g0, _)) = state.bind_main(ctx, false, &frame_buf) else {
                    return Ok(());
                };
                let Some(buffers) = state.buffers.as_ref() else {
                    return Ok(());
                };
                let traced = buffers.traced;
                let mut cmds = ctx.graphics_cmds();
                ctx.begin_gpu_scope(&mut cmds, "Direct infinite: resolve");
                {
                    let mut pass = cmds.begin_compute_pass(&wgpu::ComputePassDescriptor {
                        label: Some("Direct infinite: resolve"),
                        timestamp_writes: None,
                    });
                    pass.set_bind_group(0, Some(&g0), &[]);
                    pass.set_pipeline(&state.resolve_pipeline);
                    pass.dispatch_workgroups(traced[0].div_ceil(8), traced[1].div_ceil(8), active);
                }
                ctx.end_gpu_scope(&mut cmds, "Direct infinite: resolve");
                drop(cmds);
                ctx.transient_buffers.release(TB_INF_RAYS);
                ctx.transient_buffers.release(TB_INF_HITS);
                ctx.transient_buffers.release(TB_INF_META);
            }
            InfiniteStage::Pack => {
                state.pack_cache.end_frame();
                let active = (state.active_slots as usize).min(DIRECTIONAL_VISIBILITY_MAX_LIGHTS);
                if active == 0 {
                    return Ok(());
                }
                let size = state.internal_size;
                if state
                    .packed
                    .as_ref()
                    .is_none_or(|p| p.size != size || p.layers != active as u32)
                {
                    let (texture, array_view, layer_views) = create_d2_array(
                        ctx.device,
                        "Directional visibility",
                        size,
                        active as u32,
                        wgpu::TextureUsages::STORAGE_BINDING
                            | wgpu::TextureUsages::TEXTURE_BINDING
                            | wgpu::TextureUsages::COPY_SRC,
                    );
                    state.packed = Some(PackedOutput {
                        size,
                        layers: active as u32,
                        texture,
                        array_view,
                        layer_views,
                    });
                }
                let cover = ctx
                    .registry
                    .get::<&wgpu::Buffer>(ResourceKey::new(helio_mesh_api::RAY_CANOPY_COVER))
                    .unwrap_or(&state.no_rows)
                    .clone();
                let lights = ctx
                    .scene_buffers
                    .get(BufferKey::of(LIGHT_LIST))
                    .map_or(&state.no_rows, |h| &h.buffer)
                    .clone();
                let groups = [size[0].div_ceil(8), size[1].div_ceil(8)];
                let mut bind_groups: [Option<wgpu::BindGroup>; DIRECTIONAL_VISIBILITY_MAX_LIGHTS] =
                    [const { None }; DIRECTIONAL_VISIBILITY_MAX_LIGHTS];
                for (k, slot_bg) in bind_groups.iter_mut().enumerate().take(active) {
                    let scale = state.filtered.get(k).map_or(1, |f| f.block.side());
                    let params = GpuPackParams {
                        size,
                        slot: k as u32,
                        src_scale: scale,
                        cover_from: state.cover_from,
                        answered: u32::from(state.answers.complete()),
                        _pad: [0; 2],
                    };
                    helio_core::upload::write_buffer(
                        ctx.queue,
                        &state.pack_uniforms[k],
                        0,
                        bytemuck::bytes_of(&params),
                    );
                    let denoised_key = state.filtered[k].textures[0];
                    let src_view = ctx
                        .registry
                        .texture_view(ResourceKey::new(denoised_key))
                        .unwrap_or(&state.stand_in_d2);
                    let packed = state.packed.as_ref().unwrap();
                    *slot_bg = Some(
                        state.pack_cache.bind_group(
                            ctx.device,
                            &wgpu::BindGroupDescriptor {
                                label: Some("Direct infinite pack"),
                                layout: &state.pack_layout,
                                entries: &[
                                    wgpu::BindGroupEntry {
                                        binding: 0,
                                        resource: wgpu::BindingResource::TextureView(src_view),
                                    },
                                    wgpu::BindGroupEntry {
                                        binding: 1,
                                        resource: wgpu::BindingResource::TextureView(
                                            &packed.layer_views[k],
                                        ),
                                    },
                                    entry(2, &state.pack_uniforms[k]),
                                    entry(3, &state.selection),
                                    wgpu::BindGroupEntry {
                                        binding: 4,
                                        resource: wgpu::BindingResource::TextureView(
                                            ctx.registry
                                                .texture_binding(DIRECTIONAL_VISIBILITY)
                                                .unwrap_or(&state.stand_in_array),
                                        ),
                                    },
                                    wgpu::BindGroupEntry {
                                        binding: 5,
                                        resource: wgpu::BindingResource::TextureView(ctx.depth),
                                    },
                                    entry(6, ctx.camera),
                                    entry(7, &cover),
                                    entry(8, &lights),
                                    entry(
                                        9,
                                        ctx.registry
                                            .buffer_binding(DIRECTIONAL_VISIBILITY_LIGHTS)
                                            .unwrap_or(&state.no_rows),
                                    ),
                                ],
                            },
                        ),
                    );
                }
                let mut cmds = ctx.graphics_cmds();
                ctx.begin_gpu_scope(&mut cmds, "Direct infinite: pack");
                {
                    let mut pass = cmds.begin_compute_pass(&wgpu::ComputePassDescriptor {
                        label: Some("Direct infinite: pack"),
                        timestamp_writes: None,
                    });
                    pass.set_pipeline(&state.pack_pipeline);
                    for bg in bind_groups.iter().take(active).flatten() {
                        pass.set_bind_group(0, Some(bg), &[]);
                        pass.dispatch_workgroups(groups[0], groups[1], 1);
                    }
                }
                ctx.end_gpu_scope(&mut cmds, "Direct infinite: pack");
            }
        }
        Ok(())
    }

    fn publish<'a>(&self, frame: &mut helio_core::ResourceRegistry<'a>) {
        let state = self.state.lock().unwrap();
        let writer = self.name();
        match self.stage {
            InfiniteStage::Prepare => {
                if let Some(buffers) = state.buffers.as_ref() {
                    if let (Some(rays), Some(hits)) = (buffers.rays.as_ref(), buffers.hits.as_ref())
                    {
                        frame.write_buffer_binding(state.stream.header, &buffers.header, writer);
                        frame.write_buffer_binding(state.stream.rays, rays, writer);
                        frame.write_buffer_binding(state.stream.hits, hits, writer);
                    }
                }
            }
            InfiniteStage::Resolve => {
                if state.active_slots == 0 {
                    return;
                }
                if let Some(buffers) = state.buffers.as_ref() {
                    for k in 0..(state.active_slots as usize).min(state.signals.len()) {
                        frame.write_texture_binding(
                            state.signals[k].inputs[0],
                            &buffers.vis_signal_layers[k],
                            writer,
                        );
                        frame.write_texture_binding(
                            state.signals[k].inputs[1],
                            &state.vis_scales_layers[k],
                            writer,
                        );
                    }
                }
            }
            InfiniteStage::Pack => {
                let array_view = if state.active_slots == 0 {
                    &state.stand_in_array
                } else {
                    state
                        .packed
                        .as_ref()
                        .map_or(&state.stand_in_array, |p| &p.array_view)
                };
                frame.write_texture_binding(DIRECTIONAL_VISIBILITY, array_view, writer);
                frame.write_buffer_binding(
                    DIRECTIONAL_VISIBILITY_LIGHTS,
                    &state.dir_vis_lights,
                    writer,
                );
            }
        }
    }
}

/// Adds the infinite-light visibility passes, occlusion stream, per-slot
/// [`SignalKind::Visibility`] denoisers, and packed [`DIRECTIONAL_VISIBILITY`]
/// + [`DIRECTIONAL_VISIBILITY_LIGHTS`] outputs before `CloudTracePass`.
pub fn build(build: &mut NodeBuild<'_, '_>, config: &DirectConfig) -> Result<(), String> {
    let budget = config
        .infinite_budget
        .min(DIRECTIONAL_VISIBILITY_MAX_LIGHTS as u32);
    let evaluation = light_samples::evaluation(build.env, 1)
        .ok_or_else(|| "direct infinite requires a light evaluation contract".to_string())?;
    let frame = build.env.frame;
    let infinite_block = config.sun_block;
    let signals: Vec<Signal> = (0..budget)
        .map(|k| {
            let name = helio_frame_api::static_name(&format!("direct_vis_{k}"));
            Signal::visibility(name, infinite_block, DEFAULT_SUN_ANGULAR_RADIUS)
        })
        .collect();
    let traced = Signal::visibility("direct_vis_0", infinite_block, DEFAULT_SUN_ANGULAR_RADIUS)
        .traced_size([frame.internal_width.max(1), frame.internal_height.max(1)]);
    let stream = Stream::new(
        "direct_infinite",
        RayClass::Occlusion,
        traced[0].max(1) * traced[1].max(1) * budget.max(1),
    )
    .from_shadow_maps(
        build
            .env
            .setting::<ShadowSettings>()
            .is_some_and(|shadows| shadows.sun_mode == SunMode::Maps),
    );
    let eval_reads = evaluation.reads();
    let eval_optional = evaluation.optional_reads();
    let mut eval_scene_buffers = evaluation.scene_buffers().to_vec();
    if !eval_scene_buffers.contains(&DIRECTIONAL_LIGHTS) {
        eval_scene_buffers.push(DIRECTIONAL_LIGHTS);
    }
    let answers = stream::answers(build.env, &stream);
    let active_slots_gate = Arc::new(AtomicU32::new(0));
    let state = Arc::new(Mutex::new(InfiniteState::new(
        build.env,
        config,
        signals.clone(),
        stream,
        answers,
        evaluation,
        active_slots_gate.clone(),
    )?));
    if budget == 0 {
        let pack = DirectInfinitePass {
            stage: InfiniteStage::Pack,
            state,
            reads: &[],
            writes: &[DIRECTIONAL_VISIBILITY, DIRECTIONAL_VISIBILITY_LIGHTS],
            optional_reads: &[],
            scene_buffers: &[],
        };
        build.graph.add_pass(Box::new(pack));
        return Ok(());
    }
    sampling::request(build)?;
    let mut prep_reads = vec![
        helio_frame_api::gbuffer::GROUP,
        helio_frame_api::gbuffer::DEPTH,
        history::FACE,
        sampling::SCALAR,
        sampling::VECTOR,
    ];
    for &r in eval_reads {
        if !prep_reads.contains(&r) {
            prep_reads.push(r);
        }
    }
    let prepare = DirectInfinitePass {
        stage: InfiniteStage::Prepare,
        state: state.clone(),
        reads: helio_frame_api::static_names(&prep_reads),
        writes: helio_frame_api::static_names(&[stream.header, stream.rays, stream.hits]),
        optional_reads: eval_optional,
        scene_buffers: helio_frame_api::static_names(&eval_scene_buffers),
    };
    let mut resolve_writes = Vec::with_capacity(signals.len() * 2);
    for s in &signals {
        resolve_writes.push(s.inputs[0]);
        resolve_writes.push(s.inputs[1]);
    }
    let resolve = DirectInfinitePass {
        stage: InfiniteStage::Resolve,
        state: state.clone(),
        reads: helio_frame_api::static_names(&[
            stream.hits,
            helio_frame_api::gbuffer::GROUP,
            helio_frame_api::gbuffer::DEPTH,
            history::FACE,
        ]),
        writes: helio_frame_api::static_names(&resolve_writes),
        optional_reads: &[],
        scene_buffers: &[DIRECTIONAL_LIGHTS],
    };

    build.graph.add_pass(Box::new(prepare));
    stream::trace(build, &stream)?;
    build.graph.add_pass(Box::new(resolve));

    let outer = build.graph.member_gate();
    let mut filtered = Vec::with_capacity(signals.len());
    for (k, signal) in signals.iter().enumerate() {
        if k == 0 {
            // Keep slot 0's visibility denoiser under the same `sun_gate` as
            // `DirectInfinite*` so discovering the primary sun never triggers
            // a 116 <-> 117 pass RenderGraph reschedule or wipes histories.
            build.graph.set_member_gate(outer.clone());
        } else {
            let gate_slots = active_slots_gate.clone();
            let inner = outer.clone();
            let slot = k as u32;
            let gate: helio_core::MemberGate = Arc::new(move || {
                gate_slots.load(Ordering::Relaxed) > slot
                    && inner.as_ref().is_none_or(|open| open())
            });
            build.graph.set_member_gate(Some(gate));
        }
        let res = denoise::filter(build, signal);
        build.graph.set_member_gate(outer.clone());
        filtered.push(res?);
    }
    let pack_reads: Vec<&'static str> = filtered.iter().map(|f| f.textures[0]).collect();
    state.lock().unwrap().filtered = filtered;

    let pack = DirectInfinitePass {
        stage: InfiniteStage::Pack,
        state,
        reads: &[helio_frame_api::gbuffer::DEPTH],
        writes: &[DIRECTIONAL_VISIBILITY, DIRECTIONAL_VISIBILITY_LIGHTS],
        optional_reads: helio_frame_api::static_names(&pack_reads),
        scene_buffers: &[LIGHT_LIST],
    };
    build.graph.add_pass(Box::new(pack));
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_infinite_shaders_validate() {
        let noop_eval = light_samples::SamplerEvaluation {
            prefix: "noop",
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
            include_str!("../shaders/direct_infinite.wgsl"),
            &INFINITE_SNIPPETS,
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
        for entry_name in [
            "direct_infinite_select",
            "direct_infinite_prepare",
            "direct_infinite_resolve",
        ] {
            helio_core::shader::verify_entry_layout(
                &text,
                entry_name,
                &[(0, &main_layout_entries())],
            )
            .unwrap_or_else(|e| panic!("{entry_name}: {e}"));
        }

        let pack_text = helio_core::shader::resolve_with(
            include_str!("../shaders/direct_infinite_pack.wgsl"),
            &PACK_SNIPPETS,
        );
        let pack_mod = wgpu::naga::front::wgsl::parse_str(&pack_text)
            .unwrap_or_else(|e| panic!("{}", e.emit_to_string(&pack_text)));
        wgpu::naga::valid::Validator::new(
            wgpu::naga::valid::ValidationFlags::all(),
            wgpu::naga::valid::Capabilities::all(),
        )
        .validate(&pack_mod)
        .unwrap_or_else(|e| panic!("{}", e.emit_to_string(&pack_text)));
        helio_core::shader::verify_entry_layout(
            &pack_text,
            "direct_infinite_pack",
            &[(0, &pack_layout_entries())],
        )
        .unwrap();
    }

    /// The packed layer multiplies what an earlier occluder published for the
    /// same light (the impostors' traced shadows), and only for it; and,
    /// for a light that casts, the canopy's cover past its distance. A pixel
    /// without a sample takes the light round it, and none where nothing round
    /// it has any, once the frame's rays are answered.
    #[test]
    fn packing_multiplies_an_earlier_occluder_s_term() {
        let instance = wgpu::Instance::new(helio_core::wgpu_instance_descriptor());
        let Ok(adapter) = pollster::block_on(instance.request_adapter(&Default::default())) else {
            return;
        };
        let (device, queue) =
            pollster::block_on(adapter.request_device(&Default::default())).unwrap();
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: None,
            entries: &pack_layout_entries(),
        });
        let module = helio_core::shader::module_with(
            &device,
            "pack test",
            helio_core::include_wgsl!("../shaders/direct_infinite_pack.wgsl"),
            &PACK_SNIPPETS,
        );
        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: None,
            layout: Some(
                &device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                    label: None,
                    bind_group_layouts: &[Some(&layout)],
                    immediate_size: 0,
                }),
            ),
            module: &module,
            entry_point: Some("direct_infinite_pack"),
            compilation_options: Default::default(),
            cache: None,
        });
        let usage = wgpu::TextureUsages::STORAGE_BINDING
            | wgpu::TextureUsages::TEXTURE_BINDING
            | wgpu::TextureUsages::COPY_DST
            | wgpu::TextureUsages::COPY_SRC;
        let (filtered, _, denoised) = create_d2_array(&device, "denoised", [2, 1], 1, usage);
        // One selected light, straight up.
        let selection = storage_buffer(&device, "selection", SELECTION_BYTES);
        queue.write_buffer(&selection, 0, bytemuck::bytes_of(&[1u32, 0, 0, 0]));
        queue.write_buffer(&selection, 16, bytemuck::bytes_of(&[0.0f32, 1.0, 0.0, 1.0]));
        // Its light-list row, one-based, in `disk.y`.
        queue.write_buffer(&selection, 32, bytemuck::bytes_of(&[0u32, 1, 0, 0]));
        // The one pixel's surface is at (0, 0, 0.5) before an eye at the origin.
        let mut camera_data: helio_core::GpuCameraUniforms = Zeroable::zeroed();
        camera_data.inv_view_proj = glam::Mat4::IDENTITY.to_cols_array();
        camera_data.proj =
            glam::Mat4::perspective_infinite_reverse_rh(1.0, 1.0, 0.1).to_cols_array();
        let camera = storage_buffer(
            &device,
            "camera",
            std::mem::size_of::<helio_core::GpuCameraUniforms>() as u64,
        );
        queue.write_buffer(&camera, 0, bytemuck::bytes_of(&camera_data));
        let depth = device
            .create_texture(&wgpu::TextureDescriptor {
                label: None,
                size: wgpu::Extent3d {
                    width: 2,
                    ..Default::default()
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
        let mut encoder = device.create_command_encoder(&Default::default());
        encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                view: &depth,
                depth_ops: Some(wgpu::Operations {
                    load: wgpu::LoadOp::Clear(0.5),
                    store: wgpu::StoreOp::Store,
                }),
                stencil_ops: None,
            }),
            ..Default::default()
        });
        queue.submit([encoder.finish()]);
        // Four fully covered cells round it, the surface at their ground.
        let canopy = storage_buffer(&device, "canopy", 80);
        let cell = [0.0f32, 10.0, 1.0, 1.0];
        let grid = [[-10.0f32, -10.0, 10.0, 2.0], cell, cell, cell, cell];
        queue.write_buffer(&canopy, 0, bytemuck::cast_slice(&grid));
        let lights = storage_buffer(&device, "lights", helio_light_api::GPU_LIGHT_BYTES as u64);
        let params = device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: PACK_PARAMS_BYTES,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let prior_lights = storage_buffer(&device, "prior lights", 32);
        // The packed red and green where an earlier occluder let half the red
        // and all the green of light-list row `prior_row` through. The pixel has
        // no sample of its own; the one beside it holds `beside`.
        let packed = |prior_row: u32,
                      cover_from: f32,
                      casts: bool,
                      answered: bool,
                      beside: [u16; 4]|
         -> [u16; 2] {
            queue.write_texture(
                filtered.as_image_copy(),
                bytemuck::cast_slice(&[NO_VISIBILITY, beside]),
                wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(16),
                    rows_per_image: Some(1),
                },
                filtered.size(),
            );
            queue.write_buffer(
                &params,
                0,
                bytemuck::bytes_of(&GpuPackParams {
                    size: [2, 1],
                    slot: 0,
                    src_scale: 1,
                    cover_from,
                    answered: u32::from(answered),
                    _pad: [0; 2],
                }),
            );
            let mut light: helio_light_api::GpuLight = Zeroable::zeroed();
            light.set_ray_traced_shadows(casts);
            queue.write_buffer(&lights, 0, bytemuck::bytes_of(&light));
            let (prior, prior_view, _) = create_d2_array(&device, "prior", [1, 1], 1, usage);
            // (f16: 0.5 = 0x3800, 1 = 0x3c00.)
            write_texel(&queue, &prior, [0x3800, 0x3c00, 0x3c00, 0x3c00]);
            let ids = [1u32, 0, 0, 0, prior_row | 0x8000_0000];
            queue.write_buffer(&prior_lights, 0, bytemuck::bytes_of(&ids));
            let (out, _, out_layers) = create_d2_array(&device, "out", [2, 1], 1, usage);
            let view = wgpu::BindingResource::TextureView;
            let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: None,
                layout: &layout,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: view(&denoised[0]),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: view(&out_layers[0]),
                    },
                    entry(2, &params),
                    entry(3, &selection),
                    wgpu::BindGroupEntry {
                        binding: 4,
                        resource: view(&prior_view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 5,
                        resource: view(&depth),
                    },
                    entry(6, &camera),
                    entry(7, &canopy),
                    entry(8, &lights),
                    entry(9, &prior_lights),
                ],
            });
            let staging = device.create_buffer(&wgpu::BufferDescriptor {
                label: None,
                size: 256,
                usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
                mapped_at_creation: false,
            });
            let mut encoder = device.create_command_encoder(&Default::default());
            {
                let mut pass = encoder.begin_compute_pass(&Default::default());
                pass.set_pipeline(&pipeline);
                pass.set_bind_group(0, &group, &[]);
                pass.dispatch_workgroups(1, 1, 1);
            }
            encoder.copy_texture_to_buffer(
                out.as_image_copy(),
                wgpu::TexelCopyBufferInfo {
                    buffer: &staging,
                    layout: wgpu::TexelCopyBufferLayout {
                        offset: 0,
                        bytes_per_row: Some(256),
                        rows_per_image: Some(1),
                    },
                },
                out.size(),
            );
            queue.submit([encoder.finish()]);
            staging
                .slice(..)
                .map_async(wgpu::MapMode::Read, |r| r.unwrap());
            device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
            let bytes = staging.slice(..).get_mapped_range().unwrap();
            [0, 2].map(|at| u16::from_le_bytes([bytes[at], bytes[at + 1]]))
        };
        const LIT: [u16; 2] = [0x3c00; 2];
        // The selected light is row 0.
        assert_eq!(
            packed(0, -1.0, true, false, NO_VISIBILITY),
            [0x3800, 0x3c00],
            "its own colour"
        );
        assert_eq!(
            packed(1, -1.0, true, false, NO_VISIBILITY),
            LIT,
            "another light's: ignored"
        );
        // 1 - 0.8 = 0.2 under a full canopy (f16: 0x3266).
        assert_eq!(
            packed(1, 0.0, true, false, NO_VISIBILITY),
            [0x3266; 2],
            "covered everywhere"
        );
        assert_eq!(
            packed(1, 100.0, true, false, NO_VISIBILITY),
            LIT,
            "nearer than the cover"
        );
        assert_eq!(
            packed(1, 0.0, false, false, NO_VISIBILITY),
            LIT,
            "a light that casts none"
        );
        // Lit half in red, not in green, by a blocker 1 m away.
        const HALF_RED: [u16; 4] = [0x3800, 0, 0, 0x3c00];
        assert_eq!(
            packed(1, -1.0, true, true, NO_VISIBILITY),
            [0; 2],
            "no ray round it: everything there faces away, so it is dark"
        );
        assert_eq!(
            packed(1, -1.0, true, true, HALF_RED),
            [0x3800, 0],
            "the light of the pixel beside it"
        );
    }
}
