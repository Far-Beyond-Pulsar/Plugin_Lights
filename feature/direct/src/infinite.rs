//! Infinite (directional) light visibility for the direct pass (`helio-pass-light-direct`):
//! selects the top `infinite_budget` live `DIRECTIONAL_LIGHTS` by irradiance
//! bound descending (`light_luminance`, tie-break ascending light-list row),
//! draws 1 disc sample per pixel and traces its occlusion ray
//! (`RayClass::Occlusion`, carrying blocker distance), of the pixels the light
//! can reach alone: the rays are compacted, counted on the GPU, so what a pixel
//! facing away costs is its signal's 8 bytes. Denoises each active slot via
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
use helio_core::graph::ports::{Buffer, Io, Opt, Port, PortDecl, Texture};
use helio_core::{
    PassContext, PassIo, PortReads, PrepareContext, RenderPass, Result as HelioResult,
};
use helio_feature_api::{BuildEnv, NodeBuild};
use helio_frame_api::denoise::{self, Filtered, Signal, TraceBlock};
use helio_frame_api::gbuffer::{GBufferReads, DEPTH, EXTRA, SSS};
use helio_frame_api::history;
use helio_frame_api::lighting::{
    DIRECTIONAL_VISIBILITY, DIRECTIONAL_VISIBILITY_LIGHTS, DIRECTIONAL_VISIBILITY_LIGHTS_BYTES,
    DIRECTIONAL_VISIBILITY_MAX_LIGHTS,
};
use helio_frame_api::rays::light_samples::{self, LightEvaluation, ShaderResourceCounts};
use helio_frame_api::rays::stream::{self, RayClass, Stream, StreamHeader, StreamPorts};
use helio_frame_api::sampling::{self, HASH_SNIPPET};
use helio_light_api::{
    DirectionalLights, ShadowSettings, SunMode, DIRECTIONAL_LIGHTS_ROW, LIGHT_LIST_SNIPPET,
    MAX_DIRECTIONAL_LIGHTS, SCENE_LIGHTS,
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

/// The entry points of `direct_infinite.wgsl`.
const ENTRIES: [&str; 3] = [
    "direct_infinite_select",
    "direct_infinite_prepare",
    "direct_infinite_resolve",
];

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

fn view_entry(binding: u32, view: &wgpu::TextureView) -> wgpu::BindGroupEntry<'_> {
    wgpu::BindGroupEntry {
        binding,
        resource: wgpu::BindingResource::TextureView(view),
    }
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

/// What the select and prepare entries bind.
struct MainPorts {
    gbuffer: GBufferReads,
    depth: Port<Texture>,
    sss: Opt<Texture>,
    extra: Opt<Texture>,
    face: Port<Texture>,
    scalar: Port<Texture>,
    vector: Port<Texture>,
    directional: Port<Buffer>,
}

impl MainPorts {
    fn declare(io: &mut Io) -> Self {
        Self {
            gbuffer: GBufferReads::declare(io),
            depth: io.read("depth", DEPTH),
            sss: io.maybe("sss", SSS),
            extra: io.maybe("extra", EXTRA),
            face: io.read(history::FACE.name, history::FACE),
            scalar: io.read("sampling_scalar", sampling::SCALAR),
            vector: io.read("sampling_vec2", sampling::VECTOR),
            directional: io.scene(DIRECTIONAL_LIGHTS_ROW),
        }
    }
}

/// What the pack entry reads; absent without any traced sun.
struct PackInputs {
    depth: Port<Texture>,
    denoised: Vec<Opt<Texture>>,
    /// An earlier occluder's term, which the packed layers multiply.
    visibility: Opt<Texture>,
    visibility_lights: Opt<Buffer>,
    canopy_cover: Opt<Buffer>,
    lights: Port<Buffer>,
}

enum InfinitePorts {
    Prepare {
        main: MainPorts,
        stream: StreamPorts,
    },
    Resolve {
        signals: Vec<[Port<Texture>; 2]>,
    },
    Pack {
        inputs: Option<PackInputs>,
        visibility: Port<Texture>,
        visibility_lights: Port<Buffer>,
    },
}

impl InfinitePorts {
    fn pack(io: &mut Io, denoised: Option<&[denoise::Filtered]>) -> Self {
        let inputs = denoised.map(|denoised| PackInputs {
            depth: io.read("depth", DEPTH),
            denoised: denoised
                .iter()
                .enumerate()
                .map(|(k, f)| {
                    let label = helio_frame_api::static_name(&format!("denoised_{k}"));
                    io.maybe(label, f.textures[0])
                })
                .collect(),
            visibility: io.maybe("earlier_visibility", DIRECTIONAL_VISIBILITY),
            visibility_lights: io.maybe("earlier_visibility_lights", DIRECTIONAL_VISIBILITY_LIGHTS),
            canopy_cover: io.host_maybe("canopy_cover", helio_mesh_api::RAY_CANOPY_COVER),
            lights: io.scene(SCENE_LIGHTS),
        });
        Self::Pack {
            inputs,
            visibility: io.publish("directional_visibility", DIRECTIONAL_VISIBILITY),
            visibility_lights: io.publish(
                "directional_visibility_lights",
                DIRECTIONAL_VISIBILITY_LIGHTS,
            ),
        }
    }
}

struct InfiniteBuffers {
    traced: [u32; 2],
    layers: u32,
    header: wgpu::Buffer,
    rays: Option<wgpu::Buffer>,
    hits: Option<wgpu::Buffer>,
    /// The pixel each row serves.
    pixels: wgpu::Buffer,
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
            pixels: storage_buffer(
                device,
                "Direct infinite ray pixels",
                u64::from(traced[0].max(1) * traced[1].max(1) * layers) * 4,
            ),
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
    buffers: Option<InfiniteBuffers>,
    packed: Option<PackedOutput>,
    frame_buf: wgpu::Buffer,
    resolve_frame_buf: wgpu::Buffer,
    frame_data: GpuInfiniteFrame,
    /// An empty stream, published while no sun is traced.
    idle: [wgpu::Buffer; 3],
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
    /// The select's, the prepare's and the resolve's.
    layouts: [wgpu::BindGroupLayout; 3],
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
    stats: helio_core::FrameStats,
}

/// The bindings of `ENTRIES[i]` in `direct_infinite.wgsl`.
fn layout_entries(i: usize) -> Vec<wgpu::BindGroupLayoutEntry> {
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
    let texture = |binding, sample_type, view_dimension| wgpu::BindGroupLayoutEntry {
        binding,
        visibility: compute,
        ty: wgpu::BindingType::Texture {
            sample_type,
            view_dimension,
            multisampled: false,
        },
        count: None,
    };
    let tex_2d = |binding, ty| texture(binding, ty, wgpu::TextureViewDimension::D2);
    let written = |binding| wgpu::BindGroupLayoutEntry {
        binding,
        visibility: compute,
        ty: wgpu::BindingType::StorageTexture {
            access: wgpu::StorageTextureAccess::WriteOnly,
            format: wgpu::TextureFormat::Rgba16Float,
            view_dimension: wgpu::TextureViewDimension::D2Array,
        },
        count: None,
    };
    let frame = buf(0, wgpu::BufferBindingType::Uniform);
    match i {
        0 => vec![
            frame,
            storage(9, true),
            storage(10, false),
            storage(11, false),
            written(16),
        ],
        1 => {
            let float = wgpu::TextureSampleType::Float { filterable: false };
            let uint = wgpu::TextureSampleType::Uint;
            let array = wgpu::TextureViewDimension::D2Array;
            let mut entries = vec![
                frame,
                storage(1, true),
                tex_2d(2, wgpu::TextureSampleType::Depth),
            ];
            entries.extend((3..=8).map(|b| tex_2d(b, float)));
            entries.extend([10, 12, 13, 14].map(|b| storage(b, false)));
            entries.extend([
                written(15),
                texture(17, uint, array),
                texture(18, uint, array),
                tex_2d(19, uint),
                storage(20, false),
                storage(22, false),
            ]);
            entries
        }
        _ => vec![
            frame,
            storage(13, false),
            storage(14, false),
            written(15),
            storage(21, true),
        ],
    }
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
        let layouts = std::array::from_fn(|i| {
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some(ENTRIES[i]),
                entries: &layout_entries(i),
            })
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
        let stat = stream.stat(env.stats);
        let constants = [("DIRECT_INFINITE_STAT", f64::from(stat.index()))];
        // Only the prepare evaluates a light, and counts its rays.
        let make_compute = |i: usize| {
            let prepares = ENTRIES[i] == "direct_infinite_prepare";
            let groups = [Some(&layouts[i]), Some(evaluation.layout())];
            let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some(ENTRIES[i]),
                bind_group_layouts: &groups[..1 + usize::from(prepares)],
                immediate_size: 0,
            });
            helio_core::shader::create_compute_pipeline_deferred(
                device,
                wgpu::ComputePipelineDescriptor {
                    label: Some(ENTRIES[i]),
                    layout: Some(&layout),
                    module: &module,
                    entry_point: Some(ENTRIES[i]),
                    compilation_options: wgpu::PipelineCompilationOptions {
                        constants: &constants[..usize::from(prepares)],
                        ..Default::default()
                    },
                    cache: None,
                },
            )
        };
        let [select_pipeline, prepare_pipeline, resolve_pipeline] = [0, 1, 2].map(make_compute);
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
            idle: {
                let header = device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("Direct infinite idle header"),
                    size: StreamHeader::BYTES,
                    usage: wgpu::BufferUsages::STORAGE
                        | wgpu::BufferUsages::COPY_DST
                        | wgpu::BufferUsages::INDIRECT,
                    mapped_at_creation: false,
                });
                helio_core::upload::write_buffer(
                    env.queue,
                    &header,
                    0,
                    bytemuck::bytes_of(&StreamHeader::of(0)),
                );
                [
                    header,
                    storage_buffer(device, "Direct infinite idle rays", stream::SceneRay::BYTES),
                    storage_buffer(device, "Direct infinite idle hits", stream::SceneHit::BYTES),
                ]
            },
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
            layouts,
            pack_layout,
            evaluation,
            select_pipeline,
            prepare_pipeline,
            resolve_pipeline,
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

    fn prepare(&mut self, ctx: &PrepareContext, directional: Port<Buffer>) {
        self.poll_readback();
        self.evaluation.prepare(ctx);
        let size = [ctx.width.max(1), ctx.height.max(1)];
        self.internal_size = size;
        let ref_sig = Signal::visibility("direct_vis_0", self.block, DEFAULT_SUN_ANGULAR_RADIUS);
        let traced = ref_sig.traced_size(size);
        let gen = ctx
            .rows(directional)
            .map(|h| (h.epoch, h.content_generation));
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
            // `direct_infinite_prepare` counts the rays as it writes them.
            helio_core::upload::write_buffer(
                ctx.queue,
                &buffers.header,
                0,
                bytemuck::bytes_of(&StreamHeader::of(0)),
            );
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

    /// The select's and the prepare's groups, and the light evaluation's.
    fn bind_main(&mut self, ctx: &PassContext, io: &MainPorts) -> Option<[wgpu::BindGroup; 3]> {
        let buffers = self.buffers.as_ref()?;
        let rays = buffers.rays.as_ref()?;
        let hits = buffers.hits.as_ref()?;
        let sampling_scalar = ctx.view(io.scalar);
        let sampling_vec2 = ctx.view(io.vector);
        let gbuffer = [
            ctx.view(io.gbuffer.albedo),
            ctx.view(io.gbuffer.normal),
            ctx.view(io.gbuffer.orm),
            ctx.view(io.gbuffer.emissive),
        ];
        let depth = ctx.view(io.depth);
        let face = ctx.view(io.face);
        let sss = ctx
            .try_view(io.sss)
            .unwrap_or_else(|| self.stand_in_d2.clone());
        let extra = ctx
            .try_view(io.extra)
            .unwrap_or_else(|| self.stand_in_d2.clone());
        let dir_lights = ctx
            .rows(io.directional)
            .map_or_else(|| self.no_dir_lights.clone(), |h| h.buffer);
        let select = self.cache.bind_group(
            ctx.device,
            &wgpu::BindGroupDescriptor {
                label: Some(ENTRIES[0]),
                layout: &self.layouts[0],
                entries: &[
                    entry(0, &self.frame_buf),
                    entry(9, &dir_lights),
                    entry(10, &self.selection),
                    entry(11, &self.dir_vis_lights),
                    view_entry(16, &self.vis_scales_array),
                ],
            },
        );
        let prepare = self.cache.bind_group(
            ctx.device,
            &wgpu::BindGroupDescriptor {
                label: Some(ENTRIES[1]),
                layout: &self.layouts[1],
                entries: &[
                    entry(0, &self.frame_buf),
                    entry(1, ctx.camera),
                    view_entry(2, &depth),
                    view_entry(3, &gbuffer[0]),
                    view_entry(4, &gbuffer[1]),
                    view_entry(5, &gbuffer[2]),
                    view_entry(6, &gbuffer[3]),
                    view_entry(7, &sss),
                    view_entry(8, &extra),
                    entry(10, &self.selection),
                    entry(12, rays),
                    entry(13, hits),
                    entry(14, &buffers.pixels),
                    view_entry(15, &buffers.vis_signal_array),
                    view_entry(17, &sampling_scalar),
                    view_entry(18, &sampling_vec2),
                    view_entry(19, &face),
                    entry(20, &buffers.header),
                    entry(22, self.stats.buffer()),
                ],
            },
        );
        Some([select, prepare, self.evaluation.bind_group(ctx)])
    }

    fn bind_resolve(&mut self, ctx: &PassContext) -> Option<wgpu::BindGroup> {
        let buffers = self.buffers.as_ref()?;
        Some(self.cache.bind_group(
            ctx.device,
            &wgpu::BindGroupDescriptor {
                label: Some(ENTRIES[2]),
                layout: &self.layouts[2],
                entries: &[
                    entry(0, &self.resolve_frame_buf),
                    entry(13, buffers.hits.as_ref()?),
                    entry(14, &buffers.pixels),
                    view_entry(15, &buffers.vis_signal_array),
                    entry(21, &buffers.header),
                ],
            },
        ))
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
    decls: Vec<PortDecl>,
    io: InfinitePorts,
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

    fn ports(&self) -> &[PortDecl] {
        &self.decls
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
        if let InfinitePorts::Prepare { main, .. } = &self.io {
            self.state.lock().unwrap().prepare(ctx, main.directional);
        }
        Ok(())
    }

    fn execute(&mut self, ctx: &mut PassContext) -> HelioResult<()> {
        let mut state = self.state.lock().unwrap();
        match &self.io {
            InfinitePorts::Prepare { main, stream } => {
                state.answers.begin();
                state.cache.end_frame();
                if state.need_readback && state.pending_readback.is_none() {
                    if let Some(handle) = ctx.rows(main.directional) {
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
                let Some(buffers) = state.buffers.as_mut() else {
                    return Ok(());
                };
                let cap = buffers.capacity();
                let traced = buffers.traced;
                buffers.rays = Some(ctx.lease_buffer(
                    stream.rays,
                    "Direct infinite rays",
                    (cap * stream::SceneRay::BYTES).max(16),
                ));
                buffers.hits = Some(ctx.lease_buffer(
                    stream.hits,
                    "Direct infinite hits",
                    (cap * stream::SceneHit::BYTES).max(16),
                ));
                let Some([select, prepare, lights]) = state.bind_main(ctx, main) else {
                    return Ok(());
                };
                let mut cmds = ctx.graphics_cmds();
                ctx.begin_gpu_scope(&mut cmds, "Direct infinite: select & prepare");
                {
                    let mut pass = cmds.begin_compute_pass(&wgpu::ComputePassDescriptor {
                        label: Some("Direct infinite: select"),
                        timestamp_writes: None,
                    });
                    pass.set_bind_group(0, Some(&select), &[]);
                    pass.set_pipeline(&state.select_pipeline);
                    pass.dispatch_workgroups(1, 1, 1);
                }
                {
                    let mut pass = cmds.begin_compute_pass(&wgpu::ComputePassDescriptor {
                        label: Some("Direct infinite: prepare"),
                        timestamp_writes: None,
                    });
                    pass.set_bind_group(0, Some(&prepare), &[]);
                    pass.set_bind_group(1, Some(&lights), &[]);
                    pass.set_pipeline(&state.prepare_pipeline);
                    pass.dispatch_workgroups(traced[0].div_ceil(8), traced[1].div_ceil(8), active);
                }
                ctx.end_gpu_scope(&mut cmds, "Direct infinite: select & prepare");
            }
            InfinitePorts::Resolve { .. } => {
                if state.active_slots == 0 {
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
                let Some(group) = state.bind_resolve(ctx) else {
                    return Ok(());
                };
                let Some(buffers) = state.buffers.as_ref() else {
                    return Ok(());
                };
                let mut cmds = ctx.graphics_cmds();
                ctx.begin_gpu_scope(&mut cmds, "Direct infinite: resolve");
                {
                    let mut pass = cmds.begin_compute_pass(&wgpu::ComputePassDescriptor {
                        label: Some("Direct infinite: resolve"),
                        timestamp_writes: None,
                    });
                    pass.set_bind_group(0, Some(&group), &[]);
                    pass.set_pipeline(&state.resolve_pipeline);
                    pass.dispatch_workgroups_indirect(&buffers.header, 0);
                }
                ctx.end_gpu_scope(&mut cmds, "Direct infinite: resolve");
            }
            InfinitePorts::Pack { inputs, .. } => {
                let Some(inputs) = inputs else {
                    return Ok(());
                };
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
                    .try_buffer(inputs.canopy_cover)
                    .unwrap_or_else(|| state.no_rows.clone());
                let lights = ctx
                    .rows(inputs.lights)
                    .map_or_else(|| state.no_rows.clone(), |h| h.buffer);
                let depth = ctx.view(inputs.depth);
                let earlier = ctx
                    .try_view(inputs.visibility)
                    .unwrap_or_else(|| state.stand_in_array.clone());
                let earlier_lights = ctx
                    .try_buffer(inputs.visibility_lights)
                    .unwrap_or_else(|| state.no_rows.clone());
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
                    let src_view = inputs
                        .denoised
                        .get(k)
                        .and_then(|port| ctx.try_view(*port))
                        .unwrap_or_else(|| state.stand_in_d2.clone());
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
                                        resource: wgpu::BindingResource::TextureView(&src_view),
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
                                        resource: wgpu::BindingResource::TextureView(&earlier),
                                    },
                                    wgpu::BindGroupEntry {
                                        binding: 5,
                                        resource: wgpu::BindingResource::TextureView(&depth),
                                    },
                                    entry(6, ctx.camera),
                                    entry(7, &cover),
                                    entry(8, &lights),
                                    entry(9, &earlier_lights),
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

    fn publish(&self, ports: &mut PassIo<'_>) {
        let state = self.state.lock().unwrap();
        match &self.io {
            InfinitePorts::Prepare { stream, .. } => {
                // A tracer of an empty stream traces nothing.
                let [header, rays, hits] = &state.idle;
                let live = state.buffers.as_ref().and_then(|b| {
                    Some((&b.header, b.rays.as_ref()?, b.hits.as_ref()?))
                });
                let (header, rays, hits) = live
                    .filter(|_| state.active_slots > 0)
                    .unwrap_or((header, rays, hits));
                ports.publish_buffer(stream.header, header);
                ports.publish_buffer(stream.rays, rays);
                ports.publish_buffer(stream.hits, hits);
            }
            InfinitePorts::Resolve { signals, .. } => {
                if state.active_slots == 0 {
                    return;
                }
                if let Some(buffers) = state.buffers.as_ref() {
                    for (k, [visibility, scales]) in signals
                        .iter()
                        .enumerate()
                        .take(state.active_slots as usize)
                    {
                        ports.publish_view(*visibility, &buffers.vis_signal_layers[k]);
                        ports.publish_view(*scales, &state.vis_scales_layers[k]);
                    }
                }
            }
            InfinitePorts::Pack {
                visibility,
                visibility_lights,
                ..
            } => {
                let array_view = state
                    .packed
                    .as_ref()
                    .filter(|_| state.active_slots > 0)
                    .map_or(&state.stand_in_array, |p| &p.array_view);
                ports.publish_view(*visibility, array_view);
                ports.publish_buffer(*visibility_lights, &state.dir_vis_lights);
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
    let mut evaluation = light_samples::evaluation(build.env, 1)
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
    let answers = stream::answers(build.env, &stream);
    let active_slots_gate = Arc::new(AtomicU32::new(0));
    // The evaluation's pins come first in the prepare stage's list.
    let mut prepare_io = Io::default();
    if budget > 0 {
        evaluation.declare(&mut prepare_io);
    }
    let prepare_ports = InfinitePorts::Prepare {
        main: MainPorts::declare(&mut prepare_io),
        stream: stream.declare_owner(&mut prepare_io),
    };
    let mut resolve_io = Io::default();
    stream.declare_reader(&mut resolve_io);
    let resolve_ports = InfinitePorts::Resolve {
        signals: signals
            .iter()
            .map(|signal| {
                [signal.input(0), signal.input(1)].map(|c| resolve_io.publish(c.name, c))
            })
            .collect(),
    };
    let state = Arc::new(Mutex::new(InfiniteState::new(
        build.env,
        config,
        signals.clone(),
        stream,
        answers,
        evaluation,
        active_slots_gate.clone(),
    )?));
    let pass = |stage, io: Io, ports, state| DirectInfinitePass {
        stage,
        state,
        decls: io.into_ports(),
        io: ports,
    };
    if budget == 0 {
        let mut io = Io::default();
        let ports = InfinitePorts::pack(&mut io, None);
        build
            .graph
            .add_pass(Box::new(pass(InfiniteStage::Pack, io, ports, state)));
        return Ok(());
    }
    sampling::request(build)?;
    let prepare = pass(
        InfiniteStage::Prepare,
        prepare_io,
        prepare_ports,
        state.clone(),
    );
    let resolve = pass(
        InfiniteStage::Resolve,
        resolve_io,
        resolve_ports,
        state.clone(),
    );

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
    let mut io = Io::default();
    let ports = InfinitePorts::pack(&mut io, Some(&filtered));
    state.lock().unwrap().filtered = filtered;
    build
        .graph
        .add_pass(Box::new(pass(InfiniteStage::Pack, io, ports, state)));
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_infinite_shaders_validate() {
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
        for (i, entry_name) in ENTRIES.into_iter().enumerate() {
            helio_core::shader::verify_entry_layout(
                &text,
                entry_name,
                &[(0, &layout_entries(i))],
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
