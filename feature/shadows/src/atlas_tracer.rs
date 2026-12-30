//! Shadow-atlas occlusion tracer (`lights` plugin): on the no-ray-query tier,
//! and with the sun in shadow maps (`SunMode::Maps`) on any.
//!
//! Registered via `RegisterRayTracer::occlusion_tracer` with
//! [`supported`]. Without ray queries it answers every `RayClass::Occlusion`
//! stream (ReSTIR DI visibility, infinite-light visibility, GI hit occlusion)
//! against the lights plugin's shadow atlases; with them, only the streams that
//! ask for the maps (`Stream::from_shadow_maps`), which the meshes' tracer
//! leaves alone. Both tiers converge through the same ray-stream architecture.

use std::sync::Arc;

use bytemuck::{Pod, Zeroable};
use helio_core::graph::ports::{Buffer, Io, Opt, Port, PortDecl, Texture, Value};
use helio_core::{
    Demands, PassContext, PortReads, PrepareContext, RenderPass, Result as HelioResult,
};
use helio_frame_api::rays::light_samples;
use helio_frame_api::rays::stream::{RayClass, StreamPorts, Tracer, TracerId};
use helio_light_api::{
    sun_occlusion_stand_in, sun_reads_shadow_maps, SunPageResources, SunPagesSlot,
    LIGHT_LIST_SNIPPET, SCENE_LIGHTS, SHADOW_ATLAS, SHADOW_ATLAS_SNIPPET, SHADOW_LOOKUP_SNIPPET,
    SHADOW_MATRICES, SHADOW_TRANSMITTANCE, STATIC_SHADOW_ATLAS, SUN_OCCLUSION_REQUESTS_SNIPPET,
    SUN_OCCLUSION_SNIPPET, SUN_SHADOW_MAPS,
};

pub const TRACER: &str = "lights_atlas_occlusion";

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct AtlasOcclusionParams {
    lights_sampler_id: u32,
    _pad: [u32; 3],
}

struct SharedPipeline {
    pipeline: helio_core::shader::DeferredCompute,
    layout: wgpu::BindGroupLayout,
    no_atlas: wgpu::TextureView,
    no_transmittance: wgpu::TextureView,
    no_matrices: wgpu::Buffer,
    no_lights: wgpu::Buffer,
    /// Without the sun's mesh pages: maps, table, frame and requests that
    /// hold and ask for nothing.
    no_pages: (wgpu::TextureView, wgpu::Buffer, wgpu::Buffer),
    no_requests: wgpu::Buffer,
}

impl SharedPipeline {
    fn layout_entries() -> Vec<wgpu::BindGroupLayoutEntry> {
        let ro_buf = |binding: u32| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Storage { read_only: true },
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        };
        let rw_buf = |binding: u32| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Storage { read_only: false },
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        };
        let tex = |binding: u32, sample_type: wgpu::TextureSampleType| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Texture {
                sample_type,
                view_dimension: wgpu::TextureViewDimension::D2Array,
                multisampled: false,
            },
            count: None,
        };
        vec![
            ro_buf(0),
            ro_buf(1),
            rw_buf(2),
            ro_buf(3),
            ro_buf(4),
            tex(5, wgpu::TextureSampleType::Depth),
            tex(6, wgpu::TextureSampleType::Depth),
            tex(7, wgpu::TextureSampleType::Float { filterable: true }),
            ro_buf(8),
            wgpu::BindGroupLayoutEntry {
                binding: 9,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            },
            // The sun's mesh pages: frame, maps, table, requests.
            wgpu::BindGroupLayoutEntry {
                binding: 10,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 11,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Texture {
                    sample_type: wgpu::TextureSampleType::Float { filterable: false },
                    view_dimension: wgpu::TextureViewDimension::D2,
                    multisampled: false,
                },
                count: None,
            },
            ro_buf(12),
            rw_buf(13),
        ]
    }

    fn new(device: &wgpu::Device) -> Self {
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("AtlasOcclusion BGL"),
            entries: &Self::layout_entries(),
        });
        let shader = helio_core::shader::module_with(
            device,
            "AtlasOcclusion",
            helio_core::include_wgsl!("../shaders/atlas_occlusion.wgsl"),
            &[
                helio_frame_api::rays::stream::SNIPPET,
                LIGHT_LIST_SNIPPET,
                SHADOW_ATLAS_SNIPPET,
                SHADOW_LOOKUP_SNIPPET,
                SUN_OCCLUSION_SNIPPET,
                SUN_OCCLUSION_REQUESTS_SNIPPET,
            ],
        );
        let pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("AtlasOcclusion PL"),
            bind_group_layouts: &[Some(&layout)],
            immediate_size: 0,
        });
        let pipeline = helio_core::shader::create_compute_pipeline_deferred(
            device,
            wgpu::ComputePipelineDescriptor {
                label: Some("AtlasOcclusion Pipeline"),
                layout: Some(&pl),
                module: &shader,
                entry_point: Some("atlas_occlusion"),
                compilation_options: Default::default(),
                cache: None,
            },
        );
        let empty_tex = |format: wgpu::TextureFormat, label: &str| {
            device
                .create_texture(&wgpu::TextureDescriptor {
                    label: Some(label),
                    size: wgpu::Extent3d {
                        width: 1,
                        height: 1,
                        depth_or_array_layers: 1,
                    },
                    mip_level_count: 1,
                    sample_count: 1,
                    dimension: wgpu::TextureDimension::D2,
                    format,
                    usage: wgpu::TextureUsages::TEXTURE_BINDING,
                    view_formats: &[],
                    texture_binding_view_dimension: None,
                })
                .create_view(&wgpu::TextureViewDescriptor {
                    dimension: Some(wgpu::TextureViewDimension::D2Array),
                    ..Default::default()
                })
        };
        let no_matrices = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("AtlasOcclusion no matrices"),
            size: std::mem::size_of::<helio_light_api::GpuShadowMatrix>() as u64,
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });
        let no_lights = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("AtlasOcclusion no lights"),
            size: helio_light_api::GPU_LIGHT_BYTES as u64,
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });
        Self {
            pipeline,
            layout,
            no_atlas: empty_tex(wgpu::TextureFormat::Depth32Float, "AtlasOcclusion no atlas"),
            no_transmittance: empty_tex(
                wgpu::TextureFormat::Rgba16Float,
                "AtlasOcclusion no transmittance",
            ),
            no_matrices,
            no_lights,
            no_pages: sun_occlusion_stand_in(device),
            // A header and one word of the bitmap, never written: the zeroed
            // frame has no epoch.
            no_requests: device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("AtlasOcclusion no sun requests"),
                size: 256,
                usage: wgpu::BufferUsages::STORAGE,
                mapped_at_creation: false,
            }),
        }
    }
}

struct SharedSlot(Option<Arc<SharedPipeline>>);

type AtlasBindKey = (
    wgpu::Buffer,
    wgpu::Buffer,
    wgpu::Buffer,
    wgpu::Buffer,
    wgpu::Buffer,
    wgpu::Buffer,
    wgpu::TextureView,
    wgpu::TextureView,
    wgpu::TextureView,
    wgpu::TextureView,
    wgpu::Buffer,
);

/// The tracer's pins beside its stream's.
#[derive(Clone, Copy)]
struct AtlasPorts {
    lights: Port<Buffer>,
    atlas: Opt<Texture>,
    static_atlas: Opt<Texture>,
    transmittance: Opt<Texture>,
    matrices: Opt<Buffer>,
    sun_maps: Port<Value<()>>,
}

struct AtlasOcclusionPass {
    name: &'static str,
    decls: Vec<PortDecl>,
    stream: StreamPorts,
    io: AtlasPorts,
    shared: Arc<SharedPipeline>,
    params_buf: wgpu::Buffer,
    lights_sampler_id: u32,
    sun_pages: SunPagesSlot,
    bind_group: Option<wgpu::BindGroup>,
    bind_key: Option<AtlasBindKey>,
}

impl RenderPass for AtlasOcclusionPass {
    fn name(&self) -> &'static str {
        self.name
    }

    fn ports(&self) -> &[PortDecl] {
        &self.decls
    }

    fn prepare(&mut self, ctx: &PrepareContext) -> HelioResult<()> {
        let params = AtlasOcclusionParams {
            lights_sampler_id: self.lights_sampler_id,
            _pad: [0; 3],
        };
        ctx.write_buffer(&self.params_buf, 0, bytemuck::bytes_of(&params));
        Ok(())
    }

    fn declare_frame_demands(&mut self, _ctx: &PrepareContext, demands: &mut Demands<'_>) {
        // The atlas occlusion tracer answers infinite-light visibility rays
        // against the shadow atlas, so the primary sun's cascades must stay
        // resident whenever this tracer runs.
        demands.demand(self.io.sun_maps);
    }

    fn execute(&mut self, ctx: &mut PassContext) -> HelioResult<()> {
        let header = ctx.buffer(self.stream.header);
        let rays = ctx.buffer(self.stream.rays);
        let hits = ctx.buffer(self.stream.hits);
        let Some(matrices) = ctx.try_buffer(self.io.matrices) else {
            return Ok(());
        };
        let lights = ctx
            .rows(self.io.lights)
            .map_or_else(|| self.shared.no_lights.clone(), |h| h.buffer);
        let dyn_atlas = ctx
            .try_view(self.io.atlas)
            .unwrap_or_else(|| self.shared.no_atlas.clone());
        let sta_atlas = ctx
            .try_view(self.io.static_atlas)
            .unwrap_or_else(|| self.shared.no_atlas.clone());
        let trans = ctx
            .try_view(self.io.transmittance)
            .unwrap_or_else(|| self.shared.no_transmittance.clone());

        // The sun's mesh pages, where the meshes fill them.
        let pages: Option<SunPageResources> = self
            .sun_pages
            .resources()
            .filter(|pages| pages.mesh_atlas().is_some());
        let (page_frame, page_maps, page_table, page_requests) = match &pages {
            Some(p) => (
                p.frame_buffer().clone(),
                p.mesh_atlas()
                    .map_or_else(|| self.shared.no_pages.0.clone(), |(_, view)| view.clone()),
                p.pages_buffer().clone(),
                p.requests_buffer().clone(),
            ),
            None => (
                self.shared.no_pages.2.clone(),
                self.shared.no_pages.0.clone(),
                self.shared.no_pages.1.clone(),
                self.shared.no_requests.clone(),
            ),
        };

        let key = (
            header.clone(),
            rays.clone(),
            hits.clone(),
            lights.clone(),
            matrices.clone(),
            ctx.camera.clone(),
            dyn_atlas.clone(),
            sta_atlas.clone(),
            trans.clone(),
            page_maps.clone(),
            page_frame.clone(),
        );
        if self.bind_key.as_ref() != Some(&key) {
            self.bind_group = Some(ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some(self.name),
                layout: &self.shared.layout,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: header.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: rays.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: hits.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: lights.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 4,
                        resource: matrices.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 5,
                        resource: wgpu::BindingResource::TextureView(&dyn_atlas),
                    },
                    wgpu::BindGroupEntry {
                        binding: 6,
                        resource: wgpu::BindingResource::TextureView(&sta_atlas),
                    },
                    wgpu::BindGroupEntry {
                        binding: 7,
                        resource: wgpu::BindingResource::TextureView(&trans),
                    },
                    wgpu::BindGroupEntry {
                        binding: 8,
                        resource: ctx.camera.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 9,
                        resource: self.params_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 10,
                        resource: page_frame.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 11,
                        resource: wgpu::BindingResource::TextureView(&page_maps),
                    },
                    wgpu::BindGroupEntry {
                        binding: 12,
                        resource: page_table.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 13,
                        resource: page_requests.as_entire_binding(),
                    },
                ],
            }));
            self.bind_key = Some(key);
        }

        let mut cmds = ctx.graphics_cmds();
        ctx.begin_gpu_scope(&mut cmds, self.name);
        {
            let mut pass = cmds.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some(self.name),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.shared.pipeline);
            pass.set_bind_group(0, self.bind_group.as_ref().unwrap(), &[]);
            pass.dispatch_workgroups_indirect(&header, 0);
        }
        ctx.end_gpu_scope(&mut cmds, self.name);
        let _ = &self.shared.no_matrices;
        Ok(())
    }
}

/// Whether the atlas answers any stream of this graph: the device has no ray
/// queries, or the sun is set to its shadow maps.
fn supported(env: &helio_feature_api::BuildEnv<'_>) -> bool {
    sun_reads_shadow_maps(env)
}

/// The shadow-atlas occlusion tracer registered by `ShadowViewsFeature`.
pub fn tracer() -> Tracer {
    Tracer {
        name: TRACER,
        supported: Arc::new(|env| supported(env)),
        trace: Arc::new(|build, stream, _id: TracerId| {
            if stream.class != RayClass::Occlusion
                || (!stream.shadow_maps && helio_feature_api::ray_queries_supported(build.env))
            {
                return Ok(());
            }
            let device = build.env.device.clone();
            let shared = build
                .env
                .shared(|| SharedSlot(None))
                .0
                .get_or_insert_with(|| Arc::new(SharedPipeline::new(&device)))
                .clone();
            let lights_sampler_id = light_samples::id_of(build.env, "lights").map_or(1, |s| s.0);
            let params_buf = build.env.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("AtlasOcclusion params"),
                size: std::mem::size_of::<AtlasOcclusionParams>() as u64,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            let name = helio_frame_api::static_name(&format!("AtlasOcclusion {}", stream.name));
            let mut io = Io::default();
            let stream_ports = stream.declare_tracer(&mut io);
            let ports = AtlasPorts {
                lights: io.scene(SCENE_LIGHTS),
                atlas: io.maybe("shadow_atlas", SHADOW_ATLAS),
                static_atlas: io.maybe("static_shadow_atlas", STATIC_SHADOW_ATLAS),
                transmittance: io.maybe("shadow_transmittance", SHADOW_TRANSMITTANCE),
                matrices: io.maybe("shadow_matrices", SHADOW_MATRICES),
                sun_maps: io.optional("sun_shadow_maps", SUN_SHADOW_MAPS),
            };
            build.graph.add_pass(Box::new(AtlasOcclusionPass {
                name,
                decls: io.into_ports(),
                stream: stream_ports,
                io: ports,
                shared,
                params_buf,
                lights_sampler_id,
                sun_pages: build.env.shared(SunPagesSlot::default).clone(),
                bind_group: None,
                bind_key: None,
            }));
            Ok(())
        }),
        surface: Arc::new(|_, _, _| Ok(())),
        way: helio_frame_api::rays::stream::no_way(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn atlas_occlusion_shader_validates() {
        let source = helio_core::shader::resolve_with(
            include_str!("../shaders/atlas_occlusion.wgsl"),
            &[
                helio_frame_api::rays::stream::SNIPPET,
                LIGHT_LIST_SNIPPET,
                SHADOW_ATLAS_SNIPPET,
                SHADOW_LOOKUP_SNIPPET,
                SUN_OCCLUSION_SNIPPET,
                SUN_OCCLUSION_REQUESTS_SNIPPET,
            ],
        );
        let module = naga::front::wgsl::parse_str(&source)
            .unwrap_or_else(|e| panic!("{}", e.emit_to_string(&source)));
        naga::valid::Validator::new(
            naga::valid::ValidationFlags::all(),
            naga::valid::Capabilities::all(),
        )
        .validate(&module)
        .unwrap_or_else(|e| panic!("{e:?}"));
        let entries = SharedPipeline::layout_entries();
        helio_core::shader::reflection::verify_entry_layout(
            &source,
            "atlas_occlusion",
            &[(0, &entries)],
        )
        .unwrap_or_else(|e| panic!("{e}"));
    }
}
