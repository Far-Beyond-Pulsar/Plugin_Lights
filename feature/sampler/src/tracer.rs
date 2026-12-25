//! The lights' tracer: rays that meet the lights' own surfaces (a rect,
//! disk, sphere or tube light's shape, a sun's disc), so a BSDF-sampled ray
//! can find a light and multiple importance sampling can weigh it against
//! the light's sample (`light_rays.wgsl`).
//!
//! - **Which rays**: nearest-hit streams whose consumer counts what they
//!   meet once (`Stream::meeting_lights`: it weighs it against its light
//!   samples, or takes no light sample covering these lights). A stream of
//!   a consumer whose receiver takes the lights as direct light by other
//!   means (GI's rays, whose pixels the deferred lighting lights) adds no
//!   pass. No occlusion rays: lights cast no shadow.
//! - **How**: the frame's light tree is the candidates' structure: a ray
//!   walks the nodes whose box it crosses, nearest first, and meets each
//!   leaf that is a light with an extent analytically, on a side that emits
//!   toward the ray's origin; a ray that met nothing goes toward a sun's
//!   disc at its whole length. Point and spot lights without a radius are
//!   leaves it never meets.
//! - **When**: a member only while the frame has a light a ray can meet (a
//!   shaped light or a sun with a disc: the lights' records count them, read
//!   back without waiting), so a frame of point and spot lights runs none of
//!   it.
//! - **Densities**: the sampler's answer to `light_samples::pdf` for the hits
//!   it owns: the tree's probability of the light at the question's point
//!   times the light's density of the direction (`light_shape_pdf`).
//!
//! Cost: a ray walks the tree's nodes its line crosses (what a BVH walk
//! costs over the lights' boxes) and meets the shaped lights among them; one
//! dispatch a stream, one for its surfaces, one a density batch.

use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::Arc;

use bytemuck::{Pod, Zeroable};
use helio_core::{PassContext, PrepareContext, RenderPass, Result as HelioResult};
use helio_feature_api::NodeBuild;
use helio_frame_api::lighting::sky::{SKY_FRAME, SKY_FRAME_BYTES};
use helio_frame_api::lighting::sun_transmittance::{self, SunTransmittance};
use helio_frame_api::rays::light_samples::{
    self, LightPdfBatch, SamplerId, LIGHT_TREE_INFO, LIGHT_TREE_LEAVES, LIGHT_TREE_NODES,
};
use helio_frame_api::rays::stream::{self, RayClass, Stream, Tracer, TracerId};
use helio_light_api::{IesProfiles, LIGHT_LIST};
use pulsar_scenedb::gpu::BufferKey;

use crate::{entry, storage, uniform};

/// The lights' tracer's name (`stream::id_of`).
pub const TRACER: &str = "lights";

/// The lights a ray can meet this frame (shaped lights and suns with a
/// disc), as the lights' records last counted them: one a graph, shared by
/// the records pass that counts and the tracer's passes that ask.
#[derive(Clone, Default)]
pub struct Hittable(pub Arc<AtomicU32>);

impl Hittable {
    pub fn count(&self) -> u32 {
        self.0.load(Ordering::Relaxed)
    }
}

/// The graph's [`Hittable`].
pub fn hittable(env: &mut helio_feature_api::BuildEnv<'_>) -> Hittable {
    env.shared(Hittable::default).clone()
}

/// What the tracer's shader is built with.
const SNIPPETS: [helio_core::shader::ShaderSnippet; 12] = [
    helio_light_api::LIGHT_LIST_SNIPPET,
    helio_light_api::LIGHT_INCIDENCE_SNIPPET,
    helio_light_api::LIGHT_SHAPES_SNIPPET,
    helio_frame_api::lighting::sky::SKY_SNIPPET,
    stream::SNIPPET,
    stream::SURFACE_SNIPPET,
    helio_frame_api::gbuffer::SURFACE_SNIPPET,
    helio_frame_api::sampling::HASH_SNIPPET,
    light_samples::SNIPPET,
    light_samples::RECORDS_SNIPPET,
    light_samples::TREE_SNIPPET,
    sun_transmittance::SNIPPET,
];

/// The lights' tracer, as [`crate::LightSamplerFeature`] registers it.
pub fn tracer() -> Tracer {
    Tracer {
        name: TRACER,
        supported: Arc::new(|_| true),
        trace: Arc::new(|build, stream, id| {
            if stream.class != RayClass::Nearest || !stream.meets_lights {
                return Ok(());
            }
            add(build, Mode::Trace(*stream), id)
        }),
        surface: Arc::new(|build, stream, id| {
            if stream.class != RayClass::Nearest || !stream.meets_lights {
                return Ok(());
            }
            add(build, Mode::Surface(*stream), id)
        }),
    }
}

/// The sampler's density answers for `batch` (its `pdf`): `false` when the
/// batch's stream cannot meet a light.
pub fn build_pdf(
    build: &mut NodeBuild<'_, '_>,
    batch: &LightPdfBatch,
    _sampler: SamplerId,
) -> Result<bool, String> {
    if !batch.stream.meets_lights {
        return Ok(false);
    }
    let Some(id) = stream::id_of(build.env, TRACER) else {
        return Ok(false);
    };
    add(build, Mode::Density(*batch), id)?;
    Ok(true)
}

fn add(build: &mut NodeBuild<'_, '_>, mode: Mode, tracer: TracerId) -> Result<(), String> {
    if !light_samples::tree(build)? {
        return Ok(());
    }
    let Some(sampler) = light_samples::id_of(build.env, crate::SAMPLER) else {
        return Ok(());
    };
    let hittable = hittable(build.env);
    // Rays that cross the media find what those take of the sun themselves.
    let crosses = mode.stream().media;
    let sun = sun_transmittance::current(build.env).filter(|_| !crosses);
    let ies = build
        .env
        .setting::<IesProfiles>()
        .map(|profiles| profiles.0.clone());
    let (device, queue) = (build.env.device.clone(), build.env.queue.clone());
    let pipelines = build
        .env
        .shared(|| SharedPipelines(None))
        .0
        .get_or_insert_with(|| Arc::new(Pipelines::new(&device)))
        .clone();
    build.graph.add_pass(Box::new(LightRayPass::new(
        &device, &queue, pipelines, mode, tracer, sampler, hittable, sun, ies,
    )));
    Ok(())
}

/// `Params` (`light_rays.wgsl`).
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Params {
    eye: [f32; 4],
    info: [u32; 4],
}

/// What a pass of the tracer does.
#[derive(Clone, Copy)]
enum Mode {
    Trace(Stream),
    Surface(Stream),
    Density(LightPdfBatch),
}

impl Mode {
    fn stream(&self) -> &Stream {
        match self {
            Mode::Trace(s) | Mode::Surface(s) => s,
            Mode::Density(b) => &b.stream,
        }
    }
}

struct SharedPipelines(Option<Arc<Pipelines>>);

/// The tracer's layout and its three kernels (one set a graph).
struct Pipelines {
    layout: wgpu::BindGroupLayout,
    nearest: helio_core::shader::DeferredCompute,
    surface: helio_core::shader::DeferredCompute,
    density: helio_core::shader::DeferredCompute,
    /// Bindings for what a kernel does not read (three: one bound read-only,
    /// two read-write, never the same buffer twice in a dispatch).
    unused: [wgpu::Buffer; 3],
}

impl Pipelines {
    fn layout_entries() -> Vec<wgpu::BindGroupLayoutEntry> {
        let texture = |binding, sample_type, view_dimension| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Texture {
                sample_type,
                view_dimension,
                multisampled: false,
            },
            count: None,
        };
        vec![
            uniform(0, std::mem::size_of::<Params>() as u64),
            storage(1, true),
            storage(2, true),
            storage(3, true),
            storage(4, false),
            storage(5, false),
            storage(6, true),
            storage(7, true),
            storage(8, true),
            storage(9, true),
            storage(10, false),
            uniform(11, SKY_FRAME_BYTES),
            texture(
                12,
                wgpu::TextureSampleType::Float { filterable: true },
                wgpu::TextureViewDimension::D2Array,
            ),
            wgpu::BindGroupLayoutEntry {
                binding: 13,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                count: None,
            },
            texture(
                14,
                wgpu::TextureSampleType::Float { filterable: false },
                wgpu::TextureViewDimension::D2,
            ),
            uniform(15, sun_transmittance::FRAME_BYTES),
            storage(16, false),
        ]
    }

    fn new(device: &wgpu::Device) -> Self {
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("Light rays"),
            entries: &Self::layout_entries(),
        });
        let module = helio_core::shader::module_with(
            device,
            "Light rays",
            helio_core::include_wgsl!("../shaders/light_rays.wgsl"),
            &SNIPPETS,
        );
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("Light rays"),
            bind_group_layouts: &[Some(&layout)],
            immediate_size: 0,
        });
        let make = |entry: &str| {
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
        };
        Self {
            nearest: make("light_rays_nearest"),
            surface: make("light_rays_surface"),
            density: make("light_rays_density"),
            unused: std::array::from_fn(|_| {
                device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("Light rays unused"),
                    size: 64,
                    usage: wgpu::BufferUsages::STORAGE,
                    mapped_at_creation: false,
                })
            }),
            layout,
        }
    }
}

/// One pass of the lights' tracer: a stream's trace, its surfaces, or a
/// density batch about its hits.
pub struct LightRayPass {
    mode: Mode,
    tracer: TracerId,
    sampler: SamplerId,
    hittable: Hittable,
    pipelines: Arc<Pipelines>,
    params: wgpu::Buffer,
    sun: Option<SunTransmittance>,
    no_sun: (wgpu::TextureView, wgpu::Buffer),
    no_sky: wgpu::Buffer,
    ies: wgpu::TextureView,
    ies_sampler: wgpu::Sampler,
    cache: helio_core::gpu_cache::GpuCache,
    name: &'static str,
    reads: &'static [&'static str],
    writes: &'static [&'static str],
}

impl LightRayPass {
    #[allow(clippy::too_many_arguments)]
    fn new(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        pipelines: Arc<Pipelines>,
        mode: Mode,
        tracer: TracerId,
        sampler: SamplerId,
        hittable: Hittable,
        sun: Option<SunTransmittance>,
        ies: Option<wgpu::TextureView>,
    ) -> Self {
        let stream = *mode.stream();
        let tree = [LIGHT_TREE_NODES, LIGHT_TREE_LEAVES, LIGHT_TREE_INFO];
        let mut reads: Vec<&'static str> = vec![stream.header, stream.rays, SKY_FRAME];
        reads.extend(tree);
        if let Some(sun) = sun {
            reads.extend([sun.map, sun.frame]);
        }
        let (name, writes) = match mode {
            Mode::Trace(s) => (format!("LightRays {}", s.name), vec![s.hits]),
            Mode::Surface(s) => {
                reads.push(s.hits);
                (
                    format!("LightRaySurfaces {}", s.name),
                    s.surfaces.into_iter().collect(),
                )
            }
            Mode::Density(b) => {
                reads.extend([b.stream.hits, b.header, b.queries]);
                (
                    format!("LightRayDensities {}", b.name),
                    vec![b.densities, b.radiances],
                )
            }
        };
        Self {
            mode,
            tracer,
            sampler,
            hittable,
            pipelines,
            params: device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("Light rays params"),
                size: std::mem::size_of::<Params>() as u64,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }),
            sun,
            no_sun: sun_transmittance::stand_in(device),
            no_sky: device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("Light rays no sky"),
                size: SKY_FRAME_BYTES,
                usage: wgpu::BufferUsages::UNIFORM,
                mapped_at_creation: false,
            }),
            ies: ies.unwrap_or_else(|| helio_light_api::ies_stand_in(device, queue)),
            ies_sampler: helio_light_api::ies_sampler(device),
            cache: helio_core::gpu_cache::GpuCache::new(),
            name: helio_frame_api::static_name(&name),
            reads: helio_frame_api::static_names(&reads),
            writes: helio_frame_api::static_names(&writes),
        }
    }
}

impl RenderPass for LightRayPass {
    fn name(&self) -> &'static str {
        self.name
    }

    fn reads(&self) -> &'static [&'static str] {
        self.reads
    }

    fn writes(&self) -> &'static [&'static str] {
        self.writes
    }

    fn scene_buffers(&self) -> &'static [&'static str] {
        &[LIGHT_LIST]
    }

    /// Only while the frame has a light a ray can meet.
    fn is_member(&mut self, _scene: &mut helio_core::graph::SceneContent<'_>) -> bool {
        self.hittable.count() > 0
    }

    fn prepare(&mut self, ctx: &PrepareContext) -> HelioResult<()> {
        let eye = &ctx.camera_data.position_near;
        let params = Params {
            eye: [eye[0], eye[1], eye[2], 0.0],
            info: [self.tracer.0, self.sampler.0, 0, 0],
        };
        helio_core::upload::write_buffer(ctx.queue, &self.params, 0, bytemuck::bytes_of(&params));
        Ok(())
    }

    fn execute(&mut self, ctx: &mut PassContext) -> HelioResult<()> {
        self.cache.end_frame();
        let binding = |name: &str| ctx.registry.buffer_binding(name);
        let stream = *self.mode.stream();
        let (Some(lights), Some(rays), Some(hits), Some(nodes), Some(leaves), Some(info)) = (
            ctx.scene_buffers
                .get(BufferKey::of(LIGHT_LIST))
                .map(|handle| handle.buffer.clone()),
            binding(stream.rays),
            binding(stream.hits),
            binding(LIGHT_TREE_NODES),
            binding(LIGHT_TREE_LEAVES),
            binding(LIGHT_TREE_INFO),
        ) else {
            return Ok(());
        };
        let [unused_read, unused_write_0, unused_write_1] = &self.pipelines.unused;
        let (header, surfaces, queries, densities, radiances, pipeline) = match self.mode {
            Mode::Trace(s) | Mode::Surface(s) => {
                let (Some(header), Some(surfaces)) =
                    (binding(s.header), s.surfaces.and_then(binding))
                else {
                    return Ok(());
                };
                let pipeline = if matches!(self.mode, Mode::Trace(_)) {
                    &self.pipelines.nearest
                } else {
                    &self.pipelines.surface
                };
                (
                    header,
                    surfaces,
                    unused_read,
                    unused_write_0,
                    unused_write_1,
                    pipeline,
                )
            }
            Mode::Density(b) => {
                let (Some(header), Some(queries), Some(densities), Some(radiances)) = (
                    binding(b.header),
                    binding(b.queries),
                    binding(b.densities),
                    binding(b.radiances),
                ) else {
                    return Ok(());
                };
                (
                    header,
                    unused_write_0,
                    queries,
                    densities,
                    radiances,
                    &self.pipelines.density,
                )
            }
        };
        let sky = ctx
            .registry
            .get::<&wgpu::Buffer>(helio_core::ResourceKey::new(SKY_FRAME))
            .unwrap_or(&self.no_sky);
        let (sun_map, sun_frame) = self
            .sun
            .and_then(|sun| {
                ctx.registry
                    .texture_binding(sun.map)
                    .zip(binding(sun.frame))
            })
            .unwrap_or((&self.no_sun.0, &self.no_sun.1));
        let group = self.cache.bind_group(
            ctx.device,
            &wgpu::BindGroupDescriptor {
                label: Some("Light rays"),
                layout: &self.pipelines.layout,
                entries: &[
                    entry(0, &self.params),
                    entry(1, &lights),
                    entry(2, header),
                    entry(3, rays),
                    entry(4, hits),
                    entry(5, surfaces),
                    entry(6, nodes),
                    entry(7, leaves),
                    entry(8, info),
                    entry(9, queries),
                    entry(10, densities),
                    entry(11, sky),
                    wgpu::BindGroupEntry {
                        binding: 12,
                        resource: wgpu::BindingResource::TextureView(&self.ies),
                    },
                    wgpu::BindGroupEntry {
                        binding: 13,
                        resource: wgpu::BindingResource::Sampler(&self.ies_sampler),
                    },
                    wgpu::BindGroupEntry {
                        binding: 14,
                        resource: wgpu::BindingResource::TextureView(sun_map),
                    },
                    entry(15, sun_frame),
                    entry(16, radiances),
                ],
            },
        );
        let header = header.clone();
        let mut cmds = ctx.graphics_cmds();
        let mut pass = cmds.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some(self.name),
            timestamp_writes: None,
        });
        pass.set_bind_group(0, Some(&group), &[]);
        pass.set_pipeline(pipeline);
        pass.dispatch_workgroups_indirect(&header, 0);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The tracer's shader validates as its passes compose it, and its
    /// params are the Rust's.
    #[test]
    fn the_shader_validates() {
        let source = include_str!("../shaders/light_rays.wgsl");
        let text = helio_core::shader::resolve_with(source, &SNIPPETS);
        let module = wgpu::naga::front::wgsl::parse_str(&text)
            .unwrap_or_else(|e| panic!("{}", e.emit_to_string(&text)));
        wgpu::naga::valid::Validator::new(
            wgpu::naga::valid::ValidationFlags::all(),
            wgpu::naga::valid::Capabilities::all(),
        )
        .validate(&module)
        .unwrap_or_else(|e| panic!("{}", e.emit_to_string(&text)));
        let entries = Pipelines::layout_entries();
        for entry in [
            "light_rays_nearest",
            "light_rays_surface",
            "light_rays_density",
        ] {
            assert!(
                module.entry_points.iter().any(|e| e.name == entry),
                "{entry}"
            );
            helio_core::shader::reflection::verify_entry_layout(&text, entry, &[(0, &entries)])
                .unwrap_or_else(|e| panic!("{e}"));
        }
        assert_eq!(std::mem::size_of::<Params>(), 32);
    }
}
