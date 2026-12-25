//! The lights' sampler: the lights' answer to the frame's light contract
//! (`helio_frame_api::rays::light_samples`). The frame's light tree chooses
//! which light a point samples, over every kind's lights; the lights publish
//! theirs to it and evaluate what it chose.
//!
//! - **Records** ([`LightRecordsPass`], once a graph): one record a
//!   light-list row at its row (a light's stable id is its row: the light
//!   instance's, kept while the light lives), frame space: the box of its
//!   shape, its axial intensity's luminance as power, its range from the
//!   centre, its emission cones (a point, sphere or tube light every way; a
//!   spot within its outer cone; a rect or disk over the hemisphere of its
//!   face, both faces when two-sided; a directional light infinite, from its
//!   disc), its coordinate space. Written on frames the light list or the
//!   frame's origin changed, each row compared with the record it replaces
//!   (shifted by the origin move), the changed rows listed for the tree
//!   (which judges whether a change is a refit or a build). Frames nothing
//!   changed it records nothing.
//! - **Evaluation** (`LightsBinder` via `//!use frame_light_evaluate`, called
//!   inline by consumer kernels and by `LightSamplePass`): for every
//!   query whose chosen record is a light's, a point on that light drawn by
//!   the lights' one evaluation of a sampled light (`light_sample_evaluate`,
//!   `//!use light_shapes`: a delta light's `light_incidence`, the one
//!   falloff, cone, IES profile, light function and the air a sun crosses; a
//!   rect, disk, sphere or tube light, or a sun's disc, over its shape),
//!   over the tree's probability of the choice. A delta light's sample has
//!   density 0; a shaped light's, the solid-angle density of its direction
//!   times the choice's probability.
//! - **Densities** ([`tracer`]): the lights' tracer answers the rays of
//!   streams that meet lights (a rect light's face, a sun's disc), and the
//!   sampler answers density questions about those hits: the tree's
//!   probability of the light times its density of the direction.
//!
//! **What scales with what.** Records: one dispatch over the light list's
//! rows on a frame it changed (the light join's own cadence), nothing
//! otherwise; the tree's refit then costs the rows that changed. Evaluation:
//! inline `lights_draw` / `lights_at` / `lights_density` inside consumer
//! kernels and `LightSamplePass` batches, one light a query. Nothing a
//! frame scans every light for every point.

pub mod tracer;

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

use bytemuck::{Pod, Zeroable};
use helio_core::gpu_cache::{PooledBuffer, ReadbackPool};
use helio_core::{PassContext, PrepareContext, RenderPass, Result as HelioResult};
use helio_feature_api::{Feature, FeatureRegistrar, NodeBuild};
use helio_frame_api::lighting::sky::{SKY_FRAME, SKY_FRAME_BYTES, SKY_SNIPPET};
use helio_frame_api::lighting::sun_transmittance::{self, SunTransmittance};
use helio_frame_api::rays::light_samples::{
    self, LightRecord, LightRecords, LightSampler, RecordsFrame, RegisterLightSampler,
    SamplerBinding, SamplerEvaluation, SamplerId, CHANGES_HEADER_WORDS,
};
use helio_frame_api::rays::stream::{self, RegisterRayTracer};
use helio_light_api::{DirectSettings, IesProfiles, LIGHTS_TO_SAMPLE, LIGHT_LIST, SCENE_LIGHTS};
use pulsar_scenedb::gpu::BufferKey;

/// The snippets the sampler's shaders are built with.
pub const SNIPPETS: [helio_core::shader::ShaderSnippet; 9] = [
    helio_frame_api::sampling::HASH_SNIPPET,
    helio_light_api::LIGHT_LIST_SNIPPET,
    helio_light_api::LIGHT_INCIDENCE_SNIPPET,
    helio_light_api::LIGHT_SHAPES_SNIPPET,
    SKY_SNIPPET,
    stream::SNIPPET,
    light_samples::SNIPPET,
    light_samples::RECORDS_SNIPPET,
    sun_transmittance::SNIPPET,
];

/// `Params` (`sampler_records.wgsl`).
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct RecordsParams {
    rows: u32,
    sampler: u32,
    moved: u32,
    direct_budget: u32,
    delta: [f32; 4],
}

const EVAL_SNIPPETS: [helio_core::shader::ShaderSnippet; 5] = [
    helio_light_api::LIGHT_LIST_SNIPPET,
    helio_light_api::LIGHT_INCIDENCE_SNIPPET,
    helio_light_api::LIGHT_SHAPES_SNIPPET,
    SKY_SNIPPET,
    sun_transmittance::SNIPPET,
];

const EVAL_BINDINGS: [SamplerBinding; 6] = [
    SamplerBinding {
        name: "lights",
        wgsl: "var<storage, read> lights: array<GpuLight>",
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Storage { read_only: true },
            has_dynamic_offset: false,
            min_binding_size: None,
        },
    },
    SamplerBinding {
        name: "sky_frame",
        wgsl: "var<uniform> sky_frame: SkyFrame",
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Uniform,
            has_dynamic_offset: false,
            min_binding_size: None,
        },
    },
    SamplerBinding {
        name: "ies_textures",
        wgsl: "var ies_textures: texture_2d_array<f32>",
        ty: wgpu::BindingType::Texture {
            sample_type: wgpu::TextureSampleType::Float { filterable: true },
            view_dimension: wgpu::TextureViewDimension::D2Array,
            multisampled: false,
        },
    },
    SamplerBinding {
        name: "ies_sampler",
        wgsl: "var ies_sampler: sampler",
        ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
    },
    SamplerBinding {
        name: "sun_transmittance_map",
        wgsl: "var sun_transmittance_map: texture_2d<f32>",
        ty: wgpu::BindingType::Texture {
            sample_type: wgpu::TextureSampleType::Float { filterable: false },
            view_dimension: wgpu::TextureViewDimension::D2,
            multisampled: false,
        },
    },
    SamplerBinding {
        name: "sun_transmittance_frame",
        wgsl: "var<uniform> sun_transmittance_frame: SunTransmittanceFrame",
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Uniform,
            has_dynamic_offset: false,
            min_binding_size: None,
        },
    },
];

struct LightsBinder {
    sun: Option<SunTransmittance>,
    no_sun: (wgpu::TextureView, wgpu::Buffer),
    no_sky: wgpu::Buffer,
    no_lights: wgpu::Buffer,
    ies: wgpu::TextureView,
    ies_sampler: wgpu::Sampler,
    optional_reads: &'static [&'static str],
}

impl light_samples::SamplerBinder for LightsBinder {
    fn optional_reads(&self) -> &[&'static str] {
        self.optional_reads
    }

    fn scene_buffers(&self) -> &[&'static str] {
        const BUFFERS: &[&str] = &[LIGHT_LIST];
        BUFFERS
    }

    fn through_media(&mut self) {
        // What the media take of the sun: the stand-in's nothing.
        self.sun = None;
    }

    fn bind<'a>(
        &'a mut self,
        ctx: &'a PassContext<'_>,
        first_binding: u32,
    ) -> Vec<wgpu::BindGroupEntry<'a>> {
        let lights = ctx
            .scene_buffers
            .get(BufferKey::of(LIGHT_LIST))
            .map(|handle| handle.buffer.as_entire_buffer_binding())
            .unwrap_or_else(|| self.no_lights.as_entire_buffer_binding());
        let sky = ctx
            .registry
            .get::<&wgpu::Buffer>(helio_core::ResourceKey::new(SKY_FRAME))
            .unwrap_or(&self.no_sky)
            .as_entire_buffer_binding();
        let (sun_map, sun_frame) = self
            .sun
            .and_then(|sun| {
                ctx.registry
                    .texture_binding(sun.map)
                    .zip(ctx.registry.buffer_binding(sun.frame))
            })
            .map(|(m, f)| (m, f.as_entire_buffer_binding()))
            .unwrap_or((&self.no_sun.0, self.no_sun.1.as_entire_buffer_binding()));
        vec![
            wgpu::BindGroupEntry {
                binding: first_binding,
                resource: wgpu::BindingResource::Buffer(lights),
            },
            wgpu::BindGroupEntry {
                binding: first_binding + 1,
                resource: wgpu::BindingResource::Buffer(sky),
            },
            wgpu::BindGroupEntry {
                binding: first_binding + 2,
                resource: wgpu::BindingResource::TextureView(&self.ies),
            },
            wgpu::BindGroupEntry {
                binding: first_binding + 3,
                resource: wgpu::BindingResource::Sampler(&self.ies_sampler),
            },
            wgpu::BindGroupEntry {
                binding: first_binding + 4,
                resource: wgpu::BindingResource::TextureView(sun_map),
            },
            wgpu::BindGroupEntry {
                binding: first_binding + 5,
                resource: wgpu::BindingResource::Buffer(sun_frame),
            },
        ]
    }
}

/// The lights' sampler's name (`light_samples::id_of`).
pub const SAMPLER: &str = "lights";

/// The lights' sampler as a feature: it registers the sampler that
/// publishes the lights to the frame's light tree and evaluates its choices,
/// and the tracer of the lights' own surfaces.
pub struct LightSamplerFeature;

impl Feature for LightSamplerFeature {
    fn id(&self) -> &'static str {
        "helio.lights.sampler"
    }

    fn register(&self, registrar: &mut FeatureRegistrar<'_>) {
        registrar.consumes(SCENE_LIGHTS);
        registrar.light_sampler(sampler());
        registrar.light_tracer(tracer::tracer());
    }
}

/// The lights' [`LightSampler`] (what [`LightSamplerFeature`] registers; a
/// test or a host without features offers it with
/// [`light_samples::offer`]).
pub fn sampler() -> LightSampler {
    // Whether the content may be narrowed to what only sampling can shade
    // (`direct.skip_without_local_lights`), as the last graph build said.
    let narrow = Arc::new(AtomicBool::new(false));
    let narrowed = narrow.clone();
    LightSampler {
        name: SAMPLER,
        supported: Arc::new(|_| true),
        records: Arc::new(
            move |build: &mut NodeBuild<'_, '_>, records: &LightRecords, id: SamplerId| {
                let met = tracer::hittable(build.env);
                let direct = build
                    .env
                    .setting::<DirectSettings>()
                    .copied()
                    .unwrap_or_default();
                let direct_budget = if direct.enabled {
                    direct.infinite_budget
                } else {
                    0
                };
                // With no budget the sun itself is a sampled candidate.
                narrowed.store(
                    direct.enabled
                        && direct.skip_without_local_lights
                        && direct.infinite_budget > 0,
                    Ordering::Relaxed,
                );
                let pass = LightRecordsPass::new(
                    build.env.device,
                    records.clone(),
                    id,
                    met,
                    direct_budget,
                );
                build.graph.add_pass(Box::new(pass));
                Ok(())
            },
        ),
        evaluation: SamplerEvaluation {
            prefix: "lights",
            source: include_str!("../shaders/sampler_eval_snippet.wgsl"),
            snippets: &EVAL_SNIPPETS,
            bindings: &EVAL_BINDINGS,
            make_binder: Arc::new(|env, _| {
                let sun = sun_transmittance::current(env);
                let ies = env
                    .setting::<IesProfiles>()
                    .map(|profiles| profiles.0.clone())
                    .unwrap_or_else(|| helio_light_api::ies_stand_in(env.device, env.queue));
                let mut optional = vec![SKY_FRAME];
                if let Some(sun) = sun {
                    optional.extend([sun.map, sun.frame]);
                }
                Box::new(LightsBinder {
                    sun,
                    no_sun: sun_transmittance::stand_in(env.device),
                    no_sky: buffer(
                        env.device,
                        "Light evaluation no sky",
                        SKY_FRAME_BYTES,
                        wgpu::BufferUsages::UNIFORM,
                    ),
                    no_lights: buffer(
                        env.device,
                        "Light evaluation empty lights",
                        256,
                        wgpu::BufferUsages::STORAGE,
                    ),
                    ies,
                    ies_sampler: helio_light_api::ies_sampler(env.device),
                    optional_reads: helio_frame_api::static_names(&optional),
                })
            }),
        },
        resolve: None,
        pdf: Some(Arc::new(tracer::build_pdf)),
        met_by_surface_rays: false,
        content: Arc::new(move |scene| {
            // A host that writes its own directional row derives no
            // `LIGHTS_TO_SAMPLE`: any light then counts.
            let derived = scene
                .scene_buffers()
                .is_some_and(|b| b.get(BufferKey::of(LIGHTS_TO_SAMPLE)).is_some());
            if narrow.load(Ordering::Relaxed) && derived {
                scene.holds_rows(LIGHTS_TO_SAMPLE)
            } else {
                scene.holds_rows(LIGHT_LIST)
            }
        }),
    }
}

fn storage(binding: u32, read_only: bool) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Storage { read_only },
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

fn uniform(binding: u32, size: u64) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Uniform,
            has_dynamic_offset: false,
            min_binding_size: wgpu::BufferSize::new(size),
        },
        count: None,
    }
}

fn entry(binding: u32, buffer: &wgpu::Buffer) -> wgpu::BindGroupEntry<'_> {
    wgpu::BindGroupEntry {
        binding,
        resource: buffer.as_entire_binding(),
    }
}

fn buffer(
    device: &wgpu::Device,
    label: &str,
    size: u64,
    usage: wgpu::BufferUsages,
) -> wgpu::Buffer {
    device.create_buffer(&wgpu::BufferDescriptor {
        label: Some(label),
        size: size.max(16),
        usage,
        mapped_at_creation: false,
    })
}

fn pipeline<'a>(
    device: &wgpu::Device,
    label: &str,
    source: impl Into<helio_core::shader::ShaderSource<'a>>,
    layouts: &[Option<&wgpu::BindGroupLayout>],
    entry: &str,
) -> helio_core::shader::DeferredCompute {
    let module = helio_core::shader::module_with(device, label, source, &SNIPPETS);
    let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some(entry),
        bind_group_layouts: layouts,
        immediate_size: 0,
    });
    helio_core::shader::create_compute_pipeline_deferred(
        device,
        wgpu::ComputePipelineDescriptor {
            label: Some(entry),
            layout: Some(&layout),
            module: &module,
            entry_point: Some(entry),
            compilation_options: Default::default(),
            cache: None,
        },
    )
}

/// Maximum infinite-light candidates tracked for `LIGHT_RECORD_DIRECT_INFINITE`
/// budget flagging per light-list upload.
const MAX_INFINITE_CANDIDATES: u64 = 1024;

/// The lights' records (module docs), once a graph, before the frame's
/// light tree. Its buffers persist over graph rebuilds and grow with the
/// light list.
pub struct LightRecordsPass {
    published: LightRecords,
    sampler: SamplerId,
    direct_budget: u32,
    layout: wgpu::BindGroupLayout,
    pipeline: helio_core::shader::DeferredCompute,
    budget_pipeline: helio_core::shader::DeferredCompute,
    params: wgpu::Buffer,
    records: wgpu::Buffer,
    changes: wgpu::Buffer,
    infinite_candidates: wgpu::Buffer,
    /// Rows the buffers hold.
    capacity: u32,
    /// Bumped whenever the buffers are made anew.
    generation: u64,
    /// The light list's rows this frame (none: no list).
    rows: u32,
    /// What the records were last written from (the list's epoch, contents,
    /// rows and direct budget), and the frame's origin then.
    written: Option<(u64, u64, u32, u32)>,
    origin: Option<glam::DVec3>,
    /// Whether this frame writes.
    write: bool,
    /// Set whenever `write` runs so a readback that could not start because
    /// `pending` was still in flight is retried once the slot frees up.
    need_readback: bool,
    /// The lights a ray can meet, counted on every write (word 0) and read
    /// back without waiting into `hittable` (the tracer's membership).
    met: wgpu::Buffer,
    hittable: tracer::Hittable,
    readbacks: ReadbackPool,
    pending: Option<(PooledBuffer, bool, Arc<AtomicBool>)>,
    cache: helio_core::gpu_cache::GpuCache,
}

impl LightRecordsPass {
    /// The records of sampler `sampler`, published under `published`'s
    /// names.
    pub fn new(
        device: &wgpu::Device,
        published: LightRecords,
        sampler: SamplerId,
        hittable: tracer::Hittable,
        direct_budget: u32,
    ) -> Self {
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("Light records"),
            entries: &[
                uniform(0, std::mem::size_of::<RecordsParams>() as u64),
                storage(1, true),
                storage(2, false),
                storage(3, false),
                storage(4, false),
                storage(5, false),
            ],
        });
        let shader_src = helio_core::include_wgsl!("../shaders/sampler_records.wgsl");
        let records_pipeline = pipeline(
            device,
            "Light records",
            shader_src,
            &[Some(&layout)],
            "light_records",
        );
        let budget_pipeline = pipeline(
            device,
            "Light records budget",
            shader_src,
            &[Some(&layout)],
            "light_records_budget",
        );
        let usage = wgpu::BufferUsages::STORAGE
            | wgpu::BufferUsages::COPY_DST
            | wgpu::BufferUsages::COPY_SRC;
        Self {
            published,
            sampler,
            direct_budget,
            layout,
            pipeline: records_pipeline,
            budget_pipeline,
            params: buffer(
                device,
                "Light records params",
                std::mem::size_of::<RecordsParams>() as u64,
                wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            ),
            records: buffer(device, "Light records", LightRecord::BYTES, usage),
            changes: buffer(
                device,
                "Light record changes",
                u64::from(CHANGES_HEADER_WORDS + 1) * 4,
                usage,
            ),
            infinite_candidates: buffer(
                device,
                "Light infinite candidates",
                MAX_INFINITE_CANDIDATES * 16,
                wgpu::BufferUsages::STORAGE,
            ),
            capacity: 0,
            generation: 0,
            rows: 0,
            written: None,
            origin: None,
            write: false,
            need_readback: false,
            met: buffer(device, "Lights a ray meets", 16, usage),
            hittable,
            readbacks: ReadbackPool::new("Lights a ray meets read-back"),
            pending: None,
            cache: helio_core::gpu_cache::GpuCache::new(),
        }
    }

    /// The count of lights a ray meets, once its read-back is back.
    fn read_back(&mut self) {
        let Some((buffer, mapping, ready)) = self.pending.as_mut() else {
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
            self.hittable.0.store(count, Ordering::Relaxed);
        }
        buffer.unmap();
        self.pending = None;
    }
}

impl RenderPass for LightRecordsPass {
    fn name(&self) -> &'static str {
        "LightRecords"
    }

    fn writes(&self) -> &'static [&'static str] {
        helio_frame_api::static_names(&[self.published.records, self.published.changes])
    }

    fn scene_buffers(&self) -> &'static [&'static str] {
        &[LIGHT_LIST]
    }

    fn inherit_persistent_state(&mut self, previous: &mut dyn RenderPass) -> bool {
        let Some(previous) = previous.as_any_mut().downcast_mut::<Self>() else {
            return false;
        };
        std::mem::swap(&mut self.records, &mut previous.records);
        std::mem::swap(&mut self.changes, &mut previous.changes);
        self.capacity = previous.capacity;
        self.generation = previous.generation;
        self.written = previous.written.take();
        self.origin = previous.origin;
        std::mem::swap(&mut self.met, &mut previous.met);
        self.pending = previous.pending.take();
        self.need_readback = previous.need_readback;
        self.hittable
            .0
            .store(previous.hittable.count(), Ordering::Relaxed);
        true
    }

    fn on_leave(&mut self, _device: &wgpu::Device) {
        // No light batch: the tracer's passes leave with it.
        self.hittable.0.store(0, Ordering::Relaxed);
    }

    fn prepare(&mut self, ctx: &PrepareContext) -> HelioResult<()> {
        self.read_back();
        let list = ctx.scene_buffers.get(BufferKey::of(LIGHT_LIST));
        self.rows = list.map_or(0, |lights| lights.row_capacity());
        if self.rows > self.capacity {
            let capacity = self.rows.next_power_of_two();
            let usage = wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_DST
                | wgpu::BufferUsages::COPY_SRC;
            self.records = buffer(
                ctx.device,
                "Light records",
                u64::from(capacity) * LightRecord::BYTES,
                usage,
            );
            self.changes = buffer(
                ctx.device,
                "Light record changes",
                u64::from(capacity + CHANGES_HEADER_WORDS) * 4,
                usage,
            );
            self.capacity = capacity;
            self.generation += 1;
            self.written = None;
        }
        let origin = ctx.world_origin;
        let moved = self.origin.is_some_and(|o| o != origin);
        let delta = self.origin.map_or(glam::DVec3::ZERO, |o| o - origin);
        let from = list.map(|l| (l.epoch, l.content_generation, self.rows, self.direct_budget));
        self.write = from.is_some() && (self.written != from || moved);
        if self.write {
            self.written = from;
            self.need_readback = true;
            self.origin = Some(origin);
            let params = RecordsParams {
                rows: self.rows,
                sampler: self.sampler.0,
                moved: u32::from(moved),
                direct_budget: self.direct_budget,
                delta: [delta.x as f32, delta.y as f32, delta.z as f32, 0.0],
            };
            helio_core::upload::write_buffer(
                ctx.queue,
                &self.params,
                0,
                bytemuck::bytes_of(&params),
            );
        } else if self.origin.is_none() {
            self.origin = Some(origin);
        }
        *self.published.frame.lock().unwrap() = RecordsFrame {
            capacity: self.rows,
            written: self.write,
            generation: self.generation,
        };
        Ok(())
    }

    fn execute(&mut self, ctx: &mut PassContext) -> HelioResult<()> {
        self.cache.end_frame();
        if !self.write && !(self.need_readback && self.pending.is_none()) {
            return Ok(());
        }
        let mut cmds = ctx.graphics_cmds();
        if self.write {
            let Some(lights) = ctx
                .scene_buffers
                .get(BufferKey::of(LIGHT_LIST))
                .map(|handle| handle.buffer.clone())
            else {
                return Ok(());
            };
            let group = self.cache.bind_group(
                ctx.device,
                &wgpu::BindGroupDescriptor {
                    label: Some("Light records"),
                    layout: &self.layout,
                    entries: &[
                        entry(0, &self.params),
                        entry(1, &lights),
                        entry(2, &self.records),
                        entry(3, &self.changes),
                        entry(4, &self.met),
                        entry(5, &self.infinite_candidates),
                    ],
                },
            );
            cmds.clear_buffer(&self.changes, 0, Some(u64::from(CHANGES_HEADER_WORDS) * 4));
            cmds.clear_buffer(&self.met, 0, None);
            {
                let mut pass = cmds.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("Light records"),
                    timestamp_writes: None,
                });
                pass.set_bind_group(0, Some(&group), &[]);
                pass.set_pipeline(&self.pipeline);
                pass.dispatch_workgroups(self.rows.div_ceil(64), 1, 1);
            }
            {
                let mut pass = cmds.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("Light records budget"),
                    timestamp_writes: None,
                });
                pass.set_bind_group(0, Some(&group), &[]);
                pass.set_pipeline(&self.budget_pipeline);
                pass.dispatch_workgroups(1, 1, 1);
            }
        }
        // The count back without waiting; if a readback is already in flight,
        // `need_readback` stays true so the latest counts are read once free.
        if self.need_readback && self.pending.is_none() {
            let staging = self.readbacks.get(ctx.device, 16);
            cmds.copy_buffer_to_buffer(&self.met, 0, &staging, 0, 16);
            self.need_readback = false;
            self.pending = Some((staging, false, Arc::new(AtomicBool::new(false))));
        }
        Ok(())
    }

    fn publish<'a>(&self, frame: &mut helio_core::ResourceRegistry<'a>) {
        frame.write_buffer_binding(self.published.records, &self.records, "LightRecords");
        frame.write_buffer_binding(self.published.changes, &self.changes, "LightRecords");
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The sampler's records shader and inline evaluation snippet parse and
    /// validate as composed, reflect cleanly, and copy no per-frame table into
    /// invocation memory.
    #[test]
    fn the_shaders_validate() {
        let records_text = helio_core::shader::resolve_with(
            include_str!("../shaders/sampler_records.wgsl"),
            &SNIPPETS,
        );
        let module = wgpu::naga::front::wgsl::parse_str(&records_text)
            .unwrap_or_else(|e| panic!("{}", e.emit_to_string(&records_text)));
        wgpu::naga::valid::Validator::new(
            wgpu::naga::valid::ValidationFlags::all(),
            wgpu::naga::valid::Capabilities::all(),
        )
        .validate(&module)
        .unwrap_or_else(|e| panic!("{}", e.emit_to_string(&records_text)));
        let copies = helio_core::shader::value_array_copies(&records_text).unwrap();
        assert!(copies.is_empty(), "{copies:#?}");

        let s = sampler();
        let consumer = "\
            //!use frame_light_evaluate\n\
            @group(0) @binding(0) var<storage, read_write> out_buf: array<LightSample>;\n\
            @compute @workgroup_size(1)\n\
            fn main() {\n\
                let q = LightQuery(vec3<f32>(0.0), 0.0, 0u, 0u, 0u, 0u);\n\
                let d = light_evaluate_draw(q, 1u);\n\
                let a = light_evaluate_at(q, 1u, 0u);\n\
                let pdf = light_evaluate_density(q, 1u, 0u);\n\
                out_buf[0] = LightSample(d.radiance + a.radiance, pdf, 0u, 0.0, d.point, 0u);\n\
            }\n";
        let resolved = light_samples::resolve_evaluation_for_test(
            1,
            &[(SamplerId(1), s.name, &s.evaluation)],
            consumer,
            &[],
        );
        helio_core::shader::reflection::reflect_entry(&resolved, "main")
            .unwrap_or_else(|e| panic!("{e}"));
        let copies = helio_core::shader::value_array_copies(&resolved).unwrap();
        assert!(copies.is_empty(), "{copies:#?}");
        assert_eq!(std::mem::size_of::<RecordsParams>(), 32);
    }
}
