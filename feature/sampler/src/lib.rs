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
//!   (shifted by the origin move), the changed rows listed for the tree's
//!   refit and a light appearing, leaving or turning between local and
//!   directional flagged as a change of the set. Frames nothing changed it
//!   records nothing.
//! - **Evaluation** ([`LightEvaluatePass`], one a light batch): for every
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
//! one dispatch a batch, one light a query. Nothing a frame scans every
//! light for every point.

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
    self, LightBatch, LightRecord, LightRecords, LightSampler, RecordsFrame, RegisterLightSampler,
    SamplerId, CHANGES_HEADER_WORDS,
};
use helio_frame_api::rays::stream::{self, RegisterRayTracer};
use helio_light_api::{IesProfiles, LIGHT_LIST, SCENE_LIGHTS};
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
    _pad: u32,
    delta: [f32; 4],
}

/// `Params` (`sampler_evaluate.wgsl`).
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct EvaluateParams {
    eye: [f32; 4],
    info: [u32; 4],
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
    LightSampler {
        name: SAMPLER,
        supported: Arc::new(|_| true),
        records: Arc::new(
            |build: &mut NodeBuild<'_, '_>, records: &LightRecords, id: SamplerId| {
                let met = tracer::hittable(build.env);
                let pass = LightRecordsPass::new(build.env.device, records.clone(), id, met);
                build.graph.add_pass(Box::new(pass));
                Ok(())
            },
        ),
        evaluate: Arc::new(build_evaluate),
        pdf: Some(Arc::new(tracer::build_pdf)),
        content: Arc::new(|scene| scene.holds_rows(LIGHT_LIST)),
    }
}

fn build_evaluate(
    build: &mut NodeBuild<'_, '_>,
    batch: &LightBatch,
    id: SamplerId,
) -> Result<(), String> {
    let sun = sun_transmittance::current(build.env);
    let ies = build
        .env
        .setting::<IesProfiles>()
        .map(|profiles| profiles.0.clone());
    let device = build.env.device.clone();
    let queue = build.env.queue.clone();
    build.graph.add_pass(Box::new(LightEvaluatePass::new(
        &device, &queue, *batch, id, sun, ies,
    )));
    Ok(())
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

/// The lights' records (module docs), once a graph, before the frame's
/// light tree. Its buffers persist over graph rebuilds and grow with the
/// light list.
pub struct LightRecordsPass {
    published: LightRecords,
    sampler: SamplerId,
    layout: wgpu::BindGroupLayout,
    pipeline: helio_core::shader::DeferredCompute,
    params: wgpu::Buffer,
    records: wgpu::Buffer,
    changes: wgpu::Buffer,
    /// Rows the buffers hold.
    capacity: u32,
    /// Bumped whenever the buffers are made anew.
    generation: u64,
    /// The light list's rows this frame (none: no list).
    rows: u32,
    /// What the records were last written from (the list's epoch, contents
    /// and rows), and the frame's origin then.
    written: Option<(u64, u64, u32)>,
    origin: Option<glam::DVec3>,
    /// Whether this frame writes.
    write: bool,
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
    ) -> Self {
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("Light records"),
            entries: &[
                uniform(0, std::mem::size_of::<RecordsParams>() as u64),
                storage(1, true),
                storage(2, false),
                storage(3, false),
                storage(4, false),
            ],
        });
        let pipeline = pipeline(
            device,
            "Light records",
            helio_core::include_wgsl!("../shaders/sampler_records.wgsl"),
            &[Some(&layout)],
            "light_records",
        );
        let usage = wgpu::BufferUsages::STORAGE
            | wgpu::BufferUsages::COPY_DST
            | wgpu::BufferUsages::COPY_SRC;
        Self {
            published,
            sampler,
            layout,
            pipeline,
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
            capacity: 0,
            generation: 0,
            rows: 0,
            written: None,
            origin: None,
            write: false,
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
        let from = list.map(|l| (l.epoch, l.content_generation, self.rows));
        self.write = from.is_some() && (self.written != from || moved);
        if self.write {
            self.written = from;
            self.origin = Some(origin);
            let params = RecordsParams {
                rows: self.rows,
                sampler: self.sampler.0,
                moved: u32::from(moved),
                _pad: 0,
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
        if !self.write {
            return Ok(());
        }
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
                ],
            },
        );
        let mut cmds = ctx.graphics_cmds();
        cmds.clear_buffer(&self.changes, 0, Some(u64::from(CHANGES_HEADER_WORDS) * 4));
        cmds.clear_buffer(&self.met, 0, None);
        let mut pass = cmds.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("Light records"),
            timestamp_writes: None,
        });
        pass.set_bind_group(0, Some(&group), &[]);
        pass.set_pipeline(&self.pipeline);
        pass.dispatch_workgroups(self.rows.div_ceil(64), 1, 1);
        drop(pass);
        // The count back without waiting (one read-back at a time: a later
        // write's count is taken when the slot is free again).
        if self.pending.is_none() {
            let staging = self.readbacks.get(ctx.device, 16);
            cmds.copy_buffer_to_buffer(&self.met, 0, &staging, 0, 16);
            self.pending = Some((staging, false, Arc::new(AtomicBool::new(false))));
        }
        Ok(())
    }

    fn publish<'a>(&self, frame: &mut helio_core::ResourceRegistry<'a>) {
        frame.write_buffer_binding(self.published.records, &self.records, "LightRecords");
        frame.write_buffer_binding(self.published.changes, &self.changes, "LightRecords");
    }
}

/// One batch's evaluation of the tree's choices (module docs): an indirect
/// dispatch over the batch's header, after the tree's choice.
pub struct LightEvaluatePass {
    batch: LightBatch,
    sampler: SamplerId,
    layout: wgpu::BindGroupLayout,
    pipeline: helio_core::shader::DeferredCompute,
    params: wgpu::Buffer,
    sun: Option<SunTransmittance>,
    no_sun: (wgpu::TextureView, wgpu::Buffer),
    no_sky: wgpu::Buffer,
    ies: wgpu::TextureView,
    ies_sampler: wgpu::Sampler,
    cache: helio_core::gpu_cache::GpuCache,
    reads: &'static [&'static str],
    writes: &'static [&'static str],
}

impl LightEvaluatePass {
    /// The evaluation of `batch`'s choices of sampler `sampler`'s lights,
    /// the sun through the media `sun` published (none: no medium), the
    /// lights' profiles `ies` (none: the stand-in).
    pub fn new(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        batch: LightBatch,
        sampler: SamplerId,
        sun: Option<SunTransmittance>,
        ies: Option<wgpu::TextureView>,
    ) -> Self {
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
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("Light evaluation"),
            entries: &[
                uniform(0, std::mem::size_of::<EvaluateParams>() as u64),
                storage(1, true),
                storage(2, true),
                storage(3, true),
                storage(4, false),
                uniform(5, SKY_FRAME_BYTES),
                texture(
                    6,
                    wgpu::TextureSampleType::Float { filterable: true },
                    wgpu::TextureViewDimension::D2Array,
                ),
                wgpu::BindGroupLayoutEntry {
                    binding: 7,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
                texture(
                    8,
                    wgpu::TextureSampleType::Float { filterable: false },
                    wgpu::TextureViewDimension::D2,
                ),
                uniform(9, sun_transmittance::FRAME_BYTES),
            ],
        });
        let pipeline = pipeline(
            device,
            "Light evaluation",
            helio_core::include_wgsl!("../shaders/sampler_evaluate.wgsl"),
            &[Some(&layout)],
            "light_evaluate",
        );
        let mut reads = vec![batch.header, batch.queries, batch.samples, SKY_FRAME];
        if let Some(sun) = sun {
            reads.extend([sun.map, sun.frame]);
        }
        Self {
            batch,
            sampler,
            layout,
            pipeline,
            params: buffer(
                device,
                "Light evaluation params",
                std::mem::size_of::<EvaluateParams>() as u64,
                wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            ),
            sun,
            no_sun: sun_transmittance::stand_in(device),
            no_sky: buffer(
                device,
                "Light evaluation no sky",
                SKY_FRAME_BYTES,
                wgpu::BufferUsages::UNIFORM,
            ),
            ies: ies.unwrap_or_else(|| helio_light_api::ies_stand_in(device, queue)),
            ies_sampler: helio_light_api::ies_sampler(device),
            cache: helio_core::gpu_cache::GpuCache::new(),
            reads: helio_frame_api::static_names(&reads),
            writes: helio_frame_api::static_names(&[batch.samples]),
        }
    }
}

impl RenderPass for LightEvaluatePass {
    fn name(&self) -> &'static str {
        "LightEvaluate"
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

    fn prepare(&mut self, ctx: &PrepareContext) -> HelioResult<()> {
        let eye = &ctx.camera_data.position_near;
        let params = EvaluateParams {
            eye: [eye[0], eye[1], eye[2], 0.0],
            info: [self.sampler.0, 0, 0, 0],
        };
        helio_core::upload::write_buffer(ctx.queue, &self.params, 0, bytemuck::bytes_of(&params));
        Ok(())
    }

    fn execute(&mut self, ctx: &mut PassContext) -> HelioResult<()> {
        let binding = |name: &str| ctx.registry.buffer_binding(name);
        let (Some(lights), Some(header), Some(queries), Some(samples)) = (
            ctx.scene_buffers
                .get(BufferKey::of(LIGHT_LIST))
                .map(|handle| handle.buffer.clone()),
            binding(self.batch.header),
            binding(self.batch.queries),
            binding(self.batch.samples),
        ) else {
            // No light list: the tree holds none of its lights.
            return Ok(());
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
        self.cache.end_frame();
        let group = self.cache.bind_group(
            ctx.device,
            &wgpu::BindGroupDescriptor {
                label: Some("Light evaluation"),
                layout: &self.layout,
                entries: &[
                    entry(0, &self.params),
                    entry(1, &lights),
                    entry(2, header),
                    entry(3, queries),
                    entry(4, samples),
                    entry(5, sky),
                    wgpu::BindGroupEntry {
                        binding: 6,
                        resource: wgpu::BindingResource::TextureView(&self.ies),
                    },
                    wgpu::BindGroupEntry {
                        binding: 7,
                        resource: wgpu::BindingResource::Sampler(&self.ies_sampler),
                    },
                    wgpu::BindGroupEntry {
                        binding: 8,
                        resource: wgpu::BindingResource::TextureView(sun_map),
                    },
                    entry(9, sun_frame),
                ],
            },
        );
        let header = header.clone();
        let mut cmds = ctx.graphics_cmds();
        let mut pass = cmds.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("Light evaluation"),
            timestamp_writes: None,
        });
        pass.set_bind_group(0, Some(&group), &[]);
        pass.set_pipeline(&self.pipeline);
        pass.dispatch_workgroups_indirect(&header, 0);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The sampler's shaders parse and validate as their passes compose
    /// them, and copy no per-frame table into invocation memory.
    #[test]
    fn the_shaders_validate() {
        for source in [
            include_str!("../shaders/sampler_records.wgsl"),
            include_str!("../shaders/sampler_evaluate.wgsl"),
        ] {
            let text = helio_core::shader::resolve_with(source, &SNIPPETS);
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
        }
        assert_eq!(std::mem::size_of::<RecordsParams>(), 32);
        assert_eq!(std::mem::size_of::<EvaluateParams>(), 32);
    }
}
