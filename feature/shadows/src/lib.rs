//! GPU shadow allocation with a bounded asynchronous residency commit.
use bytemuck::{Pod, Zeroable};
use helio_core::graph::ports::{Buffer, Io, Port, PortDecl, Ports, Texture, Value};
use helio_core::{
    CommandRecorder, Demands, PassContext, PassIo, PortReads, PrepareContext, RenderPass,
    Result as HelioResult,
};
use std::sync::Arc;
pub mod atlas;
pub mod atlas_tracer;
pub mod feature;
pub mod low_media;
mod material_refresh;
pub mod sun_page_casters;
pub mod sun_page_requests;
pub use atlas::{ShadowAtlasPass, ShadowAtlasPorts, ShadowAtlasRetirePass, ShadowAtlasRetirePorts};
pub use feature::{shadow_atlas_needed, ShadowViewsFeature};
pub use low_media::{LowMediaPass, LowMediaPorts};
// The lights' contract (matrices, budget, settings, flags) is the api's.
use helio_light_api::*;

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct ShadowMatrixUniforms {
    light_count: u32,
    shadow_atlas_size: u32,
    /// `ShadowBudget::cascade_split_hold` (`view_depth_bounds.wgsl`).
    split_hold: u32,
    /// `ShadowAtlasDemand::media_reach`, metres (`view_depth_bounds.wgsl`).
    media_reach: f32,
}
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct CasterParams {
    row_count: u32,
    caster_capacity: u32,
    nonce: u32,
    atlas_size: u32,
    view_proj: [f32; 16],
    inv_view_proj: [f32; 16],
    camera: [f32; 4],
    tuning: [f32; 4],
}
/// Minimum frames between residency solves. The solve is cheap now and a
/// longer gap only delays new lights getting their maps (shadow pop-in); the
/// readback in flight already bounds the rate.
const REBUILD_INTERVAL_FRAMES: u64 = 1;
/// Minimum frames between residency solves when the only reason is that the
/// lights buffer was rewritten (its generation moves whenever any object
/// moves, see prepare): a new, removed or retuned light waits at most this
/// long for its shadow. A camera move or a reallocation still solves at once.
const GENERATION_REBUILD_INTERVAL_FRAMES: u64 = 8;
/// The frames after activity in which the maps reach their final state: two
/// deferred solves (the second takes the room a faded-out light left), their
/// readbacks and the fades between them.
fn residency_settling_frames(fade_frames: u32) -> u32 {
    2 * GENERATION_REBUILD_INTERVAL_FRAMES as u32 + 3 * fade_frames.max(1)
}
const TABLE_BYTES: u64 = std::mem::size_of::<ResidencyTable>() as u64;
type MapDone = std::sync::Arc<std::sync::Mutex<Option<bool>>>;
enum Readback {
    Idle,
    Copied(u32),
    Mapping(u32, MapDone),
}

/// The shadow matrix pass's pins.
#[derive(Clone, Copy)]
pub struct ShadowMatrixPorts {
    pub lights: Port<Buffer>,
    pub sun: Port<Buffer>,
    /// The depth pyramids placing the cascades (none yet: the default range).
    pub hiz: Port<Texture>,
    pub hiz_nearest: Port<Texture>,
    pub matrices: Port<Buffer>,
    pub views: Port<Value<ShadowMatricesFrameData>>,
    /// The demand on the sun's maps: who samples them asks for them.
    pub sun_maps: Port<Value<()>>,
    pub dirty_flags: Port<Value<LightDirtyFlags>>,
}

impl Ports for ShadowMatrixPorts {
    fn declare(io: &mut Io) -> Self {
        Self {
            lights: io.scene(helio_light_api::SCENE_LIGHTS),
            sun: io.scene(helio_light_api::DIRECTIONAL_LIGHTS_ROW),
            hiz: io.optional("hiz", helio_frame_api::depth::HIZ),
            hiz_nearest: io.optional("hiz_nearest", helio_frame_api::depth::HIZ_NEAREST),
            matrices: io.publish("shadow_matrices", helio_light_api::SHADOW_MATRICES),
            views: io.publish("shadow_views", helio_light_api::SHADOW_VIEWS),
            sun_maps: io.publish("sun_shadow_maps", helio_light_api::SUN_SHADOW_MAPS),
            dirty_flags: io.offer("light_dirty_flags", helio_light_api::LIGHT_DIRTY_FLAGS),
        }
    }
}

pub struct ShadowMatrixPass {
    decls: Vec<PortDecl>,
    io: ShadowMatrixPorts,
    /// The flags it offers: the buffer the matrix shader writes.
    dirty_flags: std::sync::Arc<wgpu::Buffer>,
    pipeline: helio_core::shader::DeferredCompute,
    bind_group_layout: wgpu::BindGroupLayout,
    uniform_buf: wgpu::Buffer,
    bind_group: wgpu::BindGroup,
    depth_bounds_buf: wgpu::Buffer,
    /// `measure_view_range`, then `split_view_range`.
    depth_bounds_pipelines: [helio_core::shader::DeferredCompute; 2],
    view_range_buf: wgpu::Buffer,
    depth_bounds_layout: wgpu::BindGroupLayout,
    no_hiz_view: wgpu::TextureView,
    depth_bounds_group: Option<(
        Option<wgpu::Texture>,
        Option<wgpu::Texture>,
        wgpu::BindGroup,
    )>,
    shadow_matrix_buf: wgpu::Buffer,
    desired_matrices: wgpu::Buffer,
    camera_buf: wgpu::Buffer,
    shadow_dirty_buf: wgpu::Buffer,
    shadow_hashes_buf: wgpu::Buffer,
    bound_lights: wgpu::Buffer,
    /// `DIRECTIONAL_LIGHTS` as the allocator binds it (zeros until published).
    bound_sun: wgpu::Buffer,
    /// Set where the direct pass was built: it traces the sun for itself.
    direct: DirectBuilt,
    /// How far mid-air readers of the maps sample, asked for at build.
    demand: ShadowAtlasDemand,
    /// The primary sun was given no maps by the last solve asked for.
    sun_skipped: bool,
    /// Whether any sun cascade is read this frame (the depth range is reduced).
    cascades_live: bool,
    shadow_atlas_size: u32,
    face_capacity: u32,
    caster_pipelines: [helio_core::shader::DeferredCompute; 4],
    caster_bind_group_layout: wgpu::BindGroupLayout,
    caster_bind_group: wgpu::BindGroup,
    caster_params_buf: wgpu::Buffer,
    proposed: wgpu::Buffer,
    committed: wgpu::Buffer,
    candidates: wgpu::Buffer,
    staging: wgpu::Buffer,
    readback: Readback,
    residency: Arc<ResidencyTable>,
    nonce: u32,
    rows: u32,
    frame: u64,
    generations: [u64; MAX_SHADOW_CASTERS],
    last_generation: Option<(u64, u64)>,
    /// rame when the last residency solve was dispatched.
    last_solve_frame: u64,
    last_view: [f32; 16],
    last_position: [f32; 4],
    rebuild: bool,
    /// Decided in `prepare` so the nonce and the dispatch always agree.
    rebuilding: bool,
    /// Earliest frame a camera- or retry-driven rebuild may run; a changed
    /// light set resets it so real edits are never delayed.
    next_rebuild: u64,
    commit: bool,
    budget: ShadowBudget,
    /// The render height the standing selection chose tile sizes for.
    selected_height: u32,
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
fn bgl(
    device: &wgpu::Device,
    label: &str,
    kinds: &[wgpu::BufferBindingType],
) -> wgpu::BindGroupLayout {
    device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some(label),
        entries: &kinds
            .iter()
            .enumerate()
            .map(|(i, kind)| wgpu::BindGroupLayoutEntry {
                binding: i as u32,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: *kind,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            })
            .collect::<Vec<_>>(),
    })
}
fn bind(
    device: &wgpu::Device,
    layout: &wgpu::BindGroupLayout,
    buffers: &[&wgpu::Buffer],
) -> wgpu::BindGroup {
    device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("Shadow bindings"),
        layout,
        entries: &buffers
            .iter()
            .enumerate()
            .map(|(i, b)| wgpu::BindGroupEntry {
                binding: i as u32,
                resource: b.as_entire_binding(),
            })
            .collect::<Vec<_>>(),
    })
}
fn pipeline(
    device: &wgpu::Device,
    layout: &wgpu::BindGroupLayout,
    shader: &wgpu::ShaderModule,
    entry: &str,
) -> helio_core::shader::DeferredCompute {
    let pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some(entry),
        bind_group_layouts: &[Some(layout)],
        immediate_size: 0,
    });
    helio_core::shader::create_compute_pipeline_deferred(
        device,
        wgpu::ComputePipelineDescriptor {
            label: Some(entry),
            layout: Some(&pl),
            module: shader,
            entry_point: Some(entry),
            compilation_options: Default::default(),
            cache: None,
        },
    )
}
impl ShadowMatrixPass {
    pub fn new(
        device: &wgpu::Device,
        lights: &wgpu::Buffer,
        matrices: &wgpu::Buffer,
        camera: &wgpu::Buffer,
        dirty: &wgpu::Buffer,
        hashes: &wgpu::Buffer,
        atlas_size: u32,
    ) -> Self {
        use wgpu::BufferBindingType::{Storage, Uniform};
        use wgpu::BufferUsages as U;
        let ro = Storage { read_only: true };
        let rw = Storage { read_only: false };
        let uniform_buf = buffer(device, "Shadow matrix params", 16, U::UNIFORM | U::COPY_DST);
        let desired = buffer(
            device,
            "Pending shadow matrices",
            matrices.size(),
            U::STORAGE | U::COPY_DST | U::COPY_SRC,
        );
        let depth_bounds_buf = wgpu::util::DeviceExt::create_buffer_init(
            device,
            &wgpu::util::BufferInitDescriptor {
                label: Some("Shadow view depth bounds"),
                // The splits, then the depth range they hold.
                contents: bytemuck::bytes_of(&[helio_light_api::default_pssm_splits(), [0.0; 4]]),
                usage: U::STORAGE | U::COPY_DST,
            },
        );
        let view_range_buf = wgpu::util::DeviceExt::create_buffer_init(
            device,
            &wgpu::util::BufferInitDescriptor {
                label: Some("Shadow view range"),
                contents: bytemuck::bytes_of(&VIEW_RANGE_NONE),
                usage: U::STORAGE,
            },
        );
        let depth_bounds_layout =
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("Shadow view depth bounds BGL"),
                entries: &[
                    wgpu::BindGroupLayoutEntry {
                        binding: 0,
                        visibility: wgpu::ShaderStages::COMPUTE,
                        ty: wgpu::BindingType::Texture {
                            sample_type: wgpu::TextureSampleType::Float { filterable: false },
                            view_dimension: wgpu::TextureViewDimension::D2,
                            multisampled: false,
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 1,
                        visibility: wgpu::ShaderStages::COMPUTE,
                        ty: wgpu::BindingType::Texture {
                            sample_type: wgpu::TextureSampleType::Float { filterable: false },
                            view_dimension: wgpu::TextureViewDimension::D2,
                            multisampled: false,
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 2,
                        visibility: wgpu::ShaderStages::COMPUTE,
                        ty: wgpu::BindingType::Buffer {
                            ty: ro,
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 3,
                        visibility: wgpu::ShaderStages::COMPUTE,
                        ty: wgpu::BindingType::Buffer {
                            ty: rw,
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 4,
                        visibility: wgpu::ShaderStages::COMPUTE,
                        ty: wgpu::BindingType::Buffer {
                            ty: Uniform,
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 5,
                        visibility: wgpu::ShaderStages::COMPUTE,
                        ty: wgpu::BindingType::Buffer {
                            ty: rw,
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                        count: None,
                    },
                ],
            });
        let depth_bounds_shader = helio_core::shader::module(
            device,
            "Shadow view depth bounds",
            helio_core::include_wgsl!("../shaders/view_depth_bounds.wgsl"),
        );
        let depth_bounds_pipelines = ["measure_view_range", "split_view_range"]
            .map(|entry| pipeline(device, &depth_bounds_layout, &depth_bounds_shader, entry));
        let no_hiz_view = device
            .create_texture(&wgpu::TextureDescriptor {
                label: Some("Shadow matrix no HiZ"),
                size: wgpu::Extent3d {
                    width: 1,
                    height: 1,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::R32Float,
                usage: wgpu::TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
                texture_binding_view_dimension: None,
            })
            .create_view(&Default::default());
        let layout = bgl(
            device,
            "Shadow matrices",
            &[ro, rw, ro, Uniform, rw, rw, ro],
        );
        let bindings = bind(
            device,
            &layout,
            &[
                lights,
                &desired,
                camera,
                &uniform_buf,
                dirty,
                hashes,
                &depth_bounds_buf,
            ],
        );
        let shader = helio_core::shader::module_with(
            device,
            "Shadow matrices",
            helio_core::include_wgsl!("../shaders/shadow_matrices.wgsl"),
            &[
                helio_light_api::LIGHT_LIST_SNIPPET,
                helio_light_api::SHADOW_ATLAS_SNIPPET,
            ],
        );
        let matrix_pipeline = pipeline(device, &layout, &shader, "compute_shadow_matrices");
        let caster_layout = bgl(device, "Shadow allocation", &[rw, Uniform, rw, ro, rw, ro]);
        let no_sun = buffer(device, "No primary sun", 16, U::STORAGE);
        let proposed = buffer(
            device,
            "Proposed shadow residency",
            TABLE_BYTES,
            U::STORAGE | U::COPY_SRC,
        );
        let committed = buffer(
            device,
            "Committed shadow residency",
            TABLE_BYTES,
            U::STORAGE | U::COPY_DST,
        );
        let candidates = buffer(
            device,
            "Shadow candidate scores",
            lights.size() / helio_light_api::GPU_LIGHT_BYTES as u64 * 16,
            U::STORAGE,
        );
        let params = buffer(
            device,
            "Shadow allocation params",
            std::mem::size_of::<CasterParams>() as u64,
            U::UNIFORM | U::COPY_DST,
        );
        let caster_bindings = bind(
            device,
            &caster_layout,
            &[lights, &params, &proposed, &committed, &candidates, &no_sun],
        );
        let shader = helio_core::shader::module_with(
            device,
            "Shadow residency",
            helio_core::include_wgsl!("../shaders/shadow_casters.wgsl"),
            &[helio_light_api::LIGHT_LIST_SNIPPET],
        );
        let pipelines = [
            "score_lights",
            "select_lights",
            "pack_tiles",
            "commit_lights",
        ]
        .map(|entry| pipeline(device, &caster_layout, &shader, entry));
        let (decls, io) = ShadowMatrixPorts::declared(Vec::new());
        Self {
            decls,
            io,
            dirty_flags: std::sync::Arc::new(dirty.clone()),
            pipeline: matrix_pipeline,
            bind_group_layout: layout,
            uniform_buf,
            bind_group: bindings,
            depth_bounds_buf,
            depth_bounds_pipelines,
            view_range_buf,
            depth_bounds_layout,
            no_hiz_view,
            depth_bounds_group: None,
            shadow_matrix_buf: matrices.clone(),
            desired_matrices: desired,
            camera_buf: camera.clone(),
            shadow_dirty_buf: dirty.clone(),
            shadow_hashes_buf: hashes.clone(),
            bound_lights: lights.clone(),
            bound_sun: no_sun,
            direct: DirectBuilt::default(),
            demand: ShadowAtlasDemand::default(),
            sun_skipped: false,
            cascades_live: true,
            shadow_atlas_size: atlas_size,
            face_capacity: (matrices.size() / std::mem::size_of::<GpuShadowMatrix>() as u64) as u32,
            caster_pipelines: pipelines,
            caster_bind_group_layout: caster_layout,
            caster_bind_group: caster_bindings,
            caster_params_buf: params,
            proposed,
            committed,
            candidates,
            staging: buffer(
                device,
                "Shadow residency readback",
                TABLE_BYTES,
                U::COPY_DST | U::MAP_READ,
            ),
            readback: Readback::Idle,
            residency: Arc::new(ResidencyTable::default()),
            nonce: 0,
            rows: 0,
            frame: 0,
            generations: [1; MAX_SHADOW_CASTERS],
            last_generation: None,
            last_solve_frame: 0,
            last_view: [0.0; 16],
            last_position: [0.0; 4],
            rebuild: true,
            rebuilding: false,
            next_rebuild: 0,
            commit: true,
            budget: ShadowBudget::default(),
            selected_height: 0,
        }
    }
    /// Shares what the direct pass built: where it did, the sun's shadow is its
    /// visibility, not a lookup in the maps, and only a frame demand keeps them.
    pub fn with_direct(mut self, direct: DirectBuilt) -> Self {
        self.direct = direct;
        self
    }
    /// The graph's atlas demand: its media reach floors the last cascade split.
    pub fn with_demand(mut self, demand: ShadowAtlasDemand) -> Self {
        self.demand = demand;
        self
    }
    pub fn with_budget(mut self, budget: ShadowBudget) -> Self {
        let wanted = budget
            .max_resolution
            .min(self.shadow_atlas_size)
            .clamp(128, 2048);
        let admitted = budget.largest_face(wanted);
        if admitted < wanted {
            log::warn!(
                "shadow tiles are limited to {admitted} texels, not {wanted}: redrawing a face \n                 (three layers) must fit the update budget of {} texels a frame; raise the \n                 shadows setting `update_megatexels` (and `memory_mb` for room beside it)",
                budget.update_texels_per_frame
            );
        }
        self.budget = budget;
        self
    }
    pub fn face_capacity(&self) -> u32 {
        self.face_capacity
    }
    pub fn caster_capacity(&self) -> u32 {
        (self.face_capacity / 6).min(MAX_SHADOW_CASTERS as u32)
    }
    pub fn atlas_size(&self) -> u32 {
        self.shadow_atlas_size
    }
    /// Last asynchronously committed, bounded residency snapshot.
    pub fn residency(&self) -> &ResidencyTable {
        &self.residency
    }
    pub fn matrices(&self) -> &wgpu::Buffer {
        &self.shadow_matrix_buf
    }
    fn poll(&mut self, queue: &wgpu::Queue) {
        match &self.readback {
            Readback::Idle => {}
            Readback::Copied(nonce) => {
                let nonce = *nonce;
                let done = std::sync::Arc::new(std::sync::Mutex::new(None));
                let callback = done.clone();
                self.staging
                    .slice(..)
                    .map_async(wgpu::MapMode::Read, move |r| {
                        if let Ok(mut d) = callback.lock() {
                            *d = Some(r.is_ok());
                        }
                    });
                self.readback = Readback::Mapping(nonce, done);
            }
            Readback::Mapping(nonce, done) => {
                let Some(ok) = done.lock().ok().and_then(|v| *v) else {
                    return;
                };
                if ok {
                    let mapped = self.staging.slice(..).get_mapped_range().unwrap();
                    let table = bytemuck::pod_read_unaligned::<ResidencyTable>(&mapped);
                    if table.header[1] == *nonce && *nonce == self.nonce {
                        for s in 0..self.caster_capacity() as usize {
                            let old = self.residency.residents[s];
                            let mut new = table.residents[s];
                            if old.owner == new.owner {
                                new.strength = old.strength;
                            }
                            if old.owner != new.owner
                                || old.tiles != new.tiles
                                || old.flags != new.flags
                            {
                                self.generations[s] = self.generations[s].wrapping_add(1);
                                for f in 0..6 {
                                    if old.owner == new.owner
                                        && old.tiles[f] == new.tiles[f]
                                        && old.flags == new.flags
                                    {
                                        continue;
                                    }
                                    let t = new.tiles[f];
                                    let a = self.shadow_atlas_size as f32;
                                    let atlas = [
                                        t.x as f32 / a,
                                        t.y as f32 / a,
                                        t.size as f32 / a,
                                        new.strength,
                                    ];
                                    let mut meta = [0u32; 8];
                                    for j in 0..4 {
                                        meta[j] = atlas[j].to_bits();
                                    }
                                    meta[5] = new.flags;
                                    meta[6] = t.size;
                                    meta[7] = 1;
                                    queue.write_buffer(
                                        &self.shadow_matrix_buf,
                                        (s * 6 + f) as u64 * 96 + 64,
                                        bytemuck::cast_slice(&meta),
                                    );
                                    meta[7] = 2;
                                    queue.write_buffer(
                                        &self.desired_matrices,
                                        (s * 6 + f) as u64 * 96 + 64,
                                        bytemuck::cast_slice(&meta),
                                    );
                                }
                            }
                            Arc::make_mut(&mut self.residency).residents[s] = new;
                        }
                        self.commit = true;
                        // Retry missing tiles after fading residents release their space.
                        self.rebuild |= self
                            .residency
                            .residents
                            .iter()
                            .any(|r| r.owner != 0 && r.target == 0);
                    }
                    drop(mapped);
                    self.staging.unmap();
                } else {
                    self.rebuild = true;
                }
                self.readback = Readback::Idle;
            }
        }
    }
    fn allocation_bindings(&self, device: &wgpu::Device) -> wgpu::BindGroup {
        bind(
            device,
            &self.caster_bind_group_layout,
            &[
                &self.bound_lights,
                &self.caster_params_buf,
                &self.proposed,
                &self.committed,
                &self.candidates,
                &self.bound_sun,
            ],
        )
    }
    fn rebuild_due(&self) -> bool {
        self.rebuild && matches!(self.readback, Readback::Idle) && self.frame >= self.next_rebuild
    }
    fn dispatch(&self, cmds: &mut CommandRecorder<'_>, index: usize, groups: u32) {
        let mut pass = cmds.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("Shadow residency"),
            timestamp_writes: None,
        });
        pass.set_pipeline(&self.caster_pipelines[index]);
        pass.set_bind_group(0, &self.caster_bind_group, &[]);
        pass.dispatch_workgroups(groups.max(1), 1, 1);
    }
}
impl RenderPass for ShadowMatrixPass {
    /// A solve is deferred, read back frames later and faded in; a still view
    /// would keep the maps half-way. Counted from activity, so a solve that
    /// keeps retrying cannot hold the view awake.
    fn settling_frames(&self) -> u32 {
        if self.rows == 0 {
            0
        } else {
            residency_settling_frames(self.budget.fade_frames)
        }
    }

    fn declare_frame_demands(&mut self, _ctx: &PrepareContext, demands: &mut Demands<'_>) {
        // The nearest pyramid only places the cascades: not built while no
        // cascade is read (last frame's answer; this frame's comes later).
        if self.cascades_live {
            demands.demand(self.io.hiz_nearest);
        }
    }

    fn ports(&self) -> &[PortDecl] {
        &self.decls
    }

    fn offer(&self, ports: &mut PassIo<'_>) {
        ports.publish(
            self.io.dirty_flags,
            LightDirtyFlags(self.dirty_flags.clone()),
        );
    }

    fn name(&self) -> &'static str {
        "ShadowMatrix"
    }
    fn publish(&self, ports: &mut PassIo<'_>) {
        ports.publish_buffer(self.io.matrices, &self.shadow_matrix_buf);
        ports.publish(self.io.sun_maps, ());
        ports.publish(
            self.io.views,
            ShadowMatricesFrameData {
                shadow_matrices: self.shadow_matrix_buf.clone(),
                desired_matrices: Some(self.desired_matrices.clone()),
                residency: Some(self.residency.clone()),
                budget: self.budget,
                shadow_count: self.face_capacity,
                per_caster_dirty_gen: self.generations,
                movable_objects_generation: self.frame,
                caster_layout: None,
            },
        );
    }
    fn prepare(&mut self, ctx: &PrepareContext) -> HelioResult<()> {
        helio_core::cpu_scope!("ShadowMatrix: prepare");
        let lights = ctx.rows(self.io.lights);
        self.rows = lights.as_ref().map_or(0, |l| l.row_capacity());
        let sun = ctx.rows(self.io.sun).map(|handle| handle.buffer);
        let new_sun = sun.as_ref().filter(|buffer| **buffer != self.bound_sun);
        if let Some(buffer) = new_sun {
            self.bound_sun = buffer.clone();
        }
        let new_lights = lights.as_ref().filter(|l| l.buffer != self.bound_lights);
        if new_sun.is_some() && new_lights.is_none() {
            self.caster_bind_group = self.allocation_bindings(ctx.device);
            self.rebuild = true;
        }
        // Skipped only on positive evidence: the direct pass has the sun and the
        // frame's demands, which this graph collected, do not name its maps.
        let skip = self.direct.get().is_some() && sun.is_some() && !ctx.demanded(self.io.sun_maps);
        if skip != self.sun_skipped {
            self.sun_skipped = skip;
            self.rebuild = true;
        }
        if let Some(l) = new_lights {
            self.bound_lights = l.buffer.clone();
            self.candidates = buffer(
                ctx.device,
                "Shadow candidates",
                u64::from(self.rows) * 16,
                wgpu::BufferUsages::STORAGE,
            );
            self.bind_group = bind(
                ctx.device,
                &self.bind_group_layout,
                &[
                    &self.bound_lights,
                    &self.desired_matrices,
                    &self.camera_buf,
                    &self.uniform_buf,
                    &self.shadow_dirty_buf,
                    &self.shadow_hashes_buf,
                    &self.depth_bounds_buf,
                ],
            );
            self.caster_bind_group = self.allocation_bindings(ctx.device);
            self.rebuild = true;
            self.commit = true;
            self.next_rebuild = 0;
        }
        let generation = lights.as_ref().map(|l| (l.epoch, l.content_generation));
        if generation != self.last_generation {
            // The lights buffer is joined from the scene-wide `Transform`
            // column, so its `content_generation` moves whenever ANY object
            // moves, light or not (a gizmo drag moves it every frame).
            // Treating that as "every light changed" bumped every caster's
            // generation, which marks every face changed (a full, top
            // priority rebuild of both layers) and bumped the nonce, which
            // discards the residency solve in flight. Both starved the
            // per-frame shadow budget while an object was being dragged, so
            // its shadow only caught up once it stopped. A moved light is
            // already caught per caster on the GPU (`light_dirty`, from the
            // matrix hashes), and added, removed or retuned lights come back
            // from the re-solve as owner/tile/flag changes, so only the
            // re-solve is requested here. A reallocation (a new `epoch`)
            // does invalidate everything.
            let reallocated = generation.map(|g| g.0) != self.last_generation.map(|g| g.0);
            self.rebuild = true;
            self.commit = true;
            self.last_generation = generation;
            if reallocated {
                self.next_rebuild = 0;
                self.nonce = self.nonce.wrapping_add(1);
                for g in &mut self.generations {
                    *g = g.wrapping_add(1);
                }
            } else {
                self.next_rebuild = self
                    .next_rebuild
                    .max(self.last_solve_frame + GENERATION_REBUILD_INTERVAL_FRAMES);
            }
        }
        {
            helio_core::cpu_scope!("ShadowMatrix: poll residency readback");
            self.poll(ctx.queue);
        }
        // A traced primary sun leaves no cascade to read, unless another
        // directional light holds tiles.
        self.cascades_live = !self.sun_skipped
            || self
                .residency
                .residents
                .iter()
                .any(|r| r.owner != 0 && r.light_type == 0);
        let camera = &ctx.camera_data;
        let significant = camera
            .view_proj
            .iter()
            .zip(self.last_view)
            .any(|(a, b)| (*a - b).abs() > 0.01)
            || camera.position_near[..3]
                .iter()
                .zip(&self.last_position[..3])
                .any(|(a, b)| (*a - *b).abs() > 0.05);
        if significant {
            self.rebuild = true;
            self.last_view = camera.view_proj;
            self.last_position = camera.position_near;
        }
        // Tile sizes follow the render height, which a resize changes under
        // the same pass.
        if ctx.height != self.selected_height {
            self.selected_height = ctx.height;
            self.rebuild = true;
        }
        for s in 0..self.caster_capacity() as usize {
            let r = &mut Arc::make_mut(&mut self.residency).residents[s];
            if r.owner == 0 {
                continue;
            }
            let target = r.target as f32 / 65535.0;
            let step = 1.0 / self.budget.fade_frames.max(1) as f32;
            let old = r.strength;
            r.strength += (target - r.strength).clamp(-step, step);
            if old != r.strength {
                for f in 0..6 {
                    let offset = (s * 6 + f) as u64 * 96 + 76;
                    ctx.write_buffer(
                        &self.shadow_matrix_buf,
                        offset,
                        bytemuck::bytes_of(&r.strength),
                    );
                    ctx.write_buffer(
                        &self.desired_matrices,
                        offset,
                        bytemuck::bytes_of(&r.strength),
                    );
                }
                if r.strength == 0.0 {
                    self.rebuild = true;
                }
            }
        }
        // The allocator always reads the current fade values and stable ownership.
        ctx.queue
            .write_buffer(&self.committed, 0, bytemuck::bytes_of(&*self.residency));
        let max_res = self.budget.largest_face(
            self.budget
                .max_resolution
                .min(self.shadow_atlas_size)
                .clamp(128, 2048),
        );
        self.rebuilding = self.rebuild_due();
        if self.rebuilding {
            self.nonce = self.nonce.wrapping_add(1);
        }
        let params = CasterParams {
            row_count: self.rows,
            caster_capacity: self.caster_capacity(),
            nonce: self.nonce,
            atlas_size: self.shadow_atlas_size,
            view_proj: camera.view_proj,
            inv_view_proj: camera.inv_view_proj,
            camera: [
                camera.position_near[0],
                camera.position_near[1],
                camera.position_near[2],
                self.budget.max_distance,
            ],
            tuning: [
                ctx.height.max(1) as f32,
                max_res as f32,
                self.budget.hysteresis,
                f32::from(u8::from(self.sun_skipped)),
            ],
        };
        ctx.queue
            .write_buffer(&self.caster_params_buf, 0, bytemuck::bytes_of(&params));
        ctx.write_buffer(
            &self.uniform_buf,
            0,
            bytemuck::bytes_of(&ShadowMatrixUniforms {
                light_count: self.rows,
                shadow_atlas_size: self.shadow_atlas_size,
                split_hold: self.budget.cascade_split_hold,
                media_reach: self.demand.media_reach(),
            }),
        );
        self.frame += 1;
        Ok(())
    }

    fn execute(&mut self, ctx: &mut PassContext) -> HelioResult<()> {
        helio_core::cpu_scope!("ShadowMatrix: execute");
        let mut cmds = ctx.graphics_cmds();
        if self.rows == 0 {
            return Ok(());
        }
        if self.commit {
            ctx.begin_gpu_scope(&mut cmds, "Shadow Matrix: commit residency");
            self.dispatch(&mut cmds, 3, self.rows.div_ceil(64));
            ctx.end_gpu_scope(&mut cmds, "Shadow Matrix: commit residency");
            self.commit = false;
        }
        if self.rebuilding {
            self.rebuilding = false;
            self.next_rebuild = self.frame + REBUILD_INTERVAL_FRAMES;
            self.last_solve_frame = self.frame;
            ctx.begin_gpu_scope(&mut cmds, "Shadow Matrix: residency solve");
            self.dispatch(&mut cmds, 0, self.rows.div_ceil(64));
            self.dispatch(&mut cmds, 1, 1);
            self.dispatch(&mut cmds, 2, 1);
            cmds.copy_buffer_to_buffer(&self.proposed, 0, &self.staging, 0, TABLE_BYTES);
            ctx.end_gpu_scope(&mut cmds, "Shadow Matrix: residency solve");
            self.readback = Readback::Copied(self.nonce);
            self.rebuild = false;
        }
        // The distances the view saw last frame (HiZ/HiZ_NEAREST) set the
        // cascade splits before the light matrices are computed.
        let hiz_far = ctx
            .written(self.io.hiz)
            .then(|| ctx.texture(self.io.hiz))
            .flatten();
        let hiz_near = ctx
            .written(self.io.hiz_nearest)
            .then(|| ctx.texture(self.io.hiz_nearest))
            .flatten();
        let needs_rebuild = match self.depth_bounds_group.as_ref() {
            Some((f, n, _)) => *f != hiz_far || *n != hiz_near,
            None => true,
        };
        if needs_rebuild {
            let pyramid = |tex: Option<&wgpu::Texture>| {
                tex.map_or_else(
                    || self.no_hiz_view.clone(),
                    |t| t.create_view(&wgpu::TextureViewDescriptor::default()),
                )
            };
            let far_view = pyramid(hiz_far.as_ref());
            let near_view = pyramid(hiz_near.as_ref());
            let bg = ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("ShadowMatrix depth bounds BG"),
                layout: &self.depth_bounds_layout,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: wgpu::BindingResource::TextureView(&far_view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: wgpu::BindingResource::TextureView(&near_view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: self.camera_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: self.depth_bounds_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 4,
                        resource: self.uniform_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 5,
                        resource: self.view_range_buf.as_entire_binding(),
                    },
                ],
            });
            self.depth_bounds_group = Some((hiz_far, hiz_near, bg));
        }
        if self.cascades_live {
            ctx.begin_gpu_scope(&mut cmds, "Shadow Matrix: view depth bounds");
            {
                let mut pass = cmds.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("Shadow view depth bounds"),
                    timestamp_writes: None,
                });
                let (far, _, group) = self.depth_bounds_group.as_ref().unwrap();
                let [measure, split] = &self.depth_bounds_pipelines;
                pass.set_bind_group(0, group, &[]);
                pass.set_pipeline(measure);
                let [x, y] = view_range_groups(far.as_ref());
                pass.dispatch_workgroups(x, y, 1);
                pass.set_pipeline(split);
                pass.dispatch_workgroups(1, 1, 1);
            }
            ctx.end_gpu_scope(&mut cmds, "Shadow Matrix: view depth bounds");
        }

        ctx.begin_gpu_scope(&mut cmds, "Shadow Matrix: build matrices");
        {
            let mut pass = cmds.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("Shadow matrices"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.pipeline);
            pass.set_bind_group(0, &self.bind_group, &[]);
            pass.dispatch_workgroups(self.rows.div_ceil(64), 1, 1);
        }
        ctx.end_gpu_scope(&mut cmds, "Shadow Matrix: build matrices");
        Ok(())
    }
}

/// `view_depth_bounds.wgsl`'s `RANGE_NONE`.
const VIEW_RANGE_NONE: [u32; 2] = [u32::MAX, 0];

/// `measure_view_range`'s workgroups over `pyramid`: 8x8 cells of its
/// `MEASURE_LEVEL` (2) or its last level.
fn view_range_groups(pyramid: Option<&wgpu::Texture>) -> [u32; 2] {
    let Some(pyramid) = pyramid else {
        return [1; 2];
    };
    let level = (pyramid.mip_level_count() - 1).min(2);
    [pyramid.width(), pyramid.height()].map(|size| (size >> level).max(1).div_ceil(8))
}
#[cfg(test)]
mod tests;
