//! O(lights) GPU z-binned light culling pass (`LIGHT_ZBINS`).
//!
//! Four stages (`light_zbin.wgsl`):
//! - Stage 1 (`zbin_prep`, O(light_rows)): classifies directional vs local
//!   lights, populates portal-remapped live local lights, frustum-culls and
//!   projects visible local lights to screen tiles + 64 logarithmic z-bins.
//! - Stage 2 (`zbin_prefix`, 1 workgroup of 64): exclusive prefix sum over the
//!   64 bins, initializes z-bin `(min, max)` sentinels, writes the header and
//!   indirect scatter dispatch.
//! - Stage 3 (`zbin_scatter`, indirect O(visible_lights)): scatters visible
//!   local lights in sorted `min_bin` order, updates z-bin ranges and sets each
//!   light's bit in the tile columns and tile rows its screen rectangle spans.
//! - Stage 4 (`zbin_counts`, O(tiles)): counts each tile's lights from its
//!   column's and row's words (`TILE_COUNTS`).
//!
//! A light's screen bound is a rectangle, so "column and row" says exactly which
//! tiles it covers. Stamping `columns + rows` words instead of every covered
//! tile keeps one light's work, which a single invocation does in series, at a
//! few hundred steps however much of the screen the light reaches.
//!
//! Zero 64-light cap, zero CPU readback, and one compact `LIGHT_ZBIN_DATA`
//! storage buffer binding for every closed-form reader.

pub mod directional;
pub mod feature;
pub mod forward_resolve;
pub mod scene_rows;
pub use directional::{DirectionalLightsDerivation, DirectionalLightsPick};
pub use feature::LightCullFeature;
pub use forward_resolve::{ForwardResolvePass, ForwardResolvePorts};

use bytemuck::{Pod, Zeroable};
use helio_core::graph::ports::{Buffer, Io, Port, PortDecl, Ports, Value};
use helio_core::{
    PassContext, PassIo, PortReads, PrepareContext, RenderPass, Result as HelioResult,
};
use helio_frame_api::diagnostics::TILE_COUNTS;
use helio_light_api::*;

#[cfg(test)]
mod tests;

const MIN_ZBIN_LOCAL_CAP: u32 = 256;
const DEFAULT_Z_FAR: f32 = 4096.0;
const VISIBLE_LIGHT_BYTES: u64 = 16;
/// `zbin_counts`' workgroup size.
const COUNTS_WORKGROUP: u32 = 64;

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct ZBinCullParams {
    num_tiles_x: u32,
    num_tiles_y: u32,
    words_per_tile: u32,
    num_lights: u32,
    max_local: u32,
    screen_width: u32,
    screen_height: u32,
    sorted_offset: u32,
    masks_offset: u32,
    remapped_offset: u32,
    z_bin_count: u32,
    z_near: f32,
    z_far: f32,
    z_inv_log_span: f32,
    _pad0: u32,
    _pad1: u32,
}

/// Where the sections of `LIGHT_ZBIN_DATA` begin for a view of `width` x
/// `height` pixels (`helio_light_api::binning` documents them).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct BufferLayout {
    max_local: u32,
    num_tiles_x: u32,
    num_tiles_y: u32,
    words_per_tile: u32,
    sorted_offset: u32,
    masks_offset: u32,
    remapped_offset: u32,
    total_words: u32,
}

impl BufferLayout {
    fn compute(width: u32, height: u32, requested_rows: u32) -> Self {
        let num_tiles_x = width.max(1).div_ceil(TILE_SIZE);
        let num_tiles_y = height.max(1).div_ceil(TILE_SIZE);
        let max_local = requested_rows
            .clamp(MIN_ZBIN_LOCAL_CAP, LIGHT_ZBIN_MAX_LOCAL)
            .next_power_of_two();
        let words_per_tile = max_local.div_ceil(32);
        let sorted_offset = LIGHT_ZBIN_PREFIX_WORDS;
        let masks_offset = sorted_offset + max_local;
        let remapped_offset = masks_offset + (num_tiles_x + num_tiles_y) * words_per_tile;
        Self {
            max_local,
            num_tiles_x,
            num_tiles_y,
            words_per_tile,
            sorted_offset,
            masks_offset,
            remapped_offset,
            total_words: remapped_offset + max_local,
        }
    }

    fn tiles(&self) -> u32 {
        self.num_tiles_x * self.num_tiles_y
    }

    /// The column and row masks: `(offset, length)` in bytes.
    fn mask_bytes(&self) -> (u64, u64) {
        (
            u64::from(self.masks_offset) * 4,
            u64::from(self.remapped_offset - self.masks_offset) * 4,
        )
    }
}

fn storage_entry(binding: u32, read_only: bool) -> wgpu::BindGroupLayoutEntry {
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

pub struct LightCullPass {
    decls: Vec<PortDecl>,
    io: LightCullPorts,
    prep_pipeline: helio_core::shader::DeferredCompute,
    prefix_pipeline: helio_core::shader::DeferredCompute,
    scatter_pipeline: helio_core::shader::DeferredCompute,
    counts_pipeline: helio_core::shader::DeferredCompute,
    bgl: wgpu::BindGroupLayout,
    prefix_bg_1: wgpu::BindGroup,
    params_buf: wgpu::Buffer,
    /// Packed `LIGHT_ZBIN_DATA` buffer (`array<u32>`).
    pub zbin_data: wgpu::Buffer,
    /// Per-16px-tile light counts (`TILE_COUNTS`), for perf overlay / cost view.
    pub tile_light_counts: wgpu::Buffer,
    visible_lights: wgpu::Buffer,
    bin_counts: wgpu::Buffer,
    bin_offsets: wgpu::Buffer,
    scatter_indirect: wgpu::Buffer,
    layout: BufferLayout,
    bind_group: Option<wgpu::BindGroup>,
    bind_group_key: Option<(wgpu::Buffer, u64, BufferLayout)>,
    cull_cache_key: Option<(u64, (u64, u64), u32, BufferLayout)>,
    width: u32,
    height: u32,
}

/// The culler's pins: the light list in, the binned grid, its buffer and the
/// per-tile counts out.
#[derive(Clone, Copy)]
pub struct LightCullPorts {
    pub lights: Port<Buffer>,
    pub zbins: Port<Value<LightZBinGrid>>,
    pub zbin_data: Port<Buffer>,
    pub tile_counts: Port<Buffer>,
}

impl Ports for LightCullPorts {
    fn declare(io: &mut Io) -> Self {
        Self {
            lights: io.scene(SCENE_LIGHTS),
            zbins: io.publish("light_zbins", LIGHT_ZBINS),
            zbin_data: io.publish("light_zbin_data", LIGHT_ZBIN_DATA),
            tile_counts: io.publish("tile_counts", TILE_COUNTS),
        }
    }
}

impl LightCullPass {
    pub fn new(device: &wgpu::Device, width: u32, height: u32) -> Self {
        let width = width.max(1);
        let height = height.max(1);
        let layout = BufferLayout::compute(width, height, MIN_ZBIN_LOCAL_CAP);

        let shader = helio_core::shader::module_with(
            device,
            "LightZBin Shader",
            helio_core::include_wgsl!("../shaders/light_zbin.wgsl"),
            &[LIGHT_LIST_SNIPPET],
        );

        let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("LightZBin BGL"),
            entries: &Self::bgl_entries(),
        });
        let prefix_bgl_1 = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("LightZBin Prefix BGL1"),
            entries: &Self::prefix_bgl_1_entries(),
        });
        let pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("LightZBin PL"),
            bind_group_layouts: &[Some(&bgl)],
            immediate_size: 0,
        });
        let prefix_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("LightZBin Prefix PL"),
            bind_group_layouts: &[Some(&bgl), Some(&prefix_bgl_1)],
            immediate_size: 0,
        });
        let make_pipe = |entry: &'static str, layout: &wgpu::PipelineLayout| {
            helio_core::shader::create_compute_pipeline_deferred(
                device,
                wgpu::ComputePipelineDescriptor {
                    label: Some(entry),
                    layout: Some(layout),
                    module: &shader,
                    entry_point: Some(entry),
                    compilation_options: Default::default(),
                    cache: None,
                },
            )
        };

        let params_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("LightZBin Params"),
            size: std::mem::size_of::<ZBinCullParams>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let zbin_data = Self::alloc_zbin_data(device, layout);
        let visible_lights = Self::alloc_visible(device, layout.max_local);
        let tile_light_counts = Self::alloc_counts(device, layout);
        let bin_counts = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("LightZBin BinCounts"),
            size: u64::from(LIGHT_ZBINS_COUNT) * 4,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let bin_offsets = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("LightZBin BinOffsets"),
            size: u64::from(LIGHT_ZBINS_COUNT) * 4,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let scatter_indirect = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("LightZBin ScatterIndirect"),
            size: 16,
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::INDIRECT
                | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let prefix_bg_1 = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("LightZBin Prefix BG1"),
            layout: &prefix_bgl_1,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: scatter_indirect.as_entire_binding(),
            }],
        });

        let (decls, io) = LightCullPorts::declared(Vec::new());
        Self {
            decls,
            io,
            prep_pipeline: make_pipe("zbin_prep", &pl),
            prefix_pipeline: make_pipe("zbin_prefix", &prefix_pl),
            scatter_pipeline: make_pipe("zbin_scatter", &pl),
            counts_pipeline: make_pipe("zbin_counts", &pl),
            bgl,
            prefix_bg_1,
            params_buf,
            zbin_data,
            tile_light_counts,
            visible_lights,
            bin_counts,
            bin_offsets,
            scatter_indirect,
            layout,
            bind_group: None,
            bind_group_key: None,
            cull_cache_key: None,
            width,
            height,
        }
    }

    fn bgl_entries() -> [wgpu::BindGroupLayoutEntry; 8] {
        [
            storage_entry(0, true),
            wgpu::BindGroupLayoutEntry {
                binding: 1,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            },
            storage_entry(2, true),
            storage_entry(3, false),
            storage_entry(4, false),
            storage_entry(5, false),
            storage_entry(6, false),
            storage_entry(7, false),
        ]
    }

    fn prefix_bgl_1_entries() -> [wgpu::BindGroupLayoutEntry; 1] {
        [storage_entry(0, false)]
    }

    fn alloc_zbin_data(device: &wgpu::Device, layout: BufferLayout) -> wgpu::Buffer {
        device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("LightZBin Data"),
            size: u64::from(layout.total_words) * 4,
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_DST
                | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        })
    }

    fn alloc_visible(device: &wgpu::Device, max_local: u32) -> wgpu::Buffer {
        device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("LightZBin VisibleStaging"),
            size: u64::from(max_local.max(1)) * VISIBLE_LIGHT_BYTES,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        })
    }

    fn alloc_counts(device: &wgpu::Device, layout: BufferLayout) -> wgpu::Buffer {
        device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("LightZBin TileCounts"),
            size: u64::from(layout.tiles()) * 4,
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_DST
                | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        })
    }

    fn ensure_layout(&mut self, device: &wgpu::Device, requested_rows: u32) {
        let wanted = BufferLayout::compute(self.width, self.height, requested_rows);
        if wanted != self.layout {
            self.zbin_data = Self::alloc_zbin_data(device, wanted);
            if wanted.max_local != self.layout.max_local {
                self.visible_lights = Self::alloc_visible(device, wanted.max_local);
            }
            self.layout = wanted;
            self.bind_group = None;
            self.bind_group_key = None;
            self.cull_cache_key = None;
        }
    }

    pub fn num_tiles_x(&self) -> u32 {
        self.layout.num_tiles_x
    }

    pub fn num_tiles_y(&self) -> u32 {
        self.layout.num_tiles_y
    }
}

impl RenderPass for LightCullPass {
    fn name(&self) -> &'static str {
        "LightCull"
    }

    fn ports(&self) -> &[PortDecl] {
        &self.decls
    }

    fn on_resize(&mut self, device: &wgpu::Device, size: helio_core::RenderSize) {
        let [w, h] = size.internal;
        let w = w.max(1);
        let h = h.max(1);
        if w == self.width && h == self.height {
            return;
        }
        self.width = w;
        self.height = h;
        self.layout = BufferLayout::compute(w, h, self.layout.max_local);
        self.tile_light_counts = Self::alloc_counts(device, self.layout);
        self.zbin_data = Self::alloc_zbin_data(device, self.layout);
        self.bind_group = None;
        self.bind_group_key = None;
        self.cull_cache_key = None;
    }

    fn publish(&self, ports: &mut PassIo<'_>) {
        ports.publish_buffer(self.io.zbin_data, &self.zbin_data);
        ports.publish_buffer(self.io.tile_counts, &self.tile_light_counts);
        ports.publish(
            self.io.zbins,
            LightZBinGrid {
                data: self.zbin_data.clone(),
                tile_light_counts: self.tile_light_counts.clone(),
                num_tiles_x: self.layout.num_tiles_x,
                num_tiles_y: self.layout.num_tiles_y,
            },
        );
    }

    fn prepare(&mut self, ctx: &PrepareContext) -> HelioResult<()> {
        helio_core::cpu_scope!("LightCull: prepare");
        let num_lights = ctx.rows(self.io.lights).map_or(0, |h| h.row_capacity());
        self.ensure_layout(ctx.device, num_lights);

        let z_near = ctx.camera_data.position_near[3].clamp(0.05, 10.0);
        let z_far = ctx.camera_data.forward_far[3].max(DEFAULT_Z_FAR);
        let z_inv_log_span = (LIGHT_ZBINS_COUNT as f32) / (z_far / z_near).log2().max(1.0);
        let params = ZBinCullParams {
            num_tiles_x: self.layout.num_tiles_x,
            num_tiles_y: self.layout.num_tiles_y,
            words_per_tile: self.layout.words_per_tile,
            num_lights,
            max_local: self.layout.max_local,
            screen_width: self.width,
            screen_height: self.height,
            sorted_offset: self.layout.sorted_offset,
            masks_offset: self.layout.masks_offset,
            remapped_offset: self.layout.remapped_offset,
            z_bin_count: LIGHT_ZBINS_COUNT,
            z_near,
            z_far,
            z_inv_log_span,
            _pad0: 0,
            _pad1: 0,
        };
        ctx.write_buffer(&self.params_buf, 0, bytemuck::bytes_of(&params));
        Ok(())
    }

    fn execute(&mut self, ctx: &mut PassContext) -> HelioResult<()> {
        helio_core::cpu_scope!("LightCull: execute");
        let scene_lights_handle = ctx.rows(self.io.lights);
        let num_lights = scene_lights_handle.as_ref().map_or(0, |h| h.row_capacity());
        if num_lights == 0 {
            let mut cmds = ctx.graphics_cmds();
            cmds.clear_buffer(
                &self.zbin_data,
                0,
                Some(u64::from(LIGHT_ZBIN_HEADER_WORDS) * 4),
            );
            cmds.clear_buffer(&self.tile_light_counts, 0, None);
            self.cull_cache_key = None;
            return Ok(());
        }
        let lights_handle = scene_lights_handle.expect("num_lights > 0");
        let lights_gen = (lights_handle.epoch, lights_handle.content_generation);
        let cache_key = (ctx.camera_generation, lights_gen, num_lights, self.layout);
        if self.cull_cache_key == Some(cache_key) {
            return Ok(());
        }
        self.cull_cache_key = Some(cache_key);

        let bg_key = (ctx.camera.clone(), lights_handle.epoch, self.layout);
        if self.bind_group_key.as_ref() != Some(&bg_key) {
            self.bind_group = Some(ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("LightZBin BG"),
                layout: &self.bgl,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: ctx.camera.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: self.params_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: lights_handle.buffer.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: self.zbin_data.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 4,
                        resource: self.visible_lights.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 5,
                        resource: self.bin_counts.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 6,
                        resource: self.bin_offsets.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 7,
                        resource: self.tile_light_counts.as_entire_binding(),
                    },
                ],
            }));
            self.bind_group_key = Some(bg_key);
        }

        let bg = self.bind_group.as_ref().unwrap();
        let mut cmds = ctx.graphics_cmds();
        // Clear header atomic counters (words 4..7), bin_counts, and the column and row masks.
        cmds.clear_buffer(&self.zbin_data, 16, Some(12));
        cmds.clear_buffer(&self.bin_counts, 0, None);
        let (masks_offset, masks_len) = self.layout.mask_bytes();
        cmds.clear_buffer(&self.zbin_data, masks_offset, Some(masks_len));

        ctx.begin_gpu_scope(&mut cmds, "LightZBin");
        {
            let mut pass = cmds.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("LightZBin Prep/Prefix"),
                timestamp_writes: None,
            });
            pass.set_bind_group(0, bg, &[]);

            // Stage 1: O(light_rows) classify, frustum-cull, project, histogram
            pass.set_pipeline(&self.prep_pipeline);
            pass.dispatch_workgroups(num_lights.div_ceil(256), 1, 1);

            // Stage 2: 1 workgroup prefix sum + header finalize + indirect args
            pass.set_pipeline(&self.prefix_pipeline);
            pass.set_bind_group(1, &self.prefix_bg_1, &[]);
            pass.dispatch_workgroups(1, 1, 1);
        }
        {
            // Separate compute pass so `scatter_indirect` transitions cleanly
            // from STORAGE_READ_WRITE to INDIRECT.
            let mut pass = cmds.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("LightZBin Scatter/Counts"),
                timestamp_writes: None,
            });
            pass.set_bind_group(0, bg, &[]);
            pass.set_pipeline(&self.scatter_pipeline);
            pass.dispatch_workgroups_indirect(&self.scatter_indirect, 0);

            // Stage 4: per-tile counts out of the column and row masks
            pass.set_pipeline(&self.counts_pipeline);
            pass.dispatch_workgroups(self.layout.tiles().div_ceil(COUNTS_WORKGROUP), 1, 1);
        }
        ctx.end_gpu_scope(&mut cmds, "LightZBin");
        Ok(())
    }
}

#[cfg(test)]
mod reflect_tests {
    use super::*;

    #[test]
    fn zbin_entry_points_match_hand_written_layouts() {
        let source = helio_core::shader::resolve_with(
            include_str!("../shaders/light_zbin.wgsl"),
            &[LIGHT_LIST_SNIPPET],
        );
        let bgl0 = LightCullPass::bgl_entries();
        let bgl1 = LightCullPass::prefix_bgl_1_entries();
        for entry in ["zbin_prep", "zbin_scatter", "zbin_counts"] {
            helio_core::shader::reflection::verify_entry_layout(&source, entry, &[(0, &bgl0)])
                .unwrap_or_else(|e| panic!("{e}"));
        }
        helio_core::shader::reflection::verify_entry_layout(
            &source,
            "zbin_prefix",
            &[(0, &bgl0), (1, &bgl1)],
        )
        .unwrap_or_else(|e| panic!("{e}"));
    }
}
