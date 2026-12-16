//! O(lights) GPU z-binned light culling pass (`LIGHT_ZBINS`).
//!
//! Replaces the legacy `O(tiles x lights)` 64-light-cap tiled light culler with
//! a three-stage z-binned + tile-bitmask builder (`light_zbin.wgsl`):
//! - Stage 1 (`zbin_prep`, O(light_rows)): classifies directional vs local
//!   lights, populates portal-remapped live local lights, frustum-culls and
//!   projects visible local lights to screen tiles + 64 logarithmic z-bins.
//! - Stage 2 (`zbin_prefix`, 1 workgroup of 64): exclusive prefix sum over the
//!   64 bins, initializes z-bin `(min, max)` sentinels, writes the header and
//!   indirect scatter dispatch.
//! - Stage 3 (`zbin_scatter`, indirect O(visible_lights)): scatters visible
//!   local lights in sorted `min_bin` order, updates z-bin ranges, stamps
//!   per-tile bitmasks, and updates per-16px-tile `TILE_LIGHT_COUNTS`.
//!
//! Zero 64-light cap, zero CPU readback, and one compact `LIGHT_ZBIN_DATA`
//! storage buffer binding for every closed-form reader.

pub mod directional;
pub mod feature;
pub mod scene_rows;
pub use directional::{DirectionalLightsDerivation, DirectionalLightsPick};
pub use feature::LightCullFeature;

use bytemuck::{Pod, Zeroable};
use helio_core::graph::ResourceBuilder;
use helio_core::{PassContext, PrepareContext, RenderPass, Result as HelioResult};
use helio_light_api::*;
use pulsar_scenedb::gpu::BufferKey;

#[cfg(test)]
mod tests;

const MAX_ZBIN_LOCAL_CAP: u32 = 65_536;
const MIN_ZBIN_LOCAL_CAP: u32 = 256;
const DEFAULT_Z_FAR: f32 = 4096.0;
const VISIBLE_LIGHT_BYTES: u64 = 16;
const MAX_ZBIN_TARGET_BYTES: u64 = 32 * 1024 * 1024;

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct ZBinCullParams {
    num_tiles_x: u32,
    num_tiles_y: u32,
    tile_shift: u32,
    words_per_tile: u32,
    num_lights: u32,
    max_local: u32,
    screen_width: u32,
    screen_height: u32,
    counts_tiles_x: u32,
    counts_tiles_y: u32,
    sorted_offset: u32,
    masks_offset: u32,
    remapped_offset: u32,
    z_bin_count: u32,
    z_near: f32,
    z_far: f32,
    z_inv_log_span: f32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct BufferLayout {
    width: u32,
    height: u32,
    max_local: u32,
    tile_shift: u32,
    num_tiles_x: u32,
    num_tiles_y: u32,
    words_per_tile: u32,
    sorted_offset: u32,
    masks_offset: u32,
    remapped_offset: u32,
    total_words: u32,
}

impl BufferLayout {
    fn compute(width: u32, height: u32, requested_rows: u32, max_binding_bytes: u64) -> Self {
        let width = width.max(1);
        let height = height.max(1);
        let budget_bytes = MAX_ZBIN_TARGET_BYTES.min((max_binding_bytes / 2).max(1024 * 1024));
        let mut max_local = requested_rows
            .next_power_of_two()
            .clamp(MIN_ZBIN_LOCAL_CAP, MAX_ZBIN_LOCAL_CAP);
        loop {
            let words_per_tile = max_local.div_ceil(32);
            let mut fit = None;
            for shift in [4u32, 5, 6] {
                let tile_px = 1u32 << shift;
                let tx = width.div_ceil(tile_px);
                let ty = height.div_ceil(tile_px);
                let mask_words = u64::from(tx) * u64::from(ty) * u64::from(words_per_tile);
                let total_words =
                    u64::from(LIGHT_ZBIN_PREFIX_WORDS) + u64::from(max_local) * 2 + mask_words;
                if total_words * 4 <= budget_bytes {
                    fit = Some((shift, tx, ty, total_words as u32));
                    break;
                }
            }
            if let Some((shift, tx, ty, total_words)) = fit {
                let sorted_offset = LIGHT_ZBIN_PREFIX_WORDS;
                let masks_offset = sorted_offset + max_local;
                let remapped_offset = masks_offset + tx * ty * words_per_tile;
                return Self {
                    width,
                    height,
                    max_local,
                    tile_shift: shift,
                    num_tiles_x: tx,
                    num_tiles_y: ty,
                    words_per_tile,
                    sorted_offset,
                    masks_offset,
                    remapped_offset,
                    total_words,
                };
            }
            if max_local <= MIN_ZBIN_LOCAL_CAP {
                let tile_px = 1u32 << 6;
                let tx = width.div_ceil(tile_px);
                let ty = height.div_ceil(tile_px);
                let words_per_tile = max_local.div_ceil(32);
                let sorted_offset = LIGHT_ZBIN_PREFIX_WORDS;
                let masks_offset = sorted_offset + max_local;
                let remapped_offset = masks_offset + tx * ty * words_per_tile;
                let total_words = remapped_offset + max_local;
                return Self {
                    width,
                    height,
                    max_local,
                    tile_shift: 6,
                    num_tiles_x: tx,
                    num_tiles_y: ty,
                    words_per_tile,
                    sorted_offset,
                    masks_offset,
                    remapped_offset,
                    total_words,
                };
            }
            max_local /= 2;
        }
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
    prep_pipeline: helio_core::shader::DeferredCompute,
    prefix_pipeline: helio_core::shader::DeferredCompute,
    seed_counts_pipeline: helio_core::shader::DeferredCompute,
    scatter_pipeline: helio_core::shader::DeferredCompute,
    bgl: wgpu::BindGroupLayout,
    prefix_bg_1: wgpu::BindGroup,
    params_buf: wgpu::Buffer,
    /// Packed `LIGHT_ZBIN_DATA` buffer (`array<u32>`).
    pub zbin_data: wgpu::Buffer,
    /// Per-16px-tile light counts (`TILE_LIGHT_COUNTS`), for perf overlay / cost view.
    pub tile_light_counts: wgpu::Buffer,
    visible_lights: wgpu::Buffer,
    bin_counts: wgpu::Buffer,
    bin_offsets: wgpu::Buffer,
    scatter_indirect: wgpu::Buffer,
    layout: BufferLayout,
    max_binding_bytes: u64,
    bind_group: Option<wgpu::BindGroup>,
    bind_group_key: Option<(wgpu::Buffer, u64, BufferLayout)>,
    cull_cache_key: Option<(u64, (u64, u64), u32, BufferLayout)>,
    width: u32,
    height: u32,
    counts_tiles_x: u32,
    counts_tiles_y: u32,
}

impl LightCullPass {
    pub fn new(device: &wgpu::Device, width: u32, height: u32) -> Self {
        let width = width.max(1);
        let height = height.max(1);
        let max_binding_bytes = device.limits().max_storage_buffer_binding_size;
        let layout = BufferLayout::compute(width, height, MIN_ZBIN_LOCAL_CAP, max_binding_bytes);
        let counts_tiles_x = width.div_ceil(TILE_SIZE);
        let counts_tiles_y = height.div_ceil(TILE_SIZE);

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
        let tile_light_counts = Self::alloc_counts(device, counts_tiles_x, counts_tiles_y);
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

        Self {
            prep_pipeline: make_pipe("zbin_prep", &pl),
            prefix_pipeline: make_pipe("zbin_prefix", &prefix_pl),
            seed_counts_pipeline: make_pipe("zbin_seed_counts", &pl),
            scatter_pipeline: make_pipe("zbin_scatter", &pl),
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
            max_binding_bytes,
            bind_group: None,
            bind_group_key: None,
            cull_cache_key: None,
            width,
            height,
            counts_tiles_x,
            counts_tiles_y,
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
            size: (u64::from(layout.total_words) * 4).max(u64::from(LIGHT_ZBIN_PREFIX_WORDS) * 4),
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

    fn alloc_counts(device: &wgpu::Device, tx: u32, ty: u32) -> wgpu::Buffer {
        device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("LightZBin TileCounts"),
            size: (u64::from(tx.max(1)) * u64::from(ty.max(1)) * 4).max(16),
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_DST
                | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        })
    }

    fn ensure_layout(&mut self, device: &wgpu::Device, requested_rows: u32) {
        let wanted = BufferLayout::compute(
            self.width,
            self.height,
            requested_rows,
            self.max_binding_bytes,
        );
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

    pub fn tile_shift(&self) -> u32 {
        self.layout.tile_shift
    }
}

impl RenderPass for LightCullPass {
    fn scene_buffers(&self) -> &'static [&'static str] {
        &[helio_light_api::LIGHT_LIST]
    }

    fn name(&self) -> &'static str {
        "LightCull"
    }

    fn writes(&self) -> &'static [&'static str] {
        &[
            helio_light_api::LIGHT_ZBINS,
            helio_light_api::LIGHT_ZBIN_DATA,
            helio_light_api::TILE_LIGHT_COUNTS,
        ]
    }

    fn declare_resources(&self, builder: &mut ResourceBuilder) {
        builder.write_buffer(helio_light_api::LIGHT_ZBINS);
        builder.write_buffer(helio_light_api::LIGHT_ZBIN_DATA);
        builder.write_buffer(helio_light_api::TILE_LIGHT_COUNTS);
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
        self.counts_tiles_x = w.div_ceil(TILE_SIZE);
        self.counts_tiles_y = h.div_ceil(TILE_SIZE);
        self.tile_light_counts =
            Self::alloc_counts(device, self.counts_tiles_x, self.counts_tiles_y);
        let max_local = self.layout.max_local;
        self.layout = BufferLayout::compute(w, h, max_local, self.max_binding_bytes);
        self.zbin_data = Self::alloc_zbin_data(device, self.layout);
        self.bind_group = None;
        self.bind_group_key = None;
        self.cull_cache_key = None;
    }

    fn publish<'a>(&self, frame: &mut helio_core::ResourceRegistry<'a>) {
        // SAFETY: `self` is owned by the RenderGraph, which outlives the per-frame registry.
        let zbin_data: &'a wgpu::Buffer = unsafe { std::mem::transmute(&self.zbin_data) };
        let counts: &'a wgpu::Buffer = unsafe { std::mem::transmute(&self.tile_light_counts) };
        frame.write(
            helio_core::ResourceKey::new(helio_light_api::LIGHT_ZBIN_DATA),
            zbin_data,
            self.name(),
        );
        frame.write_buffer_binding(
            helio_light_api::LIGHT_ZBIN_DATA,
            &self.zbin_data,
            self.name(),
        );
        frame.write(
            helio_core::ResourceKey::new(helio_light_api::TILE_LIGHT_COUNTS),
            counts,
            self.name(),
        );
        frame.write_buffer_binding(
            helio_light_api::TILE_LIGHT_COUNTS,
            &self.tile_light_counts,
            self.name(),
        );
        frame.write(
            helio_core::ResourceKey::new(helio_light_api::LIGHT_ZBINS),
            LightZBinGrid {
                data: zbin_data,
                tile_light_counts: counts,
                num_tiles_x: self.layout.num_tiles_x,
                num_tiles_y: self.layout.num_tiles_y,
                tile_shift: self.layout.tile_shift,
            },
            self.name(),
        );
    }

    fn render_pass_descriptor<'a>(
        &'a self,
        _target: &'a wgpu::TextureView,
        _depth: &'a wgpu::TextureView,
        _resources: &'a helio_core::ResourceRegistry<'a>,
    ) -> Option<wgpu::RenderPassDescriptor<'a>> {
        None
    }

    fn prepare(&mut self, ctx: &PrepareContext) -> HelioResult<()> {
        helio_core::cpu_scope!("LightCull: prepare");
        let num_lights = ctx
            .scene_buffers
            .get(BufferKey::of(helio_light_api::LIGHT_LIST))
            .map_or(0, |h| h.row_capacity());
        self.ensure_layout(ctx.device, num_lights);

        let z_near = ctx.camera_data.position_near[3].clamp(0.05, 10.0);
        let z_far = ctx.camera_data.forward_far[3].max(DEFAULT_Z_FAR);
        let z_inv_log_span = (LIGHT_ZBINS_COUNT as f32) / (z_far / z_near).log2().max(1.0);
        let params = ZBinCullParams {
            num_tiles_x: self.layout.num_tiles_x,
            num_tiles_y: self.layout.num_tiles_y,
            tile_shift: self.layout.tile_shift,
            words_per_tile: self.layout.words_per_tile,
            num_lights,
            max_local: self.layout.max_local,
            screen_width: self.width,
            screen_height: self.height,
            counts_tiles_x: self.counts_tiles_x,
            counts_tiles_y: self.counts_tiles_y,
            sorted_offset: self.layout.sorted_offset,
            masks_offset: self.layout.masks_offset,
            remapped_offset: self.layout.remapped_offset,
            z_bin_count: LIGHT_ZBINS_COUNT,
            z_near,
            z_far,
            z_inv_log_span,
            _pad0: 0,
            _pad1: 0,
            _pad2: 0,
        };
        ctx.write_buffer(&self.params_buf, 0, bytemuck::bytes_of(&params));
        Ok(())
    }

    fn execute(&mut self, ctx: &mut PassContext) -> HelioResult<()> {
        helio_core::cpu_scope!("LightCull: execute");
        let scene_lights_handle = ctx
            .scene_buffers
            .get(BufferKey::of(helio_light_api::LIGHT_LIST));
        let num_lights = scene_lights_handle.map_or(0, |h| h.row_capacity());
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
        // Clear header atomic counters (words 4..7), bin_counts, and tile bitmasks.
        cmds.clear_buffer(&self.zbin_data, 16, Some(12));
        cmds.clear_buffer(&self.bin_counts, 0, None);
        let masks_byte_offset = u64::from(self.layout.masks_offset) * 4;
        let masks_byte_len = u64::from(self.layout.num_tiles_x)
            * u64::from(self.layout.num_tiles_y)
            * u64::from(self.layout.words_per_tile)
            * 4;
        if masks_byte_len > 0 {
            cmds.clear_buffer(&self.zbin_data, masks_byte_offset, Some(masks_byte_len));
        }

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

            // Stage 2b: seed per-16px-tile counts with directional light count
            let count_tiles = self.counts_tiles_x * self.counts_tiles_y;
            pass.set_pipeline(&self.seed_counts_pipeline);
            pass.dispatch_workgroups(count_tiles.div_ceil(64).max(1), 1, 1);
        }
        {
            // Separate compute pass so `scatter_indirect` transitions cleanly
            // from STORAGE_READ_WRITE to INDIRECT.
            let mut pass = cmds.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("LightZBin Scatter"),
                timestamp_writes: None,
            });
            pass.set_bind_group(0, bg, &[]);
            pass.set_pipeline(&self.scatter_pipeline);
            pass.dispatch_workgroups_indirect(&self.scatter_indirect, 0);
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
        for entry in ["zbin_prep", "zbin_seed_counts", "zbin_scatter"] {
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
