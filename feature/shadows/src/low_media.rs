//! The sun's side of the shadow the media in the scene cast (smoke): this
//! places the low part of the frame's sun transmittance
//! (`helio_frame_api::lighting::sun_transmittance`) round the camera along
//! the sun and empties it, before its casters draw into it. The lights own
//! it for the reason they own the solid casters' shadow views: it is a view
//! from one of them. Which media cast is not known here.
//!
//! In a graph with no caster it is not built; in frames where no caster has
//! a row it switches the part off and records nothing.

use helio_core::gpu_cache::GpuCache;
use helio_core::graph::ports::{Access, Buffer, Io, Opt, Port, PortDecl, Ports, Texture};
use helio_core::graph::SceneContent;
use helio_core::{PassContext, PortReads, RenderPass, Result as HelioResult};
use helio_frame_api::lighting::{sky, sun_transmittance};
use sun_transmittance::Maps;

/// The pass's ports.
#[expect(
    dead_code,
    reason = "declared so the graph orders the pass after its writer"
)]
pub struct LowMediaPorts {
    sun: Port<Buffer>,
    sky_frame: Opt<Buffer>,
    map: Port<Texture>,
    frame: Port<Buffer>,
}

impl Ports for LowMediaPorts {
    fn declare(io: &mut Io) -> Self {
        Self {
            sun: io.scene(helio_light_api::DIRECTIONAL_LIGHTS_ROW),
            sky_frame: io.maybe("sky_frame", sky::SKY_FRAME),
            map: io.modify(
                "sun_transmittance_map",
                sun_transmittance::MAP,
                Access::ColorAttachment,
            ),
            frame: io.modify(
                "sun_transmittance_frame",
                sun_transmittance::FRAME,
                Access::StorageReadWrite,
            ),
        }
    }
}

/// See the module docs.
pub struct LowMediaPass {
    maps: Maps,
    decls: Vec<PortDecl>,
    io: LowMediaPorts,
    layout: wgpu::BindGroupLayout,
    place: wgpu::ComputePipeline,
    empty: wgpu::RenderPipeline,
    /// Zeroed: no planet, so no sky.
    no_sky: wgpu::Buffer,
    /// A caster has a row this frame, and whether the part is on.
    live: bool,
    on: bool,
    cache: GpuCache,
}

const SNIPPETS: [helio_core::shader::ShaderSnippet; 5] = [
    helio_light_api::LIGHT_LIST_SNIPPET,
    helio_light_api::LIGHT_MAIN_SUN_SNIPPET,
    sky::SKY_SNIPPET,
    sun_transmittance::SNIPPET,
    sun_transmittance::WRITER_SNIPPET,
];

impl LowMediaPass {
    /// The pass over the graph's maps (`sun_transmittance::request`).
    pub fn new(device: &wgpu::Device, maps: Maps) -> Self {
        let entry = |binding, ty, bytes| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty,
                has_dynamic_offset: false,
                min_binding_size: std::num::NonZeroU64::new(bytes),
            },
            count: None,
        };
        let storage = |read_only| wgpu::BufferBindingType::Storage { read_only };
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("Low Media"),
            entries: &[
                entry(0, storage(true), 0),
                entry(1, storage(true), 0),
                entry(2, wgpu::BufferBindingType::Uniform, sky::SKY_FRAME_BYTES),
                entry(3, storage(false), sun_transmittance::FRAME_BYTES),
            ],
        });
        let module = helio_core::shader::module_with(
            device,
            "Low Media",
            helio_core::include_wgsl!("../shaders/low_media.wgsl"),
            &SNIPPETS,
        );
        let pipeline_layout = |layouts: &[Option<&wgpu::BindGroupLayout>]| {
            device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("Low Media"),
                bind_group_layouts: layouts,
                immediate_size: 0,
            })
        };
        let place = helio_core::shader::create_compute_pipeline(
            device,
            wgpu::ComputePipelineDescriptor {
                label: Some("Low Media Place"),
                layout: Some(&pipeline_layout(&[Some(&layout)])),
                module: &module,
                entry_point: Some("cs_place"),
                compilation_options: Default::default(),
                cache: None,
            },
        );
        let empty = helio_core::shader::create_render_pipeline(
            device,
            wgpu::RenderPipelineDescriptor {
                label: Some("Low Media Empty"),
                layout: Some(&pipeline_layout(&[])),
                vertex: wgpu::VertexState {
                    module: &module,
                    entry_point: Some("vs_empty"),
                    compilation_options: Default::default(),
                    buffers: &[],
                },
                fragment: Some(wgpu::FragmentState {
                    module: &module,
                    entry_point: Some("fs_empty"),
                    compilation_options: Default::default(),
                    targets: &[Some(sun_transmittance::FORMAT.into())],
                }),
                primitive: Default::default(),
                depth_stencil: None,
                multisample: Default::default(),
                multiview_mask: None,
                cache: None,
            },
        );
        let (decls, io) = LowMediaPorts::declared(Vec::new());
        Self {
            maps,
            decls,
            io,
            layout,
            place,
            empty,
            no_sky: device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("Low Media No Sky"),
                size: sky::SKY_FRAME_BYTES,
                usage: wgpu::BufferUsages::UNIFORM,
                mapped_at_creation: false,
            }),
            live: false,
            on: false,
            cache: GpuCache::new(),
        }
    }
}

fn bound(binding: u32, buffer: &wgpu::Buffer) -> wgpu::BindGroupEntry<'_> {
    wgpu::BindGroupEntry {
        binding,
        resource: buffer.as_entire_binding(),
    }
}

impl RenderPass for LowMediaPass {
    fn name(&self) -> &'static str {
        "LowMedia"
    }

    fn ports(&self) -> &[PortDecl] {
        &self.decls
    }

    /// Always: the maps are there for their other writer too.
    fn is_member(&mut self, scene: &mut SceneContent<'_>) -> bool {
        // Every buffer is asked: a reader answers only while it is asked.
        self.live = self
            .maps
            .casters
            .iter()
            .fold(false, |live, rows| scene.holds_rows(rows) | live);
        true
    }

    fn execute(&mut self, ctx: &mut PassContext) -> HelioResult<()> {
        let directional = ctx.rows(self.io.sun);
        let Some(directional) = directional.filter(|_| self.live) else {
            if std::mem::take(&mut self.on) {
                helio_core::upload::write_buffer(
                    ctx.queue,
                    &self.maps.frame,
                    sun_transmittance::MAPS_BYTES,
                    &[0u8; 16],
                );
            }
            return Ok(());
        };
        self.on = true;
        let sky_frame = ctx
            .try_buffer(self.io.sky_frame)
            .unwrap_or_else(|| self.no_sky.clone());
        self.cache.end_frame();
        let group = self.cache.bind_group(
            ctx.device,
            &wgpu::BindGroupDescriptor {
                label: Some("Low Media"),
                layout: &self.layout,
                entries: &[
                    bound(0, ctx.camera),
                    bound(1, &directional.buffer),
                    bound(2, &sky_frame),
                    bound(3, &self.maps.frame),
                ],
            },
        );
        let mut cmds = ctx.graphics_cmds();
        {
            let mut pass = cmds.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("Low Media Place"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.place);
            pass.set_bind_group(0, Some(&group), &[]);
            pass.dispatch_workgroups(1, 1, 1);
        }
        let mut pass = self.maps.draw_low(&mut cmds, "Low Media Empty");
        pass.set_pipeline(&self.empty);
        for cascade in 0..2 {
            Maps::low_viewport(&mut pass, cascade);
            pass.draw(0..3, 0..1);
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_shader_s_cascades_are_the_contract_s() {
        let source = include_str!("../shaders/low_media.wgsl");
        let [near, far] = sun_transmittance::LOW_HALF_METRES.map(|m| m / 1000.0);
        assert!(source.contains(&format!("const LOW_NEAR_KM: f32 = {near};")));
        assert!(source.contains(&format!("const LOW_FAR_KM: f32 = {far};")));
    }
}
