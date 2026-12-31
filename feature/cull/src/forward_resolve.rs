//! The forward lighting model's node at its own point
//! (`helio_frame_api::surface_route`): lights what the kinds with no forward
//! version drew into the G-buffer.
//!
//! It is the forward drawers' light ([`ForwardLighting`]) taken from a
//! G-buffer texel instead of a surface just drawn, so a voxel hill lit here and
//! a mesh on it lit in its drawer agree, and a forward frame runs none of the
//! deferred lighting's own passes (traced and denoised light, ambient
//! occlusion, reflections). Its cost is one full-screen draw, in the frames that
//! have such a kind to show.
//!
//! What is drawn through a portal's chain is lit where it is drawn, not where it
//! stands (the deferred lighting's view remaps).

use helio_core::graph::ports::{Io, Port, PortDecl, Ports, Texture};
use helio_core::graph::DescriptorContext;
use helio_core::shader::DeferredRender;
use helio_core::{
    Demands, PassContext, PortReads, PrepareContext, RenderPass, Result as HelioResult,
};
use helio_feature_api::ExtensionPoint;
use helio_frame_api::surface_route::SurfaceRoute;
use helio_frame_api::{color, gbuffer};
use helio_light_api::{ForwardLightPorts, ForwardLighting, FragmentRoom, FORWARD_LIGHT_GROUP};

/// Where the forward model's node joins the graph.
pub const POINT: ExtensionPoint = ExtensionPoint("lighting.model.forward");

/// What the pass binds itself: the cameras, the G-buffer and the depth.
pub(crate) const ROOM: FragmentRoom = FragmentRoom {
    storage_buffers: 1,
    sampled_textures: 7,
};

/// The G-buffer it lights, the scene colour it draws over and its light.
#[derive(Clone, Copy)]
pub struct ForwardResolvePorts {
    /// In the shader's binding order: albedo, normal, ORM, emissive, lobes,
    /// specular, depth.
    surface: [Port<Texture>; 7],
    color: Port<Texture>,
    light: ForwardLightPorts,
}

impl Ports for ForwardResolvePorts {
    fn declare(io: &mut Io) -> Self {
        Self {
            surface: [
                gbuffer::ALBEDO,
                gbuffer::NORMAL,
                gbuffer::ORM,
                gbuffer::EMISSIVE,
                gbuffer::LOBES,
                gbuffer::SPECULAR,
                gbuffer::DEPTH,
            ]
            .map(|column| io.read(column.name, column)),
            color: io.draw("color", color::SCENE_COLOR),
            light: ForwardLighting::declare(io),
        }
    }
}

/// Lights the G-buffer's surfaces as the forward drawers light theirs.
pub struct ForwardResolvePass {
    decls: Vec<PortDecl>,
    io: ForwardResolvePorts,
    light: ForwardLighting,
    layout: wgpu::BindGroupLayout,
    pipeline: DeferredRender,
    group: Option<(wgpu::Buffer, [wgpu::TextureView; 7], wgpu::BindGroup)>,
    /// What brings it into the frame, and what of that the log has named.
    route: Option<SurfaceRoute>,
    named: Vec<&'static str>,
}

impl ForwardResolvePass {
    /// `light` is made for [`ROOM`].
    pub fn new(
        device: &wgpu::Device,
        scene_color: wgpu::TextureFormat,
        light: ForwardLighting,
    ) -> Self {
        let colour = wgpu::TextureSampleType::Float { filterable: false };
        let packed = wgpu::TextureSampleType::Uint;
        let depth = wgpu::TextureSampleType::Depth;
        let entry = |binding, ty| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::FRAGMENT,
            ty,
            count: None,
        };
        let mut entries = vec![entry(
            0,
            wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Storage { read_only: true },
                has_dynamic_offset: false,
                min_binding_size: None,
            },
        )];
        let samples = [colour, packed, colour, packed, packed, packed, depth];
        entries.extend((1..).zip(samples).map(|(binding, sample_type)| {
            entry(
                binding,
                wgpu::BindingType::Texture {
                    sample_type,
                    view_dimension: wgpu::TextureViewDimension::D2,
                    multisampled: false,
                },
            )
        }));
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("Forward resolve BGL"),
            entries: &entries,
        });
        let mut groups = [None; FORWARD_LIGHT_GROUP as usize + 1];
        groups[0] = Some(&layout);
        groups[FORWARD_LIGHT_GROUP as usize] = Some(light.layout());
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("Forward resolve"),
            bind_group_layouts: &groups,
            immediate_size: 0,
        });
        let source = program();
        let mut snippets = ForwardLighting::snippets(light.parts());
        snippets.push(gbuffer::SURFACE_SNIPPET);
        let module =
            helio_core::shader::module_with(device, "Forward resolve", source.as_str(), &snippets);
        let pipeline = helio_core::shader::create_render_pipeline_deferred(
            device,
            wgpu::RenderPipelineDescriptor {
                label: Some("Forward resolve"),
                layout: Some(&pipeline_layout),
                vertex: wgpu::VertexState {
                    module: &module,
                    entry_point: Some("vs_main"),
                    compilation_options: Default::default(),
                    buffers: &[],
                },
                fragment: Some(wgpu::FragmentState {
                    module: &module,
                    entry_point: Some("fs_main"),
                    compilation_options: Default::default(),
                    targets: &[Some(scene_color.into())],
                }),
                primitive: Default::default(),
                depth_stencil: None,
                multisample: Default::default(),
                multiview_mask: None,
                cache: None,
            },
        );
        let (decls, io) = ForwardResolvePorts::declared(Vec::new());
        Self {
            decls,
            io,
            light,
            layout,
            pipeline,
            group: None,
            route: None,
            named: Vec::new(),
        }
    }

    /// Says in the log what `route` brings through the G-buffer.
    pub fn with_route(mut self, route: Option<SurfaceRoute>) -> Self {
        self.route = route;
        self
    }

    /// Each pass is named once, when it first draws.
    fn name_new(&mut self) {
        let Some(route) = &self.route else {
            return;
        };
        let (names, every_surface) = route.through_gbuffer();
        let new: Vec<_> = names
            .into_iter()
            .filter(|name| !self.named.contains(name))
            .collect();
        if new.is_empty() {
            return;
        }
        log::info!(
            "Forward: {} through the G-buffer because of {}",
            if every_surface {
                "every surface goes"
            } else {
                "only what they draw goes"
            },
            new.join(", "),
        );
        self.named.extend(new);
    }
}

/// The shader behind the markers of the light it takes.
pub(crate) fn program() -> String {
    [
        ForwardLighting::MARKERS,
        include_str!("../shaders/forward_resolve.wgsl"),
    ]
    .concat()
}

impl RenderPass for ForwardResolvePass {
    fn name(&self) -> &'static str {
        "ForwardResolve"
    }

    fn ports(&self) -> &[PortDecl] {
        &self.decls
    }

    fn render_pass_descriptor<'a>(
        &'a self,
        ctx: &DescriptorContext<'a>,
        storage: &'a mut helio_core::RenderFrameStorage,
    ) -> Option<wgpu::RenderPassDescriptor<'a>> {
        let color = storage.retain_boxed_slice(Box::new([Some(wgpu::RenderPassColorAttachment {
            view: ctx.ports.view(self.io.color),
            resolve_target: None,
            depth_slice: None,
            // The background is under it.
            ops: wgpu::Operations {
                load: wgpu::LoadOp::Load,
                store: wgpu::StoreOp::Store,
            },
        })]));
        Some(wgpu::RenderPassDescriptor {
            label: Some("ForwardResolve"),
            color_attachments: color,
            depth_stencil_attachment: None,
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        })
    }

    fn declare_frame_demands(&mut self, _ctx: &PrepareContext, demands: &mut Demands<'_>) {
        self.light.demand(&self.io.light, demands);
    }

    fn prepare(&mut self, ctx: &PrepareContext) -> HelioResult<()> {
        self.name_new();
        self.light.prepare(ctx, &self.io.light);
        Ok(())
    }

    fn execute(&mut self, ctx: &mut PassContext) -> HelioResult<()> {
        let views = self.io.surface.map(|port| ctx.view(port));
        let bound = self.group.as_ref();
        if bound.is_none_or(|(camera, last, _)| camera != ctx.camera || *last != views) {
            let mut entries = vec![wgpu::BindGroupEntry {
                binding: 0,
                resource: ctx.camera.as_entire_binding(),
            }];
            entries.extend(
                (1..)
                    .zip(&views)
                    .map(|(binding, view)| wgpu::BindGroupEntry {
                        binding,
                        resource: wgpu::BindingResource::TextureView(view),
                    }),
            );
            let group = ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("Forward resolve BG"),
                layout: &self.layout,
                entries: &entries,
            });
            self.group = Some((ctx.camera.clone(), views, group));
        }
        let light = self.light.bind_group(ctx, &self.io.light).clone();
        let (_, _, surface) = self.group.as_ref().expect("just bound");
        let mut pass = ctx.render_cmds().expect("a render pass");
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, surface, &[]);
        pass.set_bind_group(FORWARD_LIGHT_GROUP, &light, &[]);
        pass.draw(0..3, 0..1);
        Ok(())
    }
}
