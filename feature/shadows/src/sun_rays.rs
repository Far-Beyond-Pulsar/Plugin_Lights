//! The primary sun's shadow by rays ([`SunMode::Rays`], setting
//! `shadows.sun_mode`): the quality tier above the cascaded shadow maps, and
//! the reference the maps' filtering is judged against.
//!
//! [`SunRayPass`] sends, from every surface of the G-buffer, a few rays a
//! frame towards points of the sun's disk (its angular size, the penumbra
//! tangent the lights publish with [`helio_light_api::DIRECTIONAL_LIGHTS`])
//! against the frame's acceleration structure, the one the mesh rays and GI
//! trace (`RenderEnvironment::tlas`). A ray that reaches the sun adds its
//! share; the lighting's temporal filter averages the frames, so the
//! penumbra is exact at every distance (hard at contact, as wide as the
//! disk makes it under a tall caster) with no depth bias, no texel and no
//! cascade seam. The result is the occluders'
//! [`DIRECTIONAL_VISIBILITY`], times an earlier occluder's term for the same
//! sun (terrain that is not in the acceleration structure); deferred
//! lighting takes it as the sun's whole shadow (`DeferredLightPass::
//! set_sun_traced`) where it holds the sun's direction, so those pixels read
//! no cascade at all.
//!
//! Only where the device has hardware ray queries ([`SunMode::traces`]); on
//! any other the node builds nothing and the maps stay the sun's shadow. A
//! frame without an acceleration structure (none published) leaves the
//! term unwritten, and the lighting reads the maps in it.
//!
//! Cut-outs (leaves, fences, decals: the meshes' `RAY_INSTANCE_MASKED`
//! segments, non-opaque in their BLAS) stop a ray only where their alpha says
//! the surface is, by the meshes' own test (`helio_mesh_api::RAY_CUT_OUT_SNIPPET`,
//! the materials' `vg_alpha`), as the raster cuts them; without the meshes or
//! the materials their stand-ins make every candidate opaque.
//!
//! **Cost** (internal pixels `P`, `s` rays): `P x s` ray queries of one
//! first-hit traversal each, plus a UV fetch and an alpha read for each
//! cut-out candidate a ray meets (at most `MAX_CUT_OUTS`, 16), and the
//! texture of 8 bytes a pixel. Nothing scales with lights or casters.

use std::sync::Mutex;

use bytemuck::{Pod, Zeroable};
use helio_core::graph::ResourceBuilder;
use helio_core::{PassContext, PrepareContext, RenderPass, Result as HelioResult};
use helio_feature_api::{pass_node, BuildEnv, NodeBuild, NodeDescriptor};
use helio_frame_api::lighting::{
    lighting_model, model, DIRECTIONAL_VISIBILITY, DIRECTIONAL_VISIBILITY_LIGHTS,
    DIRECTIONAL_VISIBILITY_LIGHTS_BYTES,
};
use helio_frame_api::rays::{RAY_TRANSMISSION, RAY_TRANSMISSION_SNIPPET};
use helio_frame_api::{FrameNode, Slot};
use helio_light_api::{DirectBuilt, ShadowSettings, SunMode, DIRECTIONAL_LIGHTS, LIGHT_LIST};

/// `SunRayParams` (sun_rays.wgsl).
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Params {
    size: [u32; 2],
    frame: u32,
    samples: u32,
    flags: [u32; 2],
    pixel_scale: f32,
    /// Cut-outs a ray alpha-tests at most (`ShadowSettings::sun_ray_cut_outs`).
    cut_outs: u32,
    /// Metres from the eye past which a pixel is not traced and the rays are no longer (0: no limit).
    range: f32,
    /// 1: past the range the canopy cover grid dims the sun.
    far_cover: u32,
    /// 1: the sun's rays count the canopy boxes.
    volumes: u32,
    /// Metres past which the cover stand-in dims the sun (`ShadowSettings::sun_far_cover_from`).
    cover_from: f32,
}

const PARAMS_BYTES: u64 = std::mem::size_of::<Params>() as u64;
const FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;

/// The sun's rays ([`crate`]).
pub struct SunRayPass {
    /// Whether this frame's sun is shadowed here, for the shadow allocator.
    traced: crate::SunTraced,
    samples: u32,
    cut_outs: u32,
    /// `Params::range`.
    range: f32,
    far_cover: bool,
    cover_from: f32,
    volumes: bool,
    pipeline: wgpu::ComputePipeline,
    layout: wgpu::BindGroupLayout,
    /// Group 1: the meshes' ray rows and pools, for the cut-out test.
    meshes_layout: wgpu::BindGroupLayout,
    /// Group 2: the cut-outs' alpha (`vg_alpha`: material rows, texture table).
    materials_layout: wgpu::BindGroupLayout,
    binding: helio_mats::MaterialBindingConfig,
    /// The materials' stand-in (a grey opaque row, a white table) where the
    /// frame has no material table; made on the first frame.
    stand_in: Option<helio_mats::MaterialStandIn>,
    params: wgpu::Buffer,
    /// Zeros bound where the frame publishes no sun row or transmission.
    no_rows: wgpu::Buffer,
    no_prior: wgpu::TextureView,
    dir_vis_lights: wgpu::Buffer,
    image: Mutex<Option<Image>>,
    cache: helio_core::gpu_cache::GpuCache,
    /// The materials' group, which holds the texture table.
    materials_group: helio_core::gpu_cache::BindGroupSlot,
    published: bool,
}

struct Image {
    size: [u32; 2],
    view: wgpu::TextureView,
}

fn entry(binding: u32, ty: wgpu::BindingType) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty,
        count: None,
    }
}

fn storage_buffer() -> wgpu::BindingType {
    wgpu::BindingType::Buffer {
        ty: wgpu::BufferBindingType::Storage { read_only: true },
        has_dynamic_offset: false,
        min_binding_size: None,
    }
}

fn texture(depth: bool, array: bool) -> wgpu::BindingType {
    wgpu::BindingType::Texture {
        sample_type: if depth {
            wgpu::TextureSampleType::Depth
        } else {
            wgpu::TextureSampleType::Float { filterable: false }
        },
        view_dimension: if array {
            wgpu::TextureViewDimension::D2Array
        } else {
            wgpu::TextureViewDimension::D2
        },
        multisampled: false,
    }
}

impl SunRayPass {
    /// `samples` rays a pixel a frame, each testing at most `cut_outs`
    /// cut-outs (`ShadowSettings`).
    /// Shares the flag the shadow allocator reads.
    pub fn with_sun_traced(mut self, traced: crate::SunTraced) -> Self {
        self.traced = traced;
        self
    }

    /// The distance from the eye the sun is traced within, metres (0: everywhere): past it a pixel
    /// is lit by the sun unshadowed, as the shadow maps leave a pixel past their distance, and a
    /// ray is no longer than it. Fades over the last fifth.
    pub fn with_range(mut self, metres: f32, far_cover: bool, volumes: bool) -> Self {
        self.range = metres.max(0.0);
        self.far_cover = far_cover;
        self.volumes = volumes;
        self
    }

    /// The distance past which the canopy cover stand-in dims the sun (0: everywhere), fading in over the
    /// fifth before it.
    pub fn with_cover_from(mut self, metres: f32) -> Self {
        self.cover_from = metres.max(0.0);
        self
    }

    pub fn new(device: &wgpu::Device, samples: u32, cut_outs: u32) -> Self {
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("Sun rays"),
            entries: &[
                entry(
                    0,
                    wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                ),
                entry(1, storage_buffer()),
                entry(2, texture(true, false)),
                entry(3, texture(false, false)),
                entry(4, texture(false, true)),
                entry(5, storage_buffer()),
                entry(
                    6,
                    wgpu::BindingType::AccelerationStructure {
                        vertex_return: false,
                    },
                ),
                entry(7, storage_buffer()),
                entry(
                    8,
                    wgpu::BindingType::StorageTexture {
                        access: wgpu::StorageTextureAccess::WriteOnly,
                        format: FORMAT,
                        view_dimension: wgpu::TextureViewDimension::D2Array,
                    },
                ),
                entry(9, storage_buffer()),
                entry(
                    10,
                    wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: false },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                ),
            ],
        });
        let meshes_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("Sun rays meshes"),
            entries: &(0..7)
                .map(|binding| entry(binding, storage_buffer()))
                .collect::<Vec<_>>(),
        });
        let binding = helio_mats::MaterialBindingConfig::for_device(device);
        let materials_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("Sun rays materials"),
            entries: &helio_mats::vg_alpha::layout_entries(binding, 1, wgpu::ShaderStages::COMPUTE),
        });
        let module =
            helio_core::shader::module_with(device, "Sun rays", &shader_source(binding), &SNIPPETS);
        let pipeline = helio_core::shader::create_compute_pipeline(
            device,
            wgpu::ComputePipelineDescriptor {
                label: Some("Sun rays"),
                layout: Some(
                    &device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                        label: Some("Sun rays"),
                        bind_group_layouts: &[
                            Some(&layout),
                            Some(&meshes_layout),
                            Some(&materials_layout),
                        ],
                        immediate_size: 0,
                    }),
                ),
                module: &module,
                entry_point: Some("cs_sun_rays"),
                compilation_options: Default::default(),
                cache: None,
            },
        );
        let buffer = |label: &str, size: u64, usage| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size,
                usage,
                mapped_at_creation: false,
            })
        };
        let no_prior = device
            .create_texture(&wgpu::TextureDescriptor {
                label: Some("Sun rays no prior"),
                size: wgpu::Extent3d {
                    width: 1,
                    height: 1,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: FORMAT,
                usage: wgpu::TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
                texture_binding_view_dimension: None,
            })
            .create_view(&wgpu::TextureViewDescriptor {
                dimension: Some(wgpu::TextureViewDimension::D2Array),
                ..Default::default()
            });
        let dir_vis_lights = buffer(
            "Sun rays directional visibility lights",
            DIRECTIONAL_VISIBILITY_LIGHTS_BYTES,
            wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::UNIFORM,
        );
        Self {
            traced: Default::default(),
            samples,
            cut_outs: cut_outs.min(SunMode::MAX_CUT_OUTS),
            range: 0.0,
            far_cover: false,
            cover_from: 0.0,
            volumes: false,
            pipeline,
            layout,
            meshes_layout,
            materials_layout,
            binding,
            stand_in: None,
            params: buffer(
                "Sun rays params",
                PARAMS_BYTES,
                wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            ),
            no_rows: buffer("Sun rays no rows", 256, wgpu::BufferUsages::STORAGE),
            no_prior,
            dir_vis_lights,
            image: Mutex::new(None),
            cache: helio_core::gpu_cache::GpuCache::new(),
            materials_group: Default::default(),
            published: false,
        }
    }
}

impl RenderPass for SunRayPass {
    fn name(&self) -> &'static str {
        "SunRays"
    }

    fn scene_buffers(&self) -> &'static [&'static str] {
        const LIST: &[&str] = &[
            DIRECTIONAL_LIGHTS,
            LIGHT_LIST,
            helio_mesh_api::MESH_VERTICES.name(),
            helio_mesh_api::MESH_INDICES.name(),
            helio_mats::MATERIALS.name(),
        ];
        LIST
    }

    fn reads(&self) -> &'static [&'static str] {
        &[
            helio_frame_api::gbuffer::GROUP,
            helio_frame_api::gbuffer::DEPTH,
            helio_core::resource_keys::RENDER_ENVIRONMENT,
        ]
    }

    fn writes(&self) -> &'static [&'static str] {
        &[DIRECTIONAL_VISIBILITY, DIRECTIONAL_VISIBILITY_LIGHTS]
    }

    fn declare_frame_demands(
        &mut self,
        ctx: &PrepareContext,
        _demands: &mut helio_core::FrameDemands,
    ) {
        // Not a demand of its own: tells the allocator, before it prepares,
        // whether this frame's sun is shadowed here.
        self.traced.set(
            ctx.registry
                .get::<helio_core::RenderEnvironment>(
                    helio_core::resource_keys::render_environment(),
                )
                .is_some_and(|environment| environment.tlas.is_some()),
        );
    }

    fn declare_resources(&self, builder: &mut ResourceBuilder) {
        // An earlier occluder's term, which this one multiplies.
        builder.read_optional(DIRECTIONAL_VISIBILITY);
        builder.read_optional(RAY_TRANSMISSION);
        // The cut-out test's inputs (stand-ins where absent).
        for name in [
            helio_mesh_api::RAY_INSTANCES,
            helio_mesh_api::RAY_PROXY_VERTICES,
            helio_mesh_api::RAY_PROXY_INDICES,
            helio_mesh_api::RAY_SKINNED_VERTICES,
            helio_mesh_api::RAY_CANOPY_COVER,
            helio_mats::MATERIAL_TEXTURES,
        ] {
            builder.read_optional(name);
        }
    }

    fn render_pass_descriptor<'a>(
        &'a self,
        _target: &'a wgpu::TextureView,
        _depth: &'a wgpu::TextureView,
        _resources: &'a helio_core::ResourceRegistry<'a>,
    ) -> Option<wgpu::RenderPassDescriptor<'a>> {
        None
    }

    fn on_resize(&mut self, _device: &wgpu::Device, _size: helio_core::RenderSize) {
        *self.image.get_mut().unwrap() = None;
    }

    fn prepare(&mut self, ctx: &PrepareContext) -> HelioResult<()> {
        let size = [ctx.width.max(1), ctx.height.max(1)];
        let p = ctx.camera_data.proj;
        let params = Params {
            size,
            frame: ctx.frame_num as u32,
            samples: self.samples,
            // Flags are set in `execute`, where the frame's bindings are.
            flags: [0, 0],
            pixel_scale: 2.0 / (p[5].abs().max(1e-12) * size[1] as f32),
            cut_outs: self.cut_outs,
            range: self.range,
            far_cover: u32::from(self.far_cover),
            volumes: u32::from(self.volumes),
            cover_from: self.cover_from,
        };
        ctx.write_buffer(&self.params, 0, bytemuck::bytes_of(&params));
        Ok(())
    }

    fn execute(&mut self, ctx: &mut PassContext) -> HelioResult<()> {
        self.published = false;
        let Some(gbuffer) = ctx.registry.read::<helio_core::ViewGroup<'_, 4>>(
            helio_core::ResourceKey::new(helio_frame_api::gbuffer::GROUP),
            "SunRays",
        ) else {
            return Ok(());
        };
        let Some(tlas) = ctx
            .registry
            .read::<helio_core::RenderEnvironment>(
                helio_core::resource_keys::render_environment(),
                "SunRays",
            )
            .and_then(|environment| environment.tlas)
        else {
            return Ok(());
        };
        let Some(sun) = ctx
            .scene_buffers
            .get(pulsar_scenedb::gpu::BufferKey::of(DIRECTIONAL_LIGHTS))
            .map(|handle| &handle.buffer)
        else {
            return Ok(());
        };
        let extent = ctx.depth.texture().size();
        let size = [extent.width, extent.height];
        let mut image = self.image.lock().unwrap();
        if image.as_ref().is_none_or(|i| i.size != size) {
            *image = Some(Image {
                size,
                view: ctx
                    .device
                    .create_texture(&wgpu::TextureDescriptor {
                        label: Some("Sun ray visibility"),
                        size: wgpu::Extent3d {
                            width: size[0],
                            height: size[1],
                            depth_or_array_layers: 1,
                        },
                        mip_level_count: 1,
                        sample_count: 1,
                        dimension: wgpu::TextureDimension::D2,
                        format: FORMAT,
                        usage: wgpu::TextureUsages::STORAGE_BINDING
                            | wgpu::TextureUsages::TEXTURE_BINDING,
                        view_formats: &[],
                        texture_binding_view_dimension: None,
                    })
                    .create_view(&wgpu::TextureViewDescriptor {
                        dimension: Some(wgpu::TextureViewDimension::D2Array),
                        ..Default::default()
                    }),
            });
        }
        let Some(image) = image.as_ref() else {
            return Ok(());
        };
        let prior = ctx.registry.texture_binding(DIRECTIONAL_VISIBILITY);
        let transmission = ctx
            .registry
            .get::<&wgpu::Buffer>(helio_core::ResourceKey::new(RAY_TRANSMISSION));
        // The two flags the shader reads (`SunRayParams::flags`).
        ctx.write_buffer(
            &self.params,
            16,
            bytemuck::bytes_of(&[
                u32::from(prior.is_some()),
                u32::from(transmission.is_some()),
            ]),
        );
        let lights_buf = ctx
            .scene_buffers
            .get(pulsar_scenedb::gpu::BufferKey::of(LIGHT_LIST))
            .map(|handle| &handle.buffer)
            .unwrap_or(&self.no_rows);
        self.cache.end_frame();
        let group = self.cache.bind_group(
            ctx.device,
            &wgpu::BindGroupDescriptor {
                label: Some("Sun rays"),
                layout: &self.layout,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: self.params.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: ctx.camera.as_entire_binding(),
                    },
                    view_entry(2, ctx.depth),
                    view_entry(3, gbuffer.views[1]),
                    view_entry(4, prior.unwrap_or(&self.no_prior)),
                    wgpu::BindGroupEntry {
                        binding: 5,
                        resource: sun.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 6,
                        resource: tlas.as_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 7,
                        resource: transmission.unwrap_or(&self.no_rows).as_entire_binding(),
                    },
                    view_entry(8, &image.view),
                    wgpu::BindGroupEntry {
                        binding: 9,
                        resource: lights_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 10,
                        resource: self.dir_vis_lights.as_entire_binding(),
                    },
                ],
            },
        );
        // The meshes' rows and pools and the materials' alpha, for the
        // cut-out test; stand-ins where a kind is absent.
        let named = |name: &'static str| {
            ctx.registry
                .get::<&wgpu::Buffer>(helio_core::ResourceKey::new(name))
                .map(|buffer| (*buffer).clone())
        };
        let pool = |key: helio_core::BufferKey| {
            ctx.scene_buffers
                .get(key)
                .map(|handle| handle.buffer.clone())
        };
        let meshes = [
            named(helio_mesh_api::RAY_INSTANCES),
            pool(helio_mesh_api::MESH_VERTICES.key()),
            pool(helio_mesh_api::MESH_INDICES.key()),
            named(helio_mesh_api::RAY_PROXY_VERTICES),
            named(helio_mesh_api::RAY_PROXY_INDICES),
            named(helio_mesh_api::RAY_SKINNED_VERTICES),
            named(helio_mesh_api::RAY_CANOPY_COVER),
        ]
        .map(|buffer| buffer.unwrap_or_else(|| self.no_rows.clone()));
        let meshes_entries: Vec<_> = meshes
            .iter()
            .enumerate()
            .map(|(binding, buffer)| wgpu::BindGroupEntry {
                binding: binding as u32,
                resource: buffer.as_entire_binding(),
            })
            .collect();
        let meshes_group = self.cache.bind_group(
            ctx.device,
            &wgpu::BindGroupDescriptor {
                label: Some("Sun rays meshes"),
                layout: &self.meshes_layout,
                entries: &meshes_entries,
            },
        );
        let stand_in = self
            .stand_in
            .get_or_insert_with(|| helio_mats::MaterialStandIn::new(ctx.device, ctx.queue));
        let rows = pool(helio_mats::MATERIALS.key());
        let textures = ctx
            .registry
            .get::<helio_mats::MaterialTextureBindings<'_>>(helio_mats::material_textures());
        let (rows, textures) = match (rows.as_ref(), textures) {
            (Some(rows), Some(textures)) => (rows, textures),
            _ => (stand_in.rows(), stand_in.textures()),
        };
        let materials_entries = helio_mats::vg_alpha::bind_entries(self.binding, 1, rows, textures);
        let materials_group = self.materials_group.get(
            ctx.device,
            &wgpu::BindGroupDescriptor {
                label: Some("Sun rays materials"),
                layout: &self.materials_layout,
                entries: &materials_entries,
            },
        );
        let mut cmds = ctx.graphics_cmds();
        let mut pass = cmds.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("Sun rays"),
            timestamp_writes: None,
        });
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, &group, &[]);
        pass.set_bind_group(1, &meshes_group, &[]);
        pass.set_bind_group(2, &materials_group, &[]);
        pass.dispatch_workgroups(size[0].div_ceil(8), size[1].div_ceil(8), 1);
        drop(pass);
        self.published = true;
        Ok(())
    }

    fn publish<'a>(&self, frame: &mut helio_core::ResourceRegistry<'a>) {
        if !self.published {
            return;
        }
        if let Some(image) = self.image.lock().unwrap().as_ref() {
            // SAFETY of lifetime: the registry takes the view for the frame
            // (`write_texture_binding`), as every pass that publishes a view
            // it owns does.
            frame.write_texture_binding(DIRECTIONAL_VISIBILITY, &image.view, self.name());
            frame.write_buffer_binding(
                DIRECTIONAL_VISIBILITY_LIGHTS,
                &self.dir_vis_lights,
                self.name(),
            );
        }
    }
}

/// `sun_rays.wgsl` with the cut-outs' alpha evaluator (`helio_mats::vg_alpha`,
/// group 2 from binding 1) in front, for `binding`'s device.
pub fn shader_source(binding: helio_mats::MaterialBindingConfig) -> String {
    use helio_mats::vg_alpha;
    format!(
        "{}{}\n{}\n{}",
        vg_alpha::module_header(binding),
        vg_alpha::bindings_wgsl(binding, 2, 1),
        vg_alpha::WGSL,
        include_str!("../shaders/sun_rays.wgsl")
    )
}

/// What the shader resolves (`//!use` markers).
pub const SNIPPETS: [helio_core::shader::ShaderSnippet; 7] = [
    RAY_TRANSMISSION_SNIPPET,
    helio_frame_api::rays::stream::SNIPPET,
    helio_light_api::LIGHT_LIST_SNIPPET,
    helio_mesh_api::RAY_ROWS_SNIPPET,
    helio_mesh_api::MESH_VERTEX_DECODE_SNIPPET,
    helio_mesh_api::RAY_SURFACE_SNIPPET,
    helio_mesh_api::RAY_CUT_OUT_SNIPPET,
];

fn view_entry(binding: u32, view: &wgpu::TextureView) -> wgpu::BindGroupEntry<'_> {
    wgpu::BindGroupEntry {
        binding,
        resource: wgpu::BindingResource::TextureView(view),
    }
}

fn enabled(env: &BuildEnv<'_>) -> Option<ShadowSettings> {
    let settings = env.setting::<ShadowSettings>().copied().unwrap_or_default();
    // The deferred lighting is what takes the term as the sun's shadow, and a
    // capture's view (a reflection, a mirror) shares neither its sun nor its
    // pixels.
    (settings.sun_mode == SunMode::Rays
        && helio_feature_api::ray_queries_supported(env)
        && lighting_model(env) == Some(model::DEFERRED)
        && helio_frame_api::view::view_of(env).is_primary())
    .then_some(settings)
}

fn build(build: &mut NodeBuild<'_, '_>) -> Result<(), String> {
    if build.env.shared(DirectBuilt::default).get().is_some() {
        build.env.shared(crate::SunTraced::default).set(true);
        return Ok(());
    }
    let Some(settings) = enabled(build.env) else {
        return Ok(());
    };
    debug_assert_eq!(settings.sun_mode, SunMode::Rays);
    let traced = build.env.shared(crate::SunTraced::default).clone();
    build.graph.add_pass(Box::new(
        SunRayPass::new(
            build.env.device,
            settings.sun_ray_samples.clamp(1, SunMode::MAX_SAMPLES),
            settings.sun_ray_cut_outs,
        )
        .with_sun_traced(traced)
        .with_range(
            settings.sun_ray_range,
            settings.sun_far_cover,
            settings.sun_volume_shadows,
        )
        .with_cover_from(settings.sun_far_cover_from),
    ));
    Ok(())
}

/// The sun rays node, registered by the shadow views feature.
pub(crate) fn node() -> NodeDescriptor {
    pass_node(
        "sun_rays",
        "Shadows: Sun Rays",
        "Passes: Lighting",
        "Traces rays from each surface to the sun disk against the frame acceleration structure: the primary sun shadow, exact at every distance. Builds nothing unless the sun shadow mode is rays and the device has ray queries.",
        build,
    )
    .in_slot(Slot::LightingInputs, 2)
}

#[cfg(test)]
mod range_tests {
    use super::*;

    /// `SunRayParams` (sun_rays.wgsl) is 48 bytes: the pad words fill its last 16-byte row.
    #[test]
    fn the_params_are_the_shaders_48_bytes() {
        assert_eq!(PARAMS_BYTES, 48);
        assert_eq!(std::mem::offset_of!(Params, range), 32);
        assert_eq!(std::mem::offset_of!(Params, far_cover), 36);
    }

    /// The sun is traced within the shadow distance by default, and the setting turns it off.
    #[test]
    fn the_sun_is_traced_to_two_kilometres_with_the_far_stand_in_on() {
        let settings = ShadowSettings::default();
        assert_eq!(settings.sun_ray_range, 2000.0);
        assert!(settings.sun_far_cover);
        assert!(!settings.sun_volume_shadows);
        assert_eq!(std::mem::offset_of!(Params, volumes), 40);
        assert_eq!(std::mem::offset_of!(Params, cover_from), 44);
        assert_eq!(settings.sun_far_cover_from, 1800.0);
    }
}
