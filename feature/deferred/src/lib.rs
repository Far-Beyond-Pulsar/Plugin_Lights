use bytemuck::{Pod, Zeroable};
use helio_core::graph::{ResourceBuilder, ResourceSize};
use helio_core::{
    DebugViewDescriptor, DebugViewLegend, DebugViewLegendStop, PassContext, PrepareContext,
    RenderPass, Result as HelioResult,
};
use helio_frame_api::lighting::sky::{
    sky_radiance_sampler as make_sky_radiance_sampler, sky_radiance_stand_in, SKY_FRAME,
    SKY_FRAME_BYTES, SKY_RADIANCE, SKY_RADIANCE_SNIPPET, SKY_SNIPPET, SKY_TABLE, SKY_TABLE_BYTES,
    SKY_TABLE_SNIPPET,
};
use helio_frame_api::lighting::{
    DIRECTIONAL_VISIBILITY, DIRECTIONAL_VISIBILITY_LIGHTS, DIRECTIONAL_VISIBILITY_LIGHTS_BYTES,
    ENVIRONMENT_CUBES, ENVIRONMENT_CUBES_SAMPLER, ENVIRONMENT_PROBES, INDIRECT_DIFFUSE,
    INDIRECT_SPECULAR_LAYERS, SUN_VISIBILITY, TRANSMISSION, VIEW_REMAPS, VIEW_REMAPS_BYTES,
    VIEW_REMAP_SPACES, VIEW_REMAP_SPACES_BYTES,
};
use helio_light_api::LIGHT_LIST;
use pulsar_scenedb::gpu::BufferKey;

mod components;
pub mod feature;
pub mod gpu_types;
#[cfg(feature = "host-rows")]
pub mod host_rows;
pub use components::REFLECTION_CAPTURES;
pub use components::{ReflectionCaptureRow, MAX_REFLECTION_CAPTURES};
pub use feature::DeferredLightingFeature;
pub use gpu_types::*;

/// Sampled textures visible to each deferred-light fragment entry point
/// (their pipeline layouts; a test counts them).
///
/// Base lighting uses eleven G-buffer/occlusion inputs (the depth, sun's
/// visibility and the indirect occlusion, near and far, included) and five
/// scene textures (the dynamic and static shadow atlases, the IES profiles,
/// the shadow transmittance, the shaped lights' closed-form table).
/// Composite lighting uses the same eleven group-1 inputs and four direct
/// textures (the denoised diffuse/specular signals and the directional
/// visibility array). Reflection composition uses nine G-buffer/occlusion
/// inputs (SSS and extra surface flags included for clearcoat sky
/// reflection), the environment cubes, two indirect-specular layers,
/// the transmission and the sky's radiance table.
pub const BASE_SAMPLED_TEXTURE_COUNT: u32 = 16;
pub const COMPOSITE_SAMPLED_TEXTURE_COUNT: u32 = 15;
pub const REFLECTION_SAMPLED_TEXTURE_COUNT: u32 = 14;
const _: () = assert!(BASE_SAMPLED_TEXTURE_COUNT <= 16);
const _: () = assert!(COMPOSITE_SAMPLED_TEXTURE_COUNT <= 16);
const _: () = assert!(REFLECTION_SAMPLED_TEXTURE_COUNT <= 16);

/// The snippets the lighting shader opts into: the frame's surface and its
/// BSDF (how a surface returns light), the sky, the lights' list and
/// incidence (how a light reaches a point), the shadow atlas.
const SHADER_SNIPPETS: &[helio_core::shader::ShaderSnippet] = &[
    helio_frame_api::gbuffer::SURFACE_SNIPPET,
    helio_frame_api::gbuffer::BSDF_SNIPPET,
    helio_frame_api::denoise::IRRADIANCE_SNIPPET,
    helio_frame_api::sampling::HASH_SNIPPET,
    helio_frame_api::rays::light_samples::SNIPPET,
    helio_light_api::LIGHT_INCIDENCE_SNIPPET,
    helio_frame_api::rays::stream::SNIPPET,
    helio_light_api::LIGHT_SHAPES_SNIPPET,
    helio_light_api::LIGHT_LTC_SNIPPET,
    SKY_SNIPPET,
    SKY_TABLE_SNIPPET,
    SKY_RADIANCE_SNIPPET,
    helio_frame_api::lighting::sky::SURFACE_AMBIENT_SNIPPET,
    helio_frame_api::lighting::sky::SURFACE_ENVIRONMENT_SNIPPET,
    helio_frame_api::lighting::INDIRECT_DIFFUSE_SNIPPET,
    helio_frame_api::lighting::INDIRECT_SPECULAR_SNIPPET,
    helio_frame_api::lighting::indirect_occlusion::SNIPPET,
    helio_light_api::LIGHT_LIST_SNIPPET,
    helio_light_api::LIGHT_ZBINS_SNIPPET,
    helio_light_api::SHADOW_ATLAS_SNIPPET,
    helio_light_api::SHADOW_LOOKUP_SNIPPET,
    helio_light_api::SHADOW_FILTER_SNIPPET,
    helio_light_api::CONTACT_SHADOW_SNIPPET,
];

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct DeferredGlobals {
    frame: u32,
    delta_time: f32,
    light_count: u32,
    ambient_intensity: f32,
    ambient_color: [f32; 4],
    debug_mode: u32,
    /// Number of tiles in the X dimension for tiled light culling.
    num_tiles_x: u32,
    /// Number of reflection captures in the capture storage buffer. Zero means
    /// the shader skips capture blending and falls straight through to the
    /// skylight cubemap.
    reflection_capture_count: u32,
    /// 0 on targets where `helio_core::REFLECTIONS_SUPPORTED` is false. Makes
    /// the shader skip the reflection-capture cube array along with the SSR and
    /// planar composites, so no reflection path contributes to indirect
    /// specular. Direct light and ambient are unaffected.
    enable_reflections: u32,
    /// 0 disables the environment-cubemap indirect specular term specifically.
    ///
    /// The cubemap is the *base* reflection layer — SSR and planar reflections
    /// only composite on top of it — so gating those two passes does not remove
    /// reflections from the image. This is the switch that does.
    enable_env_reflections: u32,
    /// Pads the struct to a 16-byte multiple, as WGSL requires of a uniform.
    measured_lighting_ms: f32,
    pixel_count: u32,
    /// How far contact shadows march (m; 0: none).
    contact_reach: f32,
    /// 1 while another pass paints the debug mode into the G-buffer albedo.
    unlit_albedo: u32,
    /// 1 when the primary sun's shadow is the traced visibility
    /// (`ShadowSettings::sun_mode`): a pixel that holds a term of the sun's
    /// visibility takes it as the sun's shadow and reads no cascade.
    sun_traced: u32,
    /// 1: a crown's light through its leaves is the broad lobe
    /// (`ShadowSettings::leaf_transmission_lobe`).
    leaf_transmission_lobe: u32,
    /// Not 0 while `fs_infinite` draws the infinite lights listed beside
    /// `directional_visibility` (set by `execute`, which knows); 2: with
    /// their contact shadows (`set_traced_contact`).
    infinite_separate: u32,
}

pub struct DeferredLightPass {
    pipeline: helio_core::shader::DeferredRender,
    composite_pipeline: helio_core::shader::DeferredRender,
    /// `fs_remapped`, drawn over the composite while the frame has view remaps.
    remapped_pipeline: helio_core::shader::DeferredRender,
    /// `fs_infinite`, added over `fs_main` with the composite's layouts.
    infinite_pipeline: helio_core::shader::DeferredRender,
    reflection_pipeline: helio_core::shader::DeferredRender,
    reflection_debug_pipeline: helio_core::shader::DeferredRender,
    globals_buf: wgpu::Buffer,
    shadow_config_buf: wgpu::Buffer,
    contact_reach: f32,
    traced_contact: bool,
    sun_traced: bool,
    direct_resampled: bool,
    leaf_transmission_lobe: bool,
    bgl_0: wgpu::BindGroupLayout,
    fallback_shadow_caster_counts: wgpu::Buffer,
    /// A zeroed `SkyFrame`: no atmosphere, bound until one publishes.
    fallback_atmosphere: wgpu::Buffer,
    fallback_sky_table: wgpu::Buffer,
    fallback_view_remaps: wgpu::Buffer,
    fallback_dir_vis_lights: wgpu::Buffer,
    fallback_dir_vis_view: wgpu::TextureView,
    /// The camera, caster counts, sky data, remap tables and directional visibility IDs bound in group 0.
    bind_group_0_key: Option<[wgpu::Buffer; 7]>,
    bgl_1: wgpu::BindGroupLayout,
    bgl_2: wgpu::BindGroupLayout,
    composite_bgl_2: wgpu::BindGroupLayout,
    bgl_3: wgpu::BindGroupLayout,
    reflection_bgl_1: wgpu::BindGroupLayout,
    reflection_bgl_2: wgpu::BindGroupLayout,
    bind_group_0: wgpu::BindGroup,
    bind_group_1: Option<wgpu::BindGroup>,
    bind_group_2: Option<wgpu::BindGroup>,
    composite_bind_group_2: Option<wgpu::BindGroup>,
    bind_group_3: Option<wgpu::BindGroup>,
    reflection_bind_group_1: Option<wgpu::BindGroup>,
    reflection_bind_group_2: Option<wgpu::BindGroup>,
    /// Views bound in `bind_group_1`, compared by resource identity: an
    /// address key can match a new view allocated where a freed one was
    /// (a recreated voxel renderer's sun texture read stale shadows).
    bind_group_1_key: Option<Vec<wgpu::TextureView>>,
    bind_group_2_key: Option<(
        usize,
        [wgpu::TextureView; 4],
        [wgpu::Sampler; 3],
        wgpu::Buffer,
    )>,
    composite_bind_group_2_key: Option<(usize, [wgpu::TextureView; 4])>,
    bind_group_3_key: Option<[wgpu::Buffer; 3]>,
    reflection_bind_group_1_key: Option<Vec<wgpu::TextureView>>,
    reflection_bind_group_2_key: Option<([wgpu::TextureView; 5], wgpu::Sampler, wgpu::Buffer)>,
    fallback_zbin_data: wgpu::Buffer,
    fallback_tile_counts: wgpu::Buffer,
    /// One pixel's indirect diffuse (none held): nothing publishes it.
    fallback_indirect_diffuse: wgpu::Buffer,
    pre_aa_format: wgpu::TextureFormat,
    fallback_shadow_view: wgpu::TextureView,
    fallback_static_shadow_view: wgpu::TextureView,
    /// Zeroed: no translucent casters filter any light.
    fallback_transmittance_view: wgpu::TextureView,
    fallback_shadow_sampler: wgpu::Sampler,
    shadow_depth_sampler: wgpu::Sampler,
    fallback_env_view: wgpu::TextureView,
    fallback_env_sampler: wgpu::Sampler,
    no_sky_radiance: wgpu::TextureView,
    sky_radiance_sampler: wgpu::Sampler,
    /// 1×1 black Rgba16Float: nothing adds transmission.
    fallback_transmission_view: wgpu::TextureView,
    /// Bound in place of `"environment_probes"` when no
    /// `ReflectionCaptureRow` has ever been inserted -- SceneDB is the
    /// only source this pass reads. `reflection_capture_count` is 0
    /// whenever this is bound, so it's never dereferenced.
    fallback_reflection_captures: wgpu::Buffer,
    /// 1×1 Rg16Float fallback for the G-buffer's surface channel: the plain tag.
    fallback_surface_view: wgpu::TextureView,
    /// 1×1 black Rgba16Float stand-ins for the indirect-specular layers
    /// (no coverage) and the sun's visibility.
    fallback_ssr_view: wgpu::TextureView,
    /// The occluders' visibility array and its first layer, the sun's, alone.
    occluded_sun: Option<(wgpu::TextureView, wgpu::TextureView)>,
    fallback_planar_view: wgpu::TextureView,
    fallback_direct_view: wgpu::TextureView,
    fallback_ies_view: wgpu::TextureView,
    /// The shaped lights' closed-form table (`helio_light_api::ltc_table`).
    ltc_table: wgpu::TextureView,
    /// The lights' IES profiles ([`helio_light_api::IesProfiles`]); the
    /// stand-in without.
    ies_profiles: Option<wgpu::TextureView>,
    ies_sampler: wgpu::Sampler,
    pub debug_mode: u32,
    /// [`RenderPass::set_unlit_debug_view`].
    unlit_debug_view: bool,
    /// Most recently completed GPU duration for this pass.
    measured_lighting_ms: f32,
    /// Whether the environment cubemap contributes indirect specular.
    pub enable_env_reflections: bool,
}

impl DeferredLightPass {
    pub fn new(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        camera_buf: &wgpu::Buffer,
        pre_aa_format: wgpu::TextureFormat,
    ) -> Self {
        // Fallback storage buffers used when LightCullPass is absent.
        let fallback_zbin_data = helio_light_api::zbin_stand_in(device);
        let fallback_tile_counts = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Deferred Fallback TileCounts"),
            size: 4,
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });
        let fallback_indirect_diffuse = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Deferred Fallback Indirect Diffuse"),
            size: 8,
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });
        let shader = helio_core::shader::module_with(
            device,
            "Deferred Lighting Shader",
            helio_core::include_wgsl!("../shaders/deferred_lighting.wgsl"),
            SHADER_SNIPPETS,
        );

        let globals_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Deferred Globals"),
            size: std::mem::size_of::<DeferredGlobals>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let shadow_config_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Shadow Config"),
            size: std::mem::size_of::<helio_light_api::ShadowConfig>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        queue.write_buffer(
            &shadow_config_buf,
            0,
            bytemuck::bytes_of(&helio_light_api::ShadowConfig::from_quality(
                helio_light_api::ShadowQuality::Medium,
            )),
        );

        let bgl_0 = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("DeferredLight BGL0"),
            entries: &group_0_layout(),
        });
        // Bound until view remaps are published; never read then, because only
        // remapped pixels index it.
        let fallback_view_remaps = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("DeferredLight No View Remaps"),
            size: VIEW_REMAPS_BYTES,
            usage: wgpu::BufferUsages::UNIFORM,
            mapped_at_creation: false,
        });
        let fallback_dir_vis_lights = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("DeferredLight No Directional Visibility Lights"),
            size: DIRECTIONAL_VISIBILITY_LIGHTS_BYTES,
            usage: wgpu::BufferUsages::UNIFORM,
            mapped_at_creation: false,
        });
        let fallback_dir_vis_view = device
            .create_texture(&wgpu::TextureDescriptor {
                label: Some("DeferredLight No Directional Visibility"),
                size: wgpu::Extent3d {
                    width: 1,
                    height: 1,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::Rgba16Float,
                usage: wgpu::TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
                texture_binding_view_dimension: None,
            })
            .create_view(&wgpu::TextureViewDescriptor {
                dimension: Some(wgpu::TextureViewDimension::D2Array),
                ..Default::default()
            });
        let fallback_atmosphere = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("DeferredLight No Atmosphere"),
            size: SKY_FRAME_BYTES,
            usage: wgpu::BufferUsages::UNIFORM,
            mapped_at_creation: false,
        });
        let fallback_sky_table = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("DeferredLight No Sky Table"),
            size: SKY_TABLE_BYTES,
            usage: wgpu::BufferUsages::UNIFORM,
            mapped_at_creation: false,
        });
        // Bound until ObjectBatch publishes its counts: claims casters in
        // both atlases, so both are sampled, as before the counts existed.
        let fallback_shadow_caster_counts = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("DeferredLight Shadow Caster Counts Fallback"),
            size: 16,
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: true,
        });
        fallback_shadow_caster_counts
            .slice(..)
            .get_mapped_range_mut()
            .expect("mapped at creation")
            .copy_from_slice(bytemuck::cast_slice(&[1u32, 1, 1, 0]));
        fallback_shadow_caster_counts.unmap();
        let bgl_1 = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("DeferredLight BGL1"),
            entries: &base_group_1_layout(),
        });
        let bgl_2 = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("DeferredLight BGL2"),
            entries: &base_group_2_layout(),
        });
        let composite_bgl_2 = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("DeferredComposite BGL2"),
            entries: &composite_group_2_layout(),
        });

        // Group 3: Z-binned light culling buffer, per-tile light counts (for
        // debug view 38), and per-pixel indirect diffuse.
        let bgl_3 = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("DeferredLight BGL3"),
            entries: &group_3_layout(),
        });

        // Reflection composition is a second draw in the same render pass. Its
        // deliberately narrow layouts keep each fragment stage within the
        // portable 16 sampled textures (see `BASE_SAMPLED_TEXTURE_COUNT`).
        let reflection_bgl_1 = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("DeferredReflection BGL1"),
            entries: &reflection_group_1_layout(),
        });
        let reflection_bgl_2 = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("DeferredReflection BGL2"),
            entries: &reflection_group_2_layout(),
        });

        let bind_group_0 = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("DeferredLight BG0"),
            layout: &bgl_0,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: camera_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: globals_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 7,
                    resource: shadow_config_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 8,
                    resource: fallback_shadow_caster_counts.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 9,
                    resource: fallback_atmosphere.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 10,
                    resource: fallback_sky_table.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 11,
                    resource: fallback_view_remaps.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 12,
                    resource: fallback_view_remaps.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 13,
                    resource: fallback_dir_vis_lights.as_entire_binding(),
                },
            ],
        });

        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("DeferredLight PL"),
            bind_group_layouts: &[Some(&bgl_0), Some(&bgl_1), Some(&bgl_2), Some(&bgl_3)],
            immediate_size: 0,
        });
        let pipeline = helio_core::shader::create_render_pipeline_deferred(
            device,
            wgpu::RenderPipelineDescriptor {
                label: Some("DeferredLight Pipeline"),
                layout: Some(&pipeline_layout),
                vertex: wgpu::VertexState {
                    module: &shader,
                    entry_point: Some("vs_main"),
                    compilation_options: Default::default(),
                    buffers: &[],
                },
                fragment: Some(wgpu::FragmentState {
                    module: &shader,
                    entry_point: Some("fs_main"),
                    compilation_options: Default::default(),
                    targets: &[Some(wgpu::ColorTargetState {
                        format: pre_aa_format,
                        blend: None,
                        write_mask: wgpu::ColorWrites::ALL,
                    })],
                }),
                primitive: wgpu::PrimitiveState {
                    topology: wgpu::PrimitiveTopology::TriangleList,
                    ..Default::default()
                },
                depth_stencil: None,
                multisample: wgpu::MultisampleState::default(),
                multiview_mask: None,
                cache: None,
            },
        );
        let composite_pipeline_layout =
            device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("DeferredComposite PL"),
                bind_group_layouts: &[
                    Some(&bgl_0),
                    Some(&bgl_1),
                    Some(&composite_bgl_2),
                    Some(&bgl_3),
                ],
                immediate_size: 0,
            });
        // `fs_main`'s bindings, over the composite: only remapped pixels.
        let remapped_pipeline = helio_core::shader::create_render_pipeline_deferred(
            device,
            wgpu::RenderPipelineDescriptor {
                label: Some("DeferredRemapped Pipeline"),
                layout: Some(&pipeline_layout),
                vertex: wgpu::VertexState {
                    module: &shader,
                    entry_point: Some("vs_main"),
                    compilation_options: Default::default(),
                    buffers: &[],
                },
                fragment: Some(wgpu::FragmentState {
                    module: &shader,
                    entry_point: Some("fs_remapped"),
                    compilation_options: Default::default(),
                    targets: &[Some(wgpu::ColorTargetState {
                        format: pre_aa_format,
                        blend: None,
                        write_mask: wgpu::ColorWrites::ALL,
                    })],
                }),
                primitive: wgpu::PrimitiveState {
                    topology: wgpu::PrimitiveTopology::TriangleList,
                    ..Default::default()
                },
                depth_stencil: None,
                multisample: wgpu::MultisampleState::default(),
                multiview_mask: None,
                cache: None,
            },
        );
        let composite_pipeline = helio_core::shader::create_render_pipeline_deferred(
            device,
            wgpu::RenderPipelineDescriptor {
                label: Some("DeferredComposite Pipeline"),
                layout: Some(&composite_pipeline_layout),
                vertex: wgpu::VertexState {
                    module: &shader,
                    entry_point: Some("vs_main"),
                    compilation_options: Default::default(),
                    buffers: &[],
                },
                fragment: Some(wgpu::FragmentState {
                    module: &shader,
                    entry_point: Some("fs_composite"),
                    compilation_options: Default::default(),
                    targets: &[Some(wgpu::ColorTargetState {
                        format: pre_aa_format,
                        blend: None,
                        write_mask: wgpu::ColorWrites::ALL,
                    })],
                }),
                primitive: wgpu::PrimitiveState {
                    topology: wgpu::PrimitiveTopology::TriangleList,
                    ..Default::default()
                },
                depth_stencil: None,
                multisample: wgpu::MultisampleState::default(),
                multiview_mask: None,
                cache: None,
            },
        );
        let additive = wgpu::BlendState {
            color: wgpu::BlendComponent {
                src_factor: wgpu::BlendFactor::One,
                dst_factor: wgpu::BlendFactor::One,
                operation: wgpu::BlendOperation::Add,
            },
            alpha: wgpu::BlendComponent {
                src_factor: wgpu::BlendFactor::Zero,
                dst_factor: wgpu::BlendFactor::One,
                operation: wgpu::BlendOperation::Add,
            },
        };
        let infinite_pipeline = helio_core::shader::create_render_pipeline_deferred(
            device,
            wgpu::RenderPipelineDescriptor {
                label: Some("DeferredInfinite Additive Pipeline"),
                layout: Some(&composite_pipeline_layout),
                vertex: wgpu::VertexState {
                    module: &shader,
                    entry_point: Some("vs_main"),
                    compilation_options: Default::default(),
                    buffers: &[],
                },
                fragment: Some(wgpu::FragmentState {
                    module: &shader,
                    entry_point: Some("fs_infinite"),
                    compilation_options: Default::default(),
                    targets: &[Some(wgpu::ColorTargetState {
                        format: pre_aa_format,
                        blend: Some(additive),
                        write_mask: wgpu::ColorWrites::ALL,
                    })],
                }),
                primitive: wgpu::PrimitiveState {
                    topology: wgpu::PrimitiveTopology::TriangleList,
                    ..Default::default()
                },
                depth_stencil: None,
                multisample: wgpu::MultisampleState::default(),
                multiview_mask: None,
                cache: None,
            },
        );
        let reflection_pipeline_layout =
            device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("DeferredReflection PL"),
                bind_group_layouts: &[
                    Some(&bgl_0),
                    Some(&reflection_bgl_1),
                    Some(&reflection_bgl_2),
                    Some(&bgl_3),
                ],
                immediate_size: 0,
            });
        let reflection_pipeline = helio_core::shader::create_render_pipeline_deferred(
            device,
            wgpu::RenderPipelineDescriptor {
                label: Some("DeferredReflection Additive Pipeline"),
                layout: Some(&reflection_pipeline_layout),
                vertex: wgpu::VertexState {
                    module: &shader,
                    entry_point: Some("vs_main"),
                    compilation_options: Default::default(),
                    buffers: &[],
                },
                fragment: Some(wgpu::FragmentState {
                    module: &shader,
                    entry_point: Some("fs_reflection"),
                    compilation_options: Default::default(),
                    targets: &[Some(wgpu::ColorTargetState {
                        format: pre_aa_format,
                        blend: Some(additive),
                        write_mask: wgpu::ColorWrites::ALL,
                    })],
                }),
                primitive: wgpu::PrimitiveState {
                    topology: wgpu::PrimitiveTopology::TriangleList,
                    ..Default::default()
                },
                depth_stencil: None,
                multisample: wgpu::MultisampleState::default(),
                multiview_mask: None,
                cache: None,
            },
        );
        let reflection_debug_pipeline = helio_core::shader::create_render_pipeline_deferred(
            device,
            wgpu::RenderPipelineDescriptor {
                label: Some("DeferredReflection Debug Pipeline"),
                layout: Some(&reflection_pipeline_layout),
                vertex: wgpu::VertexState {
                    module: &shader,
                    entry_point: Some("vs_main"),
                    compilation_options: Default::default(),
                    buffers: &[],
                },
                fragment: Some(wgpu::FragmentState {
                    module: &shader,
                    entry_point: Some("fs_reflection"),
                    compilation_options: Default::default(),
                    targets: &[Some(wgpu::ColorTargetState {
                        format: pre_aa_format,
                        blend: None,
                        write_mask: wgpu::ColorWrites::ALL,
                    })],
                }),
                primitive: wgpu::PrimitiveState {
                    topology: wgpu::PrimitiveTopology::TriangleList,
                    ..Default::default()
                },
                depth_stencil: None,
                multisample: wgpu::MultisampleState::default(),
                multiview_mask: None,
                cache: None,
            },
        );

        let (_fallback_shadow_tex, fallback_shadow_view) = fallback_shadow_texture(device);
        let (_fallback_static_shadow_tex, fallback_static_shadow_view) =
            fallback_shadow_texture(device);
        let fallback_transmittance_view = clear_transmittance_texture(device);
        let fallback_shadow_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("Deferred Fallback Shadow Sampler"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            address_mode_w: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            compare: Some(wgpu::CompareFunction::LessEqual),
            ..Default::default()
        });
        let shadow_depth_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("Shadow Depth Sampler (PCSS)"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            address_mode_w: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            compare: None, // No comparison - returns actual depth values for PCSS blocker search
            ..Default::default()
        });
        let no_sky_radiance = sky_radiance_stand_in(device);
        let sky_radiance_sampler = make_sky_radiance_sampler(device);
        let (_fallback_env_texture, fallback_env_view) = black_cube_texture(device, queue);
        let fallback_env_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("Deferred Env Sampler"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            address_mode_w: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::MipmapFilterMode::Nearest,
            ..Default::default()
        });
        let (_fallback_transmission_texture, fallback_transmission_view) =
            black_2d_texture(device, queue, "Deferred No Transmission");

        // Without the lights' IES profiles: their stand-in (the sampler's too).
        let fallback_ies_view = helio_light_api::ies_stand_in(device, queue);
        let ltc_table = helio_light_api::ltc_table(device, queue);
        let ies_sampler = helio_light_api::ies_sampler(device);

        let fallback_reflection_captures = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Fallback Reflection Captures"),
            size: std::mem::size_of::<crate::GpuReflectionCapture>() as u64,
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });

        // Fallback 1×1 black Rgba16Float SSR texture (no SSR available).
        let (_fallback_ssr_texture, fallback_ssr_view) =
            black_2d_texture(device, queue, "Deferred Fallback SSR");

        // Fallback 1×1 black Rgba16Float planar reflection texture.
        let (_fallback_planar_texture, fallback_planar_view) =
            black_2d_texture(device, queue, "Deferred Fallback Planar");

        // Fallback 1×1 black Rgba16Float direct denoised signal texture.
        let (_fallback_direct_texture, fallback_direct_view) =
            black_2d_texture(device, queue, "Deferred No Direct Signal");

        // Fallback 1×1 Rg16Float surface channel holding the plain tag.
        let fallback_surface_tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("Deferred Fallback Surface"),
            size: wgpu::Extent3d {
                width: 1,
                height: 1,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rg16Float,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
            texture_binding_view_dimension: None,
        });
        queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: &fallback_surface_tex,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            // The plain tag (-1, -1) as two f16s: a surface with no payload.
            &[0x00, 0xBC, 0x00, 0xBC],
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(4),
                rows_per_image: Some(1),
            },
            wgpu::Extent3d {
                width: 1,
                height: 1,
                depth_or_array_layers: 1,
            },
        );
        let fallback_surface_view = fallback_surface_tex.create_view(&Default::default());

        Self {
            pipeline,
            composite_pipeline,
            remapped_pipeline,
            infinite_pipeline,
            reflection_pipeline,
            reflection_debug_pipeline,
            globals_buf,
            shadow_config_buf,
            bgl_0,
            fallback_shadow_caster_counts,
            fallback_view_remaps,
            fallback_atmosphere,
            fallback_sky_table,
            fallback_dir_vis_lights,
            fallback_dir_vis_view,
            bind_group_0_key: None,
            bgl_1,
            bgl_2,
            composite_bgl_2,
            bgl_3,
            reflection_bgl_1,
            reflection_bgl_2,
            bind_group_0,
            bind_group_1: None,
            bind_group_2: None,
            composite_bind_group_2: None,
            bind_group_3: None,
            reflection_bind_group_1: None,
            reflection_bind_group_2: None,
            bind_group_1_key: None,
            bind_group_2_key: None,
            composite_bind_group_2_key: None,
            bind_group_3_key: None,
            reflection_bind_group_1_key: None,
            reflection_bind_group_2_key: None,
            fallback_zbin_data,
            fallback_tile_counts,
            fallback_indirect_diffuse,
            pre_aa_format,
            fallback_shadow_view,
            fallback_static_shadow_view,
            fallback_transmittance_view,
            fallback_shadow_sampler,
            shadow_depth_sampler,
            fallback_env_view,
            fallback_env_sampler,
            no_sky_radiance,
            sky_radiance_sampler,
            fallback_transmission_view,
            fallback_reflection_captures,
            fallback_surface_view,
            fallback_ssr_view,
            occluded_sun: None,
            fallback_planar_view,
            fallback_direct_view,
            fallback_ies_view,
            ltc_table,
            ies_profiles: None,
            ies_sampler,
            contact_reach: helio_light_api::ShadowSettings::default().contact_distance,
            traced_contact: true,
            sun_traced: false,
            direct_resampled: false,
            leaf_transmission_lobe: helio_light_api::ShadowSettings::default()
                .leaf_transmission_lobe,
            debug_mode: 0,
            unlit_debug_view: false,
            measured_lighting_ms: 0.0,
            enable_env_reflections: false,
        }
    }

    /// Set the debug visualisation mode:
    /// - 0  = normal PBR lighting
    /// - 10 = shadow factor greyscale (white=lit, black=shadowed)
    /// - 11 = raw shadow atlas depth slice 0 (unmipped, linear)
    ///
    /// Enable/disable the environment-cubemap indirect specular term.
    pub fn set_env_reflections(&mut self, enabled: bool) {
        self.enable_env_reflections = enabled;
    }

    pub fn set_debug_mode(&mut self, mode: u32) {
        self.debug_mode = mode;
    }

    /// Lights with an IES profile sample `profiles`' layers.
    pub fn set_ies_profiles(&mut self, profiles: Option<wgpu::TextureView>) {
        self.ies_profiles = profiles;
    }

    /// Set shadow quality at runtime (zero CPU cost per frame, one-time buffer write).
    /// How far the contact shadows of lights that cast them march (m; 0:
    /// none).
    /// Whether the primary sun's shadow is the traced sun visibility
    /// (`ShadowSettings::sun_mode`, built with the pass that traces it).
    /// `ShadowSettings::leaf_transmission_lobe`.
    pub fn set_leaf_transmission_lobe(&mut self, on: bool) {
        self.leaf_transmission_lobe = on;
    }

    pub fn set_sun_traced(&mut self, traced: bool) {
        self.sun_traced = traced;
    }

    /// Whether `DirectInfinite` + `DirectQuality::Resampled` owns the primary
    /// view's direct lighting composite even when `DirectPass` is dormant on
    /// scenes with zero local lights or emissives.
    pub fn set_direct_resampled(&mut self, resampled: bool) {
        self.direct_resampled = resampled;
    }

    pub fn set_contact_reach(&mut self, metres: f32) {
        self.contact_reach = metres.max(0.0);
    }

    /// Whether the infinite lights `fs_infinite` adds take their contact
    /// shadows beside their traced visibility.
    pub fn set_traced_contact(&mut self, on: bool) {
        self.traced_contact = on;
    }

    pub fn set_shadow_quality(
        &mut self,
        quality: helio_light_api::ShadowQuality,
        queue: &wgpu::Queue,
    ) {
        let config = helio_light_api::ShadowConfig::from_quality(quality);
        queue.write_buffer(&self.shadow_config_buf, 0, bytemuck::bytes_of(&config));
    }
}

impl RenderPass for DeferredLightPass {
    fn declare_frame_demands(
        &mut self,
        _ctx: &helio_core::PrepareContext,
        demands: &mut helio_core::FrameDemands,
    ) {
        // A view whose sun is not traced is shadowed by the maps.
        if !self.sun_traced {
            demands.demand(helio_light_api::SUN_SHADOW_MAPS);
        }
    }

    fn scene_buffers(&self) -> &'static [&'static str] {
        &[ENVIRONMENT_PROBES, LIGHT_LIST]
    }

    fn name(&self) -> &'static str {
        "DeferredLight"
    }

    /// Its cost view (debug mode 34) shows its own measured time.
    fn set_measured_gpu_ms(&mut self, milliseconds: f32) -> bool {
        let milliseconds = milliseconds.max(0.0);
        if (self.measured_lighting_ms - milliseconds).abs() < 0.001 {
            return false;
        }
        self.measured_lighting_ms = milliseconds;
        true
    }

    fn reads(&self) -> &'static [&'static str] {
        &[
            helio_frame_api::gbuffer::GROUP,
            helio_frame_api::gbuffer::SURFACE,
            helio_frame_api::gbuffer::SSS,
            helio_frame_api::gbuffer::EXTRA,
            helio_frame_api::gbuffer::DEPTH,
            SKY_FRAME,
            SKY_TABLE,
            SUN_VISIBILITY,
            helio_light_api::LIGHT_ZBIN_DATA,
            helio_light_api::TILE_LIGHT_COUNTS,
            INDIRECT_DIFFUSE,
            helio_core::resource_keys::RENDER_ENVIRONMENT,
            TRANSMISSION,
            helio_frame_api::color::SCENE_COLOR,
            INDIRECT_SPECULAR_LAYERS[0],
            INDIRECT_SPECULAR_LAYERS[1],
        ]
    }

    fn declare_resources(&self, builder: &mut ResourceBuilder) {
        builder.read_optional(helio_light_api::SHADOW_ATLAS);
        builder.read_optional(helio_light_api::STATIC_SHADOW_ATLAS);
        builder.read_optional(helio_light_api::SHADOW_SAMPLER);
        builder.read_optional(helio_light_api::SHADOW_TRANSMITTANCE);
        builder.read_optional(helio_light_api::SHADOW_CASTER_COUNTS);
        builder.read_optional(helio_light_api::SHADOW_MATRICES);
        builder.read_optional(helio_light_api::LIGHT_ZBINS);
        builder.read_optional(DIRECTIONAL_VISIBILITY);
        builder.read_optional(DIRECTIONAL_VISIBILITY_LIGHTS);
        builder.read_optional("direct_diffuse_denoised0");
        builder.read_optional("direct_diffuse_denoised1");
        builder.read_optional("direct_specular_denoised0");
        builder.read_optional(SKY_RADIANCE);
        builder.read_optional(helio_frame_api::lighting::indirect_occlusion::TEXTURE);
        builder.read_optional(helio_frame_api::lighting::indirect_occlusion::FAR);
        builder.write_color_raw(
            helio_frame_api::color::SCENE_COLOR,
            self.pre_aa_format,
            ResourceSize::MatchSurface,
        );
    }

    fn on_resize(&mut self, _device: &wgpu::Device, _size: helio_core::RenderSize) {}

    fn publish<'a>(&self, _frame: &mut helio_core::ResourceRegistry<'a>) {}

    fn prepare(&mut self, ctx: &PrepareContext) -> HelioResult<()> {
        let environment = ctx
            .registry
            .get::<helio_core::RenderEnvironment>(helio_core::resource_keys::render_environment());
        let (ambient_color, ambient_intensity) = if let Some(environment) = environment {
            (environment.ambient_color, environment.ambient_intensity)
        } else {
            ([0.5, 0.5, 0.6], 1.0) // Brighter fallback ambient: sky-blue tint
        };
        let globals = DeferredGlobals {
            frame: ctx.frame_num as u32,
            delta_time: ctx.delta_time,
            // The buffer's live row count: it grows with the scene, so any
            // constant either reads past its end or drops lights.
            light_count: ctx
                .scene_buffers
                .get(BufferKey::of(helio_light_api::LIGHT_LIST))
                .map_or(0, |lights| lights.row_capacity()),
            ambient_intensity,
            ambient_color: [ambient_color[0], ambient_color[1], ambient_color[2], 1.0],
            debug_mode: self.debug_mode,
            num_tiles_x: ctx.width.div_ceil(16),
            // SceneDB is the only reflection-capture source: fixed capacity,
            // not a live count -- see `MAX_REFLECTION_CAPTURES`'s doc.
            reflection_capture_count: if ctx
                .scene_buffers
                .contains(BufferKey::of(helio_frame_api::lighting::ENVIRONMENT_PROBES))
            {
                MAX_REFLECTION_CAPTURES
            } else {
                0
            },
            enable_reflections: helio_core::REFLECTIONS_SUPPORTED as u32,
            enable_env_reflections: self.enable_env_reflections as u32,
            measured_lighting_ms: self.measured_lighting_ms,
            pixel_count: ctx.width.saturating_mul(ctx.height).max(1),
            contact_reach: self.contact_reach,
            unlit_albedo: u32::from(self.unlit_debug_view),
            sun_traced: u32::from(self.sun_traced),
            leaf_transmission_lobe: u32::from(self.leaf_transmission_lobe),
            infinite_separate: 0,
        };
        ctx.write_buffer(&self.globals_buf, 0, bytemuck::bytes_of(&globals));
        Ok(())
    }

    fn render_pass_descriptor_with_storage<'a>(
        &'a self,
        _target: &'a wgpu::TextureView,
        _depth: &'a wgpu::TextureView,
        resources: &'a helio_core::ResourceRegistry<'a>,
        storage: &'a mut helio_core::RenderFrameStorage,
    ) -> Option<wgpu::RenderPassDescriptor<'a>> {
        let pre_aa_view = resources.read(
            helio_core::ResourceKey::new(helio_frame_api::color::SCENE_COLOR),
            "DeferredLight",
        )?;
        // Loaded: the graph's background pass has cleared `pre_aa`, and
        // reflections may have sampled it, before lighting covers it.
        let load_op = wgpu::LoadOp::Load;
        let color_attachments: &'a [Option<wgpu::RenderPassColorAttachment<'a>>] = storage
            .retain_boxed_slice(Box::new([Some(wgpu::RenderPassColorAttachment {
                view: pre_aa_view,
                resolve_target: None,
                depth_slice: None,
                ops: wgpu::Operations {
                    load: load_op,
                    store: wgpu::StoreOp::Store,
                },
            })]));
        Some(wgpu::RenderPassDescriptor {
            label: Some("DeferredLight"),
            color_attachments,
            depth_stencil_attachment: None,
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        })
    }

    fn execute(&mut self, ctx: &mut PassContext) -> HelioResult<()> {
        let gbuffer_opt = ctx.registry.read::<helio_core::ViewGroup<'_, 4>>(
            helio_core::ResourceKey::new(helio_frame_api::gbuffer::GROUP),
            "DeferredLight",
        );
        let gbuffer = gbuffer_opt.as_ref().ok_or_else(|| {
            helio_core::Error::InvalidPassConfig(
                "DeferredLight requires published gbuffer resources".to_string(),
            )
        })?;

        // The G-buffer's surface channel
        let surface_view = ctx
            .registry
            .get(helio_core::ResourceKey::new(
                helio_frame_api::gbuffer::SURFACE,
            ))
            .unwrap_or(&self.fallback_surface_view);

        // SSS/Extra data from GBuffer
        let sss_view = ctx
            .registry
            .get(helio_core::ResourceKey::new(helio_frame_api::gbuffer::SSS))
            .unwrap_or(&self.fallback_surface_view);
        let extra_view = ctx
            .registry
            .get(helio_core::ResourceKey::new(
                helio_frame_api::gbuffer::EXTRA,
            ))
            .unwrap_or(&self.fallback_surface_view);
        // The sun's visibility: occluders' and media's together, or where no
        // sky combines them (`SUN_VISIBILITY`'s contract) the occluders' own.
        // With traced infinite lights the occluders' array is read beside
        // their list instead, and may be smaller than the frame.
        let occluders = ctx.registry.texture_binding(DIRECTIONAL_VISIBILITY);
        if self.occluded_sun.as_ref().map(|(array, _)| array) != occluders {
            self.occluded_sun = occluders.map(|array| {
                let sun = array.texture().create_view(&wgpu::TextureViewDescriptor {
                    label: Some("DeferredLight Occluded Sun"),
                    dimension: Some(wgpu::TextureViewDimension::D2),
                    array_layer_count: Some(1),
                    ..Default::default()
                });
                (array.clone(), sun)
            });
        }
        let sun_visibility_view = ctx
            .registry
            .texture_binding(SUN_VISIBILITY)
            .or_else(|| {
                let (_, sun) = self.occluded_sun.as_ref()?;
                (!self.sun_traced).then_some(sun)
            })
            .unwrap_or(&self.fallback_ssr_view);
        // The budgeted infinite lights' visibility array (`directional_visibility`).
        let directional_visibility_view = ctx
            .registry
            .texture_binding(DIRECTIONAL_VISIBILITY)
            .unwrap_or(&self.fallback_dir_vis_view);
        // The frame's indirect occlusion; the 1x1 stand-in reads as nothing occluded.
        let occlusion_view = ctx
            .registry
            .texture_binding(helio_frame_api::lighting::indirect_occlusion::TEXTURE)
            .unwrap_or(&self.fallback_ssr_view);
        // The far occlusion; the 1x1 stand-in reads as the sky open.
        let far_occlusion_view = ctx
            .registry
            .texture_binding(helio_frame_api::lighting::indirect_occlusion::FAR)
            .unwrap_or(&self.fallback_ssr_view);

        let gbuffer_key: Vec<wgpu::TextureView> = [
            gbuffer.views[0],
            gbuffer.views[1],
            gbuffer.views[2],
            gbuffer.views[3],
            ctx.depth,
            surface_view,
            sss_view,
            extra_view,
            sun_visibility_view,
            occlusion_view,
            far_occlusion_view,
        ]
        .into_iter()
        .cloned()
        .collect();
        if self.bind_group_1_key.as_ref() != Some(&gbuffer_key) {
            self.bind_group_1 = Some(ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("DeferredLight BG1"),
                layout: &self.bgl_1,
                entries: &[
                    texture_view_entry(0, gbuffer.views[0]),
                    texture_view_entry(1, gbuffer.views[1]),
                    texture_view_entry(2, gbuffer.views[2]),
                    texture_view_entry(3, gbuffer.views[3]),
                    wgpu::BindGroupEntry {
                        binding: 4,
                        resource: wgpu::BindingResource::TextureView(ctx.depth),
                    },
                    // The G-buffer's surface channel (binding 7)
                    texture_view_entry(7, surface_view),
                    // SSS data (binding 8)
                    texture_view_entry(8, sss_view),
                    // Extra surface data (binding 9)
                    texture_view_entry(9, extra_view),
                    texture_view_entry(10, sun_visibility_view),
                    texture_view_entry(11, occlusion_view),
                    texture_view_entry(12, far_occlusion_view),
                ],
            }));
            self.bind_group_1_key = Some(gbuffer_key);
        }

        let reflection_gbuffer_key: Vec<wgpu::TextureView> = [
            gbuffer.views[1],
            gbuffer.views[2],
            gbuffer.views[3],
            ctx.depth,
            surface_view,
            sss_view,
            extra_view,
            occlusion_view,
            far_occlusion_view,
        ]
        .into_iter()
        .cloned()
        .collect();
        if self.reflection_bind_group_1_key.as_ref() != Some(&reflection_gbuffer_key) {
            self.reflection_bind_group_1 =
                Some(ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("DeferredReflection BG1"),
                    layout: &self.reflection_bgl_1,
                    entries: &[
                        texture_view_entry(1, gbuffer.views[1]),
                        texture_view_entry(2, gbuffer.views[2]),
                        texture_view_entry(3, gbuffer.views[3]),
                        wgpu::BindGroupEntry {
                            binding: 4,
                            resource: wgpu::BindingResource::TextureView(ctx.depth),
                        },
                        texture_view_entry(7, surface_view),
                        texture_view_entry(8, sss_view),
                        texture_view_entry(9, extra_view),
                        texture_view_entry(11, occlusion_view),
                        texture_view_entry(12, far_occlusion_view),
                    ],
                }));
            self.reflection_bind_group_1_key = Some(reflection_gbuffer_key);
        }

        let shadow_view = ctx
            .registry
            .get(helio_core::ResourceKey::new(helio_light_api::SHADOW_ATLAS))
            .unwrap_or(&self.fallback_shadow_view);
        let static_shadow_view = ctx
            .registry
            .get(helio_core::ResourceKey::new(
                helio_light_api::STATIC_SHADOW_ATLAS,
            ))
            .unwrap_or(&self.fallback_static_shadow_view);
        let transmittance_view = ctx
            .registry
            .get(helio_core::ResourceKey::new(
                helio_light_api::SHADOW_TRANSMITTANCE,
            ))
            .unwrap_or(&self.fallback_transmittance_view);
        let shadow_sampler = ctx
            .registry
            .get(helio_core::ResourceKey::new(
                helio_light_api::SHADOW_SAMPLER,
            ))
            .unwrap_or(&self.fallback_shadow_sampler);
        // Baked reflection cube array from the probe bake. Falls back to a 1×1
        // black cube array when nothing has been baked, which reads as "no
        // environment" rather than failing to bind.
        let env_view = ctx
            .registry
            .get(helio_core::ResourceKey::new(ENVIRONMENT_CUBES))
            .unwrap_or(&self.fallback_env_view);
        let env_sampler = ctx
            .registry
            .get(helio_core::ResourceKey::new(ENVIRONMENT_CUBES_SAMPLER))
            .unwrap_or(&self.fallback_env_sampler);

        // The sky's radiance table (the atmosphere's sky along a direction):
        // one texel, and no atmosphere to read, while nothing publishes it.
        let sky_view = ctx
            .registry
            .get::<&wgpu::TextureView>(helio_core::ResourceKey::new(SKY_RADIANCE))
            .unwrap_or(&self.no_sky_radiance);

        // Radiance media add (the frame's `transmission`).
        let transmission_view = ctx
            .registry
            .get(helio_core::ResourceKey::new(TRANSMISSION))
            .unwrap_or(&self.fallback_transmission_view);
        // SceneDB is the only reflection-capture source, resolved fresh by
        // key every frame -- see `ReflectionCaptureRow`'s doc.
        let reflection_captures_buf = ctx
            .scene_buffers
            .get(BufferKey::of(ENVIRONMENT_PROBES))
            .map(|handle| &handle.buffer)
            .unwrap_or(&self.fallback_reflection_captures);
        let ies_view = self
            .ies_profiles
            .as_ref()
            .unwrap_or(&self.fallback_ies_view);

        // The frame's indirect-specular layers, in composite order.
        let ssr_view = ctx
            .registry
            .get(helio_core::ResourceKey::new(INDIRECT_SPECULAR_LAYERS[0]))
            .unwrap_or(&self.fallback_ssr_view);
        let planar_view = ctx
            .registry
            .get(helio_core::ResourceKey::new(INDIRECT_SPECULAR_LAYERS[1]))
            .unwrap_or(&self.fallback_planar_view);

        // A view graph inherits its requester's resources, and the direct
        // signals are the requester's screen: only a view whose own graph
        // traces its lights (`sun_traced`) composites them, so a capture
        // shades every light itself.
        let has_direct_signals = ctx
            .registry
            .texture_view(helio_core::ResourceKey::new("direct_diffuse_denoised0"))
            .is_some();
        let use_composite = self.sun_traced
            && (has_direct_signals || self.direct_resampled)
            && ctx
                .registry
                .texture_view(helio_core::ResourceKey::new(DIRECTIONAL_VISIBILITY))
                .is_some()
            && !matches!(self.debug_mode, 10 | 11 | 38 | 50 | 51 | 52);
        // Traced infinite lights without the composite (the closed-form
        // setting, traced sun rays): `fs_main` has no slot for their array,
        // so they are added by a second draw in the lit views.
        let draw_infinite = !use_composite
            && self.sun_traced
            && !self.unlit_debug_view
            && matches!(self.debug_mode, 0 | 22 | 24)
            && ctx
                .registry
                .texture_view(helio_core::ResourceKey::new(DIRECTIONAL_VISIBILITY))
                .is_some()
            && ctx
                .registry
                .buffer_binding(DIRECTIONAL_VISIBILITY_LIGHTS)
                .is_some();
        // Through the graph's uploads, as `prepare` wrote the block: a queue
        // write would land before them, and the block's 0 over this word.
        let separate = match (draw_infinite, self.traced_contact) {
            (false, _) => 0u32,
            (true, false) => 1,
            (true, true) => 2,
        };
        ctx.write_buffer(
            &self.globals_buf,
            std::mem::offset_of!(DeferredGlobals, infinite_separate) as u64,
            bytemuck::bytes_of(&separate),
        );

        let lights_handle = ctx.scene_buffers.get(BufferKey::of(LIGHT_LIST));
        let lights_epoch = lights_handle.map_or(usize::MAX, |handle| handle.epoch as usize);
        let lights_buf = lights_handle
            .map(|handle| &handle.buffer)
            .unwrap_or(ctx.camera);
        if use_composite || draw_infinite {
            let dd0_view = ctx
                .registry
                .texture_view(helio_core::ResourceKey::new("direct_diffuse_denoised0"))
                .unwrap_or(&self.fallback_direct_view);
            let dd1_view = ctx
                .registry
                .texture_view(helio_core::ResourceKey::new("direct_diffuse_denoised1"))
                .unwrap_or(&self.fallback_direct_view);
            let ds0_view = ctx
                .registry
                .texture_view(helio_core::ResourceKey::new("direct_specular_denoised0"))
                .unwrap_or(&self.fallback_direct_view);
            let composite_key = (
                lights_epoch,
                [
                    dd0_view.clone(),
                    dd1_view.clone(),
                    ds0_view.clone(),
                    directional_visibility_view.clone(),
                ],
            );
            if self.composite_bind_group_2_key.as_ref() != Some(&composite_key) {
                self.composite_bind_group_2 =
                    Some(ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
                        label: Some("DeferredComposite BG2"),
                        layout: &self.composite_bgl_2,
                        entries: &[
                            wgpu::BindGroupEntry {
                                binding: 0,
                                resource: lights_buf.as_entire_binding(),
                            },
                            texture_view_entry(24, dd0_view),
                            texture_view_entry(25, dd1_view),
                            texture_view_entry(26, ds0_view),
                            texture_view_entry(27, directional_visibility_view),
                        ],
                    }));
                self.composite_bind_group_2_key = Some(composite_key);
            }
        }
        // The sampled direct light knows no portal remap: remapped pixels are
        // lit again in closed form over the composite.
        let draw_remapped = use_composite
            && ctx
                .registry
                .get::<&wgpu::Buffer>(helio_core::ResourceKey::new(VIEW_REMAPS))
                .is_some();
        if !use_composite || draw_remapped {
            let shadow_matrices_buf = ctx
                .registry
                .get::<helio_light_api::ShadowMatricesFrameData<'_>>(
                    helio_light_api::shadow_matrices(),
                )
                .map(|s| s.shadow_matrices)
                .unwrap_or(ctx.camera);
            let scene_key = (
                // SceneDB epoch, not this frame's handle address: a reallocated
                // lights buffer can land at the same address.
                lights_epoch,
                [
                    shadow_view.clone(),
                    static_shadow_view.clone(),
                    ies_view.clone(),
                    transmittance_view.clone(),
                ],
                [
                    shadow_sampler.clone(),
                    self.shadow_depth_sampler.clone(),
                    self.ies_sampler.clone(),
                ],
                shadow_matrices_buf.clone(),
            );
            if self.bind_group_2_key.as_ref() != Some(&scene_key) {
                self.bind_group_2 =
                    Some(ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
                        label: Some("DeferredLight BG2"),
                        layout: &self.bgl_2,
                        entries: &[
                            wgpu::BindGroupEntry {
                                binding: 0,
                                resource: lights_buf.as_entire_binding(),
                            },
                            wgpu::BindGroupEntry {
                                binding: 1,
                                resource: wgpu::BindingResource::TextureView(shadow_view),
                            },
                            wgpu::BindGroupEntry {
                                binding: 2,
                                resource: wgpu::BindingResource::Sampler(shadow_sampler),
                            },
                            wgpu::BindGroupEntry {
                                binding: 4,
                                resource: shadow_matrices_buf.as_entire_binding(),
                            },
                            wgpu::BindGroupEntry {
                                binding: 7,
                                resource: wgpu::BindingResource::Sampler(
                                    &self.shadow_depth_sampler,
                                ),
                            },
                            // Static shadow atlas (binding 11) — cached, only changes with Static topology
                            texture_view_entry(11, static_shadow_view),
                            // IES textures (binding 18) — from frame resources, fallback to identity
                            wgpu::BindGroupEntry {
                                binding: 18,
                                resource: wgpu::BindingResource::TextureView(ies_view),
                            },
                            // IES sampler (binding 19)
                            wgpu::BindGroupEntry {
                                binding: 19,
                                resource: wgpu::BindingResource::Sampler(&self.ies_sampler),
                            },
                            texture_view_entry(20, transmittance_view),
                            wgpu::BindGroupEntry {
                                binding: 21,
                                resource: wgpu::BindingResource::Sampler(
                                    &self.fallback_env_sampler,
                                ),
                            },
                            texture_view_entry(28, &self.ltc_table),
                        ],
                    }));
                self.bind_group_2_key = Some(scene_key);
            }
        }

        let reflection_scene_key = (
            [
                env_view.clone(),
                ssr_view.clone(),
                planar_view.clone(),
                transmission_view.clone(),
                sky_view.clone(),
            ],
            env_sampler.clone(),
            reflection_captures_buf.clone(),
        );
        if self.reflection_bind_group_2_key.as_ref() != Some(&reflection_scene_key) {
            self.reflection_bind_group_2 =
                Some(ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("DeferredReflection BG2"),
                    layout: &self.reflection_bgl_2,
                    entries: &[
                        texture_view_entry(3, env_view),
                        wgpu::BindGroupEntry {
                            binding: 6,
                            resource: wgpu::BindingResource::Sampler(env_sampler),
                        },
                        texture_view_entry(14, ssr_view),
                        wgpu::BindGroupEntry {
                            binding: 15,
                            resource: reflection_captures_buf.as_entire_binding(),
                        },
                        texture_view_entry(16, planar_view),
                        texture_view_entry(8, transmission_view),
                        texture_view_entry(22, sky_view),
                        wgpu::BindGroupEntry {
                            binding: 23,
                            resource: wgpu::BindingResource::Sampler(&self.sky_radiance_sampler),
                        },
                    ],
                }));
            self.reflection_bind_group_2_key = Some(reflection_scene_key);
        }

        // ── Bind group 3: Z-binned light culling + indirect diffuse ───────────
        let zbin_data = ctx
            .registry
            .buffer_binding(helio_light_api::LIGHT_ZBIN_DATA)
            .unwrap_or(&self.fallback_zbin_data);
        let tile_counts = ctx
            .registry
            .get::<&wgpu::Buffer>(helio_core::ResourceKey::new(
                helio_light_api::TILE_LIGHT_COUNTS,
            ))
            .unwrap_or(&self.fallback_tile_counts);
        // Indirect diffuse a pixel (the frame's `indirect_diffuse`).
        let gi_irradiance = ctx
            .registry
            .buffer_binding(INDIRECT_DIFFUSE)
            .unwrap_or(&self.fallback_indirect_diffuse);
        let tile_key = [
            zbin_data.clone(),
            tile_counts.clone(),
            gi_irradiance.clone(),
        ];
        if self.bind_group_3_key.as_ref() != Some(&tile_key) {
            self.bind_group_3 = Some(ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("DeferredLight BG3"),
                layout: &self.bgl_3,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: zbin_data.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: tile_counts.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: gi_irradiance.as_entire_binding(),
                    },
                ],
            }));
            self.bind_group_3_key = Some(tile_key);
        }

        // ── Bind group 0: camera, globals, shadow config, caster counts,
        //    atmosphere ─────────────────────────────────────────────────────
        let caster_counts = ctx
            .registry
            .get::<&wgpu::Buffer>(helio_core::ResourceKey::new(
                helio_light_api::SHADOW_CASTER_COUNTS,
            ))
            .unwrap_or(&self.fallback_shadow_caster_counts);
        let atmosphere = ctx
            .registry
            .get::<&wgpu::Buffer>(helio_core::ResourceKey::new(SKY_FRAME))
            .unwrap_or(&self.fallback_atmosphere);
        let sky_table = ctx
            .registry
            .get::<&wgpu::Buffer>(helio_core::ResourceKey::new(SKY_TABLE))
            .unwrap_or(&self.fallback_sky_table);
        // The frame's view table: inline views' pixels are lit in their
        // content's space.
        let view_remaps = ctx
            .registry
            .get::<&wgpu::Buffer>(helio_core::ResourceKey::new(VIEW_REMAPS))
            .map_or_else(
                || self.fallback_view_remaps.clone(),
                |buffer| buffer.clone(),
            );
        let remap_spaces = ctx
            .registry
            .buffer_binding(VIEW_REMAP_SPACES)
            .unwrap_or(&self.fallback_view_remaps);
        let dir_vis_lights = ctx
            .registry
            .buffer_binding(DIRECTIONAL_VISIBILITY_LIGHTS)
            .unwrap_or(&self.fallback_dir_vis_lights);
        let key_0 = [
            ctx.camera.clone(),
            caster_counts.clone(),
            atmosphere.clone(),
            sky_table.clone(),
            view_remaps.clone(),
            remap_spaces.clone(),
            dir_vis_lights.clone(),
        ];
        if self.bind_group_0_key.as_ref() != Some(&key_0) {
            self.bind_group_0 = ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("DeferredLight BG0"),
                layout: &self.bgl_0,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: ctx.camera.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: self.globals_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 7,
                        resource: self.shadow_config_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 8,
                        resource: caster_counts.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 9,
                        resource: atmosphere.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 10,
                        resource: sky_table.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 11,
                        resource: view_remaps.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 12,
                        resource: remap_spaces.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 13,
                        resource: dir_vis_lights.as_entire_binding(),
                    },
                ],
            });
            self.bind_group_0_key = Some(key_0);
        }

        let mut rp = ctx.render_cmds().unwrap();
        if use_composite {
            rp.set_pipeline(&self.composite_pipeline);
            rp.set_bind_group(0, &self.bind_group_0, &[]);
            rp.set_bind_group(1, self.bind_group_1.as_ref().unwrap(), &[]);
            rp.set_bind_group(2, self.composite_bind_group_2.as_ref().unwrap(), &[]);
            rp.set_bind_group(3, self.bind_group_3.as_ref().unwrap(), &[]);
        } else {
            rp.set_pipeline(&self.pipeline);
            rp.set_bind_group(0, &self.bind_group_0, &[]);
            rp.set_bind_group(1, self.bind_group_1.as_ref().unwrap(), &[]);
            rp.set_bind_group(2, self.bind_group_2.as_ref().unwrap(), &[]);
            rp.set_bind_group(3, self.bind_group_3.as_ref().unwrap(), &[]);
        }
        rp.draw(0..3, 0..1);
        if draw_remapped {
            rp.set_pipeline(&self.remapped_pipeline);
            rp.set_bind_group(2, self.bind_group_2.as_ref().unwrap(), &[]);
            rp.draw(0..3, 0..1);
        }
        if draw_infinite {
            rp.set_pipeline(&self.infinite_pipeline);
            rp.set_bind_group(2, self.composite_bind_group_2.as_ref().unwrap(), &[]);
            rp.draw(0..3, 0..1);
        }

        let reflection_pipeline = if matches!(self.debug_mode, 30 | 31) {
            &self.reflection_debug_pipeline
        } else {
            &self.reflection_pipeline
        };
        rp.set_pipeline(reflection_pipeline);
        rp.set_bind_group(0, &self.bind_group_0, &[]);
        rp.set_bind_group(1, self.reflection_bind_group_1.as_ref().unwrap(), &[]);
        rp.set_bind_group(2, self.reflection_bind_group_2.as_ref().unwrap(), &[]);
        rp.set_bind_group(3, self.bind_group_3.as_ref().unwrap(), &[]);
        rp.draw(0..3, 0..1);
        Ok(())
    }

    fn set_debug_mode(&mut self, mode: u32) {
        self.debug_mode = mode;
    }

    fn set_unlit_debug_view(&mut self, unlit: bool) {
        self.unlit_debug_view = unlit;
    }

    fn debug_views(&self) -> &'static [DebugViewDescriptor] {
        static VIEWS: &[DebugViewDescriptor] = &[
            DebugViewDescriptor {
                name: "Albedo Only",
                debug_mode: 4,
                description: "G-buffer albedo without lighting",
            },
            DebugViewDescriptor {
                name: "World Normals",
                debug_mode: 5,
                description: "World-space normals remapped to RGB",
            },
            DebugViewDescriptor {
                name: "Roughness",
                debug_mode: 6,
                description: "Material roughness as grayscale",
            },
            DebugViewDescriptor {
                name: "Metallic",
                debug_mode: 7,
                description: "Material metallic value as grayscale",
            },
            DebugViewDescriptor {
                name: "Material AO",
                debug_mode: 8,
                description: "Per-material ambient occlusion",
            },
            DebugViewDescriptor {
                name: "Emissive",
                debug_mode: 9,
                description: "Emissive material contribution",
            },
            DebugViewDescriptor {
                name: "Shadow Heatmap",
                debug_mode: 10,
                description: "Shadow factor: white=lit, black=shadowed. Magenta tint: too many lights here to evaluate them all",
            },
            DebugViewDescriptor {
                name: "Light Depth",
                debug_mode: 11,
                description: "Light-space depth projection",
            },
            DebugViewDescriptor {
                name: "Combined AO",
                debug_mode: 12,
                description: "The occlusion the lighting multiplies indirect light by: the material's (a traced surface's own included)",
            },
            DebugViewDescriptor {
                name: "Tile Light Count",
                debug_mode: 38,
                description: "Number of local and directional lights assigned to each 16×16 screen tile",
            },
            DebugViewDescriptor {
                name: "Specular F0",
                debug_mode: 13,
                description: "Base specular reflectance before Fresnel",
            },
            DebugViewDescriptor {
                name: "Surface Payload",
                debug_mode: 14,
                description: "The G-buffer surface payload a feature requested (a bake's lightmap UVs); gray means a tag (no payload)",
            },
            DebugViewDescriptor {
                name: "Subsurface Color",
                debug_mode: 15,
                description: "Authored subsurface scattering color",
            },
            DebugViewDescriptor {
                name: "Anisotropy",
                debug_mode: 16,
                description: "Anisotropic roughness axes and tangent rotation",
            },
            DebugViewDescriptor {
                name: "Surface Flags",
                debug_mode: 17,
                description: "Red=anisotropic, green=subsurface, blue=low specular",
            },
            DebugViewDescriptor {
                name: "Subsurface Radius",
                debug_mode: 18,
                description: "Subsurface scattering radius as grayscale",
            },
            DebugViewDescriptor {
                name: "Fresnel",
                debug_mode: 19,
                description: "Schlick specular Fresnel response at the current view angle",
            },
            DebugViewDescriptor {
                name: "Direct Lighting",
                debug_mode: 22,
                description: "Direct light contribution after shadowing",
            },
            DebugViewDescriptor {
                name: "Indirect Lighting",
                debug_mode: 23,
                description: "Diffuse indirect light: the sky ambient or the frame's indirect diffuse (GI probes, baked lightmaps)",
            },
            DebugViewDescriptor {
                name: "Lighting Only",
                debug_mode: 24,
                description: "Direct plus indirect diffuse lighting without emissive",
            },
            DebugViewDescriptor {
                name: "Emissive",
                debug_mode: 25,
                description: "Emissive material output",
            },
            DebugViewDescriptor {
                name: "Voxel Sun Visibility",
                debug_mode: 26,
                description: "Voxel sun-visibility factor sampled by deferred lighting",
            },
            DebugViewDescriptor {
                name: "GI Blend",
                debug_mode: 27,
                description: "Red=the frame's indirect-diffuse weight",
            },
            DebugViewDescriptor {
                name: "GI Irradiance",
                debug_mode: 28,
                description: "Irradiance / pi from the GI probes at each pixel (purple: none)",
            },
            DebugViewDescriptor {
                name: "GI vs Sky Ambient",
                debug_mode: 29,
                description: "What GI changes against the sky's ambient: green brighter, red darker (full at 3 stops), blue where no probe holds the point",
            },
            DebugViewDescriptor {
                name: "SSR Confidence",
                debug_mode: 30,
                description: "Coverage/confidence of screen-space reflection hits; black means no valid hit",
            },
            DebugViewDescriptor {
                name: "SSR Reflected Radiance",
                debug_mode: 31,
                description: "Raw reflected scene radiance before Fresnel and material weighting",
            },
            DebugViewDescriptor {
                name: "Light Complexity",
                debug_mode: 50,
                description: "Scalar heat map of directional lights and local lights within their attenuation radii",
            },
            DebugViewDescriptor {
                name: "Shader Complexity",
                debug_mode: 51,
                description: "Scalar heat map of per-surface light and material shader work, without lighting contrast",
            },
            DebugViewDescriptor {
                name: "GPU-Time-Weighted Shader Cost",
                debug_mode: 52,
                description: "Estimated absolute shader time contribution per pixel in microseconds, weighted by the last measured DeferredLight GPU duration",
            },
            DebugViewDescriptor {
                name: "Ray Trace vs Raster",
                debug_mode: 33,
                description: "Per-pixel source of the visible surface, as recorded where it was produced: warm = rasterized (orange hardware, yellow compute micro-raster, red dense-tile peel), cool = ray traced (cyan voxels, blue virtual-geometry ray queries)",
            },
        ];
        VIEWS
    }

    fn debug_view_category(&self, _debug_mode: u32) -> &'static str {
        "Lighting"
    }

    fn debug_view_legend(&self, debug_mode: u32) -> Option<DebugViewLegend> {
        static COLORS: &[DebugViewLegendStop] = &[
            DebugViewLegendStop {
                label: "0 µs/px",
                color: [0, 0, 255],
            },
            DebugViewLegendStop {
                label: "0.01 µs/px",
                color: [0, 255, 255],
            },
            DebugViewLegendStop {
                label: "0.03 µs/px",
                color: [0, 255, 0],
            },
            DebugViewLegendStop {
                label: "0.1 µs/px",
                color: [255, 255, 0],
            },
            DebugViewLegendStop {
                label: "0.5+ µs/px",
                color: [255, 0, 0],
            },
        ];
        static LIGHTS: &[DebugViewLegendStop] = &[
            DebugViewLegendStop {
                label: "0",
                color: [0, 0, 255],
            },
            DebugViewLegendStop {
                label: "2",
                color: [0, 255, 255],
            },
            DebugViewLegendStop {
                label: "4",
                color: [0, 255, 0],
            },
            DebugViewLegendStop {
                label: "6",
                color: [255, 255, 0],
            },
            DebugViewLegendStop {
                label: "8+",
                color: [255, 0, 0],
            },
        ];
        static WORK: &[DebugViewLegendStop] = &[
            DebugViewLegendStop {
                label: "0",
                color: [0, 0, 255],
            },
            DebugViewLegendStop {
                label: "8",
                color: [0, 255, 255],
            },
            DebugViewLegendStop {
                label: "16",
                color: [0, 255, 0],
            },
            DebugViewLegendStop {
                label: "24",
                color: [255, 255, 0],
            },
            DebugViewLegendStop {
                label: "32+",
                color: [255, 0, 0],
            },
        ];
        static TILE_LIGHTS: &[DebugViewLegendStop] = &[
            DebugViewLegendStop {
                label: "0",
                color: [0, 0, 255],
            },
            DebugViewLegendStop {
                label: "16",
                color: [0, 255, 255],
            },
            DebugViewLegendStop {
                label: "32",
                color: [0, 255, 0],
            },
            DebugViewLegendStop {
                label: "48",
                color: [255, 255, 0],
            },
            DebugViewLegendStop {
                label: "64+",
                color: [255, 0, 0],
            },
        ];

        // Colours match `deferred_lighting.wgsl` (classic, voxel) and the virtual
        // geometry debug pass (`DBG_RVR_*` in `vg_debug.wgsl`).
        static RAY_VS_RASTER: &[DebugViewLegendStop] = &[
            DebugViewLegendStop {
                label: "Raster: hardware (classic, VG tier 1)",
                color: [255, 92, 20],
            },
            DebugViewLegendStop {
                label: "Raster: compute micro-raster (VG tier 2)",
                color: [255, 217, 26],
            },
            DebugViewLegendStop {
                label: "Raster: dense-tile depth peel (VG tier 3)",
                color: [230, 26, 26],
            },
            DebugViewLegendStop {
                label: "Ray traced: voxels",
                color: [31, 199, 255],
            },
            DebugViewLegendStop {
                label: "Ray traced: VG ray query (tier 3)",
                color: [77, 102, 255],
            },
        ];

        match debug_mode {
            33 => Some(DebugViewLegend {
                title: "Ray trace vs raster",
                unit: "",
                stops: RAY_VS_RASTER,
            }),
            38 => Some(DebugViewLegend {
                title: "Lights per screen tile",
                unit: "lights",
                stops: TILE_LIGHTS,
            }),
            50 => Some(DebugViewLegend {
                title: "Light complexity",
                unit: "lights",
                stops: LIGHTS,
            }),
            51 => Some(DebugViewLegend {
                title: "Shader complexity",
                unit: "work units",
                stops: WORK,
            }),
            52 => Some(DebugViewLegend {
                title: "Estimated GPU time per pixel",
                unit: "µs / pixel",
                stops: COLORS,
            }),
            _ => None,
        }
    }
}

/// Base lighting, group 1: the G-buffer, screen AO and voxel sun visibility.
fn base_group_1_layout() -> Vec<wgpu::BindGroupLayoutEntry> {
    vec![
        texture_entry(0, wgpu::TextureSampleType::Float { filterable: false }),
        texture_entry(1, wgpu::TextureSampleType::Float { filterable: false }),
        texture_entry(2, wgpu::TextureSampleType::Float { filterable: false }),
        texture_entry(3, wgpu::TextureSampleType::Float { filterable: false }),
        wgpu::BindGroupLayoutEntry {
            binding: 4,
            visibility: wgpu::ShaderStages::FRAGMENT,
            ty: wgpu::BindingType::Texture {
                sample_type: wgpu::TextureSampleType::Depth,
                view_dimension: wgpu::TextureViewDimension::D2,
                multisampled: false,
            },
            count: None,
        },
        // The G-buffer's surface channel (binding 7, Rg16Float)
        texture_entry(7, wgpu::TextureSampleType::Float { filterable: false }),
        // SSS data: subsurface_color.rgb + subsurface_radius (Rgba16Float)
        texture_entry(8, wgpu::TextureSampleType::Float { filterable: false }),
        // Extra surface data: roughness_aniso_x, roughness_aniso_y, aniso_rotation, bitcast<f32>(flags) (Rgba16Float)
        texture_entry(9, wgpu::TextureSampleType::Float { filterable: false }),
        texture_entry(10, wgpu::TextureSampleType::Float { filterable: false }),
        // The frame's indirect occlusion (binding 11) and far occlusion (12)
        texture_entry(11, wgpu::TextureSampleType::Float { filterable: false }),
        texture_entry(12, wgpu::TextureSampleType::Float { filterable: false }),
    ]
}

/// Composite lighting, group 2: lights, the direct pass's denoised
/// diffuse (YCoCg + directional gradients) and demodulated specular outputs,
/// and the budgeted infinite lights' visibility array.
fn composite_group_2_layout() -> Vec<wgpu::BindGroupLayoutEntry> {
    vec![
        storage_entry(0),
        texture_entry(24, wgpu::TextureSampleType::Float { filterable: false }),
        texture_entry(25, wgpu::TextureSampleType::Float { filterable: false }),
        texture_entry(26, wgpu::TextureSampleType::Float { filterable: false }),
        wgpu::BindGroupLayoutEntry {
            binding: 27,
            visibility: wgpu::ShaderStages::FRAGMENT,
            ty: wgpu::BindingType::Texture {
                sample_type: wgpu::TextureSampleType::Float { filterable: false },
                view_dimension: wgpu::TextureViewDimension::D2Array,
                multisampled: false,
            },
            count: None,
        },
    ]
}

/// Base lighting, group 2: lights, shadows, IES profiles.
fn base_group_2_layout() -> Vec<wgpu::BindGroupLayoutEntry> {
    vec![
        storage_entry(0),
        wgpu::BindGroupLayoutEntry {
            binding: 1,
            visibility: wgpu::ShaderStages::FRAGMENT,
            ty: wgpu::BindingType::Texture {
                sample_type: wgpu::TextureSampleType::Depth,
                view_dimension: wgpu::TextureViewDimension::D2Array,
                multisampled: false,
            },
            count: None,
        },
        wgpu::BindGroupLayoutEntry {
            binding: 2,
            visibility: wgpu::ShaderStages::FRAGMENT,
            ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Comparison),
            count: None,
        },
        storage_entry(4),
        wgpu::BindGroupLayoutEntry {
            binding: 7,
            visibility: wgpu::ShaderStages::FRAGMENT,
            ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
            count: None,
        },
        // Static shadow atlas (cached, rendered only when Static/Stationary topology changes)
        wgpu::BindGroupLayoutEntry {
            binding: 11,
            visibility: wgpu::ShaderStages::FRAGMENT,
            ty: wgpu::BindingType::Texture {
                sample_type: wgpu::TextureSampleType::Depth,
                view_dimension: wgpu::TextureViewDimension::D2Array,
                multisampled: false,
            },
            count: None,
        },
        // IES texture array (binding 18)
        wgpu::BindGroupLayoutEntry {
            binding: 18,
            visibility: wgpu::ShaderStages::FRAGMENT,
            ty: wgpu::BindingType::Texture {
                sample_type: wgpu::TextureSampleType::Float { filterable: true },
                view_dimension: wgpu::TextureViewDimension::D2Array,
                multisampled: false,
            },
            count: None,
        },
        // IES sampler (binding 19)
        wgpu::BindGroupLayoutEntry {
            binding: 19,
            visibility: wgpu::ShaderStages::FRAGMENT,
            ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
            count: None,
        },
        // Coloured shadow transmittance (binding 20) + its sampler (21)
        wgpu::BindGroupLayoutEntry {
            binding: 20,
            visibility: wgpu::ShaderStages::FRAGMENT,
            ty: wgpu::BindingType::Texture {
                sample_type: wgpu::TextureSampleType::Float { filterable: true },
                view_dimension: wgpu::TextureViewDimension::D2Array,
                multisampled: false,
            },
            count: None,
        },
        wgpu::BindGroupLayoutEntry {
            binding: 21,
            visibility: wgpu::ShaderStages::FRAGMENT,
            ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
            count: None,
        },
        // The shaped lights' closed-form table (binding 28).
        helio_light_api::ltc_table_layout_entry(28, wgpu::ShaderStages::FRAGMENT),
    ]
}

/// Reflection composition, group 1: the G-buffer inputs it reads.
fn reflection_group_1_layout() -> Vec<wgpu::BindGroupLayoutEntry> {
    vec![
        texture_entry(1, wgpu::TextureSampleType::Float { filterable: false }),
        texture_entry(2, wgpu::TextureSampleType::Float { filterable: false }),
        texture_entry(3, wgpu::TextureSampleType::Float { filterable: false }),
        wgpu::BindGroupLayoutEntry {
            binding: 4,
            visibility: wgpu::ShaderStages::FRAGMENT,
            ty: wgpu::BindingType::Texture {
                sample_type: wgpu::TextureSampleType::Depth,
                view_dimension: wgpu::TextureViewDimension::D2,
                multisampled: false,
            },
            count: None,
        },
        texture_entry(7, wgpu::TextureSampleType::Float { filterable: false }),
        texture_entry(8, wgpu::TextureSampleType::Float { filterable: false }),
        texture_entry(9, wgpu::TextureSampleType::Float { filterable: false }),
        texture_entry(11, wgpu::TextureSampleType::Float { filterable: false }),
        texture_entry(12, wgpu::TextureSampleType::Float { filterable: false }),
    ]
}

/// Reflection composition, group 2: environment probes, the indirect-specular
/// layers and the transmission.
fn reflection_group_2_layout() -> Vec<wgpu::BindGroupLayoutEntry> {
    vec![
        wgpu::BindGroupLayoutEntry {
            binding: 3,
            visibility: wgpu::ShaderStages::FRAGMENT,
            ty: wgpu::BindingType::Texture {
                sample_type: wgpu::TextureSampleType::Float { filterable: true },
                view_dimension: wgpu::TextureViewDimension::CubeArray,
                multisampled: false,
            },
            count: None,
        },
        wgpu::BindGroupLayoutEntry {
            binding: 6,
            visibility: wgpu::ShaderStages::FRAGMENT,
            ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
            count: None,
        },
        texture_entry(14, wgpu::TextureSampleType::Float { filterable: false }),
        storage_entry(15),
        texture_entry(16, wgpu::TextureSampleType::Float { filterable: true }),
        // The frame's transmission (radiance media add).
        texture_entry(8, wgpu::TextureSampleType::Float { filterable: false }),
        // The sky's radiance table and its sampler: the sky specular where no
        // cube holds the sky.
        sky_radiance_entry(22),
        wgpu::BindGroupLayoutEntry {
            binding: 23,
            visibility: wgpu::ShaderStages::FRAGMENT,
            ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
            count: None,
        },
    ]
}

fn sky_radiance_entry(binding: u32) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::FRAGMENT,
        ty: wgpu::BindingType::Texture {
            sample_type: wgpu::TextureSampleType::Float { filterable: true },
            view_dimension: wgpu::TextureViewDimension::D3,
            multisampled: false,
        },
        count: None,
    }
}

fn storage_entry(binding: u32) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::FRAGMENT,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Storage { read_only: true },
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

fn texture_entry(binding: u32, sample_type: wgpu::TextureSampleType) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::FRAGMENT,
        ty: wgpu::BindingType::Texture {
            sample_type,
            view_dimension: wgpu::TextureViewDimension::D2,
            multisampled: false,
        },
        count: None,
    }
}

fn texture_view_entry<'a>(binding: u32, view: &'a wgpu::TextureView) -> wgpu::BindGroupEntry<'a> {
    wgpu::BindGroupEntry {
        binding,
        resource: wgpu::BindingResource::TextureView(view),
    }
}

fn fallback_shadow_texture(device: &wgpu::Device) -> (wgpu::Texture, wgpu::TextureView) {
    let texture = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("Deferred Fallback Shadow"),
        size: wgpu::Extent3d {
            width: 1,
            height: 1,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Depth32Float,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::RENDER_ATTACHMENT,
        view_formats: &[],
        texture_binding_view_dimension: None,
    });
    let view = texture.create_view(&wgpu::TextureViewDescriptor {
        dimension: Some(wgpu::TextureViewDimension::D2Array),
        ..Default::default()
    });
    (texture, view)
}

fn black_2d_texture(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    label: &str,
) -> (wgpu::Texture, wgpu::TextureView) {
    let texture = device.create_texture(&wgpu::TextureDescriptor {
        label: Some(label),
        size: wgpu::Extent3d {
            width: 1,
            height: 1,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba16Float,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
        texture_binding_view_dimension: None,
    });
    let zero = [0u8; 8];
    queue.write_texture(
        wgpu::TexelCopyTextureInfo {
            texture: &texture,
            mip_level: 0,
            origin: wgpu::Origin3d::ZERO,
            aspect: wgpu::TextureAspect::All,
        },
        &zero,
        wgpu::TexelCopyBufferLayout {
            offset: 0,
            bytes_per_row: Some(8),
            rows_per_image: Some(1),
        },
        wgpu::Extent3d {
            width: 1,
            height: 1,
            depth_or_array_layers: 1,
        },
    );
    let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
    (texture, view)
}

/// A 1×1×6 black cube *array* of a single layer, bound when no baked
/// reflection array is resident. The view dimension has to match BGL2's
/// `CubeArray` or bind group creation fails, so this cannot be a plain Cube.
fn black_cube_texture(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
) -> (wgpu::Texture, wgpu::TextureView) {
    let texture = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("Deferred Fallback Env Cube Array"),
        size: wgpu::Extent3d {
            width: 1,
            height: 1,
            depth_or_array_layers: 6,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba16Float,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
        texture_binding_view_dimension: None,
    });
    let zero = [0u8; 8 * 6];
    queue.write_texture(
        wgpu::TexelCopyTextureInfo {
            texture: &texture,
            mip_level: 0,
            origin: wgpu::Origin3d::ZERO,
            aspect: wgpu::TextureAspect::All,
        },
        &zero,
        wgpu::TexelCopyBufferLayout {
            offset: 0,
            bytes_per_row: Some(8),
            rows_per_image: Some(1),
        },
        wgpu::Extent3d {
            width: 1,
            height: 1,
            depth_or_array_layers: 6,
        },
    );
    let view = texture.create_view(&wgpu::TextureViewDescriptor {
        dimension: Some(wgpu::TextureViewDimension::CubeArray),
        ..Default::default()
    });
    (texture, view)
}

/// 1×1 zeroed `Rgba16Float` array: the transmittance layer stores 1 - T, so
/// zero filters nothing when no shadow pass publishes a layer.
fn clear_transmittance_texture(device: &wgpu::Device) -> wgpu::TextureView {
    let texture = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("Deferred Fallback Transmittance"),
        size: wgpu::Extent3d {
            width: 1,
            height: 1,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba16Float,
        usage: wgpu::TextureUsages::TEXTURE_BINDING,
        view_formats: &[],
        texture_binding_view_dimension: None,
    });
    texture.create_view(&wgpu::TextureViewDescriptor {
        dimension: Some(wgpu::TextureViewDimension::D2Array),
        ..Default::default()
    })
}

#[cfg(test)]
mod layout_tests {
    use super::*;

    fn sampled_textures(layouts: &[Vec<wgpu::BindGroupLayoutEntry>]) -> u32 {
        layouts
            .iter()
            .flatten()
            .filter(|entry| matches!(entry.ty, wgpu::BindingType::Texture { .. }))
            .count() as u32
    }

    /// The documented counts are the layouts' counts, within the portable
    /// limit of 16 sampled textures per fragment stage.
    #[test]
    fn each_entry_point_fits_the_portable_texture_limit() {
        let base = sampled_textures(&[base_group_1_layout(), base_group_2_layout()]);
        let composite = sampled_textures(&[base_group_1_layout(), composite_group_2_layout()]);
        let reflection =
            sampled_textures(&[reflection_group_1_layout(), reflection_group_2_layout()]);
        assert_eq!(base, BASE_SAMPLED_TEXTURE_COUNT);
        assert_eq!(composite, COMPOSITE_SAMPLED_TEXTURE_COUNT);
        assert_eq!(reflection, REFLECTION_SAMPLED_TEXTURE_COUNT);
        assert!(base <= 16 && composite <= 16 && reflection <= 16);
    }

    /// The Shadow Heatmap evaluates shadows light by light: its walk is
    /// bounded, over the live lights and not every row of the light list.
    #[test]
    fn the_shadow_heatmap_s_walk_is_bounded() {
        let source = include_str!("../shaders/deferred_lighting.wgsl");
        for (name, value) in [
            ("SHADOW_HEAT_MAX_LIGHTS", 4096),
            (
                "SHADOW_HEAT_MAX_CASTERS",
                helio_light_api::MAX_SHADOW_CASTERS,
            ),
        ] {
            assert!(
                source.contains(&format!("const {name}: u32 = {value}u;")),
                "{name}"
            );
        }
        assert!(source.contains("min(h.remapped_count, SHADOW_HEAT_MAX_LIGHTS)"));
        assert!(source.contains("casters >= SHADOW_HEAT_MAX_CASTERS"));
        assert!(!source.contains("shadow_sum"));
    }

    /// Every pixel runs this shader: no per-frame table (the atmosphere's
    /// directional lights, the sky table) may be indexed through a value,
    /// which copies the whole table per pixel (`value_array_copies`).
    #[test]
    fn the_lighting_shader_indexes_no_table_through_a_value() {
        let source = helio_core::shader::resolve_with(
            include_str!("../shaders/deferred_lighting.wgsl"),
            SHADER_SNIPPETS,
        );
        let copies = helio_core::shader::value_array_copies(&source).unwrap();
        assert!(copies.is_empty(), "{copies:#?}");
    }

    /// What the composite adds beside direct light comes from light: with none
    /// (no ambient, no sky, no indirect light) and no emission, every kind of
    /// surface is black from every angle.
    #[test]
    fn gpu_a_surface_with_no_light_on_it_is_black() {
        let Some((device, queue)) = pollster::block_on(async {
            let adapter = wgpu::Instance::default()
                .request_adapter(&wgpu::RequestAdapterOptions {
                    force_fallback_adapter: true,
                    ..Default::default()
                })
                .await
                .ok()?;
            let limits = adapter.limits();
            adapter
                .request_device(&wgpu::DeviceDescriptor {
                    required_limits: limits,
                    ..Default::default()
                })
                .await
                .ok()
        }) else {
            eprintln!("no software adapter: skipped");
            return;
        };
        const FLAGS: [&str; 5] = [
            "0u",
            "SURFACE_FLAG_SUBSURFACE",
            "SURFACE_FLAG_TWO_SIDED",
            "SURFACE_FLAG_SHEEN",
            "SURFACE_FLAG_CLEARCOAT",
        ];
        const ANGLES: usize = 4;
        let kernel = format!(
            "{}
@group(0) @binding(40) var<storage, read_write> unlit: array<vec4<f32>>;
@compute @workgroup_size(1)
fn unlit_surfaces() {{
    let flags = array<u32, {kinds}>({flags});
    for (var i = 0u; i < {count}u; i++) {{
        // Head on to grazing.
        let cosine = 1.0 - f32(i % {ANGLES}u) / f32({ANGLES}u);
        let v = vec3<f32>(sqrt(1.0 - cosine * cosine), 0.0, cosine);
        let n = vec3<f32>(0.0, 0.0, 1.0);
        var s = surface_data(vec3<f32>(0.5), n, 0.5, 0.0, vec3<f32>(0.0));
        s.flags |= flags[i / {ANGLES}u];
        s.subsurface_color = vec3<f32>(0.6, 0.4, 0.2);
        s.subsurface_radius = 0.5;
        var g: DeferredGeometry;
        g.screen_size = vec2<f32>(1.0);
        g.N = n;
        g.N_plane = n;
        g.V = v;
        g.NdV = cosine;
        g.F0 = s.specular_f0;
        g.lit_surface = s;
        g.has_subsurface = (s.flags & SURFACE_FLAG_SUBSURFACE) != 0u;
        g.two_sided = (s.flags & SURFACE_FLAG_TWO_SIDED) != 0u;
        g.has_sheen = (s.flags & SURFACE_FLAG_SHEEN) != 0u;
        g.sss_color = s.subsurface_color;
        g.ao_returned = 1.0;
        g.ao_combined = 1.0;
        unlit[i] = vec4<f32>(finish_deferred_lighting(vec2<f32>(0.0), g, s.albedo.rgb, vec3<f32>(0.0)).rgb, 1.0);
    }}
}}
",
            include_str!("../shaders/deferred_lighting.wgsl"),
            kinds = FLAGS.len(),
            flags = FLAGS.join(", "),
            count = FLAGS.len() * ANGLES,
        );
        #[allow(clippy::disallowed_methods)] // a test's one-off module, not a pass's
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("unlit surfaces"),
            source: wgpu::ShaderSource::Wgsl(helio_core::shader::resolve_with(
                &kernel,
                SHADER_SNIPPETS,
            )),
        });
        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("unlit surfaces"),
            layout: None,
            module: &module,
            entry_point: Some("unlit_surfaces"),
            compilation_options: Default::default(),
            cache: None,
        });
        let buffer = |size, usage| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("unlit surfaces"),
                size,
                usage,
                mapped_at_creation: false,
            })
        };
        // The globals, the sky (none) and the indirect light, all zero.
        let zero = buffer(65536, wgpu::BufferUsages::UNIFORM);
        let no_gi = buffer(256, wgpu::BufferUsages::STORAGE);
        let size = (FLAGS.len() * ANGLES * 16) as u64;
        let out = buffer(
            size,
            wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        );
        let read = buffer(
            size,
            wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        );
        let group = |index: u32, buffers: &[(u32, &wgpu::Buffer)]| {
            let entries: Vec<_> = buffers
                .iter()
                .map(|(binding, buffer)| wgpu::BindGroupEntry {
                    binding: *binding,
                    resource: buffer.as_entire_binding(),
                })
                .collect();
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("unlit surfaces"),
                layout: &pipeline.get_bind_group_layout(index),
                entries: &entries,
            })
        };
        let groups = [
            group(0, &[(1, &zero), (9, &zero), (10, &zero), (40, &out)]),
            group(1, &[]),
            group(2, &[]),
            group(3, &[(3, &no_gi)]),
        ];
        let mut encoder = device.create_command_encoder(&Default::default());
        {
            let mut pass = encoder.begin_compute_pass(&Default::default());
            pass.set_pipeline(&pipeline);
            for (index, group) in groups.iter().enumerate() {
                pass.set_bind_group(index as u32, group, &[]);
            }
            pass.dispatch_workgroups(1, 1, 1);
        }
        encoder.copy_buffer_to_buffer(&out, 0, &read, 0, size);
        queue.submit([encoder.finish()]);
        read.slice(..)
            .map_async(wgpu::MapMode::Read, |r| r.unwrap());
        device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
        let mapped = read.slice(..).get_mapped_range().expect("mapped");
        let unlit: &[[f32; 4]] = bytemuck::cast_slice(&mapped);
        for (i, light) in unlit.iter().enumerate() {
            let (kind, angle) = (FLAGS[i / ANGLES], i % ANGLES);
            assert_eq!(*light, [0.0, 0.0, 0.0, 1.0], "{kind} at angle {angle}");
        }
    }

    #[test]
    fn deferred_entry_points_match_hand_written_layouts() {
        let source = helio_core::shader::resolve_with(
            include_str!("../shaders/deferred_lighting.wgsl"),
            SHADER_SNIPPETS,
        );
        let g0 = group_0_layout();
        let g1 = base_group_1_layout();
        let g2 = base_group_2_layout();
        let g2_comp = composite_group_2_layout();
        let g3 = group_3_layout();
        let rg1 = reflection_group_1_layout();
        let rg2 = reflection_group_2_layout();
        helio_core::shader::reflection::verify_entry_layout(
            &source,
            "fs_main",
            &[(0, &g0), (1, &g1), (2, &g2), (3, &g3)],
        )
        .unwrap_or_else(|e| panic!("{e}"));
        helio_core::shader::reflection::verify_entry_layout(
            &source,
            "fs_remapped",
            &[(0, &g0), (1, &g1), (2, &g2), (3, &g3)],
        )
        .unwrap_or_else(|e| panic!("{e}"));
        helio_core::shader::reflection::verify_entry_layout(
            &source,
            "fs_composite",
            &[(0, &g0), (1, &g1), (2, &g2_comp), (3, &g3)],
        )
        .unwrap_or_else(|e| panic!("{e}"));
        helio_core::shader::reflection::verify_entry_layout(
            &source,
            "fs_infinite",
            &[(0, &g0), (1, &g1), (2, &g2_comp), (3, &g3)],
        )
        .unwrap_or_else(|e| panic!("{e}"));
        helio_core::shader::reflection::verify_entry_layout(
            &source,
            "fs_reflection",
            &[(0, &g0), (1, &rg1), (2, &rg2), (3, &g3)],
        )
        .unwrap_or_else(|e| panic!("{e}"));
    }
}

fn group_0_layout() -> Vec<wgpu::BindGroupLayoutEntry> {
    vec![
        wgpu::BindGroupLayoutEntry {
            binding: 0,
            visibility: wgpu::ShaderStages::FRAGMENT,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Storage { read_only: true },
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        },
        wgpu::BindGroupLayoutEntry {
            binding: 1,
            visibility: wgpu::ShaderStages::FRAGMENT,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Uniform,
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        },
        wgpu::BindGroupLayoutEntry {
            binding: 7,
            visibility: wgpu::ShaderStages::FRAGMENT,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Uniform,
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        },
        wgpu::BindGroupLayoutEntry {
            binding: 8,
            visibility: wgpu::ShaderStages::FRAGMENT,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Storage { read_only: true },
                has_dynamic_offset: false,
                min_binding_size: wgpu::BufferSize::new(16),
            },
            count: None,
        },
        wgpu::BindGroupLayoutEntry {
            binding: 9,
            visibility: wgpu::ShaderStages::FRAGMENT,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Uniform,
                has_dynamic_offset: false,
                min_binding_size: wgpu::BufferSize::new(SKY_FRAME_BYTES),
            },
            count: None,
        },
        wgpu::BindGroupLayoutEntry {
            binding: 10,
            visibility: wgpu::ShaderStages::FRAGMENT,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Uniform,
                has_dynamic_offset: false,
                min_binding_size: wgpu::BufferSize::new(SKY_TABLE_BYTES),
            },
            count: None,
        },
        wgpu::BindGroupLayoutEntry {
            binding: 11,
            visibility: wgpu::ShaderStages::FRAGMENT,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Uniform,
                has_dynamic_offset: false,
                min_binding_size: wgpu::BufferSize::new(VIEW_REMAPS_BYTES),
            },
            count: None,
        },
        wgpu::BindGroupLayoutEntry {
            binding: 12,
            visibility: wgpu::ShaderStages::FRAGMENT,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Uniform,
                has_dynamic_offset: false,
                min_binding_size: wgpu::BufferSize::new(VIEW_REMAP_SPACES_BYTES),
            },
            count: None,
        },
        wgpu::BindGroupLayoutEntry {
            binding: 13,
            visibility: wgpu::ShaderStages::FRAGMENT,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Uniform,
                has_dynamic_offset: false,
                min_binding_size: wgpu::BufferSize::new(DIRECTIONAL_VISIBILITY_LIGHTS_BYTES),
            },
            count: None,
        },
    ]
}

fn group_3_layout() -> Vec<wgpu::BindGroupLayoutEntry> {
    vec![
        storage_entry(0), // light_zbin_data
        storage_entry(1), // tile_light_counts
        storage_entry(3), // indirect diffuse a pixel
    ]
}
