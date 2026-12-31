//! Shadows for drawers that light what they draw (the forward and transparent
//! phases): [`ForwardShadows`] is their bind group 3, and
//! [`FORWARD_SHADOWS_SNIPPET`] implements `light_visibility` reading it. A
//! device whose per-stage limits leave no room beside a drawer's own bindings
//! draws with [`LIGHT_UNSHADOWED_SNIPPET`] and no group 3 instead. Terrain sun
//! occlusion (`//!use sun_occlusion`) is bound directly by the forward drawers
//! and applied once in `light_forward.wgsl`.

use helio_core::graph::ports::{Buffer, Io, Opt, Port, Texture, Value};
use helio_core::{Demands, PassContext, PortReads};

use crate::{
    ShadowConfig, ShadowQuality, SHADOW_ATLAS, SHADOW_MATRICES, SHADOW_SAMPLER,
    SHADOW_TRANSMITTANCE, STATIC_SHADOW_ATLAS, SUN_SHADOW_MAPS,
};

/// `light_visibility` reading the shadow maps through [`ForwardShadows`]' bind
/// group (`//!use light_visibility`).
pub const FORWARD_SHADOWS_SNIPPET: helio_core::shader::ShaderSnippet =
    helio_core::wgsl_snippet!("//!use light_visibility", "shaders/forward_shadows.wgsl");

/// `light_visibility` of a drawer without shadows: every light unoccluded
/// (`//!use light_visibility`).
pub const LIGHT_UNSHADOWED_SNIPPET: helio_core::shader::ShaderSnippet =
    helio_core::wgsl_snippet!("//!use light_visibility", "shaders/light_unshadowed.wgsl");

/// The bind group index [`FORWARD_SHADOWS_SNIPPET`] declares.
pub const FORWARD_SHADOWS_GROUP: u32 = 3;

/// The ports [`ForwardShadows`] reads. Without what they name every light is
/// unoccluded.
#[derive(Clone, Copy)]
pub struct ForwardShadowPorts {
    atlas: Opt<Texture>,
    static_atlas: Opt<Texture>,
    transmittance: Opt<Texture>,
    sampler: Opt<Value<wgpu::Sampler>>,
    matrices: Opt<Buffer>,
    sun_maps: Port<Value<()>>,
}

impl ForwardShadowPorts {
    /// A drawer lighting with these samples the sun's maps: call from
    /// `declare_frame_demands`.
    pub fn demand(&self, demands: &mut Demands<'_>) {
        demands.demand(self.sun_maps);
    }
}

/// The resources a shadowed forward drawer binds ([`FORWARD_SHADOWS_GROUP`]),
/// read from what the shadow features publish each frame; without them every
/// light is unoccluded.
pub struct ForwardShadows {
    layout: wgpu::BindGroupLayout,
    config: wgpu::Buffer,
    no_matrices: wgpu::Buffer,
    no_atlas: wgpu::TextureView,
    no_transmittance: wgpu::TextureView,
    sampler: wgpu::Sampler,
    bound: Option<(BoundShadows, wgpu::BindGroup)>,
}

/// What a frame binds of [`ForwardShadows`]: a bind group holding it is
/// current while this compares equal.
#[derive(Clone, PartialEq)]
pub struct BoundShadows {
    config: wgpu::Buffer,
    matrices: wgpu::Buffer,
    textures: [wgpu::TextureView; 3],
    sampler: wgpu::Sampler,
}

impl ForwardShadows {
    /// Bindings of the group, from 0.
    pub const BINDINGS: u32 = 6;
    /// Storage buffers the group adds to a fragment stage.
    pub const STORAGE_BUFFERS: u32 = 1;
    /// Sampled textures the group adds to a fragment stage.
    pub const SAMPLED_TEXTURES: u32 = 3;

    /// Whether `limits` hold the group beside a fragment stage that already
    /// binds `storage_buffers` storage buffers and `sampled_textures` sampled
    /// textures.
    pub fn fits(limits: &wgpu::Limits, storage_buffers: u32, sampled_textures: u32) -> bool {
        limits.max_bind_groups > FORWARD_SHADOWS_GROUP
            && limits.max_storage_buffers_per_shader_stage
                >= storage_buffers + Self::STORAGE_BUFFERS
            && limits.max_sampled_textures_per_shader_stage
                >= sampled_textures + Self::SAMPLED_TEXTURES
    }

    /// The group's layout entries, for the fragment stage.
    pub fn layout_entries() -> [wgpu::BindGroupLayoutEntry; Self::BINDINGS as usize] {
        let entry = |binding, ty| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::FRAGMENT,
            ty,
            count: None,
        };
        let buffer = |ty| wgpu::BindingType::Buffer {
            ty,
            has_dynamic_offset: false,
            min_binding_size: None,
        };
        let texture = |sample_type| wgpu::BindingType::Texture {
            sample_type,
            view_dimension: wgpu::TextureViewDimension::D2Array,
            multisampled: false,
        };
        let depth = texture(wgpu::TextureSampleType::Depth);
        [
            entry(0, buffer(wgpu::BufferBindingType::Uniform)),
            entry(
                1,
                buffer(wgpu::BufferBindingType::Storage { read_only: true }),
            ),
            entry(2, depth),
            entry(3, depth),
            entry(
                4,
                wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Comparison),
            ),
            entry(
                5,
                texture(wgpu::TextureSampleType::Float { filterable: true }),
            ),
        ]
    }

    pub fn new(device: &wgpu::Device, quality: ShadowQuality) -> Self {
        Self::with_config(device, ShadowConfig::from_quality(quality))
    }

    pub fn with_config(device: &wgpu::Device, config: ShadowConfig) -> Self {
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("Forward shadows BGL"),
            entries: &Self::layout_entries(),
        });
        let config = wgpu::util::DeviceExt::create_buffer_init(
            device,
            &wgpu::util::BufferInitDescriptor {
                label: Some("Forward shadow config"),
                contents: bytemuck::bytes_of(&config),
                usage: wgpu::BufferUsages::UNIFORM,
            },
        );
        let no_matrices = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Forward shadows: no views"),
            size: std::mem::size_of::<crate::GpuShadowMatrix>() as u64,
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });
        let empty = |format, label| {
            device
                .create_texture(&wgpu::TextureDescriptor {
                    label: Some(label),
                    size: wgpu::Extent3d {
                        width: 1,
                        height: 1,
                        depth_or_array_layers: 1,
                    },
                    mip_level_count: 1,
                    sample_count: 1,
                    dimension: wgpu::TextureDimension::D2,
                    format,
                    usage: wgpu::TextureUsages::TEXTURE_BINDING,
                    view_formats: &[],
                    texture_binding_view_dimension: None,
                })
                .create_view(&wgpu::TextureViewDescriptor {
                    dimension: Some(wgpu::TextureViewDimension::D2Array),
                    ..Default::default()
                })
        };
        Self {
            layout,
            config,
            no_matrices,
            no_atlas: empty(
                wgpu::TextureFormat::Depth32Float,
                "Forward shadows: no atlas",
            ),
            no_transmittance: empty(
                wgpu::TextureFormat::Rgba16Float,
                "Forward shadows: no transmittance",
            ),
            sampler: device.create_sampler(&wgpu::SamplerDescriptor {
                label: Some("Forward shadows: stand-in comparison"),
                compare: Some(wgpu::CompareFunction::LessEqual),
                ..Default::default()
            }),
            bound: None,
        }
    }

    pub fn layout(&self) -> &wgpu::BindGroupLayout {
        &self.layout
    }

    /// The ports [`Self::bind_group`] reads.
    pub fn declare(io: &mut Io) -> ForwardShadowPorts {
        ForwardShadowPorts {
            atlas: io.maybe("shadow_atlas", SHADOW_ATLAS),
            static_atlas: io.maybe("static_shadow_atlas", STATIC_SHADOW_ATLAS),
            transmittance: io.maybe("shadow_transmittance", SHADOW_TRANSMITTANCE),
            sampler: io.maybe("shadow_sampler", SHADOW_SAMPLER),
            matrices: io.maybe("shadow_matrices", SHADOW_MATRICES),
            sun_maps: io.optional("sun_shadow_maps", SUN_SHADOW_MAPS),
        }
    }

    /// What this frame binds.
    pub fn bound(&self, ctx: &PassContext, ports: &ForwardShadowPorts) -> BoundShadows {
        let view =
            |port, absent: &wgpu::TextureView| ctx.try_view(port).unwrap_or_else(|| absent.clone());
        let sampler = ctx.try_value(ports.sampler);
        BoundShadows {
            config: self.config.clone(),
            matrices: ctx
                .try_buffer(ports.matrices)
                .unwrap_or_else(|| self.no_matrices.clone()),
            textures: [
                view(ports.atlas, &self.no_atlas),
                view(ports.static_atlas, &self.no_atlas),
                view(ports.transmittance, &self.no_transmittance),
            ],
            sampler: sampler.as_deref().unwrap_or(&self.sampler).clone(),
        }
    }

    /// The group for this frame's shadow views, rebuilt when what they publish
    /// changes.
    pub fn bind_group(
        &mut self,
        ctx: &PassContext,
        ports: &ForwardShadowPorts,
    ) -> &wgpu::BindGroup {
        let bound = self.bound(ctx, ports);
        if self.bound.as_ref().is_none_or(|(last, _)| *last != bound) {
            let group = ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("Forward shadows BG"),
                layout: &self.layout,
                entries: &bound.entries(),
            });
            self.bound = Some((bound, group));
        }
        &self.bound.as_ref().expect("just bound").1
    }
}

impl BoundShadows {
    /// The bind group entries.
    pub fn entries(&self) -> [wgpu::BindGroupEntry<'_>; ForwardShadows::BINDINGS as usize] {
        let entry = |binding, resource| wgpu::BindGroupEntry { binding, resource };
        let texture = |at: usize| wgpu::BindingResource::TextureView(&self.textures[at]);
        [
            entry(0, self.config.as_entire_binding()),
            entry(1, self.matrices.as_entire_binding()),
            entry(2, texture(0)),
            entry(3, texture(1)),
            entry(4, wgpu::BindingResource::Sampler(&self.sampler)),
            entry(5, texture(2)),
        ]
    }
}
