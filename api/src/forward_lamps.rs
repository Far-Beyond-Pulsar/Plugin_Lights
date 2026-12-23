//! What one light on a forward drawn surface reads beyond the light list
//! (`light_forward_lamp.wgsl`): the lights' profiles, the closed form's table
//! and the sun's transmittance through the media above the scene.
//! [`ForwardLamps`] holds them for the drawers of the forward and transparent
//! phases, so a surface there is lit as the deferred lighting lights one in
//! the G-buffer. The sky's frame (the air) is the drawer's own binding.

use helio_core::graph::ResourceBuilder;
use helio_core::PassContext;
use helio_feature_api::BuildEnv;
use helio_frame_api::lighting::sun_transmittance::{self, SunTransmittance};

use crate::{ies_sampler, ies_stand_in, ltc_table, ltc_table_layout_entry, IesProfiles};

/// How [`crate::LIGHT_FORWARD_SNIPPET`] evaluates one light
/// (`//!use light_forward_lamp`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ForwardLampModel {
    /// As the deferred lighting does, reading what [`ForwardLamps`] binds.
    Full,
    /// As a point at its centre, reading the light list alone: for a drawer on
    /// a device whose per-stage limits have no room for [`ForwardLamps`].
    Point,
}

impl ForwardLampModel {
    /// The snippets of the model, for a program whose markers name them all:
    /// those of the other model stay comments.
    pub fn snippets(self) -> &'static [helio_core::shader::ShaderSnippet] {
        const FULL: &[helio_core::shader::ShaderSnippet] = &[
            crate::LIGHT_INCIDENCE_SNIPPET,
            crate::LIGHT_SHAPES_SNIPPET,
            crate::LIGHT_LTC_SNIPPET,
            sun_transmittance::SNIPPET,
            helio_core::wgsl_snippet!(
                "//!use light_forward_lamp",
                "shaders/light_forward_lamp.wgsl"
            ),
        ];
        const POINT: &[helio_core::shader::ShaderSnippet] = &[helio_core::wgsl_snippet!(
            "//!use light_forward_lamp",
            "shaders/light_forward_point.wgsl"
        )];
        match self {
            Self::Full => FULL,
            Self::Point => POINT,
        }
    }
}

/// The bindings [`ForwardLampModel::Full`] reads, five from the drawer's
/// `first`, in order: `ies_textures`, `ies_sampler`, `ltc_table`,
/// `sun_transmittance_map`, `sun_transmittance_frame`.
#[derive(Default)]
pub struct ForwardLamps {
    ies: Option<wgpu::TextureView>,
    sun: Option<SunTransmittance>,
    /// The table, the sampler and what stands in for the rest, made at the
    /// first frame that draws.
    made: Option<Made>,
}

struct Made {
    ies: wgpu::TextureView,
    sampler: wgpu::Sampler,
    ltc: wgpu::TextureView,
    no_sun: (wgpu::TextureView, wgpu::Buffer),
}

/// What a frame binds of [`ForwardLamps`]: a bind group holding it is current
/// while this compares equal.
#[derive(Clone, PartialEq)]
pub struct BoundLamps {
    ies: wgpu::TextureView,
    sampler: wgpu::Sampler,
    ltc: wgpu::TextureView,
    sun_map: wgpu::TextureView,
    sun_frame: wgpu::Buffer,
}

impl ForwardLamps {
    /// Bindings from the drawer's `first`.
    pub const BINDINGS: u32 = 5;
    /// Sampled textures they add to a fragment stage.
    pub const SAMPLED_TEXTURES: u32 = 3;

    /// The graph being built's profiles, and the media's map over the scene
    /// that the nodes before this one publish.
    pub fn of(env: &mut BuildEnv<'_>) -> Self {
        Self {
            ies: env.setting::<IesProfiles>().map(|ies| ies.0.clone()),
            sun: sun_transmittance::current(env),
            made: None,
        }
    }

    /// The layout entries, for the fragment stage.
    pub fn layout_entries(first: u32) -> [wgpu::BindGroupLayoutEntry; Self::BINDINGS as usize] {
        let entry = |binding, ty| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::FRAGMENT,
            ty,
            count: None,
        };
        let texture = |filterable, view_dimension| wgpu::BindingType::Texture {
            sample_type: wgpu::TextureSampleType::Float { filterable },
            view_dimension,
            multisampled: false,
        };
        [
            entry(first, texture(true, wgpu::TextureViewDimension::D2Array)),
            entry(
                first + 1,
                wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
            ),
            ltc_table_layout_entry(first + 2, wgpu::ShaderStages::FRAGMENT),
            entry(first + 3, texture(false, wgpu::TextureViewDimension::D2)),
            entry(
                first + 4,
                wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: wgpu::BufferSize::new(sun_transmittance::FRAME_BYTES),
                },
            ),
        ]
    }

    /// The graph resources [`Self::bound`] reads.
    pub fn declare(&self, builder: &mut ResourceBuilder) {
        if let Some(sun) = self.sun {
            builder.read(sun.map);
            builder.read(sun.frame);
        }
    }

    /// What this frame binds.
    pub fn bound(&mut self, ctx: &PassContext) -> BoundLamps {
        let made = self.made.get_or_insert_with(|| Made {
            ies: self
                .ies
                .clone()
                .unwrap_or_else(|| ies_stand_in(ctx.device, ctx.queue)),
            sampler: ies_sampler(ctx.device),
            ltc: ltc_table(ctx.device, ctx.queue),
            no_sun: sun_transmittance::stand_in(ctx.device),
        });
        // The medium's map and frame, both or neither.
        let sun = self.sun.and_then(|sun| {
            let map = ctx.registry.texture_binding(sun.map)?;
            let frame = ctx.registry.buffer_binding(sun.frame)?;
            Some((map.clone(), frame.clone()))
        });
        let (sun_map, sun_frame) = sun.unwrap_or_else(|| made.no_sun.clone());
        BoundLamps {
            ies: made.ies.clone(),
            sampler: made.sampler.clone(),
            ltc: made.ltc.clone(),
            sun_map,
            sun_frame,
        }
    }
}

impl BoundLamps {
    /// The bind group entries, from the drawer's `first`.
    pub fn entries(
        &self,
        first: u32,
    ) -> [wgpu::BindGroupEntry<'_>; ForwardLamps::BINDINGS as usize] {
        let entry = |at, resource| wgpu::BindGroupEntry {
            binding: first + at,
            resource,
        };
        [
            entry(0, wgpu::BindingResource::TextureView(&self.ies)),
            entry(1, wgpu::BindingResource::Sampler(&self.sampler)),
            entry(2, wgpu::BindingResource::TextureView(&self.ltc)),
            entry(3, wgpu::BindingResource::TextureView(&self.sun_map)),
            entry(4, self.sun_frame.as_entire_binding()),
        ]
    }
}
