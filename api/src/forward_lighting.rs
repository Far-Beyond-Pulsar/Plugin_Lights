//! All the light of a surface drawn in the forward phase
//! ([`ForwardLighting`]): one bind group and one WGSL function,
//! `forward_light(surface, world_pos, face, frag_xy)`, for every kind that
//! draws opaque surfaces there, so a mesh, a leaf and a voxel beside each
//! other are lit alike and none binds a light resource itself.
//!
//! It is the closed-form deferred lighting without its G-buffer: the tile's
//! lights ([`crate::LIGHT_FORWARD_SNIPPET`]) with the shadow maps
//! ([`ForwardShadows`]) and the full lamp model ([`ForwardLamps`]), the sky's
//! ambient light and the sky in the highlights, and the light the surfaces
//! round it bounce, from GI's probes (`helio_gi_api`). What the deferred
//! lighting reads per pixel from other features' screen textures (bounced light
//! traced from the pixel, ambient occlusion, screen-space reflections, contact
//! shadows) needs a G-buffer and is not here.
//!
//! What other kinds paint on every surface (decals) it asks for first
//! ([`helio_frame_api::surface_change`]), so a drawer does nothing for them but
//! read its textures from the scene's table.
//!
//! Cost: a pixel's lights are its tile's, as deferred; a hidden surface that
//! was drawn before what hides it is lit for nothing, which the deferred
//! lighting never does.

use helio_core::graph::ports::{Buffer, Io, Opt, Port, Texture, Value};
use helio_core::render_environment::{RenderEnvironment, ENVIRONMENT};
use helio_core::shader::ShaderSnippet;
use helio_core::{Demands, PassContext, PortReads, PrepareContext};
use helio_feature_api::BuildEnv;
use helio_frame_api::lighting::{indirect_occlusion, lighting_settings, sky, LightingSettings};
use helio_frame_api::surface_change::{ChangeBuffers, SurfaceChanges, SURFACE_CHANGES};

use crate::{
    BoundLamps, BoundShadows, ForwardLampModel, ForwardLampPorts, ForwardLamps, ForwardShadowPorts,
    ForwardShadows, ShadowConfig, ShadowSettings, LIGHT_ZBIN_DATA, SCENE_LIGHTS,
    SUN_OCCLUSION_FRAME, SUN_OCCLUSION_MAPS, SUN_OCCLUSION_PAGES,
};

/// The bind group [`ForwardLighting`] is. A drawer's own groups are 0 to 2.
pub const FORWARD_LIGHT_GROUP: u32 = crate::FORWARD_SHADOWS_GROUP;

/// What a drawer's fragment stage binds itself, beside the light's group: what
/// decides whether the device has room for shadows too.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct FragmentRoom {
    pub storage_buffers: u32,
    pub sampled_textures: u32,
}

/// What the group holds beside the lights and the sky, as far as the device's
/// fragment stage has room.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ForwardLightParts {
    /// The shadow maps; without, every light is unoccluded.
    pub shadows: bool,
    /// GI's probes; without, the sky is open over every surface.
    pub probes: bool,
}

/// The ports [`ForwardLighting`] reads.
#[derive(Clone, Copy)]
pub struct ForwardLightPorts {
    lights: Port<Buffer>,
    zbins: Opt<Buffer>,
    sun_maps: Port<Texture>,
    sun_pages: Port<Buffer>,
    sun_frame: Port<Buffer>,
    sky_frame: Port<Buffer>,
    sky_table: Port<Buffer>,
    sky_radiance: Port<Texture>,
    environment: Port<Value<RenderEnvironment>>,
    lamps: ForwardLampPorts,
    shadows: ForwardShadowPorts,
    /// GI's frame and its probes' records.
    probes: [Port<Buffer>; 2],
    changes: Port<Value<ChangeBuffers>>,
}

/// `ForwardLightFrame` (`forward_light.wgsl`).
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct ForwardLightFrame {
    ambient: [f32; 4],
    flags: [u32; 4],
}

/// The light of a forward drawer's surfaces (module docs).
pub struct ForwardLighting {
    layout: wgpu::BindGroupLayout,
    frame: wgpu::Buffer,
    parts: ForwardLightParts,
    /// What other kinds change on the surfaces before they are lit.
    changes: SurfaceChanges,
    /// The buffers of a change with nothing to change.
    no_change: wgpu::Buffer,
    /// Of [`ForwardLightParts::shadows`].
    shadows: Option<ForwardShadows>,
    lamps: ForwardLamps,
    sky_sampler: wgpu::Sampler,
    /// An empty binning, while no lights publish theirs.
    no_zbins: wgpu::Buffer,
    environment_reflections: bool,
    bound: Option<(Bound, wgpu::BindGroup)>,
}

#[derive(PartialEq)]
struct Bound {
    /// The light list, its z-bins, the sun's pages and their frame, the sky's
    /// frame and its table.
    buffers: [wgpu::Buffer; 6],
    /// The list's SceneDB epoch: a list that moved can be at the same address.
    lights_epoch: Option<u64>,
    sun_maps: wgpu::TextureView,
    sky_radiance: wgpu::TextureView,
    lamps: BoundLamps,
    shadows: Option<BoundShadows>,
    probes: Option<[wgpu::Buffer; 2]>,
    changes: Vec<wgpu::Buffer>,
}

/// Where [`ForwardLamps`]' bindings begin.
const LAMPS_FIRST_BINDING: u32 = 16;
/// GI's frame, and after it its probes.
const PROBES_FIRST_BINDING: u32 = 21;
/// Where the buffers of [`SurfaceChanges`] begin.
const CHANGES_FIRST_BINDING: u32 = 23;

impl ForwardLighting {
    /// Storage buffers the group adds to a fragment stage, without
    /// [`ForwardLightParts`].
    pub const STORAGE_BUFFERS: u32 = 3;
    /// Sampled textures the group adds to a fragment stage, without shadows.
    pub const SAMPLED_TEXTURES: u32 = 2 + ForwardLamps::SAMPLED_TEXTURES;

    /// What `limits` hold beside a drawer that binds `own` itself: the shadow
    /// maps first, then the probes.
    pub fn parts_that_fit(limits: &wgpu::Limits, own: FragmentRoom) -> ForwardLightParts {
        let storage = own.storage_buffers + Self::STORAGE_BUFFERS;
        let textures = own.sampled_textures + Self::SAMPLED_TEXTURES;
        let shadows = ForwardShadows::fits(limits, storage, textures);
        let probes = shadows
            && limits.max_storage_buffers_per_shader_stage
                > storage + ForwardShadows::STORAGE_BUFFERS;
        ForwardLightParts { shadows, probes }
    }

    /// The light of the graph being built, for a drawer that binds `own`
    /// itself. Its program reads the scene texture table
    /// (`//!use scene_texture_table`), for what other kinds paint on its
    /// surfaces.
    pub fn of(env: &mut BuildEnv<'_>, own: FragmentRoom) -> Self {
        let changes = SurfaceChanges::of(env);
        Self::with_changes(env, own, changes)
    }

    /// [`Self::of`] for surfaces that are finished: from a G-buffer, where the
    /// kinds that change them have drawn.
    pub fn of_finished(env: &mut BuildEnv<'_>, own: FragmentRoom) -> Self {
        Self::with_changes(env, own, SurfaceChanges::default())
    }

    fn with_changes(env: &mut BuildEnv<'_>, own: FragmentRoom, changes: SurfaceChanges) -> Self {
        let shadows = env.setting::<ShadowSettings>().copied().unwrap_or_default();
        let settings = lighting_settings(env);
        let lamps = ForwardLamps::of(env);
        Self::new(env.device, own, shadows, settings, lamps, changes)
    }

    /// [`Self::of`] from its parts, for a host that builds no features.
    pub fn new(
        device: &wgpu::Device,
        own: FragmentRoom,
        shadows: ShadowSettings,
        settings: LightingSettings,
        lamps: ForwardLamps,
        changes: SurfaceChanges,
    ) -> Self {
        let parts = Self::parts_that_fit(&device.limits(), own);
        Self {
            layout: device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("Forward light BGL"),
                entries: &Self::layout_entries(parts, &changes),
            }),
            frame: device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("Forward light frame"),
                size: std::mem::size_of::<ForwardLightFrame>() as u64,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }),
            parts,
            changes,
            no_change: device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("Forward no surface change"),
                size: 256,
                usage: wgpu::BufferUsages::STORAGE,
                mapped_at_creation: false,
            }),
            shadows: parts.shadows.then(|| {
                let config = ShadowConfig {
                    sun_edge_texels: shadows.forward_sun_edge_texels,
                    ..ShadowConfig::from_quality(shadows.quality)
                };
                ForwardShadows::with_config(device, config)
            }),
            lamps,
            sky_sampler: sky::sky_radiance_sampler(device),
            no_zbins: crate::zbin_stand_in(device),
            environment_reflections: settings.environment_reflections,
            bound: None,
        }
    }

    /// What it reads beside the lights and the sky.
    pub fn parts(&self) -> ForwardLightParts {
        self.parts
    }

    /// The group's layout: [`FORWARD_LIGHT_GROUP`] of the drawer's pipelines.
    pub fn layout(&self) -> &wgpu::BindGroupLayout {
        &self.layout
    }

    /// The snippets of a program lit by it ([`Self::snippets`]).
    pub fn program_snippets(&self) -> Vec<ShaderSnippet> {
        Self::snippets(self.parts, &self.changes)
    }

    /// The group's layout entries with `parts` and `changes`.
    pub fn layout_entries(
        parts: ForwardLightParts,
        changes: &SurfaceChanges,
    ) -> Vec<wgpu::BindGroupLayoutEntry> {
        let entry = |binding, ty| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::FRAGMENT,
            ty,
            count: None,
        };
        let storage = wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Storage { read_only: true },
            has_dynamic_offset: false,
            min_binding_size: None,
        };
        let uniform = |bytes| wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Uniform,
            has_dynamic_offset: false,
            min_binding_size: bytes,
        };
        let texture = |filterable, view_dimension| wgpu::BindingType::Texture {
            sample_type: wgpu::TextureSampleType::Float { filterable },
            view_dimension,
            multisampled: false,
        };
        let mut entries = Vec::new();
        if parts.shadows {
            entries.extend(ForwardShadows::layout_entries());
        }
        entries.extend([
            entry(6, storage),
            entry(7, storage),
            entry(8, storage),
            entry(9, texture(false, wgpu::TextureViewDimension::D2)),
            entry(10, uniform(None)),
            entry(11, uniform(wgpu::BufferSize::new(sky::SKY_FRAME_BYTES))),
            entry(12, uniform(wgpu::BufferSize::new(sky::SKY_TABLE_BYTES))),
            entry(13, texture(true, wgpu::TextureViewDimension::D3)),
            entry(
                14,
                wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
            ),
            entry(
                15,
                uniform(wgpu::BufferSize::new(
                    std::mem::size_of::<ForwardLightFrame>() as u64,
                )),
            ),
        ]);
        entries.extend(ForwardLamps::layout_entries(LAMPS_FIRST_BINDING));
        if parts.probes {
            let frame = uniform(wgpu::BufferSize::new(helio_gi_api::FRAME_BYTES));
            entries.extend([
                entry(PROBES_FIRST_BINDING, frame),
                entry(PROBES_FIRST_BINDING + 1, storage),
            ]);
        }
        let changes = CHANGES_FIRST_BINDING..CHANGES_FIRST_BINDING + changes.buffer_count();
        entries.extend(changes.map(|binding| entry(binding, storage)));
        entries
    }

    /// The markers a drawer's program carries for [`Self::snippets`], ahead of
    /// its own code.
    pub const MARKERS: &str = "//!use helio_prelude
//!use frame_surface
//!use frame_bsdf
//!use frame_ray_stream
//!use frame_sky
//!use sky_table
//!use sky_radiance
//!use surface_ambient
//!use surface_environment
//!use frame_indirect_occlusion
//!use light_list
//!use light_zbins
//!use sun_occlusion
//!use light_incidence
//!use light_shapes
//!use light_ltc
//!use sun_transmittance
//!use light_forward_lamp
//!use light_forward
//!use shadow_atlas
//!use shadow_lookup
//!use shadow_filter
//!use light_visibility
//!use gi_common
//!use gi_sample
//!use forward_bounced
//!use surface_changes
//!use forward_light
";

    /// The snippets of a program that calls `forward_light`, where the group
    /// holds `parts` ([`Self::parts`]) and the surfaces take `changes`.
    pub fn snippets(parts: ForwardLightParts, changes: &SurfaceChanges) -> Vec<ShaderSnippet> {
        let mut snippets = vec![
            helio_frame_api::rays::stream::SNIPPET,
            helio_frame_api::gbuffer::BSDF_SNIPPET,
            sky::SKY_SNIPPET,
            sky::SKY_TABLE_SNIPPET,
            sky::SKY_RADIANCE_SNIPPET,
            sky::SURFACE_AMBIENT_SNIPPET,
            sky::SURFACE_ENVIRONMENT_SNIPPET,
            indirect_occlusion::SNIPPET,
            crate::LIGHT_LIST_SNIPPET,
            crate::LIGHT_ZBINS_SNIPPET,
            crate::SUN_OCCLUSION_SNIPPET,
            crate::LIGHT_FORWARD_SNIPPET,
            changes.snippet(FORWARD_LIGHT_GROUP, CHANGES_FIRST_BINDING),
            helio_core::wgsl_snippet!("//!use forward_light", "shaders/forward_light.wgsl"),
        ];
        snippets.extend(ForwardLampModel::Full.snippets());
        if parts.shadows {
            snippets.extend([
                crate::SHADOW_ATLAS_SNIPPET,
                crate::SHADOW_LOOKUP_SNIPPET,
                crate::SHADOW_FILTER_SNIPPET,
                crate::FORWARD_SHADOWS_SNIPPET,
            ]);
        } else {
            snippets.push(crate::LIGHT_UNSHADOWED_SNIPPET);
        }
        if parts.probes {
            snippets.extend([
                helio_gi_api::GI_COMMON_SNIPPET,
                helio_gi_api::GI_SAMPLE_SNIPPET,
                helio_core::wgsl_snippet!(
                    "//!use forward_bounced",
                    "shaders/forward_bounced_probes.wgsl"
                ),
            ]);
        } else {
            snippets.push(helio_core::wgsl_snippet!(
                "//!use forward_bounced",
                "shaders/forward_bounced_none.wgsl"
            ));
        }
        snippets
    }

    /// The ports it reads: the same whatever its parts.
    pub fn declare(io: &mut Io) -> ForwardLightPorts {
        ForwardLightPorts {
            lights: io.scene(SCENE_LIGHTS),
            zbins: io.maybe("light_zbin_data", LIGHT_ZBIN_DATA),
            sun_maps: io.optional("sun_occlusion_maps", SUN_OCCLUSION_MAPS),
            sun_pages: io.optional("sun_occlusion_pages", SUN_OCCLUSION_PAGES),
            sun_frame: io.optional("sun_occlusion_frame", SUN_OCCLUSION_FRAME),
            sky_frame: io.optional("sky_frame", sky::SKY_FRAME),
            sky_table: io.optional("sky_table", sky::SKY_TABLE),
            sky_radiance: io.optional("sky_radiance", sky::SKY_RADIANCE),
            environment: io.host(ENVIRONMENT.name, ENVIRONMENT),
            lamps: ForwardLamps::declare(io),
            shadows: ForwardShadows::declare(io),
            probes: [
                io.optional("gi_frame", helio_gi_api::GI_FRAME),
                io.optional("gi_probes", helio_gi_api::GI_PROBES),
            ],
            changes: io.optional("surface_changes", SURFACE_CHANGES),
        }
    }

    /// Asks for the sun's maps in a frame the drawer lights with them: call
    /// from `declare_frame_demands`.
    pub fn demand(&self, ports: &ForwardLightPorts, demands: &mut Demands<'_>) {
        if self.parts.shadows {
            ports.shadows.demand(demands);
        }
    }

    /// Call from the drawer's `prepare`.
    pub fn prepare(&mut self, ctx: &PrepareContext, ports: &ForwardLightPorts) {
        let environment = ctx.ports.value(ports.environment);
        let [r, g, b] =
            [0, 1, 2].map(|c: usize| environment.ambient_color[c] * environment.ambient_intensity);
        let frame = ForwardLightFrame {
            ambient: [r, g, b, 0.0],
            flags: [u32::from(self.environment_reflections), 0, 0, 0],
        };
        ctx.write_buffer(&self.frame, 0, bytemuck::bytes_of(&frame));
    }

    /// The group for this frame, rebuilt when what it holds changes.
    pub fn bind_group(&mut self, ctx: &PassContext, ports: &ForwardLightPorts) -> &wgpu::BindGroup {
        let bound = Bound {
            buffers: [
                ctx.buffer(ports.lights),
                ctx.try_buffer(ports.zbins)
                    .unwrap_or_else(|| self.no_zbins.clone()),
                ctx.buffer(ports.sun_pages),
                ctx.buffer(ports.sun_frame),
                ctx.buffer(ports.sky_frame),
                ctx.buffer(ports.sky_table),
            ],
            lights_epoch: ctx.rows(ports.lights).map(|rows| rows.epoch),
            sun_maps: ctx.view(ports.sun_maps),
            sky_radiance: ctx.view(ports.sky_radiance),
            lamps: self.lamps.bound(ctx, &ports.lamps),
            shadows: self
                .shadows
                .as_ref()
                .map(|shadows| shadows.bound(ctx, &ports.shadows)),
            probes: self
                .parts
                .probes
                .then(|| ports.probes.map(|port| ctx.buffer(port))),
            changes: self
                .changes
                .bound(&ctx.value(ports.changes), &self.no_change),
        };
        if self.bound.as_ref().is_none_or(|(last, _)| *last != bound) {
            let entry = |binding, resource| wgpu::BindGroupEntry { binding, resource };
            let [lights, zbins, pages, sun_frame, sky_frame, sky_table] = &bound.buffers;
            let mut entries: Vec<_> = bound.shadows.iter().flat_map(|s| s.entries()).collect();
            entries.extend([
                entry(6, lights.as_entire_binding()),
                entry(7, zbins.as_entire_binding()),
                entry(8, pages.as_entire_binding()),
                entry(9, wgpu::BindingResource::TextureView(&bound.sun_maps)),
                entry(10, sun_frame.as_entire_binding()),
                entry(11, sky_frame.as_entire_binding()),
                entry(12, sky_table.as_entire_binding()),
                entry(13, wgpu::BindingResource::TextureView(&bound.sky_radiance)),
                entry(14, wgpu::BindingResource::Sampler(&self.sky_sampler)),
                entry(15, self.frame.as_entire_binding()),
            ]);
            entries.extend(bound.lamps.entries(LAMPS_FIRST_BINDING));
            if let Some([frame, probes]) = &bound.probes {
                entries.extend([
                    entry(PROBES_FIRST_BINDING, frame.as_entire_binding()),
                    entry(PROBES_FIRST_BINDING + 1, probes.as_entire_binding()),
                ]);
            }
            let changes = (CHANGES_FIRST_BINDING..).zip(&bound.changes);
            entries.extend(changes.map(|(at, buffer)| entry(at, buffer.as_entire_binding())));
            let group = ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("Forward light BG"),
                layout: &self.layout,
                entries: &entries,
            });
            self.bound = Some((bound, group));
        }
        &self.bound.as_ref().expect("just bound").1
    }
}
