//! The lights' public contract (`pulsar.lights`): what another kind reads
//! of the lights, and the only place it reads it from.
//!
//! - the light list ([`LIGHT_LIST`], [`GpuLight`]) and the directional
//!   lights published with it ([`DIRECTIONAL_LIGHTS`]);
//! - the z-binned light list and tile bitmasks ([`binning`]: [`LightZBinGrid`], [`LIGHT_ZBINS`]);
//! - the shadow views ([`shadows`]): their per-face matrices, atlas budget,
//!   settings ([`ShadowSettings`], host group [`SHADOWS`]) and the
//!   per-caster dirty flags what casts into them reads;
//! - the sun's occlusion by terrain that does not draw into the shadow maps
//!   ([`sun_occlusion`]), which such a terrain publishes and media read;
//! - the IES profiles and light functions ([`IesProfiles`], the stand-in
//!   [`ies_stand_in`]);
//! - the closed form's table ([`ltc_table`]: linearly transformed cosines
//!   fitted to the frame's specular lobe);
//! - in WGSL: [`LIGHT_LIST_SNIPPET`] (`//!use light_list`, with the one
//!   falloff `light_arrival`), [`LIGHT_INCIDENCE_SNIPPET`]
//!   (`//!use light_incidence`, a light's full incidence at a point),
//!   [`LIGHT_SHAPES_SNIPPET`] (`//!use light_shapes`, a shaped light
//!   sampled: `light_sample_evaluate`, `light_shape_pdf`),
//!   [`LIGHT_LTC_SNIPPET`] (`//!use light_ltc`, its closed form),
//!   [`LIGHT_FORWARD_SNIPPET`] (`//!use light_forward`, the forward light
//!   function), [`LIGHT_RAY_SNIPPET`] (`//!use light_rays`, the shadow ray
//!   toward a light), [`SHADOW_ATLAS_SNIPPET`] (`//!use shadow_atlas`),
//!   [`SHADOW_LOOKUP_SNIPPET`] (`//!use shadow_lookup`),
//!   [`CONTACT_SHADOW_SNIPPET`] (`//!use contact_shadow`) and
//!   [`SUN_OCCLUSION_SNIPPET`] (`//!use sun_occlusion`).
//!
//! No passes: a kind that reads lights depends on this crate, never on the
//! lights' feature crates. How others draw the line: Bevy's `bevy_pbr`
//! exports its light and cluster structs and `#import`able WGSL to any
//! crate shading against them; another engine's light data is one renderer-owned
//! definition (`LightData.ush`) every shader includes. Here the owner is
//! the lights plugin and the import is its snippet, so a change to a row
//! lands in one file and every reader compiles against it. With
//! `host-rows`, the light list's row as a SceneDB component for standalone
//! hosts ([`host_rows`]).

pub mod binning;
mod direct;
mod ies;
mod light;
mod ltc;
mod settings;
pub mod shadows;
pub mod sun_occlusion;

pub use binning::*;
pub use direct::{DirectBuilt, DirectQuality, DirectSettings, DIRECT};

/// One 16-byte row, derived with [`DIRECTIONAL_LIGHTS`]: non-zero while the
/// light list holds what only sampled lighting can shade, a lit local light
/// or a second directional light. The sampler's content reads it.
pub const LIGHTS_TO_SAMPLE: &str = "lights_to_sample";
pub use ies::{
    ies_sampler, ies_stand_in, parse_ies, IesParseError, IesProfileData, IesProfiles,
    DEFAULT_IES_TEXTURE_SIZE,
};
pub use light::*;
pub use ltc::{ltc_table, ltc_table_layout_entry, LTC_SIZE, LTC_TABLE};
pub use settings::SHADOWS;
pub use shadows::*;
pub use sun_occlusion::*;

#[cfg(feature = "host-rows")]
pub mod host_rows;

mod forward_shadows;
pub use forward_shadows::*;

/// The light list's row in WGSL (`//!use light_list`): `GpuLight`, the
/// `LIGHT_*` kinds, `LIGHT_NO_SHADOW`, `LIGHT_TILE_SIZE`, `DirectionalLight`,
/// `light_shadow_requested`, `light_is_sun`, `light_tile_index`.
pub const LIGHT_LIST_SNIPPET: helio_core::shader::ShaderSnippet =
    helio_core::wgsl_snippet!("//!use light_list", "shaders/light_list.wgsl");

/// Z-binned light list + screen-tile bitmask readers (`//!use light_zbins`):
/// `LightZBinHeader`, `light_zbin_header`, `light_zbin_of`, `light_zbin_range`,
/// `light_zbin_tile_word`, `light_zbin_sorted_light`, `light_zbin_remapped_light`.
/// The reader binds `light_zbin_data: array<u32>`.
pub const LIGHT_ZBINS_SNIPPET: helio_core::shader::ShaderSnippet =
    helio_core::wgsl_snippet!("//!use light_zbins", "shaders/light_zbins.wgsl");

/// A light's full incidence at a point (`//!use light_incidence`, with
/// `light_list` and the frame's `frame_sky`): `light_incidence(light, p,
/// eye)`, the falloff (`light_arrival`), the IES profile, the light function
/// and the air a directional light crosses. The deferred lighting and the
/// lights' sampler both call it. The reader binds `ies_textures`,
/// `ies_sampler` and `sky_frame`.
pub const LIGHT_INCIDENCE_SNIPPET: helio_core::shader::ShaderSnippet =
    helio_core::wgsl_snippet!("//!use light_incidence", "shaders/light_incidence.wgsl");

/// A light sampled over its shape (`//!use light_shapes`, with `light_list`,
/// `light_incidence` and the frame's `frame_ray_stream`):
/// `light_sample_evaluate(light, p, random, eye)` (a point on a rect, disk,
/// sphere, tube or a directional light's disc drawn with a query's position
/// word, its radiance over its solid-angle density and the point in the
/// light's own coordinates; a delta light's incidence), `light_shape_at(light,
/// p, point, eye)` (the light at a point it names, from any receiver: what
/// an "at" query of the frame's light contract answers with) and
/// `light_shape_pdf(light, p, dir)`. The sampler of the frame's light
/// samples calls it for the light it chose.
pub const LIGHT_SHAPES_SNIPPET: helio_core::shader::ShaderSnippet =
    helio_core::wgsl_snippet!("//!use light_shapes", "shaders/light_shapes.wgsl");

/// A shaped light's closed form (`//!use light_ltc`, with `light_list`,
/// `light_incidence`, `light_shapes` and the frame's `frame_surface` and
/// `frame_bsdf`): `light_ltc(light, p, surface, wo)`, linearly transformed
/// cosines over the light's outline. The reader binds `ltc_table`
/// ([`ltc_table`]).
pub const LIGHT_LTC_SNIPPET: helio_core::shader::ShaderSnippet =
    helio_core::wgsl_snippet!("//!use light_ltc", "shaders/light_ltc.wgsl");

/// The forward light function (`//!use light_forward`, with `light_list`
/// and the frame's `frame_surface` and `frame_bsdf`): `light_forward(frag_xy, num_tiles_x, ...)` sums the
/// direct light of the pixel's tile, for drawers that light what they draw.
pub const LIGHT_FORWARD_SNIPPET: helio_core::shader::ShaderSnippet =
    helio_core::wgsl_snippet!("//!use light_forward", "shaders/light_forward.wgsl");

/// The ray from a point toward a light (`//!use light_rays`, with
/// [`LIGHT_LIST_SNIPPET`] and the frame's `frame_ray_stream`):
/// `light_shadow_ray`, for a reader that traces its visibility inline.
pub const LIGHT_RAY_SNIPPET: helio_core::shader::ShaderSnippet =
    helio_core::wgsl_snippet!("//!use light_rays", "shaders/light_rays.wgsl");

/// The shadow atlas (`//!use shadow_atlas`): `LightMatrix`,
/// `point_light_face`, the budgeted atlas's addressing (`budget_*`) and
/// sampling (`budget_compare`, `budget_depth`, `budget_glass_tint`).
pub const SHADOW_ATLAS_SNIPPET: helio_core::shader::ShaderSnippet =
    helio_core::wgsl_snippet!("//!use shadow_atlas", "shaders/shadow_atlas.wgsl");

/// How a surface reads the shadow maps (`//!use shadow_filter`, over
/// [`SHADOW_ATLAS_SNIPPET`] and
/// [`SHADOW_LOOKUP_SNIPPET`]): the quality's filtering (`shadow_map_factor`)
/// and the translucent casters' tint (`shadow_map_tint`).
pub const SHADOW_FILTER_SNIPPET: helio_core::shader::ShaderSnippet =
    helio_core::wgsl_snippet!("//!use shadow_filter", "shaders/shadow_filter.wgsl");

/// Screen-space contact shadows (`//!use contact_shadow`, over the prelude):
/// `contact_shadow`, the one march every lighting pass traces them with.
pub const CONTACT_SHADOW_SNIPPET: helio_core::shader::ShaderSnippet =
    helio_core::wgsl_snippet!("//!use contact_shadow", "shaders/contact_shadow.wgsl");

/// A shadow lookup outside the lights' passes (`//!use shadow_lookup`, over
/// the prelude and [`SHADOW_ATLAS_SNIPPET`]): cascade selection
/// (`shadow_csm_select`) and projection into a face (`shadow_project`).
pub const SHADOW_LOOKUP_SNIPPET: helio_core::shader::ShaderSnippet =
    helio_core::wgsl_snippet!("//!use shadow_lookup", "shaders/shadow_lookup.wgsl");

/// A light's visibility at a point in mid-air, for a medium without a surface
/// (`//!use shadow_visibility`, over the prelude, [`LIGHT_LIST_SNIPPET`],
/// [`SHADOW_ATLAS_SNIPPET`] and [`SHADOW_LOOKUP_SNIPPET`]): `shadow_map_face`
/// (the face of a light's maps that holds the point), `shadow_map_query_point`
/// (the point slid toward the light by texels of that face) and
/// `shadow_map_lit` (one comparison against the dynamic and the static
/// atlases), with `shadow_map_offset_point` for a slide in metres. Both fogs
/// read the maps through it.
pub const SHADOW_VISIBILITY_SNIPPET: helio_core::shader::ShaderSnippet =
    helio_core::wgsl_snippet!("//!use shadow_visibility", "shaders/shadow_visibility.wgsl");
