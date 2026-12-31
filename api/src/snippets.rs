//! The lights' WGSL, as other shaders include it.

/// One 16-byte row, derived with [`DIRECTIONAL_LIGHTS`]: non-zero while the
/// light list holds what only sampled lighting can shade, a lit local light
/// or a second directional light. The sampler's content reads it.
pub const LIGHTS_TO_SAMPLE: &str = "lights_to_sample";

/// The light list's row in WGSL (`//!use light_list`): `GpuLight`, the
/// `LIGHT_*` kinds, `LIGHT_NO_SHADOW`, `LIGHT_TILE_SIZE`, `DirectionalLight`,
/// `light_shadow_requested`, `light_is_sun`, `light_tile_index`.
pub const LIGHT_LIST_SNIPPET: helio_core::shader::ShaderSnippet =
    helio_core::wgsl_snippet!("//!use light_list", "shaders/light_list.wgsl");

/// The sun that the frame's sun transmittance is for (`//!use light_main_sun`,
/// with `light_list` and the frame's `frame_sky`): `light_main_sun()`, the sky's
/// or the brightest directional light. The reader binds `directional`
/// ([`crate::DIRECTIONAL_LIGHTS`]) and `sky_frame`.
pub const LIGHT_MAIN_SUN_SNIPPET: helio_core::shader::ShaderSnippet =
    helio_core::wgsl_snippet!("//!use light_main_sun", "shaders/light_main_sun.wgsl");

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

/// The forward light function (`//!use light_forward`, with `light_list`,
/// `light_zbins`, a [`crate::ForwardLampModel`]'s snippets and the frame's
/// `frame_surface` and `frame_bsdf`): `light_forward(frag_xy, world_pos, ...)`
/// sums the direct light of the pixel's tile, the body's apart from the
/// highlights', for drawers that light what they draw.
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
