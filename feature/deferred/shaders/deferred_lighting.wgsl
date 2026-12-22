//!use helio_prelude
//!use frame_ray_stream
//!use frame_surface
//!use frame_bsdf
//!use frame_denoise_irradiance
//!use frame_sky
//!use sky_table
//!use sky_radiance
//!use surface_ambient
//!use frame_indirect_specular
//!use frame_indirect_occlusion
//!use light_list
//!use light_zbins
//!use light_incidence
//!use light_shapes
//!use light_ltc
//!use shadow_atlas
//!use shadow_lookup
//!use shadow_filter
//!use contact_shadow

//! Deferred lighting pass.
//!
//! Runs as a fullscreen triangle (no vertex buffer) over the G-buffer written
//! by the gbuffer pass.  Performs the full Cook-Torrance PBR evaluation,
//! PCF shadow sampling, GI probes, environment IBL and tonemapping
//! in a single screen-space draw — O(pixels) instead of O(pixels × lights).
//!
//! Feature override constants injected by PipelineCache:
//!   override ENABLE_LIGHTING:   bool = false;
//!   override LIGHT_COUNT:       u32  = 0u;
//!   override ENABLE_SHADOWS:    bool = false;
//!   override MAX_SHADOW_LIGHTS: u32  = 0u;

// ── Uniforms ──────────────────────────────────────────────────────────────────

const ENABLE_LIGHTING: bool = true;
const ENABLE_SHADOWS: bool = true;
const MAX_SHADOW_LIGHTS: u32 = 42u;

struct Globals {
    frame:             u32,
    delta_time:        f32,
    light_count:       u32,
    ambient_intensity: f32,
    ambient_color:     vec4<f32>,
    debug_mode:        u32,
    num_tiles_x:       u32,
    // Number of entries in reflection_captures. Zero skips capture blending
    // entirely and falls through to the skylight cubemap (layer 0).
    reflection_capture_count: u32,
    // 0 where the target does not support reflections (Apple platforms). The
    // cube array, SSR and planar composites are all skipped, leaving indirect
    // specular at zero — direct light and ambient still apply. SsrPass
    // and PlanarReflectionPass are not in the graph at all on those targets.
    enable_reflections: u32,
    // 0 disables the environment-cubemap indirect specular term specifically.
    // The cubemap is the base reflection layer; SSR and planar only composite
    // over it. Scalars, not vec3<u32>: a vec3 would align the tail to 16 and
    // desync the struct from its Rust mirror.
    enable_env_reflections: u32,
    measured_lighting_ms: f32,
    pixel_count: u32,
    // How far contact shadows march (m; 0: none).
    contact_reach: f32,
    // 1 while another pass paints the debug mode into the G-buffer albedo
    // (`RenderPass::debug_view_unlit`): the albedo is shown as it is.
    unlit_albedo: u32,
    // 1 when the primary sun's shadow is its traced visibility
    // (`ShadowSettings::sun_mode`): where `sun_visibility` holds the sun's
    // direction it is the sun's whole shadow, and no cascade is read.
    sun_traced: u32,
    // 1: a crown's light through its leaves is the broad lobe
    // (`SURFACE_FLAG_BROAD_TRANSMISSION`); 0: one leaf's cosine.
    leaf_transmission_lobe: u32,
    // Not 0 while `fs_infinite` draws the lights listed beside
    // `directional_visibility`: `fs_main` leaves them out. 2: with their
    // contact shadows.
    infinite_separate: u32,
}

@group(0) @binding(0) var<storage, read> cameras: array<Camera, 2>;
@group(0) @binding(1) var <uniform> globals:       Globals;
@group(0) @binding(7) var <uniform> shadow_config: ShadowConfig;

// Shadow-caster counts per atlas, written by ObjectBatch on the GPU this
// frame. An atlas with no casters holds only the cleared far plane (1.0), so
// every LessEqual comparison against it is 1 and every depth read is 1.0:
// skipping it cannot change min(dynamic, static). Scenes whose casters are
// all static (or all movable) then take one atlas sample per tap, not two.
struct ShadowCasterCounts {
    static_casters:       u32,
    movable_casters:      u32,
    transmissive_casters: u32,
    _pad:                 u32,
}
@group(0) @binding(8) var<storage, read> shadow_caster_counts: ShadowCasterCounts;

// The atmosphere resolved this frame (the frame's `sky` contract), or
// a zeroed frame (planet.w = 0) without one. A uniform: the fragment stage
// is at its storage-buffer limit. The sun reaches surfaces through the air
// between them and space, and the sky lights them; the air between them and
// the eye is the atmosphere composite's.
@group(0) @binding(9) var<uniform> sky_frame: SkyFrame;
// The sky over each surface (`SkyFrame` docs, `SKY_TABLE_*`).
@group(0) @binding(10) var<uniform> sky_table: array<vec4<f32>, SKY_TABLE_VEC4S>;

// The frame's view remaps (`helio_frame_api::lighting::VIEW_REMAPS`): per
// chain, the matrix taking a point of the host world into the world the
// chain's pixels show (`gbuffer_remap_of` reads the tag). Such a pixel is drawn at a
// transformed copy of its content, so it is lit where the content really is:
// with that world's lights, sun and sky, not the host's. A uniform for the
// same reason as the atmosphere: the fragment stage is at its storage-buffer
// limit.
@group(0) @binding(11) var<uniform> view_remaps: HelioViewRemaps;
@group(0) @binding(12) var<uniform> remap_spaces: HelioViewRemapSpaces;
// Active directional light IDs parallel to `directional_visibility` layers:
// word 0.x = count, words 1..8 = packed light IDs (4 per vec4).
@group(0) @binding(13) var<uniform> directional_visibility_lights: array<vec4<u32>, 9>;

fn complexity_color(value: f32) -> vec3<f32> {
    let t = clamp(value, 0.0, 1.0);
    if t < 0.25 { return mix(vec3<f32>(0.0, 0.0, 1.0), vec3<f32>(0.0, 1.0, 1.0), t * 4.0); }
    if t < 0.5 { return mix(vec3<f32>(0.0, 1.0, 1.0), vec3<f32>(0.0, 1.0, 0.0), (t - 0.25) * 4.0); }
    if t < 0.75 { return mix(vec3<f32>(0.0, 1.0, 0.0), vec3<f32>(1.0, 1.0, 0.0), (t - 0.5) * 4.0); }
    return mix(vec3<f32>(1.0, 1.0, 0.0), vec3<f32>(1.0, 0.0, 0.0), (t - 0.75) * 4.0);
}

// Fixed absolute scale in microseconds per pixel. Unlike a normalized
// complexity view, one color always represents the same measured duration.
fn time_cost_color(us_per_pixel: f32) -> vec3<f32> {
    let t = max(us_per_pixel, 0.0);
    if t < 0.01 { return mix(vec3<f32>(0.0, 0.0, 1.0), vec3<f32>(0.0, 1.0, 1.0), t / 0.01); }
    if t < 0.03 { return mix(vec3<f32>(0.0, 1.0, 1.0), vec3<f32>(0.0, 1.0, 0.0), (t - 0.01) / 0.02); }
    if t < 0.1 { return mix(vec3<f32>(0.0, 1.0, 0.0), vec3<f32>(1.0, 1.0, 0.0), (t - 0.03) / 0.07); }
    if t < 0.5 { return mix(vec3<f32>(1.0, 1.0, 0.0), vec3<f32>(1.0, 0.0, 0.0), (t - 0.1) / 0.4); }
    return vec3<f32>(1.0, 0.0, 0.0);
}

// min(dynamic, static) shadow comparison, skipping an atlas with no casters.
fn compare_shadow_atlases(uv: vec2<f32>, layer: u32, depth_ref: f32) -> f32 {
    var lit = 1.0;
    if shadow_caster_counts.movable_casters != 0u {
        lit = budget_compare_dynamic(uv, u32(i32(layer)), depth_ref);
    }
    if shadow_caster_counts.static_casters != 0u {
        lit = min(lit, budget_compare_static(uv, u32(i32(layer)), depth_ref));
    }
    return lit;
}

// min(dynamic, static) occluder depth, skipping an atlas with no casters.
fn load_shadow_occluder_depth(pixel: vec2<i32>, layer: u32) -> f32 {
    var depth = 1.0;
    if shadow_caster_counts.movable_casters != 0u {
        depth = budget_depth_dynamic(pixel, u32(i32(layer)));
    }
    if shadow_caster_counts.static_casters != 0u {
        depth = min(depth, budget_depth_static(pixel, u32(i32(layer))));
    }
    return depth;
}

// Group 1 – G-buffer inputs (read-only, textureLoad)
@group(1) @binding(0) var gbuf_albedo:   texture_2d<f32>;       // Rgba8Unorm   albedo.rgb + alpha
@group(1) @binding(1) var gbuf_normal:   texture_2d<f32>;       // Rgba16Float  world-space normal
@group(1) @binding(2) var gbuf_orm:      texture_2d<f32>;       // Rgba8Unorm   AO, roughness, metallic
@group(1) @binding(3) var gbuf_emissive: texture_2d<f32>;       // Rgba16Float  pre-multiplied emissive
@group(1) @binding(4) var gbuf_depth:    texture_depth_2d;      // Depth32Float
// The G-buffer's surface channel (Rg16Float): the frame's surface tags, or the
// payload a feature requested (`helio_frame_api::gbuffer::SURFACE`).
@group(1) @binding(7) var gbuf_surface: texture_2d<f32>;
// SSS data (Rgba16Float): subsurface_color.rgb, subsurface_radius
@group(1) @binding(8) var gbuf_sss: texture_2d<f32>;
// Extra surface data (Rgba16Float): roughness_aniso_x, roughness_aniso_y, aniso_rotation, numeric surface_flags
@group(1) @binding(9) var gbuf_extra: texture_2d<f32>;
// The sun's visibility at each pixel (the frame's `sun_visibility`: media's
// shadow times the occluders' `directional_visibility`, or the occluders'
// alone where no sky combines them), x the
// visibility and yzw the sun's direction it holds for; zero where none is
// published.
@group(1) @binding(10) var sun_visibility: texture_2d<f32>;
// The frame's indirect occlusion (`helio_frame_api::lighting::indirect_occlusion::
// TEXTURE`): the screen-space visibility of the hemisphere and its bent
// normal, the indirect diffuse's and the indirect specular's multiplier.
// 1x1 where no pass writes it (nothing occluded).
@group(1) @binding(11) var indirect_occlusion: texture_2d<f32>;
// The frame's far occlusion (`indirect_occlusion::FAR`): the sky beyond the
// screen-space reach (a forest's crowns) and the light those occluders return.
// 1x1 where no pass writes it (the sky open, nothing returned).
@group(1) @binding(12) var indirect_occlusion_far: texture_2d<f32>;

// Group 2 – lights, shadows, environment (same as forward geometry pass)
@group(2) @binding(0) var <storage, read> lights:          array<GpuLight>;
@group(2) @binding(1)  var shadow_atlas:         texture_depth_2d_array;  // Dynamic (Movable objects)
@group(2) @binding(11) var static_shadow_atlas:  texture_depth_2d_array;  // Static (cached forever)
@group(2) @binding(2) var shadow_sampler: sampler_comparison;
// Reflection cube array. Layer i is capture i's pre-filtered cubemap; mip m
// corresponds to a GGX lobe of increasing roughness. Layer 0 doubles as the
// skylight fallback for surfaces no capture reaches.
@group(2) @binding(3) var env_cube:       texture_cube_array<f32>;
@group(2) @binding(4) var <storage, read> shadow_matrices: array<LightMatrix>;
@group(2) @binding(6) var env_sampler:    sampler;
// The sky's radiance table (the atmosphere's sky along a direction) and its
// sampler, for `sky_radiance_eval`.
@group(2) @binding(22) var sky_radiance: texture_3d<f32>;
@group(2) @binding(23) var sky_radiance_sampler: sampler;
@group(2) @binding(7) var shadow_depth_sampler: sampler;  // Non-comparison sampler for PCSS blocker search
// Radiance media add at each pixel (`helio_frame_api::lighting::TRANSMISSION`:
// light water focuses, say), added to the indirect term. 1x1 black without.
@group(2) @binding(8) var transmission: texture_2d<f32>;
// The frame's indirect-specular layers (`helio_frame_api::lighting::
// INDIRECT_SPECULAR_LAYERS`), composited over the environment in order: rgb
// the reflected radiance before Fresnel, a its coverage. 1x1 black without.
@group(2) @binding(14) var specular_layer_0: texture_2d<f32>;
@group(2) @binding(16) var specular_layer_1: texture_2d<f32>;
@group(2) @binding(17) var planar_sampler: sampler;
// IES light profile textures (R8Unorm, 256×256 per slice, C type angular distribution)
@group(2) @binding(18) var ies_textures: texture_2d_array<f32>;
// The closed form's table (`helio_light_api::ltc_table`): a shaped light's
// linearly transformed cosines (`light_ltc`).
@group(2) @binding(28) var ltc_table: texture_2d<f32>;
@group(2) @binding(19) var ies_sampler: sampler;
// Coloured transmittance of translucent shadow casters (stained glass), stored
// as complements: rgb = 1 - T, a = 1 - light-space depth of the nearest pane.
// Zero is unfiltered. See helio-pass-shadow.
@group(2) @binding(20) var shadow_transmittance: texture_2d_array<f32>;
@group(2) @binding(21) var transmittance_sampler: sampler;

// Direct light denoised outputs & directional visibility (bound in `composite_bgl_2` for `fs_composite`).
@group(2) @binding(24) var direct_diffuse_0: texture_2d<f32>;
@group(2) @binding(25) var direct_diffuse_1: texture_2d<f32>;
@group(2) @binding(26) var direct_specular_0: texture_2d<f32>;
@group(2) @binding(27) var directional_visibility: texture_2d_array<f32>;

// Reflection captures, uploaded sorted by influence volume, largest first.
// The blend below runs front-to-back and saturates, so ordering is what lets a
// small capture override the larger one it sits inside.
struct GpuReflectionCapture {
    position_radius:    vec4<f32>,   // xyz = world position, w = influence radius
    extents_transition: vec4<f32>,   // xyz = local half-extents (box), w = transition distance
    world_to_local:     mat4x4<f32>, // box parallax; identity for spheres
    cubemap_index:      i32,         // cube array layer, -1 = no cubemap
    shape:              u32,         // 0 = sphere, 1 = box
    mobility:           u32,         // 0 = static, 1 = dynamic
    brightness:         f32,
}
@group(2) @binding(15) var<storage, read> reflection_captures: array<GpuReflectionCapture>;

const CAPTURE_SHAPE_SPHERE: u32 = 0u;
const CAPTURE_SHAPE_BOX:    u32 = 1u;

// Highest mip of the prefiltered reflection cubes (roughness 1 maps here).
const ENV_MAX_LOD: f32 = 8.0;

// Group 3 – Z-binned light culling results (written by LightCullPass each frame)
const TILE_SIZE: u32 = 16u;
@group(3) @binding(0) var<storage, read> light_zbin_data: array<u32>;
@group(3) @binding(1) var<storage, read> tile_light_counts: array<u32>;
// The frame's indirect diffuse / pi a pixel (`indirect_diffuse`): rgb and
// how much its publisher holds the point, half floats. One entry (none
// held): nothing publishes it.
@group(3) @binding(3) var<storage, read> gi_irradiance: array<vec2<u32>>;

// ── Fullscreen-triangle vertex shader ────────────────────────────────────────

struct VSOut {
    @builtin(position) clip_pos: vec4<f32>,
}

@vertex
fn vs_main(@builtin(vertex_index) vi: u32) -> VSOut {
    // Three vertices covering the entire NDC square.
    // No vertex buffer required — just draw(3, 1, 0, 0).
    var pos = array<vec2<f32>, 3>(
        vec2<f32>(-1.0, -1.0),
        vec2<f32>( 3.0, -1.0),
        vec2<f32>(-1.0,  3.0),
    );
    var out: VSOut;
    out.clip_pos = vec4<f32>(pos[vi], 0.0, 1.0);
    return out;
}

// ── Shadow helpers ────────────────────────────────────────────────────────────

// The plane of the surface a pixel shows, from the depth of its right and
// lower neighbours: the geometric normal the G-buffer does not hold (it stores
// the normal-mapped one). A shadow lookup takes the receiver plane from this:
// a normal map's per-pixel tilt would otherwise change the depth bias from
// pixel to pixel and shade a lit face with its own relief. Across a depth edge
// (a neighbour far off the footprint of a pixel, or sky) the shading normal
// stands in.
// ── Sheen (SURFACE_FLAG_SHEEN) ───────────────────────────────────────────────
// A cloth's fibres scatter light toward grazing angles. Charlie distribution
// (Estevez and Kulla) with the Neubelt visibility, times the sheen colour.
fn sheen_lobe(N: vec3<f32>, V: vec3<f32>, L: vec3<f32>, roughness: f32) -> f32 {
    let NdL = max(dot(N, L), 0.0);
    let NdV = max(dot(N, V), 1e-3);
    let H = normalize(L + V);
    let NdH = clamp(dot(N, H), 0.0, 1.0);
    let alpha = max(roughness * roughness, 0.07);
    let inv = 1.0 / alpha;
    let sin2 = max(1.0 - NdH * NdH, 0.0078125);
    let d = (2.0 + inv) * pow(sin2, inv * 0.5) / (2.0 * 3.14159265);
    let v = 1.0 / (4.0 * (NdL + NdV - NdL * NdV));
    return d * v * NdL;
}
// ── Clear coat (SURFACE_FLAG_CLEARCOAT) ──────────────────────────────────────
// A dielectric layer (F0 0.04) over the base: GGX with Schlick Fresnel and the
// Smith visibility, times its strength.
fn coat_fresnel(cos_theta: f32) -> f32 {
    let o = clamp(1.0 - cos_theta, 0.0, 1.0);
    let o2 = o * o;
    return 0.04 + 0.96 * o2 * o2 * o;
}
fn coat_lobe(N: vec3<f32>, V: vec3<f32>, L: vec3<f32>, roughness: f32) -> f32 {
    let NdL = max(dot(N, L), 0.0);
    let NdV = max(dot(N, V), 1e-3);
    let H = normalize(L + V);
    let NdH = clamp(dot(N, H), 0.0, 1.0);
    let a = max(roughness * roughness, 0.002);
    let a2 = a * a;
    let e = NdH * NdH * (a2 - 1.0) + 1.0;
    let d = a2 / (3.14159265 * e * e);
    let vis = 0.5 / (NdL * sqrt(NdV * NdV * (1.0 - a2) + a2) + NdV * sqrt(NdL * NdL * (1.0 - a2) + a2) + 1e-4);
    return d * vis * coat_fresnel(clamp(dot(V, H), 0.0, 1.0)) * NdL;
}
// What the sheen layer reflects of light from every direction above (an
// irradiance's factor): a fit to the Charlie lobe's directional albedo, low
// head-on and rising toward the silhouette, lower for the sharper lobes.
fn sheen_albedo(NdV: f32, roughness: f32) -> f32 {
    let o = clamp(1.0 - NdV, 0.0, 1.0);
    return mix(0.3, 0.9, o * o * o) * (0.5 + 0.5 * roughness);
}

fn surface_plane_normal(pix: vec2<i32>, world_pos: vec3<f32>, eye: vec3<f32>, fallback: vec3<f32>, screen_size: vec2<f32>) -> vec3<f32> {
    let limit = 0.02 * length(world_pos - eye);
    let max_pix = vec2<i32>(screen_size) - vec2<i32>(1);
    let qx = min(pix + vec2<i32>(1, 0), max_pix);
    let qy = min(pix + vec2<i32>(0, 1), max_pix);
    let dx = textureLoad(gbuf_depth, qx, 0);
    let dy = textureLoad(gbuf_depth, qy, 0);
    if helio_is_sky(dx) || helio_is_sky(dy) { return fallback; }
    let ux = (vec2<f32>(qx) + 0.5) / screen_size;
    let uy = (vec2<f32>(qy) + 0.5) / screen_size;
    let hx = cameras[0].view_proj_inv * vec4<f32>(ux.x * 2.0 - 1.0, 1.0 - ux.y * 2.0, dx, 1.0);
    let hy = cameras[0].view_proj_inv * vec4<f32>(uy.x * 2.0 - 1.0, 1.0 - uy.y * 2.0, dy, 1.0);
    let step_x = hx.xyz / hx.w - world_pos;
    let step_y = hy.xyz / hy.w - world_pos;
    if length(step_x) > limit || length(step_y) > limit { return fallback; }
    let n = cross(step_y, step_x);
    let n_len = length(n);
    if n_len < 1e-12 { return fallback; }
    // Facing the side the shading normal faces.
    return select(-n, n, dot(n, fallback) >= 0.0) / n_len;
}

// The lights' filtering (`//!use shadow_filter`) from this view's eye and cascades.
fn shadow_light(light_idx: u32) -> ShadowLight {
    let light = lights[light_idx];
    return ShadowLight(light.position_range.xyz, light.direction_outer.xyz, light.shadow_index, light.light_type, shadow_light_size(light.light_type, light.inner_angle, light.shape));
}
fn light_transmittance(light_idx: u32, world_pos: vec3<f32>, N: vec3<f32>) -> vec3<f32> {
    if !ENABLE_SHADOWS { return vec3<f32>(1.0); }
    return shadow_map_tint(shadow_light(light_idx), world_pos, N, cameras[0].position_near.xyz);
}

// MAX_SHADOW_LIGHTS bounds the atlas caster slot (shadow_index / 6), not the
// light's row. SceneDB rows are entity indices, so a row bound silently
// dropped shadows for every light spawned after the 42nd entity.
fn raster_shadow_factor(light_idx: u32, world_pos: vec3<f32>, N: vec3<f32>, frag_coord: vec2<f32>) -> f32 {
    if !ENABLE_SHADOWS { return 1.0; }
    return shadow_map_factor(shadow_light(light_idx), world_pos, N, cameras[0].position_near.xyz, frag_coord);
}

// ── Surface flags (read from gbuf_extra.a) ──────────────────────────────────

// ── Reflection captures ──────────────────────────────────────────────────────

// Anchor the reflection ray to the capture's sphere so the cubemap reads as a
// room at a real distance rather than an infinitely distant backdrop.
fn parallax_sphere(P: vec3<f32>, R: vec3<f32>, center: vec3<f32>, radius: f32) -> vec3<f32> {
    let oc = P - center;
    let b  = dot(oc, R);
    let c  = dot(oc, oc) - radius * radius;
    let disc = b * b - c;
    if disc < 0.0 {
        return R;
    }
    let t = -b + sqrt(disc);  // far hit: the ray leaves the volume here
    if t <= 0.0 {
        return R;
    }
    return (P + R * t) - center;
}

// Box parallax against the capture's oriented box.
//
// The slab test runs in capture-local space, but the resulting ray parameter t
// is invariant under the affine world→local transform, so the hit point can be
// reconstructed in world space as P + R*t. That keeps this to a single stored
// matrix — reconstructing the hit in local space instead would need the inverse
// transform as well, just to rotate the direction back.
fn parallax_box(P: vec3<f32>, R: vec3<f32>, cap: GpuReflectionCapture) -> vec3<f32> {
    let pl = (cap.world_to_local * vec4<f32>(P, 1.0)).xyz;
    let rl = (cap.world_to_local * vec4<f32>(R, 0.0)).xyz;
    let e  = cap.extents_transition.xyz;

    // Components of rl at zero produce infinities here; max() then discards
    // them, which is the correct answer for a ray parallel to that slab.
    let inv = 1.0 / rl;
    let t1  = (-e - pl) * inv;
    let t2  = (e - pl) * inv;
    let tv  = max(t1, t2);
    let t   = min(min(tv.x, tv.y), tv.z);
    if t <= 0.0 || !(t < 3.402823e38) {
        return R;
    }
    return (P + R * t) - cap.position_radius.xyz;
}

// How strongly a capture claims this point: 1 well inside, falling to 0 at the
// volume boundary so neighbouring captures cross-fade instead of popping.
fn capture_weight(P: vec3<f32>, cap: GpuReflectionCapture) -> f32 {
    if cap.shape == CAPTURE_SHAPE_BOX {
        let pl = (cap.world_to_local * vec4<f32>(P, 1.0)).xyz;
        let e  = cap.extents_transition.xyz;
        let d  = e - abs(pl);  // distance inside each pair of faces
        if d.x < 0.0 || d.y < 0.0 || d.z < 0.0 {
            return 0.0;
        }
        let transition = max(cap.extents_transition.w, 1e-4);
        return clamp(min(min(d.x, d.y), d.z) / transition, 0.0, 1.0);
    }
    let radius = cap.position_radius.w;
    let dist   = distance(P, cap.position_radius.xyz);
    if dist > radius {
        return 0.0;
    }
    // Fade across the outer 10% of the radius.
    let fade = max(radius * 0.1, 1e-4);
    return clamp((radius - dist) / fade, 0.0, 1.0);
}

// Blend every capture covering P, then let the skylight fill whatever coverage
// is left over.
//
// Captures arrive sorted smallest-influence-first, so accumulating front-to-back
// gives a small capture first claim on the pixel and lets the loop stop early
// once coverage saturates.
fn sample_reflection_environment(P: vec3<f32>, R: vec3<f32>, lod: f32) -> vec3<f32> {
    var accum   = vec3<f32>(0.0);
    var accum_a = 0.0;

    // Reflections compiled out for this target: no capture blend, and no
    // skylight fallback either — the skylight is layer 0 of the same cube array.
    if globals.enable_reflections == 0u {
        return accum;
    }

    let count = min(globals.reflection_capture_count, 64u);
    for (var i = 0u; i < count; i = i + 1u) {
        if accum_a >= 0.999 {
            break;
        }
        let cap = reflection_captures[i];
        if cap.cubemap_index < 0 {
            continue;  // no cubemap resident yet (unbaked, or awaiting capture)
        }
        let w = capture_weight(P, cap);
        if w <= 0.0 {
            continue;
        }

        var dir: vec3<f32>;
        if cap.shape == CAPTURE_SHAPE_BOX {
            dir = parallax_box(P, R, cap);
        } else {
            dir = parallax_sphere(P, R, cap.position_radius.xyz, cap.position_radius.w);
        }

        let s = textureSampleLevel(env_cube, env_sampler, dir, cap.cubemap_index, lod).rgb
              * cap.brightness;
        let contrib = w * (1.0 - accum_a);
        accum   = accum + s * contrib;
        accum_a = accum_a + contrib;
    }

    if accum_a < 0.999 {
        // Layer 0 stands in as the skylight: an un-parallaxed lookup for points
        // no capture reaches.
        var sky = textureSampleLevel(env_cube, env_sampler, R, 0, lod).rgb;
        if !any(sky > vec3<f32>(0.0)) {
            // No cube holds the sky: the atmosphere's own radiance along R
            // (km from the eye), so a rough dielectric's F0 and the coat
            // reflect the sky as the BSDF's lobe says.
            sky = sky_radiance_eval((P - cameras[0].position_near.xyz) * 0.001, R);
        }
        accum = accum + sky * (1.0 - accum_a);
    }
    return accum;
}

// ── Tonemapping & bloom ───────────────────────────────────────────────────────
// Handled by PostProcessPass (helio-pass-postprocess). This pass writes raw HDR
// linear light to pre_aa — no tonemapping or bloom here.

// ── Fragment entry ────────────────────────────────────────────────────────────

struct DeferredDebug {
    hit: bool,
    color: vec4<f32>,
}

struct DeferredGeometry {
    screen_size: vec2<f32>,
    world_pos: vec3<f32>,
    N: vec3<f32>,
    N_plane: vec3<f32>,
    coat_n: vec3<f32>,
    eye: vec3<f32>,
    V: vec3<f32>,
    NdV: f32,
    F0: vec3<f32>,
    lit_surface: SurfaceData,
    content_space: u32,
    remapped: bool,
    has_subsurface: bool,
    two_sided: bool,
    has_sheen: bool,
    has_coat: bool,
    sss_color: vec3<f32>,
    ao_returned: f32,
    ao_combined: f32,
    far: IndirectOcclusionFar,
}

fn load_deferred_surface(pix: vec2<i32>) -> SurfaceData {
    return gbuffer_surface_at(GBufferSurfaceTexels(
        textureLoad(gbuf_albedo, pix, 0),
        textureLoad(gbuf_normal, pix, 0),
        textureLoad(gbuf_orm, pix, 0),
        textureLoad(gbuf_emissive, pix, 0),
        textureLoad(gbuf_sss, pix, 0),
        textureLoad(gbuf_extra, pix, 0),
    ));
}

fn try_gbuffer_debug_before_geometry(
    pix: vec2<i32>,
    surface: SurfaceData,
    surface_tag: vec2<f32>,
    ao_combined: f32,
) -> DeferredDebug {
    let none = DeferredDebug(false, vec4<f32>(0.0));
    let is_traced = gbuffer_tagged(surface_tag, GBUFFER_TAG_TRACED);
    if globals.debug_mode == 32u
        || globals.debug_mode == 34u
        || (globals.debug_mode == 35u && pix.x * 2 < i32(textureDimensions(gbuf_albedo).x))
    {
        if is_traced {
            return DeferredDebug(true, vec4<f32>(surface.albedo.rgb, 1.0));
        }
        return DeferredDebug(true, vec4<f32>(0.035, 0.035, 0.035, 1.0));
    }
    if globals.debug_mode == 33u {
        let painted_by_virtual_geometry = surface.alpha < 0.004;
        if is_traced {
            return DeferredDebug(true, vec4<f32>(0.12, 0.78, 1.0, 1.0));
        }
        if painted_by_virtual_geometry {
            return DeferredDebug(true, vec4<f32>(surface.albedo.rgb, 1.0));
        }
        return DeferredDebug(true, vec4<f32>(1.0, 0.36, 0.08, 1.0));
    }
    if globals.debug_mode == 6u {
        return DeferredDebug(true, vec4<f32>(vec3<f32>(surface.roughness), 1.0));
    }
    if globals.debug_mode == 7u {
        return DeferredDebug(true, vec4<f32>(vec3<f32>(surface.metallic), 1.0));
    }
    if globals.debug_mode == 8u {
        return DeferredDebug(true, vec4<f32>(vec3<f32>(surface.ao), 1.0));
    }
    if globals.debug_mode == 9u {
        let readable_emissive = surface.emissive / (vec3<f32>(1.0) + max(surface.emissive, vec3<f32>(0.0)));
        return DeferredDebug(true, vec4<f32>(readable_emissive, 1.0));
    }
    if globals.debug_mode == 12u {
        return DeferredDebug(true, vec4<f32>(vec3<f32>(ao_combined), 1.0));
    }
    if globals.debug_mode == 13u {
        return DeferredDebug(true, vec4<f32>(clamp(surface.specular_f0, vec3<f32>(0.0), vec3<f32>(1.0)), 1.0));
    }
    if globals.debug_mode == 14u {
        if !gbuffer_has_payload(surface_tag) {
            return DeferredDebug(true, vec4<f32>(0.12, 0.12, 0.12, 1.0));
        }
        return DeferredDebug(true, vec4<f32>(fract(surface_tag), 0.0, 1.0));
    }
    if globals.debug_mode == 1u || globals.debug_mode == 2u || globals.debug_mode == 4u
        || globals.unlit_albedo != 0u
        || globals.debug_mode == 20u || globals.debug_mode == 21u
        || (globals.debug_mode >= 100u && globals.debug_mode < 128u)
    {
        return DeferredDebug(true, vec4<f32>(surface.albedo.rgb, surface.alpha));
    }
    if globals.debug_mode == 5u {
        return DeferredDebug(true, vec4<f32>(surface.normal * 0.5 + 0.5, 1.0));
    }
    return none;
}

fn decode_deferred_geometry(
    pix: vec2<i32>,
    clip_xy: vec2<f32>,
    depth: f32,
    surface: SurfaceData,
    surface_tag: vec2<f32>,
    far: IndirectOcclusionFar,
    ao_returned: f32,
    ao_combined: f32,
) -> DeferredGeometry {
    let screen_size = vec2<f32>(textureDimensions(gbuf_albedo));
    let uv_01 = clip_xy / screen_size;
    let ndc_xy = vec2<f32>(uv_01.x * 2.0 - 1.0, 1.0 - uv_01.y * 2.0);
    let world_h = cameras[0].view_proj_inv * vec4<f32>(ndc_xy, depth, 1.0);
    let world_pos_host = world_h.xyz / world_h.w;

    let remap_chain = gbuffer_remap_of(surface_tag);
    let remapped = remap_chain >= 0;
    var world_pos = world_pos_host;
    var N = surface.normal;
    var eye = cameras[0].position_near.xyz;
    var content_space = 0u;
    if remapped {
        let unmap = view_remaps[remap_chain];
        let r = u32(remap_chain);
        content_space = remap_spaces[r / 4u][r % 4u];
        world_pos = (unmap * vec4<f32>(world_pos_host, 1.0)).xyz;
        N = normalize((unmap * vec4<f32>(surface.normal, 0.0)).xyz);
        eye = (unmap * vec4<f32>(eye, 1.0)).xyz;
    }

    var N_plane = N;
    if !remapped {
        N_plane = surface_plane_normal(pix, world_pos, eye, N, screen_size);
    }

    let F0 = clamp(surface.specular_f0, vec3<f32>(0.0), vec3<f32>(0.999));
    let V = normalize(eye - world_pos);
    let NdV = max(dot(N, V), 0.0);
    var lit_surface = surface;
    lit_surface.normal = N;
    lit_surface.specular_f0 = F0;
    if globals.leaf_transmission_lobe == 0u {
        lit_surface.flags &= ~SURFACE_FLAG_BROAD_TRANSMISSION;
    }

    let surface_flags = surface.flags;
    let has_subsurface = (surface_flags & SURFACE_FLAG_SUBSURFACE) != 0u;
    let two_sided = (surface_flags & SURFACE_FLAG_TWO_SIDED) != 0u;
    let has_sheen = (surface_flags & SURFACE_FLAG_SHEEN) != 0u;
    let has_coat = (surface_flags & SURFACE_FLAG_CLEARCOAT) != 0u;
    let coat_n = select(N, N_plane, dot(N_plane, N) > 0.5);

    return DeferredGeometry(
        screen_size,
        world_pos,
        N,
        N_plane,
        coat_n,
        eye,
        V,
        NdV,
        F0,
        lit_surface,
        content_space,
        remapped,
        has_subsurface,
        two_sided,
        has_sheen,
        has_coat,
        surface.subsurface_color,
        ao_returned,
        ao_combined,
        far,
    );
}

fn try_surface_debug(g: DeferredGeometry) -> DeferredDebug {
    if globals.debug_mode == 19u {
        let fresnel = g.F0 + (vec3<f32>(1.0) - g.F0) * pow(1.0 - g.NdV, 5.0);
        return DeferredDebug(true, vec4<f32>(fresnel, 1.0));
    }
    if globals.debug_mode == 15u {
        return DeferredDebug(true, vec4<f32>(g.sss_color, 1.0));
    }
    if globals.debug_mode == 16u {
        return DeferredDebug(true, vec4<f32>(
            clamp(g.lit_surface.roughness_aniso_x, 0.0, 1.0),
            clamp(g.lit_surface.roughness_aniso_y, 0.0, 1.0),
            fract(g.lit_surface.aniso_rotation / (2.0 * 3.14159265)),
            1.0,
        ));
    }
    if globals.debug_mode == 17u {
        let surface_flags = g.lit_surface.flags;
        return DeferredDebug(true, vec4<f32>(
            select(0.0, 1.0, (surface_flags & SURFACE_FLAG_ANISOTROPIC) != 0u),
            select(0.0, 1.0, g.has_subsurface),
            select(0.0, 1.0, (surface_flags & SURFACE_FLAG_LOW_SPECULAR) != 0u),
            1.0,
        ));
    }
    if globals.debug_mode == 18u {
        let radius = max(g.lit_surface.subsurface_radius, 0.0);
        let readable_radius = radius / (1.0 + radius);
        return DeferredDebug(true, vec4<f32>(vec3<f32>(readable_radius), 1.0));
    }
    return DeferredDebug(false, vec4<f32>(0.0));
}

// Whether `sun_seen` holds a term for light-list row `light_idx` (x), and the
// term (y): the sky's sun, or without a sky the light it names by direction.
fn sun_visibility_at(pix: vec2<i32>, light_idx: u32, sun_seen: vec4<f32>) -> vec2<f32> {
    if dot(sun_seen.yzw, sun_seen.yzw) <= 0.5 { return vec2<f32>(0.0, 1.0); }
    let sky_sun_row_id = sky_frame.directional_light_count.y;
    var holds = sky_sun_row_id != 0u && sky_sun_row_id - 1u == light_idx;
    if sky_sun_row_id == 0u && lights[light_idx].light_type == 0u {
        holds = dot(normalize(sun_seen.yzw), normalize(-lights[light_idx].direction_outer.xyz)) > 0.99999;
    }
    if holds {
        return vec2<f32>(1.0, clamp(sun_seen.x, 0.0, 1.0));
    }
    return vec2<f32>(0.0, 1.0);
}

fn finish_deferred_lighting(
    clip_xy: vec2<f32>,
    g: DeferredGeometry,
    diffuse_ref: vec3<f32>,
    Lo: vec3<f32>,
    Lo_sheen: vec3<f32>,
    Lo_coat: vec3<f32>,
) -> vec4<f32> {
    var sss_transmission = vec3<f32>(0.0);
    if g.has_subsurface {
        let rim = pow(1.0 - g.NdV, 3.0);
        sss_transmission = g.sss_color * rim * 1.2;
    }

    let sky_scale = globals.ambient_color.rgb * globals.ambient_intensity;
    var hemi = surface_ambient(g.world_pos - g.eye, g.N, sky_scale, g.content_space == 0u) * diffuse_ref;

    let gi_word = u32(clip_xy.y) * u32(g.screen_size.x) + u32(clip_xy.x);
    var gi_weight = 0.0;
    var gi = vec3<f32>(0.0);
    if arrayLength(&gi_irradiance) > 1u && gi_word < arrayLength(&gi_irradiance) {
        let gi_val = gi_irradiance[gi_word];
        let ba = unpack2x16float(gi_val.y);
        gi = vec3<f32>(unpack2x16float(gi_val.x), ba.x);
        gi_weight = clamp(ba.y, 0.0, 1.0);
        if globals.debug_mode == 29u {
            let l = vec3<f32>(0.2126, 0.7152, 0.0722);
            let stops = log2(max(dot(gi * diffuse_ref, l), 1e-6) / max(dot(hemi, l), 1e-6)) * gi_weight;
            return vec4<f32>(clamp(-stops / 3.0, 0.0, 1.0), clamp(stops / 3.0, 0.0, 1.0), 0.0, 1.0);
        }
        hemi = mix(hemi, gi * diffuse_ref, gi_weight);
    }
    if globals.debug_mode == 29u {
        return vec4<f32>(0.0, 0.0, 0.3, 1.0);
    }
    if globals.debug_mode == 28u || globals.debug_mode == 36u || globals.debug_mode == 37u || globals.debug_mode == 39u {
        return vec4<f32>(select(vec3<f32>(0.25, 0.0, 0.25), gi, gi_weight > 0.0), 1.0);
    }
    if globals.debug_mode == 27u {
        return vec4<f32>(gi_weight, 0.0, 0.0, 1.0);
    }

    var sheen_extra = vec3<f32>(0.0);
    if g.has_sheen {
        let sheen_irradiance = mix(
            surface_ambient(g.world_pos - g.eye, g.N, sky_scale, g.content_space == 0u),
            gi,
            gi_weight,
        );
        sheen_extra = g.sss_color * sheen_albedo(g.NdV, g.lit_surface.subsurface_radius) * sheen_irradiance * g.ao_combined;
    }

    var through_ambient = vec3<f32>(0.0);
    if g.two_sided {
        let behind = surface_ambient(g.world_pos - g.eye, -g.N, sky_scale, g.content_space == 0u);
        let l = vec3<f32>(0.2126, 0.7152, 0.0722);
        let open = max(dot(surface_ambient(g.world_pos - g.eye, g.N, sky_scale, g.content_space == 0u), l), 1e-6);
        let seen = mix(1.0, clamp(dot(gi, l) / open, 0.0, 1.0), gi_weight);
        through_ambient = behind * g.sss_color * seen;
    }

    let ambient_final = hemi + through_ambient;
    let keep = sheen_keep_of(g);
    let lo_final = Lo * keep + Lo_sheen + Lo_coat;
    let indirect = (ambient_final * g.ao_combined + g.far.returned * diffuse_ref * g.ao_returned) * keep;
    var color = lo_final + indirect;
    if globals.debug_mode == 22u {
        return vec4<f32>(lo_final, 1.0);
    }
    if globals.debug_mode == 23u {
        return vec4<f32>(indirect, 1.0);
    }
    if globals.debug_mode == 24u {
        return vec4<f32>(color, 1.0);
    }
    if globals.debug_mode == 25u {
        return vec4<f32>(g.lit_surface.emissive + sss_transmission, 1.0);
    }
    color += g.lit_surface.emissive;
    color += sheen_extra;
    color += sss_transmission;
    return vec4<f32>(color, g.lit_surface.alpha);
}

struct DeferredDirectAccum {
    Lo:       vec3<f32>,
    Lo_sheen: vec3<f32>,
    Lo_coat:  vec3<f32>,
}

// The share of the base lobes a sheen or a clear coat leaves.
fn sheen_keep_of(g: DeferredGeometry) -> f32 {
    if g.has_coat {
        return 1.0 - coat_fresnel(max(dot(g.coat_n, g.V), 0.0)) * g.sss_color.x;
    }
    if g.has_sheen {
        return 1.0 - max(g.sss_color.r, max(g.sss_color.g, g.sss_color.b)) * sheen_albedo(g.NdV, g.lit_surface.subsurface_radius);
    }
    return 1.0;
}

// The light id of layer `layer` of `directional_visibility` (0: none).
fn listed_light_id(layer: u32) -> u32 {
    let v = directional_visibility_lights[1u + (layer >> 2u)];
    let c = layer & 3u;
    return select(
        select(v.z, v.w, c == 3u),
        select(v.x, v.y, c == 1u),
        c < 2u,
    );
}

// Whether light-list row `light_idx` is listed beside the visibility layers.
fn is_listed_light(light_idx: u32) -> bool {
    let count = min(directional_visibility_lights[0].x, 32u);
    for (var layer = 0u; layer < count; layer++) {
        let id = listed_light_id(layer);
        if id != 0u && (id & 0x0fffffffu) == light_idx { return true; }
    }
    return false;
}

// The budgeted infinite lights' analytic terms, each times its traced
// visibility (`sun_visibility` for the sky's sun, else its layer of
// `directional_visibility`). `march_contact`: the closed form's screen-space
// contact shadows as well, the only shadow of blades no ray tests.
fn listed_infinite_lights(
    g: DeferredGeometry,
    surface: SurfaceData,
    pix: vec2<i32>,
    sun_seen: vec4<f32>,
    march_contact: bool,
) -> DeferredDirectAccum {
    var acc = DeferredDirectAccum(vec3<f32>(0.0), vec3<f32>(0.0), vec3<f32>(0.0));
    let vis_count = min(
        directional_visibility_lights[0].x,
        min(textureNumLayers(directional_visibility), 32u),
    );
    if vis_count == 0u { return acc; }
    let vis_size = vec2<i32>(textureDimensions(directional_visibility));
    let vis_pix = min(pix, vis_size - 1);
    let lit = bsdf_prepare(g.lit_surface, g.V);
    for (var layer = 0u; layer < vis_count; layer++) {
        let light_id = listed_light_id(layer);
        if light_id == 0u { continue; }
        let light_idx = light_id & 0x0fffffffu;
        if light_idx >= globals.light_count { continue; }
        let light = lights[light_idx];
        if light.light_type != 0u || light.color_intensity.w <= 0.0 { continue; }
        if select(!helio_camera_sees_space(cameras[0], light_space(light)),
                  light_space(light) != g.content_space, g.remapped) { continue; }
        let facing = dot(g.N, normalize(-light.direction_outer.xyz));
        let back = facing < -1e-4 && g.two_sided;
        if facing <= 0.0 && !back { continue; }
        var sf = 1.0;
        if !g.remapped {
            let sun_hit = sun_visibility_at(pix, light_idx, sun_seen);
            if sun_hit.x > 0.5 {
                sf = sun_hit.y;
            } else {
                let dvis = textureLoad(directional_visibility, vis_pix, i32(layer), 0);
                sf = clamp(dvis.x, 0.0, 1.0);
            }
            if march_contact && sf > 0.0 && light_traces_shadows(light) {
                sf = min(sf, contact_visibility(light, g.world_pos, select(g.N_plane, -g.N_plane, back)));
            }
        }
        let incidence = light_directional_incidence(light, g.world_pos, g.eye);
        acc.Lo += bsdf_eval_prepared(lit, incidence.L) * incidence.radiance * sf;
        if g.has_sheen {
            acc.Lo_sheen += g.sss_color * sheen_lobe(g.N, g.V, incidence.L, surface.subsurface_radius) * incidence.radiance * sf;
        }
        if g.has_coat {
            acc.Lo_coat += g.sss_color.x * coat_lobe(g.coat_n, g.V, incidence.L, surface.subsurface_radius) * incidence.radiance * sf;
        }
    }
    return acc;
}

fn count_affecting_light(
    light_idx: u32,
    world_pos: vec3<f32>,
    remapped: bool,
    content_space: u32,
) -> vec2<f32> {
    let light = lights[light_idx];
    if light.color_intensity.w <= 0.0 { return vec2<f32>(0.0); }
    if select(!helio_camera_sees_space(cameras[0], light_space(light)),
              light_space(light) != content_space, remapped) { return vec2<f32>(0.0); }
    if light.light_type != 0u {
        let to_light = light.position_range.xyz - world_pos;
        let dist = length(to_light);
        let range = max(light.position_range.w, 1e-4);
        if dist >= range { return vec2<f32>(0.0); }
    }
    let has_shadow = light.shadow_index != 0xffffffffu
        && (!remapped || (content_space == 0u && light.light_type != 0u));
    return vec2<f32>(1.0, select(0.0, 1.0, has_shadow));
}

fn shade_deferred_light(
    light_idx: u32,
    g: DeferredGeometry,
    lit: BsdfPrepared,
    pix: vec2<i32>,
    clip_xy: vec2<f32>,
    sun_seen: vec4<f32>,
    acc: DeferredDirectAccum,
) -> DeferredDirectAccum {
    let light = lights[light_idx];
    if light.color_intensity.w <= 0.0 { return acc; }
    if select(!helio_camera_sees_space(cameras[0], light_space(light)),
              light_space(light) != g.content_space, g.remapped) { return acc; }
    if light.light_type != 0u {
        let dist = length(light.position_range.xyz - g.world_pos);
        if dist > light.position_range.w { return acc; }
    }
    let shaped = light.light_type != 0u && light_has_extent(light);
    var to_light_dir: vec3<f32>;
    if light.light_type == 0u {
        to_light_dir = normalize(-light.direction_outer.xyz);
    } else {
        let to_light = light.position_range.xyz - g.world_pos;
        let len = length(to_light);
        if len <= 1e-6 { return acc; }
        to_light_dir = to_light / len;
    }
    let back = dot(g.N, to_light_dir) < -1e-4;
    if back && !g.two_sided && !shaped { return acc; }
    let N_lit = select(g.N, -g.N, back && g.two_sided);
    let N_receiver = select(g.N_plane, -g.N_plane, back && g.two_sided);
    var sf = 1.0;
    var transmit = vec3<f32>(1.0);
    let sun_hit = sun_visibility_at(pix, light_idx, sun_seen);
    let sun_is_traced = !g.remapped && light.light_type == 0u && globals.sun_traced != 0u && sun_hit.x > 0.5;
    if sun_is_traced {
        sf = sun_hit.y;
        if !g.two_sided {
            sf = min(sf, contact_visibility(light, g.world_pos, N_receiver));
        }
    } else if !g.remapped {
        sf = shadow_factor(light_idx, g.world_pos, N_receiver, clip_xy, globals.frame);
    } else if g.content_space == 0u && light.light_type != 0u {
        sf = raster_shadow_factor(light_idx, g.world_pos, N_lit, clip_xy);
    }
    if sf > 0.0 && (!g.remapped || (g.content_space == 0u && light.light_type != 0u)) {
        transmit = light_transmittance(light_idx, g.world_pos, N_lit);
    }
    if !sun_is_traced && !g.remapped && light.light_type == 0u && sun_hit.x > 0.5 {
        sf *= sun_hit.y;
    }
    var out = acc;
    if shaped {
        out.Lo += transmit * light_ltc(light, g.world_pos, g.lit_surface, g.V) * sf;
        return out;
    }
    let incidence = light_incidence(light, g.world_pos, g.eye);
    out.Lo += transmit * bsdf_eval_prepared(lit, incidence.L) * incidence.radiance * sf;
    if g.has_sheen {
        out.Lo_sheen += transmit * g.sss_color * sheen_lobe(g.N, g.V, incidence.L, g.lit_surface.subsurface_radius) * incidence.radiance * sf;
    }
    if g.has_coat {
        out.Lo_coat += transmit * g.sss_color.x * coat_lobe(g.coat_n, g.V, incidence.L, g.lit_surface.subsurface_radius) * incidence.radiance * sf;
    }
    return out;
}

// The Shadow Heatmap's bounds (`SHADOW_HEAT_MAX_LIGHTS` and
// `SHADOW_HEAT_MAX_CASTERS` on the Rust side): it evaluates shadows light by
// light, so a walk over every row of the light list with no bound runs past
// the driver's watchdog.
const SHADOW_HEAT_MAX_LIGHTS: u32 = 4096u;
const SHADOW_HEAT_MAX_CASTERS: u32 = 256u;

// The Shadow Heatmap: the mean shadow factor over the light list's rows. Only
// the live lights are walked (the z-bin lists' directional and local ones); a
// row with no light counts as lit. A pixel the bounds cut is tinted magenta.
fn shadow_heat(world_pos: vec3<f32>, N: vec3<f32>, frag_coord: vec2<f32>) -> vec4<f32> {
    let h = light_zbin_header();
    let walked = h.dir_count + min(h.remapped_count, SHADOW_HEAT_MAX_LIGHTS);
    var cut = h.remapped_count > SHADOW_HEAT_MAX_LIGHTS;
    var casters = 0u;
    var shadowed = 0.0;
    for (var i = 0u; i < walked; i++) {
        var light_idx: u32;
        if i < h.dir_count {
            light_idx = light_zbin_dir_index(i);
        } else {
            light_idx = light_zbin_remapped_light(h, i - h.dir_count);
        }
        if !light_casts_shadows(lights[light_idx]) { continue; }
        if casters >= SHADOW_HEAT_MAX_CASTERS {
            cut = true;
            continue;
        }
        casters++;
        shadowed += 1.0 - shadow_factor(light_idx, world_pos, N, frag_coord, globals.frame);
    }
    let rows = f32(globals.light_count);
    let sf = (rows - shadowed) / max(rows, 1.0);
    let color = vec3<f32>(sf);
    return vec4<f32>(select(color, mix(color, vec3<f32>(1.0, 0.0, 1.0), 0.5), cut), 1.0);
}

// Every light's closed-form terms: the whole frame without the composite
// (`fs_main`), and the remapped pixels over it (`fs_remapped`).
fn shade_closed_form(in: VSOut) -> vec4<f32> {
    let pix = vec2<i32>(i32(in.clip_pos.x), i32(in.clip_pos.y));

    let depth = textureLoad(gbuf_depth, pix, 0);
    if helio_is_sky(depth) { discard; }

    let surface = load_deferred_surface(pix);
    let surface_tag = textureLoad(gbuf_surface, pix, 0).rg;

    let far = indirect_occlusion_far_load(indirect_occlusion_far, pix);
    let ao_returned = surface.ao * indirect_occlusion_diffuse(
        indirect_occlusion_load(indirect_occlusion, pix, surface.normal),
        surface.albedo.rgb,
    );
    let ao_combined = ao_returned * far.visibility;

    if globals.debug_mode == 38u {
        let tile_x = u32(pix.x) / TILE_SIZE;
        let tile_y = u32(pix.y) / TILE_SIZE;
        let tile_idx = tile_y * globals.num_tiles_x + tile_x;
        let count = tile_light_counts[tile_idx];
        return vec4<f32>(complexity_color(f32(count) / 64.0), 1.0);
    }

    let pre_dbg = try_gbuffer_debug_before_geometry(pix, surface, surface_tag, ao_combined);
    if pre_dbg.hit { return pre_dbg.color; }

    let g = decode_deferred_geometry(pix, in.clip_pos.xy, depth, surface, surface_tag, far, ao_returned, ao_combined);
    let world_pos = g.world_pos;
    let N = g.N;
    let remapped = g.remapped;
    let content_space = g.content_space;
    let has_subsurface = g.has_subsurface;
    let surface_flags = surface.flags;

    if globals.debug_mode == 10u {
        return shadow_heat(world_pos, N, in.clip_pos.xy);
    }

    if globals.debug_mode == 11u && globals.light_count > 0u {
        let lc  = shadow_matrices[0u].mat * vec4<f32>(world_pos, 1.0);
        if lc.w > 0.001 {
            let ndc3 = lc.xyz / lc.w;
            let uv   = vec2<f32>(ndc3.x * 0.5 + 0.5, -ndc3.y * 0.5 + 0.5);
            if all(uv >= vec2<f32>(0.0)) && all(uv <= vec2<f32>(1.0))
                    && ndc3.z >= 0.0 && ndc3.z <= 1.0 {
                return vec4<f32>(ndc3.z, ndc3.z * 0.3, 0.0, 1.0);
            }
        }
        return vec4<f32>(0.0, 0.0, 0.2, 1.0);
    }

    let surf_dbg = try_surface_debug(g);
    if surf_dbg.hit { return surf_dbg.color; }

    let h = light_zbin_header();
    let view_z = -(cameras[0].view * vec4<f32>(world_pos, 1.0)).z;

    if globals.debug_mode == 50u || globals.debug_mode == 51u || globals.debug_mode == 52u {
        var totals = vec2<f32>(0.0);
        for (var i = 0u; i < h.dir_count; i++) {
            totals += count_affecting_light(light_zbin_dir_index(i), world_pos, remapped, content_space);
        }
        if remapped {
            for (var i = 0u; i < h.remapped_count; i++) {
                totals += count_affecting_light(light_zbin_remapped_light(h, i), world_pos, remapped, content_space);
            }
        } else if h.local_count > 0u && h.num_tiles_x > 0u && h.words_per_tile > 0u {
            let range = light_zbin_range(light_zbin_of(h, view_z));
            if range.x <= range.y && range.x < h.local_count {
                let max_s = min(range.y, h.local_count - 1u);
                let tile = light_zbin_tile(h, in.clip_pos.xy);
                let w_first = range.x >> 5u;
                let w_last = max_s >> 5u;
                for (var w = w_first; w <= w_last; w++) {
                    var mask = light_zbin_tile_word(h, tile, w, range.x, max_s);
                    while mask != 0u {
                        let bit = countTrailingZeros(mask);
                        mask &= mask - 1u;
                        let light_idx = light_zbin_sorted_light(h, w * 32u + bit);
                        totals += count_affecting_light(light_idx, world_pos, remapped, content_space);
                    }
                }
            }
        }
        let affecting_lights = totals.x;
        let shadow_work = totals.y;

        if globals.debug_mode == 50u {
            return vec4<f32>(complexity_color(affecting_lights / 8.0), 1.0);
        }

        let is_anisotropic = (surface_flags & SURFACE_FLAG_ANISOTROPIC) != 0u;
        var material_work = 1.0;
        material_work += select(0.0, 1.8, is_anisotropic) + select(0.0, 1.2, has_subsurface);
        let surface_work = 2.0 + material_work * 2.0 + affecting_lights * 1.6 + shadow_work * 1.1;
        if globals.debug_mode == 52u {
            let estimated_us_per_pixel = globals.measured_lighting_ms * 1000.0
                * surface_work / f32(max(globals.pixel_count, 1u));
            return vec4<f32>(time_cost_color(estimated_us_per_pixel), 1.0);
        }
        return vec4<f32>(complexity_color(surface_work / 32.0), 1.0);
    }

    let sun_seen = textureLoad(sun_visibility, pix, 0);
    if globals.debug_mode == 26u {
        return vec4<f32>(vec3<f32>(clamp(sun_seen.x, 0.0, 1.0)), 1.0);
    }
    var acc = DeferredDirectAccum(vec3<f32>(0.0), vec3<f32>(0.0), vec3<f32>(0.0));
    let lit = bsdf_prepare(g.lit_surface, g.V);
    if ENABLE_LIGHTING {
        for (var i = 0u; i < h.dir_count; i++) {
            let dir_idx = light_zbin_dir_index(i);
            if globals.infinite_separate != 0u && !remapped && is_listed_light(dir_idx) { continue; }
            acc = shade_deferred_light(dir_idx, g, lit, pix, in.clip_pos.xy, sun_seen, acc);
        }
        if remapped {
            for (var i = 0u; i < h.remapped_count; i++) {
                acc = shade_deferred_light(light_zbin_remapped_light(h, i), g, lit, pix, in.clip_pos.xy, sun_seen, acc);
            }
        } else if h.local_count > 0u && h.num_tiles_x > 0u && h.words_per_tile > 0u {
            let range = light_zbin_range(light_zbin_of(h, view_z));
            if range.x <= range.y && range.x < h.local_count {
                let max_s = min(range.y, h.local_count - 1u);
                let tile = light_zbin_tile(h, in.clip_pos.xy);
                let w_first = range.x >> 5u;
                let w_last = max_s >> 5u;
                for (var w = w_first; w <= w_last; w++) {
                    var mask = light_zbin_tile_word(h, tile, w, range.x, max_s);
                    while mask != 0u {
                        let bit = countTrailingZeros(mask);
                        mask &= mask - 1u;
                        let light_idx = light_zbin_sorted_light(h, w * 32u + bit);
                        acc = shade_deferred_light(light_idx, g, lit, pix, in.clip_pos.xy, sun_seen, acc);
                    }
                }
            }
        }
    }

    let diffuse_ref = bsdf_diffuse_reflectance(g.lit_surface, g.NdV);
    return finish_deferred_lighting(in.clip_pos.xy, g, diffuse_ref, acc.Lo, acc.Lo_sheen, acc.Lo_coat);
}

@fragment
fn fs_main(in: VSOut) -> @location(0) vec4<f32> {
    return shade_closed_form(in);
}

// Drawn over `fs_composite` while the frame has view remaps: the sampled
// direct light's signals know no portal remap, so a remapped pixel is lit
// from its own space's lights here.
@fragment
fn fs_remapped(in: VSOut) -> @location(0) vec4<f32> {
    let tag = textureLoad(gbuf_surface, vec2<i32>(in.clip_pos.xy), 0).rg;
    if gbuffer_remap_of(tag) < 0 { discard; }
    return shade_closed_form(in);
}

// Piece 5 composite entry point: combines the denoised ReSTIR DI diffuse and
// demodulated specular signals (`direct_diffuse_0/1`, `direct_specular_0`) and
// evaluates only the budgeted infinite lights from `directional_visibility_lights`
// with `directional_visibility` / `sun_visibility`. Keeps sampled textures <= 16.
@fragment
fn fs_composite(in: VSOut) -> @location(0) vec4<f32> {
    let pix = vec2<i32>(i32(in.clip_pos.x), i32(in.clip_pos.y));

    let depth = textureLoad(gbuf_depth, pix, 0);
    if helio_is_sky(depth) { discard; }

    let surface = load_deferred_surface(pix);
    let surface_tag = textureLoad(gbuf_surface, pix, 0).rg;

    let far = indirect_occlusion_far_load(indirect_occlusion_far, pix);
    let ao_returned = surface.ao * indirect_occlusion_diffuse(
        indirect_occlusion_load(indirect_occlusion, pix, surface.normal),
        surface.albedo.rgb,
    );
    let ao_combined = ao_returned * far.visibility;

    let pre_dbg = try_gbuffer_debug_before_geometry(pix, surface, surface_tag, ao_combined);
    if pre_dbg.hit { return pre_dbg.color; }

    let g = decode_deferred_geometry(pix, in.clip_pos.xy, depth, surface, surface_tag, far, ao_returned, ao_combined);
    let surf_dbg = try_surface_debug(g);
    if surf_dbg.hit { return surf_dbg.color; }

    let sun_seen = textureLoad(sun_visibility, pix, 0);
    if globals.debug_mode == 26u {
        return vec4<f32>(vec3<f32>(clamp(sun_seen.x, 0.0, 1.0)), 1.0);
    }

    let lit = bsdf_prepare(g.lit_surface, g.V);
    let e_view = bsdf_albedo_dir(lit.lo, lit.alpha);
    let spec_albedo = bsdf_reflected(e_view, g.F0);
    let diffuse_ref = bsdf_diffuse_albedo(g.lit_surface) * (1.0 - spec_albedo);

    var Lo = vec3<f32>(0.0);
    var Lo_sheen = vec3<f32>(0.0);
    var Lo_coat = vec3<f32>(0.0);
    if ENABLE_LIGHTING {
        let dd_pix = min(pix, vec2<i32>(textureDimensions(direct_diffuse_0)) - 1);
        let ds_pix = min(pix, vec2<i32>(textureDimensions(direct_specular_0)) - 1);
        let dd0 = textureLoad(direct_diffuse_0, dd_pix, 0);
        let dd1 = textureLoad(direct_diffuse_1, dd_pix, 0);
        let dd = denoise_irradiance(dd0, dd1, surface.normal);
        let ds = textureLoad(direct_specular_0, ds_pix, 0).rgb;
        Lo = (dd / BSDF_PI) * diffuse_ref + ds * spec_albedo;
        // Restore local-light sheen and clearcoat contributions from the
        // irradiance signal's dominant incoming direction (`dd1.xyz`).
        if (g.has_sheen || g.has_coat) && dot(dd1.xyz, dd1.xyz) > 1e-10 {
            let l_local = normalize(dd1.xyz);
            let ndl_local = dot(g.N, l_local);
            if ndl_local > 1e-3 {
                let rad_local = dd / max(ndl_local, 0.1);
                if g.has_sheen {
                    Lo_sheen += g.sss_color * sheen_lobe(g.N, g.V, l_local, surface.subsurface_radius) * rad_local;
                }
                if g.has_coat {
                    Lo_coat += g.sss_color.x * coat_lobe(g.coat_n, g.V, l_local, surface.subsurface_radius) * rad_local;
                }
            }
        }

        let infinite = listed_infinite_lights(g, surface, pix, sun_seen, false);
        Lo += infinite.Lo;
        Lo_sheen += infinite.Lo_sheen;
        Lo_coat += infinite.Lo_coat;
    }

    return finish_deferred_lighting(in.clip_pos.xy, g, diffuse_ref, Lo, Lo_sheen, Lo_coat);
}

// Added over `fs_main` where the infinite lights' shadows are traced and it
// has no slot left for their visibility array (the closed-form setting, and
// traced sun rays): their terms times their visibility, with the composite's
// bindings.
@fragment
fn fs_infinite(in: VSOut) -> @location(0) vec4<f32> {
    let pix = vec2<i32>(i32(in.clip_pos.x), i32(in.clip_pos.y));

    let depth = textureLoad(gbuf_depth, pix, 0);
    if helio_is_sky(depth) { discard; }

    let surface = load_deferred_surface(pix);
    let surface_tag = textureLoad(gbuf_surface, pix, 0).rg;

    let far = indirect_occlusion_far_load(indirect_occlusion_far, pix);
    let ao_returned = surface.ao * indirect_occlusion_diffuse(
        indirect_occlusion_load(indirect_occlusion, pix, surface.normal),
        surface.albedo.rgb,
    );
    let ao_combined = ao_returned * far.visibility;

    if try_gbuffer_debug_before_geometry(pix, surface, surface_tag, ao_combined).hit { discard; }
    let g = decode_deferred_geometry(pix, in.clip_pos.xy, depth, surface, surface_tag, far, ao_returned, ao_combined);
    // `fs_main` keeps the remapped surfaces' lights.
    if try_surface_debug(g).hit || g.remapped || !ENABLE_LIGHTING { discard; }

    let acc = listed_infinite_lights(g, surface, pix, textureLoad(sun_visibility, pix, 0), globals.infinite_separate == 2u);
    return vec4<f32>(acc.Lo * sheen_keep_of(g) + acc.Lo_sheen + acc.Lo_coat, 0.0);
}

// Reflection composition (and the added transmission) is deliberately
// isolated from base lighting so neither fragment entry point exceeds the
// WebGPU baseline of 16 sampled textures.
// The normal path is additively blended over fs_main; SSR debug modes use the
// companion replacement pipeline.
@fragment
fn fs_reflection(in: VSOut) -> @location(0) vec4<f32> {
    let pix = vec2<i32>(i32(in.clip_pos.x), i32(in.clip_pos.y));
    let depth = textureLoad(gbuf_depth, pix, 0);
    if helio_is_sky(depth) { discard; }

    // The specular layers at this pixel, whatever their resolution (SSR traces
    // at half): premultiplied rgb and coverage.
    let uv = in.clip_pos.xy / vec2<f32>(textureDimensions(gbuf_depth));
    let ssr_hit = indirect_specular_at(specular_layer_0, uv);
    if globals.debug_mode == 30u {
        return vec4<f32>(vec3<f32>(ssr_hit.a), 1.0);
    }
    if globals.debug_mode == 31u {
        return vec4<f32>(ssr_hit.rgb, 1.0);
    }

    // These modes replace lighting with another diagnostic in fs_main.
    if globals.unlit_albedo != 0u
        || globals.debug_mode == 4u || globals.debug_mode == 5u
        || globals.debug_mode == 6u || globals.debug_mode == 7u
        || globals.debug_mode == 8u || globals.debug_mode == 9u
        || globals.debug_mode == 10u || globals.debug_mode == 11u
        || globals.debug_mode == 12u || globals.debug_mode == 13u
        || globals.debug_mode == 14u || globals.debug_mode == 15u
        || globals.debug_mode == 16u || globals.debug_mode == 17u
        || globals.debug_mode == 18u || globals.debug_mode == 19u
        || globals.debug_mode == 22u || globals.debug_mode == 23u
        || globals.debug_mode == 24u || globals.debug_mode == 25u
        || globals.debug_mode == 26u || globals.debug_mode == 27u
        || globals.debug_mode == 28u || globals.debug_mode == 29u
        || globals.debug_mode == 37u || globals.debug_mode == 38u
        || globals.debug_mode == 34u || globals.debug_mode == 35u
        || globals.debug_mode == 36u || globals.debug_mode == 39u
        || globals.debug_mode == 32u || globals.debug_mode == 33u
        || globals.debug_mode == 50u || globals.debug_mode == 51u
        || globals.debug_mode == 52u {
        return vec4<f32>(0.0);
    }

    let normal_r = textureLoad(gbuf_normal, pix, 0);
    let orm_r = textureLoad(gbuf_orm, pix, 0);
    let emissive_r = textureLoad(gbuf_emissive, pix, 0);
    let N_host = normalize(normal_r.xyz);
    let roughness = orm_r.g;
    let F0 = clamp(
        vec3<f32>(normal_r.w, orm_r.a, emissive_r.a),
        vec3<f32>(0.0),
        vec3<f32>(0.999),
    );

    let screen_size = vec2<f32>(textureDimensions(gbuf_normal));
    let screen_uv = in.clip_pos.xy / screen_size;
    let ao_combined = orm_r.r;
    let surface_tag = textureLoad(gbuf_surface, pix, 0).rg;

    let ndc_xy = vec2<f32>(screen_uv.x * 2.0 - 1.0, 1.0 - screen_uv.y * 2.0);
    let world_h = cameras[0].view_proj_inv * vec4<f32>(ndc_xy, depth, 1.0);
    let world_pos_host = world_h.xyz / world_h.w;

    // A remapped pixel reflects its content's world, seen from where the eye is in it.
    let remap_chain = gbuffer_remap_of(surface_tag);
    let remapped = remap_chain >= 0;
    var world_pos = world_pos_host;
    var N = N_host;
    var eye = cameras[0].position_near.xyz;
    var content_space = 0u;
    if remapped {
        let unmap = view_remaps[remap_chain];
        let r = u32(remap_chain);
        content_space = remap_spaces[r / 4u][r % 4u];
        world_pos = (unmap * vec4<f32>(world_pos_host, 1.0)).xyz;
        N = normalize((unmap * vec4<f32>(N_host, 0.0)).xyz);
        eye = (unmap * vec4<f32>(eye, 1.0)).xyz;
    }
    let V = normalize(eye - world_pos);
    let NdV = max(dot(N, V), 0.0);
    let R = reflect(-V, N);
    // What the specular lobe makes of radiance arriving along it (the split
    // sum, the frame's fit of its lobe, multiple scattering included): the
    // probes' and every layer's radiance alike.
    let lobe = bsdf_specular_reflectance(NdV, roughness * roughness, F0);

    var spec_ind = vec3<f32>(0.0);
    if globals.enable_env_reflections != 0u {
        let env_lod = roughness * ENV_MAX_LOD;
        let env_sample = sample_reflection_environment(world_pos, R, env_lod);
        spec_ind = env_sample * lobe;
    }

    // Screen-space hits are of the host's view; a remapped pixel has none of its own.
    if !remapped && globals.enable_reflections != 0u && ssr_hit.a > 0.0 {
        spec_ind = spec_ind * (1.0 - ssr_hit.a) + ssr_hit.rgb * lobe;
    }

    let planar_hit = indirect_specular_at(specular_layer_1, uv);
    if !remapped && globals.enable_reflections != 0u && planar_hit.a > 0.0 {
        spec_ind = spec_ind * (1.0 - planar_hit.a) + planar_hit.rgb * lobe;
    }

    // The far occluders hide the sky the probes reflect, too.
    var occlusion = indirect_occlusion_load(indirect_occlusion, pix, N_host);
    occlusion.visibility *= indirect_occlusion_far_load(indirect_occlusion_far, pix).visibility;
    let R_host = reflect(-normalize(cameras[0].position_near.xyz - world_pos_host), N_host);
    let contribution = spec_ind * ao_combined * indirect_specular_occlusion(occlusion, R_host, roughness);

    // Clearcoat's sky reflection (moved here so `sky_radiance` stays owned by
    // `fs_reflection` and `fs_main` / `fs_composite` stay <= 16 textures).
    var coat_extra = vec3<f32>(0.0);
    let extra_r = textureLoad(gbuf_extra, pix, 0);
    let surface_flags = u32(round(max(extra_r.a, 0.0)));
    if (surface_flags & SURFACE_FLAG_CLEARCOAT) != 0u {
        let sss_r = textureLoad(gbuf_sss, pix, 0);
        var N_plane = N;
        if !remapped {
            N_plane = surface_plane_normal(pix, world_pos, eye, N, screen_size);
        }
        let coat_n = select(N, N_plane, dot(N_plane, N) > 0.5);
        let fc = coat_fresnel(max(dot(coat_n, V), 0.0)) * sss_r.x;
        let coat_r = reflect(-V, coat_n);
        let coat_sky = sky_radiance_eval((world_pos - eye) * 0.001, coat_r);
        let gi_word = u32(in.clip_pos.y) * u32(screen_size.x) + u32(in.clip_pos.x);
        var gi_weight = 0.0;
        var gi = vec3<f32>(0.0);
        if arrayLength(&gi_irradiance) > 1u && gi_word < arrayLength(&gi_irradiance) {
            let g_val = gi_irradiance[gi_word];
            let ba = unpack2x16float(g_val.y);
            gi = vec3<f32>(unpack2x16float(g_val.x), ba.x);
            gi_weight = clamp(ba.y, 0.0, 1.0);
        }
        let coat_ambient = mix(
            surface_ambient(world_pos - eye, coat_r, globals.ambient_color.rgb * globals.ambient_intensity, content_space == 0u),
            gi,
            gi_weight,
        );
        let coat_light = select(coat_ambient, coat_sky, any(coat_sky > vec3<f32>(0.0)));
        coat_extra = coat_light * fc * ao_combined * occlusion.visibility;
    }

    var added = vec3<f32>(0.0);
    if all(vec2<u32>(pix) < textureDimensions(transmission)) {
        added = textureLoad(transmission, pix, 0).rgb;
    }
    return vec4<f32>(contribution + added + coat_extra, 0.0);
}

// One comparison against the dynamic or the static casters' atlas, and an
// occluder depth from either (the shadow atlas's `budget_*`; 32 and 16 are
// the caster-kind bits each atlas holds).
fn budget_compare_dynamic(uv:vec2f,layer:u32,depth:f32)->f32 {
    return budget_compare(shadow_atlas,shadow_sampler,uv,layer,depth,32u);
}
fn budget_depth_dynamic(pixel:vec2i,layer:u32)->f32 {
    return budget_depth(shadow_atlas,pixel,layer,32u);
}
fn budget_compare_static(uv:vec2f,layer:u32,depth:f32)->f32 {
    return budget_compare(static_shadow_atlas,shadow_sampler,uv,layer,depth,16u);
}
fn budget_depth_static(pixel:vec2i,layer:u32)->f32 {
    return budget_depth(static_shadow_atlas,pixel,layer,16u);
}

// The contact shadows' march (`//!use contact_shadow`) over this view's
// depth, without a pyramid.
fn contact_position(pixel: vec2<f32>, depth: f32) -> vec3<f32> {
    let ndc = pixel / vec2<f32>(textureDimensions(gbuf_depth)) * vec2<f32>(2.0, -2.0) + vec2<f32>(-1.0, 1.0);
    let h = cameras[0].view_proj_inv * vec4<f32>(ndc, depth, 1.0);
    return h.xyz / h.w;
}
fn contact_pyramid_levels() -> i32 { return 0; }
fn contact_pyramid_cell() -> f32 { return 1.0; }
fn contact_pyramid_nearest(cell: vec2<i32>, level: i32) -> f32 { return 0.0; }

// Traced for resident and nonresident lights alike, so a move across the
// atlas budget does not toggle contact visibility.
fn contact_visibility(light:GpuLight,position:vec3f,normal:vec3f)->f32 {
    if (light._pad&64u)!=0u || globals.contact_reach<=0.0 {return 1.0;}
    var direction=normalize(-light.direction_outer.xyz);
    var reach=globals.contact_reach;
    if light.light_type!=0u {
        let to_light=light.position_range.xyz-position;
        let distance=length(to_light);
        direction=to_light/max(distance,1e-6);
        reach=min(reach,distance);
    }
    return contact_shadow(position,normal,direction,reach,vec2f(textureDimensions(gbuf_depth)));
}
fn shadow_factor(light_idx:u32,position:vec3f,normal:vec3f,pixel:vec2f,frame:u32)->f32 {
    if !ENABLE_SHADOWS {return 1.0;}
    let light=lights[light_idx];
    if !light_casts_shadows(light) {return 1.0;}
    return min(raster_shadow_factor(light_idx,position,normal,pixel),contact_visibility(light,position,normal));
}
