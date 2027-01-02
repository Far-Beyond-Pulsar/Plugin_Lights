//!use helio_prelude
//!use frame_ray_stream
//!use frame_hash
//!use frame_light_samples
//!use frame_surface
//!use frame_bsdf
//!use frame_denoise_irradiance
//!use frame_sky
//!use sky_table
//!use sky_radiance
//!use surface_ambient
//!use surface_environment
//!use frame_indirect_diffuse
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
    // cube array, SSR and planar composites are all skipped; highlights still
    // reflect the atmosphere's sky and the bounced light, which need no cube.
    // SsrPass and PlanarReflectionPass are not in the graph at all there.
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
    // 1: the later specular layer composites under the earlier one, its
    // misses being geometry it could not see.
    later_layer_under: u32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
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

// Group 1 – G-buffer inputs (read-only, textureLoad; `gbuffer_surface_texels` says what each holds)
@group(1) @binding(0) var gbuf_albedo:   texture_2d<f32>;
@group(1) @binding(1) var gbuf_normal:   texture_2d<u32>;
@group(1) @binding(2) var gbuf_orm:      texture_2d<f32>;
@group(1) @binding(3) var gbuf_emissive: texture_2d<u32>;
@group(1) @binding(4) var gbuf_depth:    texture_depth_2d;      // Depth32Float
// The G-buffer's surface channel (Rg16Float): the frame's surface tags, or the
// payload a feature requested (`helio_frame_api::gbuffer::SURFACE`).
@group(1) @binding(7) var gbuf_surface: texture_2d<f32>;
@group(1) @binding(8) var gbuf_lobes: texture_2d<u32>;
@group(1) @binding(9) var gbuf_specular: texture_2d<u32>;
// The sun's visibility at each pixel (the frame's `sun_visibility`: media's
// shadow times the occluders' `directional_visibility`, or the occluders'
// alone where no sky combines them): rgb the share of its light that arrives,
// a whether the pixel holds a term; zero where none is published.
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
// sampler, for `sky_lobe_eval`.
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

// Reflection captures (`ReflectionCaptureRow`), in no order.
struct GpuReflectionCapture {
    position_radius:    vec4<f32>,   // xyz = world position, w = influence radius
    extents_transition: vec4<f32>,   // xyz = local half-extents (box), w = transition distance
    world_to_local:     mat4x4<f32>, // box parallax; identity for spheres
    cubemap_index:      i32,         // cube array layer, < 1 = no cubemap
    shape:              u32,         // 0 = sphere, 1 = box
    _pad:               u32,
    brightness:         f32,
}
@group(2) @binding(15) var<storage, read> reflection_captures: array<GpuReflectionCapture>;

const CAPTURE_SHAPE_SPHERE: u32 = 0u;
const CAPTURE_SHAPE_BOX:    u32 = 1u;
// Captures blended at one point, the smallest that cover it.
const MAX_OVERLAPPING_CAPTURES: u32 = 4u;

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
    return ShadowLight(light.position_range.xyz, light.direction_outer.xyz, light.shadow_index, light.light_type, light_shadow_size(light));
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

// ── Surface flags (`gbuffer_flags`) ──────────────────────────────────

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

// How large a capture's influence is, to order the overlapping ones: a box by
// its half diagonal, which a sphere's radius compares with.
fn capture_size(cap: GpuReflectionCapture) -> f32 {
    return select(cap.position_radius.w, length(cap.extents_transition.xyz), cap.shape == CAPTURE_SHAPE_BOX);
}

// The frame's indirect irradiance / pi at pixel `pix` of `width` (`w` how much
// it holds the pixel, 0 where nothing publishes it).
fn bounced_at(pix: vec2<i32>, width: u32) -> vec4<f32> {
    let word = u32(pix.y) * width + u32(pix.x);
    if arrayLength(&gi_irradiance) <= 1u || word >= arrayLength(&gi_irradiance) { return vec4<f32>(0.0); }
    return indirect_diffuse_unpack(gi_irradiance[word]);
}

// Blend every capture covering P, then let the skylight fill whatever coverage
// is left over, as far as it reaches the surface (`surface_sky_share`; N its
// normal, `bounced` its indirect light).
//
// They blend front-to-back, the smallest influence first (the first of equals),
// so a small capture covers the larger one it sits inside.
fn sample_reflection_environment(P: vec3<f32>, from_camera: vec3<f32>, R: vec3<f32>, N: vec3<f32>, roughness: f32, under_sky: bool, bounced: vec4<f32>) -> vec3<f32> {
    let lod = roughness * ENV_MAX_LOD;
    var accum   = vec3<f32>(0.0);
    var accum_a = 0.0;

    // A target that cannot read the cube array has neither the captures nor the
    // skylight cube, its layer 0: the atmosphere's own sky stands in below.
    let has_cubes = globals.enable_reflections != 0u;

    // The smallest captures covering P, by size.
    var nearest: array<u32, MAX_OVERLAPPING_CAPTURES>;
    var weights: array<f32, MAX_OVERLAPPING_CAPTURES>;
    var sizes: array<f32, MAX_OVERLAPPING_CAPTURES>;
    var covering = 0u;
    let count = select(0u, min(globals.reflection_capture_count, arrayLength(&reflection_captures)), has_cubes);
    for (var i = 0u; i < count; i = i + 1u) {
        let cap = reflection_captures[i];
        if cap.cubemap_index < 1 { continue; }  // no baked cube
        let w = capture_weight(P, cap);
        if w <= 0.0 { continue; }
        let size = capture_size(cap);
        var at = covering;
        while at > 0u && sizes[at - 1u] > size { at -= 1u; }
        if at == MAX_OVERLAPPING_CAPTURES { continue; }
        covering = min(covering + 1u, MAX_OVERLAPPING_CAPTURES);
        for (var k = covering - 1u; k > at; k -= 1u) {
            nearest[k] = nearest[k - 1u];
            weights[k] = weights[k - 1u];
            sizes[k] = sizes[k - 1u];
        }
        nearest[at] = i;
        weights[at] = w;
        sizes[at] = size;
    }
    for (var c = 0u; c < covering && accum_a < 0.999; c = c + 1u) {
        let cap = reflection_captures[nearest[c]];
        let w = weights[c];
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
        let ambient = globals.ambient_color.rgb * globals.ambient_intensity;
        let bands = specular_lobe_bands(roughness);
        let reached = surface_sky_share(from_camera, N, bands, ambient, under_sky, bounced);
        var sky = vec3<f32>(0.0);
        if reached.share > 0.0 {
            if has_cubes { sky = textureSampleLevel(env_cube, env_sampler, R, 0, lod).rgb; }
            if !any(sky > vec3<f32>(0.0)) && sky_frame.planet.w > 0.5 {
                // No skylight cube: the atmosphere's own sky about R.
                sky = surface_sky(from_camera, R, bands, ambient, under_sky);
            }
        }
        accum = accum + (bounced.rgb * reached.around + sky * reached.share) * (1.0 - accum_a);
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
    sss_color: vec3<f32>,
    ao_returned: f32,
    ao_combined: f32,
    far: IndirectOcclusionFar,
}

fn load_deferred_surface(pix: vec2<i32>) -> SurfaceData {
    let orm = textureLoad(gbuf_orm, pix, 0);
    var lobes = vec2<u32>(0u);
    if gbuffer_has_lobes(orm) { lobes = textureLoad(gbuf_lobes, pix, 0).xy; }
    return gbuffer_surface_at(GBufferSurfaceTexels(
        textureLoad(gbuf_albedo, pix, 0),
        textureLoad(gbuf_normal, pix, 0).x,
        orm,
        textureLoad(gbuf_emissive, pix, 0).x,
        lobes,
        textureLoad(gbuf_specular, pix, 0).x,
    ));
}

// Whether the debug mode's picture holds none of the lights `fs_main` adds up,
// beyond the modes that end before them (`try_gbuffer_debug_before_geometry`,
// `try_surface_debug`). A mode this pass doesn't know is a lit picture: other
// passes draw over it, and captures take 250 for the light before the post.
fn debug_hides_lights() -> bool {
    let mode = globals.debug_mode;
    return mode == 10u || mode == 11u || mode == 23u
        || (mode >= 25u && mode <= 29u)
        || (mode >= 36u && mode <= 39u)
        || (mode >= 50u && mode <= 52u);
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

// `face_read`: whether anything reads the drawn face's normal (`N_plane`), which
// costs the depths around the pixel; the shading normal stands in otherwise.
fn decode_deferred_geometry(
    pix: vec2<i32>,
    clip_xy: vec2<f32>,
    depth: f32,
    surface: SurfaceData,
    surface_tag: vec2<f32>,
    far: IndirectOcclusionFar,
    ao_returned: f32,
    ao_combined: f32,
    face_read: bool,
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
    if face_read && !remapped {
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

    return DeferredGeometry(
        screen_size,
        world_pos,
        N,
        N_plane,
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

// The light-list row layer `layer` of `directional_visibility` is for,
// one-based (0: none).
fn listed_light_row_id(layer: u32) -> u32 {
    if layer >= directional_visibility_lights[0].x { return 0u; }
    let id = directional_visibility_lights[1u + (layer >> 2u)][layer & 3u];
    return select(0u, light_id_local(id) + 1u, id != 0u);
}

// The term `sun_seen` holds for light-list row `light_idx` (rgb), and whether
// it holds one (a): it is the sky's sun's, or without a sky the first light
// listed beside the occluders' visibility.
fn sun_visibility_at(light_idx: u32, sun_seen: vec4<f32>) -> vec4<f32> {
    let sky_sun_row_id = sky_frame.directional_light_count.y;
    let row_id = select(listed_light_row_id(0u), sky_sun_row_id, sky_sun_row_id != 0u);
    if sun_seen.a <= 0.5 || row_id != light_idx + 1u { return vec4<f32>(1.0, 1.0, 1.0, 0.0); }
    return vec4<f32>(saturate(sun_seen.rgb), 1.0);
}

// The indirect light that reaches the back of a thin two-sided surface: the
// bounced light found behind it (`back`, GI's irradiance / pi about the
// opposite normal) as far as `weight` says it is known, else the sky's ambient
// on that side. Light on the front says nothing about it: the leaf hides the
// one side from the other.
fn ambient_through(behind: vec3<f32>, back: vec3<f32>, weight: f32) -> vec3<f32> {
    return mix(behind, back, weight);
}

fn finish_deferred_lighting(
    clip_xy: vec2<f32>,
    g: DeferredGeometry,
    diffuse_ref: vec3<f32>,
    Lo: vec3<f32>,
) -> vec4<f32> {
    let sky_scale = globals.ambient_color.rgb * globals.ambient_intensity;
    let gi_word = u32(clip_xy.y) * u32(g.screen_size.x) + u32(clip_xy.x);
    let held = bounced_at(vec2<i32>(clip_xy), u32(g.screen_size.x));
    let gi = held.rgb;
    let gi_weight = held.w;
    let bounced = arrayLength(&gi_irradiance) > 1u && gi_word < arrayLength(&gi_irradiance);
    // The sky's light on the front, read once.
    var open = vec3<f32>(0.0);
    if gi_weight < 1.0 || globals.debug_mode == 29u {
        open = surface_ambient(g.world_pos - g.eye, g.N, sky_scale, g.content_space == 0u);
    }
    var hemi = open * diffuse_ref;
    if bounced {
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
        let sheen_irradiance = mix(open, gi, gi_weight);
        sheen_extra = bsdf_layers_albedo(g.lit_surface, g.NdV) * sheen_irradiance * g.ao_combined;
    }

    var through_ambient = vec3<f32>(0.0);
    if g.two_sided {
        let behind = surface_ambient(g.world_pos - g.eye, -g.N, sky_scale, g.content_space == 0u);
        // GI's rows behind the frame's (`gi_resolve.wgsl`).
        var back = vec4<f32>(0.0);
        let behind_word = gi_word + u32(g.screen_size.x) * u32(g.screen_size.y);
        if bounced && behind_word < arrayLength(&gi_irradiance) {
            back = indirect_diffuse_unpack(gi_irradiance[behind_word]);
        }
        through_ambient = ambient_through(behind, back.rgb, back.a) * bsdf_through_reflectance(g.lit_surface, g.NdV);
    }

    let ambient_final = hemi + through_ambient;
    let indirect = ambient_final * g.ao_combined + g.far.returned * diffuse_ref * g.ao_returned;
    var color = Lo + indirect;
    if globals.debug_mode == 22u {
        return vec4<f32>(Lo, 1.0);
    }
    if globals.debug_mode == 23u {
        return vec4<f32>(indirect, 1.0);
    }
    if globals.debug_mode == 24u {
        return vec4<f32>(color, 1.0);
    }
    if globals.debug_mode == 25u {
        return vec4<f32>(g.lit_surface.emissive, 1.0);
    }
    color += g.lit_surface.emissive;
    color += sheen_extra;
    return vec4<f32>(color, g.lit_surface.alpha);
}

// Whether light-list row `light_idx` is listed beside the visibility layers.
fn is_listed_light(light_idx: u32) -> bool {
    let count = min(directional_visibility_lights[0].x, 32u);
    for (var layer = 0u; layer < count; layer++) {
        if listed_light_row_id(layer) == light_idx + 1u { return true; }
    }
    return false;
}

// What a directional light's rays let reach the surface (`arrives`), less its
// contact shadow: the march sees what no ray tests (grass on the ground). A thin
// surface that lets light through (a leaf, a blade) takes none: the march meets
// the leaf itself, which its rays pass, and shadows it with its own depth.
fn with_traced_contact(light: GpuLight, g: DeferredGeometry, arrives: vec3<f32>) -> vec3<f32> {
    if g.two_sided || all(arrives <= vec3<f32>(0.0)) || !light_traces_shadows(light) { return arrives; }
    return min(arrives, vec3<f32>(contact_visibility(light, g.world_pos, g.N_plane)));
}

// The budgeted infinite lights' analytic terms, each times its traced
// visibility (`sun_visibility` for the sky's sun, else its layer of
// `directional_visibility`). `march_contact`: the closed form's screen-space
// contact shadows as well (`with_traced_contact`), the only shadow of blades no
// ray tests.
fn listed_infinite_lights(
    g: DeferredGeometry,
    pix: vec2<i32>,
    sun_seen: vec4<f32>,
    march_contact: bool,
) -> vec3<f32> {
    var lo = vec3<f32>(0.0);
    let vis_count = min(
        directional_visibility_lights[0].x,
        min(textureNumLayers(directional_visibility), 32u),
    );
    if vis_count == 0u { return lo; }
    let vis_size = vec2<i32>(textureDimensions(directional_visibility));
    let vis_pix = min(pix, vis_size - 1);
    let lit = lit_of(g);
    for (var layer = 0u; layer < vis_count; layer++) {
        let row_id = listed_light_row_id(layer);
        if row_id == 0u { continue; }
        let light_idx = row_id - 1u;
        if light_idx >= globals.light_count { continue; }
        let light = lights[light_idx];
        if light.light_type != 0u || light.color_intensity.w <= 0.0 { continue; }
        if select(!helio_camera_sees_space(cameras[0], light_space(light)),
                  light_space(light) != g.content_space, g.remapped) { continue; }
        let facing = dot(g.N, normalize(-light.direction_outer.xyz));
        let back = facing < -1e-4 && g.two_sided;
        if facing <= 0.0 && !back { continue; }
        var arrives = vec3<f32>(1.0);
        if !g.remapped {
            var term = sun_visibility_at(light_idx, sun_seen);
            if term.a <= 0.5 { term = textureLoad(directional_visibility, vis_pix, i32(layer), 0); }
            if term.a > 0.5 { arrives = saturate(term.rgb); }
            if march_contact { arrives = with_traced_contact(light, g, arrives); }
        }
        let incidence = light_directional_incidence(light, g.world_pos, g.eye);
        lo += bsdf_eval_prepared(lit, incidence.L) * incidence.radiance * arrives;
    }
    return lo;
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

// The surface prepared for its lights, its clear coat on the face it is drawn on.
fn lit_of(g: DeferredGeometry) -> BsdfPrepared {
    return bsdf_prepare_on(g.lit_surface, g.V, g.N_plane);
}

fn shade_deferred_light(
    light_idx: u32,
    g: DeferredGeometry,
    lit: BsdfPrepared,
    pix: vec2<i32>,
    clip_xy: vec2<f32>,
    sun_seen: vec4<f32>,
) -> vec3<f32> {
    let light = lights[light_idx];
    if light.color_intensity.w <= 0.0 { return vec3<f32>(0.0); }
    if select(!helio_camera_sees_space(cameras[0], light_space(light)),
              light_space(light) != g.content_space, g.remapped) { return vec3<f32>(0.0); }
    if light.light_type != 0u {
        let dist = length(light.position_range.xyz - g.world_pos);
        if dist > light.position_range.w { return vec3<f32>(0.0); }
    }
    let shaped = light.light_type != 0u && light_has_extent(light);
    var to_light_dir: vec3<f32>;
    if light.light_type == 0u {
        to_light_dir = normalize(-light.direction_outer.xyz);
    } else {
        let to_light = light.position_range.xyz - g.world_pos;
        let len = length(to_light);
        if len <= 1e-6 { return vec3<f32>(0.0); }
        to_light_dir = to_light / len;
    }
    let back = dot(g.N, to_light_dir) < -1e-4;
    if back && !g.two_sided && !shaped { return vec3<f32>(0.0); }
    let N_lit = select(g.N, -g.N, back && g.two_sided);
    let N_receiver = select(g.N_plane, -g.N_plane, back && g.two_sided);
    var sf = 1.0;
    var transmit = vec3<f32>(1.0);
    let sun_term = sun_visibility_at(light_idx, sun_seen);
    let sun_is_traced = !g.remapped && light.light_type == 0u && globals.sun_traced != 0u && sun_term.a > 0.5;
    if sun_is_traced {
        transmit = with_traced_contact(light, g, sun_term.rgb);
    } else if !g.remapped {
        sf = shadow_factor(light_idx, g.world_pos, N_receiver, clip_xy, globals.frame);
    } else if g.content_space == 0u && light.light_type != 0u {
        sf = raster_shadow_factor(light_idx, g.world_pos, N_lit, clip_xy);
    }
    // A traced sun's rays took the colour of what they crossed themselves.
    if !sun_is_traced && sf > 0.0 && (!g.remapped || (g.content_space == 0u && light.light_type != 0u)) {
        transmit = light_transmittance(light_idx, g.world_pos, N_lit);
    }
    if !sun_is_traced && !g.remapped && light.light_type == 0u {
        transmit *= sun_term.rgb;
    }
    if shaped {
        return transmit * light_ltc(light, g.world_pos, g.lit_surface, g.V) * sf;
    }
    let incidence = light_incidence(light, g.world_pos, g.eye);
    return transmit * bsdf_eval_prepared(lit, incidence.L) * incidence.radiance * sf;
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

// The share of its indirect diffuse a surface keeps under what hides it up
// close: the creases the depth buffer shows (`indirect_occlusion`) and, over
// them, the ones its material paints (`surface.ao`: a texture's joints and
// pits). They are one visibility, so what the light gains by bouncing among
// them is counted once, for the two together.
fn indirect_occlusion_near(pix: vec2<i32>, surface: SurfaceData) -> f32 {
    var near = indirect_occlusion_load(indirect_occlusion, pix, surface.normal);
    near.visibility *= surface.ao;
    return indirect_occlusion_diffuse(near, surface.albedo.rgb);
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
    let ao_returned = indirect_occlusion_near(pix, surface);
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

    let g = decode_deferred_geometry(pix, in.clip_pos.xy, depth, surface, surface_tag, far, ao_returned, ao_combined, true);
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
        return vec4<f32>(select(vec3<f32>(1.0), saturate(sun_seen.rgb), sun_seen.a > 0.5), 1.0);
    }
    var lo = vec3<f32>(0.0);
    let lit = lit_of(g);
    if ENABLE_LIGHTING {
        for (var i = 0u; i < h.dir_count; i++) {
            let dir_idx = light_zbin_dir_index(i);
            if globals.infinite_separate != 0u && !remapped && is_listed_light(dir_idx) { continue; }
            lo += shade_deferred_light(dir_idx, g, lit, pix, in.clip_pos.xy, sun_seen);
        }
        if remapped {
            for (var i = 0u; i < h.remapped_count; i++) {
                lo += shade_deferred_light(light_zbin_remapped_light(h, i), g, lit, pix, in.clip_pos.xy, sun_seen);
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
                        lo += shade_deferred_light(light_idx, g, lit, pix, in.clip_pos.xy, sun_seen);
                    }
                }
            }
        }
    }

    let diffuse_ref = bsdf_diffuse_reflectance(g.lit_surface, g.NdV);
    return finish_deferred_lighting(in.clip_pos.xy, g, diffuse_ref, lo);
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
    let ao_returned = indirect_occlusion_near(pix, surface);
    let ao_combined = ao_returned * far.visibility;

    let pre_dbg = try_gbuffer_debug_before_geometry(pix, surface, surface_tag, ao_combined);
    if pre_dbg.hit { return pre_dbg.color; }

    // Traced lights take no contact shadows: only a coat follows the face.
    let g = decode_deferred_geometry(pix, in.clip_pos.xy, depth, surface, surface_tag, far, ao_returned, ao_combined, bsdf_has_layers(surface));
    let surf_dbg = try_surface_debug(g);
    if surf_dbg.hit { return surf_dbg.color; }

    let sun_seen = textureLoad(sun_visibility, pix, 0);
    if globals.debug_mode == 26u {
        return vec4<f32>(select(vec3<f32>(1.0), saturate(sun_seen.rgb), sun_seen.a > 0.5), 1.0);
    }

    let lit = lit_of(g);
    let body = bsdf_body_reflectance(lit);
    let diffuse_ref = body - lit.through;

    var Lo = vec3<f32>(0.0);
    if ENABLE_LIGHTING {
        let dd_pix = min(pix, vec2<i32>(textureDimensions(direct_diffuse_0)) - 1);
        let ds_pix = min(pix, vec2<i32>(textureDimensions(direct_specular_0)) - 1);
        let dd0 = textureLoad(direct_diffuse_0, dd_pix, 0);
        let dd1 = textureLoad(direct_diffuse_1, dd_pix, 0);
        let dd = denoise_irradiance(dd0, dd1, surface.normal);
        let ds = textureLoad(direct_specular_0, ds_pix, 0).rgb;
        Lo = (dd / BSDF_PI) * body + ds * bsdf_specular_albedo_of(lit);
        Lo += listed_infinite_lights(g, pix, sun_seen, false);
    }

    return finish_deferred_lighting(in.clip_pos.xy, g, diffuse_ref, Lo);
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
    let ao_returned = indirect_occlusion_near(pix, surface);
    let ao_combined = ao_returned * far.visibility;

    if debug_hides_lights() || try_gbuffer_debug_before_geometry(pix, surface, surface_tag, ao_combined).hit { discard; }
    let g = decode_deferred_geometry(pix, in.clip_pos.xy, depth, surface, surface_tag, far, ao_returned, ao_combined, bsdf_has_layers(surface) || globals.infinite_separate == 2u);
    // `fs_main` keeps the remapped surfaces' lights.
    if try_surface_debug(g).hit || g.remapped || !ENABLE_LIGHTING { discard; }

    let lo = listed_infinite_lights(g, pix, textureLoad(sun_visibility, pix, 0), globals.infinite_separate == 2u);
    return vec4<f32>(lo, 0.0);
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

    // These modes replace lighting with another diagnostic in fs_main, or show
    // it without reflections (22, 24).
    let mode = globals.debug_mode;
    if globals.unlit_albedo != 0u || debug_hides_lights()
        || (mode >= 4u && mode <= 9u)
        || (mode >= 12u && mode <= 19u)
        || mode == 22u || mode == 24u
        || (mode >= 32u && mode <= 35u) {
        return vec4<f32>(0.0);
    }

    let orm_r = textureLoad(gbuf_orm, pix, 0);
    let N_host = helio_gbuffer_normal(textureLoad(gbuf_normal, pix, 0));
    let roughness = orm_r.g;
    let F0 = clamp(
        surface_unpack_f0(textureLoad(gbuf_specular, pix, 0).x),
        vec3<f32>(0.0),
        vec3<f32>(0.999),
    );

    let screen_size = vec2<f32>(textureDimensions(gbuf_normal));
    let screen_uv = in.clip_pos.xy / screen_size;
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

    // What the reflection layers hold there, the later over the earlier.
    // Screen-space hits are of the host's view; a remapped pixel has none of its own.
    // A layer is composited wherever one is published: a target that renders a
    // technique wrongly leaves that technique's pass out of the graph.
    var traced = vec4<f32>(0.0);
    let planar_hit = indirect_specular_at(specular_layer_1, uv);
    if !remapped {
        var under = ssr_hit;
        var over = planar_hit;
        if globals.later_layer_under != 0u && planar_hit.a > 0.0 {
            under = planar_hit;
            over = ssr_hit;
        }
        if under.a > 0.0 { traced = under; }
        if over.a > 0.0 {
            traced = vec4<f32>(traced.rgb * (1.0 - over.a) + over.rgb, mix(traced.a, 1.0, over.a));
        }
    }

    let bounced = bounced_at(pix, u32(screen_size.x));
    var spec_ind = traced.rgb * lobe;
    if globals.enable_env_reflections != 0u && traced.a < 1.0 {
        let env_sample = sample_reflection_environment(world_pos, world_pos - eye, R, N, roughness, content_space == 0u, bounced);
        spec_ind += env_sample * lobe * (1.0 - traced.a);
    }

    // What the material paints as hidden narrows the open cone as what the
    // depth shows does; the far occluders hide the sky the probes reflect, too.
    var occlusion = indirect_occlusion_load(indirect_occlusion, pix, N_host);
    occlusion.visibility *= orm_r.r * indirect_occlusion_far_load(indirect_occlusion_far, pix).visibility;
    let R_host = reflect(-normalize(cameras[0].position_near.xyz - world_pos_host), N_host);
    var contribution = spec_ind * indirect_specular_occlusion(occlusion, R_host, roughness);

    // Clearcoat's sky reflection (moved here so `sky_radiance` stays owned by
    // `fs_reflection` and `fs_main` / `fs_composite` stay <= 16 textures).
    var coat_extra = vec3<f32>(0.0);
    let surface_flags = gbuffer_flags(orm_r);
    var layered = surface_data(vec3<f32>(0.0), N, roughness, 0.0, vec3<f32>(0.0));
    if (surface_flags & BSDF_LAYERS) != 0u {
        let lobes = surface_unpack_lobes(textureLoad(gbuf_lobes, pix, 0).xy);
        layered.flags = surface_flags;
        layered.subsurface_color = lobes.subsurface_color;
        layered.subsurface_radius = lobes.subsurface_radius;
    }
    if (surface_flags & SURFACE_FLAG_SHEEN) != 0u {
        contribution *= bsdf_layers_keep(layered, NdV);
    }
    if (surface_flags & SURFACE_FLAG_CLEARCOAT) != 0u {
        var N_plane = N;
        if !remapped {
            N_plane = surface_plane_normal(pix, world_pos, eye, N, screen_size);
        }
        let coat_n = select(N, N_plane, dot(N_plane, N) > 0.5);
        let cos_coat = max(dot(coat_n, V), 0.0);
        contribution *= bsdf_layers_keep(layered, cos_coat);
        let coat_r = reflect(-V, coat_n);
        let from_camera = world_pos - eye;
        let ambient = globals.ambient_color.rgb * globals.ambient_intensity;
        let bands = specular_lobe_bands(sqrt(bsdf_coat_alpha(layered).x));
        let reached = surface_sky_share(from_camera, coat_n, bands, ambient, content_space == 0u, bounced);
        var coat_light = bounced.rgb * reached.around;
        if reached.share > 0.0 {
            coat_light += surface_sky(from_camera, coat_r, bands, ambient, content_space == 0u) * reached.share;
        }
        coat_extra = coat_light * bsdf_layers_albedo(layered, cos_coat) * occlusion.visibility;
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
