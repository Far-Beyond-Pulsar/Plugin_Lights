// The lights' light list (`helio_light_api`, `//!use light_list`): the row
// of the scene's light list (`GpuLight`, 160 bytes, `helio_light_api::GpuLight`
// field for field), its kinds, shapes and flags, the screen-tile binning's
// shape and the directional light published with the list. A reader declares
// its own bindings of these rows; it never declares the rows.

struct GpuLight {
    position_range:  vec4<f32>,  // xyz position (a shape's centre), w range
    direction_outer: vec4<f32>,  // xyz direction it shines along (its axis), w spot outer cos
    // xyz linear colour, w intensity: candela for a local light (along its
    // axis for a shaped one), lux for a directional light.
    color_intensity: vec4<f32>,
    shadow_index:    u32,        // first atlas face, or LIGHT_NO_SHADOW
    light_type:      u32,        // LIGHT_DIRECTIONAL / POINT / SPOT / AREA
    inner_angle:     f32,        // spot inner cos
    // Shadow-intent flags: bit 0 an explicit ray-traced intent, bit 1
    // ray-traced shadows on; bits 2-3 the caster allocation's (bit 3 it
    // rewrote the row, bit 2 the shadow-map request it replaced); bits 4-5
    // the caster kinds it skips; bit 6 no contact shadows.
    _pad:            u32,
    // Light shafts (media).
    god_rays_enabled:  u32,
    god_rays_density:  f32,
    god_rays_weight:   f32,
    god_rays_decay:    f32,
    god_rays_exposure: f32,
    // Lens flare.
    flare_enabled:   u32,
    flare_type:      u32,
    flare_intensity: f32,
    // Of its light, what bounces on (`light_query_bounced`).
    indirect_intensity: f32,
    flare_tint_r:    f32,
    flare_tint_g:    f32,
    flare_tint_b:    f32,
    // IES profile and light function.
    ies_profile_index:    i32,
    light_function_index: i32,
    ies_angle_scale:      f32,
    ies_angle_offset:     f32,
    // The emitter's shape: x the kind (`LIGHT_SHAPE_*`), y the radius (a
    // directional light's: its disc's angular radius, radians), z a tube's
    // length or a rect's width, w a rect's height. All zero: a point.
    shape:   vec4<f32>,
    // xyz a rect's width axis or a tube's axis (unit, across the light's
    // axis); w 1 for a rect or disk that emits from both faces.
    tangent: vec4<f32>,
}

const LIGHT_DIRECTIONAL: u32 = 0u;
const LIGHT_POINT: u32 = 1u;
const LIGHT_SPOT: u32 = 2u;
const LIGHT_AREA: u32 = 3u;
// `GpuLight::shape.x` (`helio_light_api::LightShape`).
const LIGHT_SHAPE_SPHERE: u32 = 0u;
const LIGHT_SHAPE_RECT: u32 = 1u;
const LIGHT_SHAPE_DISK: u32 = 2u;
const LIGHT_SHAPE_TUBE: u32 = 3u;

fn light_shape(light: GpuLight) -> u32 {
    return u32(light.shape.x + 0.5);
}

// Whether `light` has an extent (a sphere or disk of nonzero radius, a rect,
// a tube; a directional light with a disc): a light a ray could meet,
// sampled over its shape, not a delta.
fn light_has_extent(light: GpuLight) -> bool {
    if light.light_type == LIGHT_DIRECTIONAL { return light.shape.y > 0.0; }
    let kind = light_shape(light);
    if kind == LIGHT_SHAPE_RECT { return light.shape.z > 0.0 && light.shape.w > 0.0; }
    if kind == LIGHT_SHAPE_TUBE { return light.shape.y > 0.0 || light.shape.z > 0.0; }
    return light.shape.y > 0.0;
}

// How wide `light` is to what it shadows: a directional light's disc as the
// tangent of its angular radius (metres a metre from the caster), a local
// light's as the radius (m) of a sphere like its shape; 0 for a point.
fn light_shadow_size(light: GpuLight) -> f32 {
    // Short of the half sphere, where the tangent has no end.
    if light.light_type == LIGHT_DIRECTIONAL { return tan(clamp(light.shape.y, 0.0, 1.4)); }
    let kind = light_shape(light);
    // A rectangle's half diagonal.
    if kind == LIGHT_SHAPE_RECT { return 0.5 * length(max(light.shape.zw, vec2<f32>(0.0))); }
    if kind == LIGHT_SHAPE_TUBE { return max(max(light.shape.y, 0.0), 0.25 * max(light.shape.z, 0.0)); }
    return max(light.shape.y, 0.0);
}

// The area of `light`'s shape projected along its axis (across the tube's
// axis for a tube), m^2: what its axial intensity is spread over, so its
// radiance is `intensity / light_projected_area`. Zero for a point.
fn light_projected_area(light: GpuLight) -> f32 {
    let r = light.shape.y;
    switch light_shape(light) {
        case 1u: { return light.shape.z * light.shape.w; }
        case 3u: { return 2.0 * r * light.shape.z + 3.14159265 * r * r; }
        default: { return 3.14159265 * r * r; }
    }
}

// How `light`'s emission falls off away from its axis, seen from unit
// direction `from_light` (light toward the point): a flat shape's cosine
// (both faces for a two-sided one), a tube's projected area against its
// largest; 1 for a sphere or a point. What the far field of a shape is: its
// projected area toward the point over the axial one.
fn light_shape_emission(light: GpuLight, from_light: vec3<f32>) -> f32 {
    let kind = light_shape(light);
    if kind == LIGHT_SHAPE_RECT || kind == LIGHT_SHAPE_DISK {
        let c = dot(normalize(light.direction_outer.xyz), from_light);
        return select(max(c, 0.0), abs(c), light.tangent.w > 0.5);
    }
    if kind == LIGHT_SHAPE_TUBE {
        let r = light.shape.y;
        let along = dot(light.tangent.xyz, from_light);
        let across = sqrt(max(1.0 - along * along, 0.0));
        let full = 2.0 * r * light.shape.z + 3.14159265 * r * r;
        return select(1.0, (2.0 * r * light.shape.z * across + 3.14159265 * r * r) / full, full > 0.0);
    }
    return 1.0;
}

// Whether `light`'s shadow map is a cube of six faces about its centre (a
// point light, and an area light shadowed at its centre); a spot light has
// one face, a directional light its cascades.
fn light_shadow_is_cube(light: GpuLight) -> bool {
    return light.light_type == LIGHT_POINT || light.light_type == LIGHT_AREA;
}

// `shadow_index` of a light with no shadow map.
const LIGHT_NO_SHADOW: u32 = 0xffffffffu;

const LIGHT_SPACE_SHIFT: u32 = 23u;
const LIGHT_SPACE_MASK: u32 = 255u;

fn light_space(light: GpuLight) -> u32 {
    return (light._pad >> LIGHT_SPACE_SHIFT) & LIGHT_SPACE_MASK;
}

// Whether `light` may move (`GpuLight::MOVABLE`).
fn light_is_movable(light: GpuLight) -> bool {
    return (light._pad & 0x100000u) != 0u;
}

fn light_flags_with_space(flags: u32, space: u32) -> u32 {
    return (flags & ~(LIGHT_SPACE_MASK << LIGHT_SPACE_SHIFT))
        | ((space & LIGHT_SPACE_MASK) << LIGHT_SPACE_SHIFT);
}

// Base tile size in pixels (shift 4 = 16 px; z-binning may widen on huge budgets).
const LIGHT_TILE_SIZE: u32 = 16u;

// The directional lights published with the list (`helio_light_api::
// DIRECTIONAL_LIGHTS`), in list order; the first is the primary sun.
const MAX_DIRECTIONAL_LIGHTS: u32 = 32u;
struct DirectionalLight {
    // Toward it, w 1.
    toward:   vec4<f32>,
    // Colour times intensity (rgb); w: bitcast<u32> of the light-list row + 1 (0 = none).
    radiance: vec4<f32>,
    // Its emitter disk (the flare words): angular radius, brightness,
    // texture kind, enabled.
    disk:     vec4<f32>,
}

// One-based light-list row (`row + 1`, `0` = none) carried in `DirectionalLight::radiance.w`.
fn directional_light_row_id(light: DirectionalLight) -> u32 {
    return bitcast<u32>(light.radiance.w);
}
struct DirectionalLights {
    lights: array<DirectionalLight, 32>,
    // x: how many of `lights` are live.
    count:  vec4<u32>,
}

// Whether `light` is a sun: a directional light with intensity and a
// direction. The lights' directional-lights kernel picks such lights
// (`helio_pass_light_cull::directional`) into `DIRECTIONAL_LIGHTS`, for every
// host; a reader wanting them reads that row, never scans the list.
fn light_is_sun(light: GpuLight) -> bool {
    return light.light_type == LIGHT_DIRECTIONAL && light.color_intensity.w > 0.0
        && dot(light.direction_outer.xyz, light.direction_outer.xyz) > 0.0;
}

// Whether `light` asks for a shadow map: its caster allocation's verdict
// once it rewrote the row, else the authored index.
fn light_shadow_requested(light: GpuLight) -> bool {
    return select(light.shadow_index != LIGHT_NO_SHADOW, (light._pad & 4u) != 0u, (light._pad & 8u) != 0u);
}

// Whether `light` casts shadows into maps: it asks for one and has not
// disabled both caster kinds.
fn light_casts_shadows(light: GpuLight) -> bool {
    return light_shadow_requested(light) && (light._pad & 48u) != 48u;
}

// Whether rays toward `light` are traced for what stands between: unless its
// author turned shadows off (`GpuLight::set_ray_traced_shadows`) or disabled
// both caster kinds. It needs no shadow map.
fn light_traces_shadows(light: GpuLight) -> bool {
    return ((light._pad & 1u) == 0u || (light._pad & 2u) != 0u) && (light._pad & 48u) != 48u;
}

// A light as it reaches a point, before anything between them: toward it
// (`L`, unit) and the radiance a surface facing it receives per unit solid
// angle of its (delta) emitter there (`radiance`: colour times intensity,
// times the falloff), and how far it is (`distance`; a directional light:
// 1e30).
struct LightIncidence {
    L: vec3<f32>,
    radiance: vec3<f32>,
    distance: f32,
}

// How `light` reaches frame point `p` by its kind alone, as the point its
// shape shrinks to: a directional light's colour and intensity along its
// direction; a local light's inverse square from its centre, windowed to
// zero at its range by `(1 - (d / range)^4)`, a spot's cone (`smoothstep`
// from its outer to its inner cosine) and a shape's emission toward the
// point (`light_shape_emission`). Nothing past a local light's range. The
// lights' one falloff: the lighting models and the forward function start
// from it (`light_incidence` adds the profile, the light function and the
// air); a shape's near field is `light_sample_evaluate`'s (sampled,
// `//!use light_shapes`) and `light_ltc`'s (closed form, `//!use
// light_ltc`), which take the range, the cone and the profile alike, from
// the centre.
fn light_arrival(light: GpuLight, p: vec3<f32>) -> LightIncidence {
    if light.light_type == LIGHT_DIRECTIONAL {
        return LightIncidence(normalize(-light.direction_outer.xyz), light.color_intensity.xyz * light.color_intensity.w, 1e30);
    }
    let to_light = light.position_range.xyz - p;
    let dist = length(to_light);
    let L = to_light / max(dist, 1e-6);
    if dist > light.position_range.w { return LightIncidence(L, vec3<f32>(0.0), dist); }
    let x = dist / light.position_range.w;
    var atten = max(0.0, 1.0 - x * x * x * x) / (dist * dist + 0.0001);
    if light.light_type == LIGHT_SPOT {
        atten *= smoothstep(light.direction_outer.w, light.inner_angle, dot(-L, light.direction_outer.xyz));
    }
    atten *= light_shape_emission(light, -L);
    return LightIncidence(L, light.color_intensity.xyz * light.color_intensity.w * atten, dist);
}

// The tile of the pixel at `frag_xy` among `num_tiles_x` tiles a row.
fn light_tile_index(frag_xy: vec2<f32>, num_tiles_x: u32) -> u32 {
    let tile = vec2<u32>(frag_xy) / LIGHT_TILE_SIZE;
    return tile.y * num_tiles_x + tile.x;
}
