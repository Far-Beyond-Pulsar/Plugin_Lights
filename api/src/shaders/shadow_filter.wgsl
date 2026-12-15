// How a surface reads the lights' shadow maps (`helio_light_api`, `//!use
// shadow_filter`; needs `//!use shadow_atlas` and `//!use shadow_lookup`):
// physical PCSS from each light's size (`GpuLight::shape`) with analytical
// texel-size normal/depth bias, and the tint of translucent casters.
//
// The reader binds `shadow_config: ShadowConfig`, `shadow_matrices` and
// `shadow_transmittance`, and provides:
//   `compare_shadow_atlases(uv, layer, depth) -> f32`
//   `load_shadow_occluder_depth(pixel, layer) -> f32`.

// `helio_light_api::ShadowConfig` (16 bytes).
struct ShadowConfig {
    pcss_blocker_samples: u32, // PCSS blocker search taps (4/8/8/16)
    pcss_filter_samples:  u32, // PCSS penumbra filter taps (4/8/16/32)
    pcf_sample_count:     u32, // Delta local-light PCF taps (8/12/12/16)
    _pad:                 u32,
}

// What a shadow lookup reads of a light, from whichever row the reader holds.
struct ShadowLight {
    position:     vec3<f32>,
    direction:    vec3<f32>, // Direction the light shines along (directional, spot).
    shadow_index: u32,       // First face in `shadow_matrices`, or LIGHT_NO_SHADOW.
    light_type:   u32,       // `LIGHT_*`: 0 directional, 1 point, 2 spot, 3 area.
    // Physical light size for PCSS (`shadow_light_size`):
    // - directional: tangent of disk angular radius (radians -> tan)
    // - local (point/spot/area): world-space emitter radius in metres (0 = delta)
    size:         f32,
}

// Unified physical light size for PCSS from `GpuLight`:
// - Directional: `tan(shape.y)` (angular radius in radians), falling back to
//   `max(inner_angle, 0.0)` when `shape.y <= 0`.
// - Local: equivalent emitter radius in metres from `shape` (`LIGHT_SHAPE_*`:
//   0 sphere, 1 rect, 2 disk, 3 tube). Zero for a delta point/spot light.
fn shadow_light_size(light_type: u32, inner_angle: f32, shape: vec4<f32>) -> f32 {
    if light_type == 0u {
        if shape.y > 0.0 {
            return tan(min(shape.y, 1.4));
        }
        return max(inner_angle, 0.0);
    }
    let kind = u32(shape.x + 0.5);
    if kind == 1u {
        // Rect: half-diagonal of width (z) x height (w).
        if shape.z > 0.0 && shape.w > 0.0 {
            return 0.5 * sqrt(shape.z * shape.z + shape.w * shape.w);
        }
        return 0.0;
    }
    if kind == 3u {
        // Tube: radius (y) and length (z).
        return max(max(shape.y, 0.0), 0.25 * max(shape.z, 0.0));
    }
    return max(shape.y, 0.0);
}

// Vogel disk sampling - blue-noise-like spiral pattern for PCF / PCSS.
fn vogel_disk_sample(sample_idx: u32, sample_count: u32, theta: f32) -> vec2<f32> {
    let GOLDEN_ANGLE = 2.39996323;
    let r = sqrt(f32(sample_idx) + 0.5) / sqrt(f32(sample_count));
    let angle = f32(sample_idx) * GOLDEN_ANGLE + theta;
    return vec2<f32>(cos(angle), sin(angle)) * r;
}

// Per-pixel hash for filter rotation (stable across frames).
fn shadow_rotation_hash(p: vec2<f32>) -> f32 {
    let p3 = fract(vec3<f32>(p.x, p.y, p.x) * 0.1031);
    let d = dot(p3, vec3<f32>(p3.y + 33.33, p3.z + 33.33, p3.x + 33.33));
    return fract((p3.x + p3.y) * d);
}

// Maximum texel reach for blocker search and penumbra filtering.
const SHADOW_PENUMBRA_MAX_TEXELS: f32 = 24.0;
// Steepest receiver plane slope followed in orthographic depth-slope bias.
const SUN_PENUMBRA_MAX_SLOPE: f32 = 8.0;
// Minimum filter half-width in texels (bilinear comparison already spans 1 texel).
const SHADOW_EDGE_TEXELS: f32 = 0.5;

// Convert perspective light-space NDC depth `[0, 1]` back to positive view distance
// along the light face's -Z axis from matrix `m` (`mat4_perspective_rh`).
fn perspective_shadow_linear_depth(m: mat4x4<f32>, ndc_z: f32) -> f32 {
    let denom = max(ndc_z - m[2][2], 1e-6);
    return max(-m[3][2] / denom, 1e-4);
}

// Physical PCSS for a local light (point / spot / area) on perspective face `layer`.
// When `source_radius <= 1e-4` (delta source), runs crisp 0.5-texel PCF with
// analytical texel-size normal/depth bias. When `source_radius > 1e-4`, computes
// perspective blocker search and penumbra width directly from `source_radius`.
fn sample_local_shadow_pcss(
    layer: u32,
    world_pos: vec3<f32>,
    N: vec3<f32>,
    L: vec3<f32>,
    source_radius: f32,
    frag_coord: vec2<f32>,
) -> f32 {
    if layer >= arrayLength(&shadow_matrices) { return 1.0; }
    let m = shadow_matrices[layer].mat;
    let resolution = budget_resolution(layer);
    let base_uv = SHADOW_EDGE_TEXELS / resolution;
    let max_uv = SHADOW_PENUMBRA_MAX_TEXELS / resolution;
    let theta = shadow_rotation_hash(frag_coord) * 6.28318530718;

    // Analytical texel-size receiver offset (1-texel footprint for delta, or up to
    // blocker search footprint clamped to keep contact tight).
    let receiver_pos = shadow_receiver_position(layer, world_pos, N, L, 1.0);
    let face = shadow_project(m, receiver_pos);
    if !face.valid { return 1.0; }
    let receiver_depth = shadow_receiver_depth(layer, receiver_pos);

    if source_radius <= 1e-4 {
        let pcf_count = max(shadow_config.pcf_sample_count, 4u);
        var lit_sum = 0.0;
        for (var i = 0u; i < pcf_count; i++) {
            let offset = vogel_disk_sample(i, pcf_count, theta) * base_uv;
            lit_sum += compare_shadow_atlases(face.uv + offset, layer, receiver_depth);
        }
        return lit_sum / f32(pcf_count);
    }

    // Physical perspective PCSS from `source_radius` (metres):
    // A light of radius `R` subtends UV radius `R * 0.5 * focal / d_receiver`
    // at the near plane projected to the receiver plane.
    let d_receiver = perspective_shadow_linear_depth(m, face.depth);
    let focal = max(length(vec3<f32>(m[0][0], m[1][0], m[2][0])), 1e-4);
    let uv_per_metre_at_receiver = 0.5 * focal / max(d_receiver, 1e-3);
    let search_uv = clamp(source_radius * uv_per_metre_at_receiver, base_uv, max_uv);

    var blocker_dist_sum = 0.0;
    var blocker_count = 0.0;
    let blocker_samples = max(shadow_config.pcss_blocker_samples, 1u);
    for (var i = 0u; i <= blocker_samples; i++) {
        var offset = vec2<f32>(0.0);
        if i > 0u {
            offset = vogel_disk_sample(i - 1u, blocker_samples, theta) * search_uv;
        }
        let pixel = vec2<i32>((face.uv + offset) * resolution);
        if any(pixel < vec2<i32>(0)) || any(pixel >= vec2<i32>(i32(resolution))) { continue; }
        let occluder_z = load_shadow_occluder_depth(pixel, layer);
        if occluder_z < receiver_depth {
            blocker_dist_sum += perspective_shadow_linear_depth(m, occluder_z);
            blocker_count += 1.0;
        }
    }
    if blocker_count < 0.5 { return 1.0; }

    let d_blocker = blocker_dist_sum / blocker_count;
    let penumbra_world = source_radius * max(d_receiver - d_blocker, 0.0) / max(d_blocker, 1e-3);
    let radius_uv = clamp(penumbra_world * uv_per_metre_at_receiver, base_uv, max_uv);
    let filter_samples = max(shadow_config.pcss_filter_samples, 1u);
    var lit_sum = 0.0;
    for (var i = 0u; i < filter_samples; i++) {
        let offset = vogel_disk_sample(i, filter_samples, theta) * radius_uv;
        lit_sum += compare_shadow_atlases(face.uv + offset, layer, receiver_depth);
    }
    return lit_sum / f32(filter_samples);
}

// ── Directional light PCSS: disk angular radius ─────────────────────────────

fn shadow_face_step(m: mat4x4<f32>, t: vec3<f32>) -> vec3<f32> {
    let ndc = vec2<f32>(dot(vec3<f32>(m[0][0], m[1][0], m[2][0]), t),
                        dot(vec3<f32>(m[0][1], m[1][1], m[2][1]), t));
    let uv = helio_ndc_to_uv(ndc) - helio_ndc_to_uv(vec2<f32>(0.0));
    return vec3<f32>(uv, dot(vec3<f32>(m[0][2], m[1][2], m[2][2]), t));
}

fn receiver_depth_slope(m: mat4x4<f32>, N: vec3<f32>, uv_per_metre: f32, depth_per_metre: f32) -> vec2<f32> {
    let helper = select(vec3<f32>(0.0, 1.0, 0.0), vec3<f32>(1.0, 0.0, 0.0), abs(N.y) > 0.9);
    let t1 = normalize(cross(N, helper));
    let t2 = cross(N, t1);
    let a = shadow_face_step(m, t1);
    let b = shadow_face_step(m, t2);
    let det = a.x * b.y - a.y * b.x;
    let safe = select(-1.0, 1.0, det >= 0.0) * max(abs(det), 0.1 * uv_per_metre * uv_per_metre);
    var slope = vec2<f32>((a.z * b.y - b.z * a.y) / safe, (a.x * b.z - b.x * a.z) / safe);
    let widest = SUN_PENUMBRA_MAX_SLOPE * depth_per_metre / max(uv_per_metre, 1e-9);
    let length_now = length(slope);
    if length_now > widest { slope *= widest / length_now; }
    return slope;
}

fn sample_cascade_shadow_sun(layer: u32, world_pos: vec3<f32>, N: vec3<f32>, frag_coord: vec2<f32>, penumbra: f32) -> f32 {
    if layer >= arrayLength(&shadow_matrices) { return 1.0; }
    let m = shadow_matrices[layer].mat;
    let face = shadow_project(m, world_pos);
    if !face.valid { return 1.0; }

    let resolution = budget_resolution(layer);
    let uv_per_metre = 0.5 * length(vec3<f32>(m[0][0], m[1][0], m[2][0]));
    let depth_per_metre = max(length(vec3<f32>(m[0][2], m[1][2], m[2][2])), 1e-9);
    let slope = receiver_depth_slope(m, N, uv_per_metre, depth_per_metre);
    let texel_metres = 1.0 / (uv_per_metre * resolution);
    let bias = (abs(slope.x) + abs(slope.y)) * (0.5 / resolution) + 0.25 * texel_metres * depth_per_metre;
    let depth = max(face.depth - bias, 0.0);
    let theta = shadow_rotation_hash(frag_coord) * 6.28318530718;

    let reach = SHADOW_PENUMBRA_MAX_TEXELS / resolution;
    let base = SHADOW_EDGE_TEXELS / resolution;

    let search = clamp(penumbra * (face.depth / depth_per_metre) * uv_per_metre, base, reach);
    var blocker_sum = 0.0;
    var blocker_count = 0.0;
    let blocker_samples = max(shadow_config.pcss_blocker_samples, 1u);
    for (var i = 0u; i <= blocker_samples; i++) {
        var offset = vec2<f32>(0.0);
        if i > 0u { offset = vogel_disk_sample(i - 1u, blocker_samples, theta) * search; }
        let pixel = vec2<i32>((face.uv + offset) * resolution);
        if any(pixel < vec2<i32>(0)) || any(pixel >= vec2<i32>(i32(resolution))) { continue; }
        let plane = depth + dot(slope, offset);
        let occluder = load_shadow_occluder_depth(pixel, layer);
        if occluder < plane {
            blocker_sum += occluder - dot(slope, offset);
            blocker_count += 1.0;
        }
    }
    if blocker_count < 0.5 { return 1.0; }

    let gap = max(depth - blocker_sum / blocker_count, 0.0) / depth_per_metre;
    let radius = clamp(penumbra * gap * uv_per_metre, base, reach);
    let filter_samples = max(shadow_config.pcss_filter_samples, 1u);
    var lit_sum = 0.0;
    for (var i = 0u; i < filter_samples; i++) {
        let offset = vogel_disk_sample(i, filter_samples, theta) * radius;
        lit_sum += compare_shadow_atlases(face.uv + offset, layer, clamp(depth + dot(slope, offset), 0.0, 1.0));
    }
    return lit_sum / f32(filter_samples);
}

fn shadow_cascade_visibility(first: u32, wanted: u32, world_pos: vec3<f32>, N: vec3<f32>, frag_coord: vec2<f32>, penumbra: f32) -> f32 {
    var cascade = wanted;
    if cascade < 3u && first + cascade < arrayLength(&shadow_matrices)
        && !shadow_project(shadow_matrices[first + cascade].mat, world_pos).valid {
        cascade += 1u;
    }
    return sample_cascade_shadow_sun(first + cascade, world_pos, N, frag_coord, penumbra);
}

fn shadow_light_direction(light: ShadowLight, world_pos: vec3<f32>) -> vec3<f32> {
    if light.light_type == 0u { return normalize(-light.direction); }
    return normalize(light.position - world_pos);
}

// The share of `light` its shadow maps let reach `world_pos` (normal `N`), as
// the view at `eye` reads them; 1 for a light without shadow maps.
fn shadow_map_factor(light: ShadowLight, world_pos: vec3<f32>, N: vec3<f32>, eye: vec3<f32>, frag_coord: vec2<f32>) -> f32 {
    if light.shadow_index == 4294967295u || light.shadow_index >= arrayLength(&shadow_matrices) { return 1.0; }
    let L = shadow_light_direction(light, world_pos);
    if light.light_type == 0u {
        let splits = shadow_csm_splits(light.shadow_index);
        let cascades = shadow_csm_select(length(world_pos - eye), splits);
        let near = shadow_cascade_visibility(light.shadow_index, cascades.cascade_a, world_pos, N, frag_coord, light.size);
        if cascades.blend <= 0.001 || cascades.cascade_b == cascades.cascade_a { return near; }
        let far = shadow_cascade_visibility(light.shadow_index, cascades.cascade_b, world_pos, N, frag_coord, light.size);
        return mix(near, far, cascades.blend);
    }
    var layer = light.shadow_index;
    if light.light_type == 1u || light.light_type == 3u {
        let toward = light.shadow_index + point_light_face(world_pos - light.position);
        let receiver = shadow_receiver_position(toward, world_pos, N, L, 1.0);
        layer += point_light_face(receiver - light.position);
    }
    return sample_local_shadow_pcss(layer, world_pos, N, L, light.size, frag_coord);
}

// Tint of translucent casters (stained glass) between `light` and `world_pos`.
fn shadow_map_tint(light: ShadowLight, world_pos: vec3<f32>, N: vec3<f32>, eye: vec3<f32>) -> vec3<f32> {
    if light.shadow_index == 4294967295u { return vec3<f32>(1.0); }
    var layer = light.shadow_index;
    if light.light_type == 1u || light.light_type == 3u {
        layer += point_light_face(world_pos - light.position);
    } else if light.light_type == 0u {
        let splits = shadow_csm_splits(light.shadow_index);
        let dist = length(world_pos - eye);
        layer += select(select(select(3u, 2u, dist < splits.z), 1u, dist < splits.y), 0u, dist < splits.x);
    }
    if layer >= arrayLength(&shadow_matrices) { return vec3<f32>(1.0); }
    let receiver = shadow_receiver_position(layer, world_pos, N, shadow_light_direction(light, world_pos), 1.0);
    let face = shadow_project(shadow_matrices[layer].mat, receiver);
    if !face.valid { return vec3<f32>(1.0); }
    return budget_glass_tint(shadow_transmittance, face.uv, i32(layer), 1.0 - face.depth);
}
