// How a surface reads the lights' shadow maps (`helio_light_api`, `//!use
// shadow_filter`; needs `//!use shadow_atlas` and `//!use shadow_lookup`): the face a light's shadow of a point is in, the
// filtering the shadow quality asks for, and the tint of translucent casters.
// Every reader that shades with shadows calls these, the lighting passes and
// the forward drawers alike. The reader binds `shadow_config: ShadowConfig`,
// `shadow_matrices` and `shadow_transmittance`, and says which atlases a
// comparison reads: `compare_shadow_atlases(uv, layer, depth) -> f32` and
// `load_shadow_occluder_depth(pixel, layer) -> f32`.

// `helio_light_api::CascadeConfig`.
struct CascadeConfig {
    split_distance:  f32, // Far plane distance (meters)
    filter_radius:   f32, // Fixed PCF filter radius of a point or spot light (texels)
    _pad0:           f32,
    _pad1:           f32,
}

// `helio_light_api::ShadowConfig`.
struct ShadowConfig {
    cascades:             array<CascadeConfig, 4>,
    _pad:                 u32,
    pcss_blocker_samples: u32, // The sun's blocker search taps
    pcss_filter_samples:  u32, // The sun's filter taps
    pcf_sample_count:     u32, // Point and spot light PCF sample count (4/8/12/16)
}

// What a shadow lookup reads of a light, from whichever row the reader holds
// (the light list's `GpuLight`, a compacted copy of its head).
struct ShadowLight {
    position:     vec3<f32>,
    direction:    vec3<f32>, // The way it shines (directional, spot).
    shadow_index: u32,       // Its first face in `shadow_matrices`, or none.
    light_type:   u32,       // `LIGHT_*`: 0 directional, 1 point.
    // A directional light's disk: the tangent of its angular radius
    // (`sun_penumbra`); 0 is a point source, a shadow of fixed filter width.
    penumbra:     f32,
}

// The `ShadowLight::penumbra` of a light row: a directional light carries its
// disk's angular-radius tangent in `inner_angle`, which only a spot's cone
// reads (`helio_light_api::GpuLight`); no other light has one.
fn sun_penumbra(light_type: u32, inner_angle: f32) -> f32 {
    return select(0.0, max(inner_angle, 0.0), light_type == 0u);
}

// Vogel disk sampling - blue-noise-like spiral pattern for high-quality PCF
fn vogel_disk_sample(sample_idx: u32, sample_count: u32, theta: f32) -> vec2<f32> {
    let GOLDEN_ANGLE = 2.39996323;  // 2π / φ² (golden angle in radians)
    let r = sqrt(f32(sample_idx) + 0.5) / sqrt(f32(sample_count));
    let angle = f32(sample_idx) * GOLDEN_ANGLE + theta;
    return vec2<f32>(cos(angle), sin(angle)) * r;
}

// Per-pixel hash for PCF rotation (reduces banding artifacts)
fn shadow_rotation_hash(p: vec2<f32>) -> f32 {
    let p3 = fract(vec3<f32>(p.x, p.y, p.x) * 0.1031);
    let d = dot(p3, vec3<f32>(p3.y + 33.33, p3.z + 33.33, p3.x + 33.33));
    return fract((p3.x + p3.y) * d);
}

// The receiver's position as the fixed filter of a point or spot light's face
// `layer` compares it (`shadow_receiver_position`): its widest reach.
fn cascade_receiver(layer: u32, cascade_idx: u32, world_pos: vec3<f32>, N: vec3<f32>, L: vec3<f32>) -> vec3<f32> {
    let radius = shadow_config.cascades[cascade_idx].filter_radius;
    return shadow_receiver_position(layer, world_pos, N, L, radius);
}

// PCF with a Vogel disk, for a point or spot light. `world_pos` is the receiver
// already placed for the face (`cascade_receiver`).
fn sample_cascade_shadow(layer: u32, cascade_idx: u32, world_pos: vec3<f32>, frag_coord: vec2<f32>) -> f32 {
    if layer >= arrayLength(&shadow_matrices) { return 1.0; }
    let face = shadow_project(shadow_matrices[layer].mat, world_pos);
    if !face.valid { return 1.0; }

    let receiver_depth = shadow_receiver_depth(layer, world_pos);
    let filter_radius = shadow_config.cascades[cascade_idx].filter_radius / budget_resolution(layer);
    // Per-pixel rotation to break up banding (stable hash — no frame counter)
    let theta = shadow_rotation_hash(frag_coord) * 6.28318530718;

    // Distant cascades are blurrier and need fewer samples.
    let base_count = shadow_config.pcf_sample_count;
    var pcf_count: u32;
    switch cascade_idx {
        case 0u: { pcf_count = base_count; }
        case 1u: { pcf_count = max(base_count * 3u / 4u, 4u); }
        case 2u: { pcf_count = max(base_count / 2u, 4u); }
        default: { pcf_count = max(base_count / 4u, 4u); }
    }

    var lit_sum = 0.0;
    for (var i = 0u; i < pcf_count; i++) {
        let offset = vogel_disk_sample(i, pcf_count, theta) * filter_radius;
        lit_sum += compare_shadow_atlases(face.uv + offset, layer, receiver_depth);
    }
    return lit_sum / f32(pcf_count);
}

// ── The sun's shadow: its disk's penumbra ───────────────────────────────────
// A directional light has an angular size (`ShadowLight::penumbra`, the
// tangent of its disk's angular radius; the sun's is 0.27 degrees). It lights a
// receiver by the share of the disk its casters leave visible. A blocker `d`
// metres nearer the light than the receiver hides a disk of radius
// `d * penumbra` metres around the receiver on the face, so the shadow edge
// widens with the distance from its caster: hard at contact, soft under a tall
// tree. The face is orthographic, so metres, texels and depth convert by the
// face's own matrix rows, whatever the cascade's size. Taps are the shadow
// quality's (`pcss_blocker_samples`, `pcss_filter_samples`); the reach is
// bounded in texels, so the cost does not grow with the disk or with the
// distance to the caster.
//
// Nothing here softens an edge the light does not: the filter is never
// narrower than half a texel (the comparisons are bilinear, so one already
// spans a texel) and the depth bias is the receiver's own plane across that
// footprint plus a quarter texel, not a constant: a shadow reaches its caster's
// contact.

// The most texels of a face the blocker search and the filter reach.
const SUN_PENUMBRA_MAX_TEXELS: f32 = 24.0;
// The steepest receiver plane the depth slope follows (depth per metre across
// the face over depth per metre along it); a plane edge-on to the light has
// none to speak of.
const SUN_PENUMBRA_MAX_SLOPE: f32 = 8.0;
// The filter a point-source sun still has: texels of half-width.
const SUN_EDGE_TEXELS: f32 = 0.5;

// What stepping `t` metres in world space does on an orthographic face
// `m`: xy its uv, z its depth.
fn shadow_face_step(m: mat4x4<f32>, t: vec3<f32>) -> vec3<f32> {
    let ndc = vec2<f32>(dot(vec3<f32>(m[0][0], m[1][0], m[2][0]), t),
                        dot(vec3<f32>(m[0][1], m[1][1], m[2][1]), t));
    let uv = helio_ndc_to_uv(ndc) - helio_ndc_to_uv(vec2<f32>(0.0));
    return vec3<f32>(uv, dot(vec3<f32>(m[0][2], m[1][2], m[2][2]), t));
}

// How the depth of the receiver's own plane (normal `N`) changes per unit of
// the face's uv: a filter tap off the centre compares against the plane there,
// so a wide filter on a slope does not shadow the receiver with itself.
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

// One cascade's visibility of `world_pos` for a light of angular size
// `penumbra` (0: a point source). `N` is the receiver's surface normal.
fn sample_cascade_shadow_sun(layer: u32, world_pos: vec3<f32>, N: vec3<f32>, frag_coord: vec2<f32>, penumbra: f32) -> f32 {
    if layer >= arrayLength(&shadow_matrices) { return 1.0; }
    let m = shadow_matrices[layer].mat;
    let face = shadow_project(m, world_pos);
    if !face.valid { return 1.0; }

    let resolution = budget_resolution(layer);
    let uv_per_metre = 0.5 * length(vec3<f32>(m[0][0], m[1][0], m[2][0]));
    let depth_per_metre = max(length(vec3<f32>(m[0][2], m[1][2], m[2][2])), 1e-9);
    let slope = receiver_depth_slope(m, N, uv_per_metre, depth_per_metre);
    // The receiver's depth, nearer the light by what one bilinear comparison
    // can disagree with its plane (half a texel each way across the slope) and
    // a quarter texel of the stored depth's quantisation.
    let texel_metres = 1.0 / (uv_per_metre * resolution);
    let bias = (abs(slope.x) + abs(slope.y)) * (0.5 / resolution) + 0.25 * texel_metres * depth_per_metre;
    let depth = max(face.depth - bias, 0.0);
    let theta = shadow_rotation_hash(frag_coord) * 6.28318530718;

    let reach = SUN_PENUMBRA_MAX_TEXELS / resolution;
    let base = SUN_EDGE_TEXELS / resolution;

    // The blocker search: how far, in metres, the casters near the receiver
    // are from its plane. It reaches as far as a caster at the face's whole
    // depth would shade, and the centre texel is always read, so a caster
    // touching the receiver is found however small the search.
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

    // The penumbra: the disk a blocker that far hides.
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

// One cascade's visibility of `world_pos`. A receiver outside the cascade's
// map reads the next one out: a cached cascade being redrawn over several
// frames (`ShadowBudget::static_triangles_per_frame`) can lag the view, and a
// coarser shadow is nearer the truth than none.
fn shadow_cascade_visibility(first: u32, wanted: u32, world_pos: vec3<f32>, N: vec3<f32>, frag_coord: vec2<f32>, penumbra: f32) -> f32 {
    var cascade = wanted;
    if cascade < 3u && first + cascade < arrayLength(&shadow_matrices)
        && !shadow_project(shadow_matrices[first + cascade].mat, world_pos).valid {
        cascade += 1u;
    }
    return sample_cascade_shadow_sun(first + cascade, world_pos, N, frag_coord, penumbra);
}

// The direction from `world_pos` to `light`.
fn shadow_light_direction(light: ShadowLight, world_pos: vec3<f32>) -> vec3<f32> {
    if light.light_type == 0u { return normalize(-light.direction); }
    return normalize(light.position - world_pos);
}

// The share of `light` its shadow maps let reach `world_pos` (normal `N`), as
// the view at `eye` with cascade boundaries `splits` reads them; 1 for a light
// without shadow maps. `frag_coord` rotates the filter.
fn shadow_map_factor(light: ShadowLight, world_pos: vec3<f32>, N: vec3<f32>, eye: vec3<f32>, splits: vec4<f32>, frag_coord: vec2<f32>) -> f32 {
    if light.shadow_index == 4294967295u || light.shadow_index >= arrayLength(&shadow_matrices) { return 1.0; }
    let L = shadow_light_direction(light, world_pos);
    if light.light_type == 0u {
        let cascades = shadow_csm_select(length(world_pos - eye), splits);
        let near = shadow_cascade_visibility(light.shadow_index, cascades.cascade_a, world_pos, N, frag_coord, light.penumbra);
        if cascades.blend <= 0.001 || cascades.cascade_b == cascades.cascade_a { return near; }
        let far = shadow_cascade_visibility(light.shadow_index, cascades.cascade_b, world_pos, N, frag_coord, light.penumbra);
        return mix(near, far, cascades.blend);
    }
    var layer = light.shadow_index;
    if light.light_type == 1u {
        // A point light's face is the one the placed receiver falls in.
        let toward = light.shadow_index + point_light_face(world_pos - light.position);
        let receiver = cascade_receiver(toward, 0u, world_pos, N, L);
        layer += point_light_face(receiver - light.position);
        return sample_cascade_shadow(layer, 0u, receiver, frag_coord);
    }
    return sample_cascade_shadow(layer, 0u, cascade_receiver(layer, 0u, world_pos, N, L), frag_coord);
}

// The tint of the translucent casters (stained glass) between `light` and
// `world_pos`, sampled on the face of its depth shadow (the nearest cascade
// for a directional light: the tint is low-frequency, so no cascade blend).
fn shadow_map_tint(light: ShadowLight, world_pos: vec3<f32>, N: vec3<f32>, eye: vec3<f32>, splits: vec4<f32>) -> vec3<f32> {
    if light.shadow_index == 4294967295u { return vec3<f32>(1.0); }
    var layer = light.shadow_index;
    if light.light_type == 1u {
        layer += point_light_face(world_pos - light.position);
    } else if light.light_type == 0u {
        let dist = length(world_pos - eye);
        layer += select(select(select(3u, 2u, dist < splits.z), 1u, dist < splits.y), 0u, dist < splits.x);
    }
    if layer >= arrayLength(&shadow_matrices) { return vec3<f32>(1.0); }
    // The four nearest texels are read: a one-texel reach.
    let receiver = shadow_receiver_position(layer, world_pos, N, shadow_light_direction(light, world_pos), 1.0);
    let face = shadow_project(shadow_matrices[layer].mat, receiver);
    if !face.valid { return vec3<f32>(1.0); }
    // Only receivers behind the nearest pane are filtered.
    return budget_glass_tint(shadow_transmittance, face.uv, i32(layer), 1.0 - face.depth);
}
