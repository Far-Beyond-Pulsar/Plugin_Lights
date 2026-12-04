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
    filter_radius:   f32, // PCF filter radius (texels)
    pcss_light_size: f32, // PCSS light size (meters, 0.0 = disable)
    _pad:            f32,
}

// `helio_light_api::ShadowConfig`.
struct ShadowConfig {
    cascades:             array<CascadeConfig, 4>,
    enable_pcss:          u32,
    pcss_blocker_samples: u32,
    pcss_filter_samples:  u32,
    pcf_sample_count:     u32, // Standard PCF sample count (4/8/12/16)
}

// What a shadow lookup reads of a light, from whichever row the reader holds
// (the light list's `GpuLight`, a compacted copy of its head).
struct ShadowLight {
    position:     vec3<f32>,
    direction:    vec3<f32>, // The way it shines (directional, spot).
    shadow_index: u32,       // Its first face in `shadow_matrices`, or none.
    light_type:   u32,       // `LIGHT_*`: 0 directional, 1 point.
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

// The receiver's position as the filter of cascade `cascade_idx` on face
// `layer` compares it (`shadow_receiver_position`): its widest reach, which
// for PCSS is three times the cascade's filter radius.
fn cascade_receiver(layer: u32, cascade_idx: u32, pcss: bool, world_pos: vec3<f32>, N: vec3<f32>, L: vec3<f32>) -> vec3<f32> {
    let radius = shadow_config.cascades[cascade_idx].filter_radius * select(1.0, 3.0, pcss);
    return shadow_receiver_position(layer, world_pos, N, L, radius);
}

// PCF with a Vogel disk. `world_pos` is the receiver already placed for the
// face (`cascade_receiver`).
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

// ── PCSS (contact-hardening shadows) ────────────────────────────────────────

// Step 1: the average occluder depth around the receiver (x) and how many
// texels held one (y).
fn pcss_blocker_search(
    layer: u32,
    shadow_uv: vec2<f32>,
    receiver_depth: f32,
    search_radius: f32,
    blocker_samples: u32,
    theta: f32
) -> vec2<f32> {
    var blocker_sum = 0.0;
    var blocker_count = 0.0;

    for (var i = 0u; i < blocker_samples; i++) {
        let offset = vogel_disk_sample(i, blocker_samples, theta) * search_radius;
        let pixel_coord = vec2<i32>((shadow_uv + offset) * budget_resolution(layer));
        if any(pixel_coord < vec2<i32>(0)) || any(pixel_coord >= vec2<i32>(i32(budget_resolution(layer)))) {
            continue;
        }
        let occluder_depth = load_shadow_occluder_depth(pixel_coord, layer);
        if occluder_depth < receiver_depth {
            blocker_sum += occluder_depth;
            blocker_count += 1.0;
        }
    }

    if blocker_count < 0.5 { return vec2<f32>(0.0); }
    return vec2<f32>(blocker_sum / blocker_count, blocker_count);
}

// Step 2: the penumbra from the blocker-receiver distance.
fn pcss_penumbra_size(receiver_depth: f32, avg_blocker_depth: f32, light_size: f32) -> f32 {
    return (receiver_depth - avg_blocker_depth) / max(avg_blocker_depth, 0.001) * light_size;
}

// Step 3: blocker search, then PCF as wide as the penumbra. `world_pos` is the
// receiver already placed for the face (`cascade_receiver`).
fn sample_cascade_shadow_pcss(layer: u32, cascade_idx: u32, world_pos: vec3<f32>, frag_coord: vec2<f32>) -> f32 {
    let config = shadow_config.cascades[cascade_idx];
    if layer >= arrayLength(&shadow_matrices) { return 1.0; }
    let face = shadow_project(shadow_matrices[layer].mat, world_pos);
    if !face.valid { return 1.0; }

    // The penumbra estimate takes the surface's own depth; the blocker search
    // and the visibility comparisons the biased one.
    let compare_depth = shadow_receiver_depth(layer, world_pos);
    let theta = shadow_rotation_hash(frag_coord) * 6.28318530718;

    let search_radius = config.pcss_light_size / budget_resolution(layer);
    let blocker = pcss_blocker_search(layer, face.uv, compare_depth, search_radius,
                                      shadow_config.pcss_blocker_samples, theta);
    if blocker.y < 0.5 { return 1.0; }

    let penumbra = pcss_penumbra_size(face.depth, blocker.x, config.pcss_light_size);
    let filter_radius = clamp(penumbra / budget_resolution(layer),
                              config.filter_radius / budget_resolution(layer),
                              config.filter_radius * 3.0 / budget_resolution(layer));

    var lit_sum = 0.0;
    for (var i = 0u; i < shadow_config.pcss_filter_samples; i++) {
        let offset = vogel_disk_sample(i, shadow_config.pcss_filter_samples, theta) * filter_radius;
        lit_sum += compare_shadow_atlases(face.uv + offset, layer, compare_depth);
    }
    return lit_sum / f32(shadow_config.pcss_filter_samples);
}

// One cascade's visibility of `world_pos`, filtered as the quality asks.
fn shadow_cascade_visibility(first: u32, cascade: u32, world_pos: vec3<f32>, N: vec3<f32>, L: vec3<f32>, frag_coord: vec2<f32>) -> f32 {
    let pcss = shadow_config.enable_pcss != 0u && shadow_config.cascades[cascade].pcss_light_size > 0.0;
    let layer = first + cascade;
    let receiver = cascade_receiver(layer, cascade, pcss, world_pos, N, L);
    if pcss { return sample_cascade_shadow_pcss(layer, cascade, receiver, frag_coord); }
    return sample_cascade_shadow(layer, cascade, receiver, frag_coord);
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
        let near = shadow_cascade_visibility(light.shadow_index, cascades.cascade_a, world_pos, N, L, frag_coord);
        if cascades.blend <= 0.001 || cascades.cascade_b == cascades.cascade_a { return near; }
        let far = shadow_cascade_visibility(light.shadow_index, cascades.cascade_b, world_pos, N, L, frag_coord);
        return mix(near, far, cascades.blend);
    }
    var layer = light.shadow_index;
    if light.light_type == 1u {
        // A point light's face is the one the placed receiver falls in.
        let toward = light.shadow_index + point_light_face(world_pos - light.position);
        let receiver = cascade_receiver(toward, 0u, false, world_pos, N, L);
        layer += point_light_face(receiver - light.position);
        return sample_cascade_shadow(layer, 0u, receiver, frag_coord);
    }
    return sample_cascade_shadow(layer, 0u, cascade_receiver(layer, 0u, false, world_pos, N, L), frag_coord);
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
