// A light's visibility at a point in mid-air (`helio_light_api`,
// `//!use shadow_visibility`, over the prelude, `light_list`, `shadow_atlas`
// and `shadow_lookup`): what a participating medium (a froxel, a ray march)
// asks of the shadow maps. A medium has no surface, so there is no normal to
// offset along and no receiver depth to bias; the query point slides toward
// the light by a number of the face's texels and is compared once, against the
// dynamic and the static casters' atlases.
//
// Pure functions, so the bindings stay the caller's (a storage array cannot be
// passed): the caller binds `shadow_matrices` (the `shadow_atlas` snippet's),
// the two atlases and the comparison sampler, then
//
//     let face = shadow_map_face(light, p, eye);
//     if face < arrayLength(&shadow_matrices) {
//         let q = shadow_map_query_point(light, face, p, texels);
//         let proj = shadow_project(shadow_matrices[face].mat, q);
//         if proj.valid { lit = shadow_map_lit(atlas, static_atlas, samp, proj.uv, face, proj.depth); }
//     }
//
// An absent map, a point outside it and a point behind the light are lit, never
// shadowed (a black shell wherever the cascade ends).

// The face of `light`'s maps that holds `p` (frame space; `eye` the view's
// position): the sun's cascade by distance from the eye (`shadow_csm_splits`,
// `shadow_csm_select`), a point/area light's cube face toward `p`, a spot
// light's only face. `LIGHT_NO_SHADOW` for a light without maps.
fn shadow_map_face(light: GpuLight, p: vec3<f32>, eye: vec3<f32>) -> u32 {
    if light.shadow_index == LIGHT_NO_SHADOW { return LIGHT_NO_SHADOW; }
    if light.light_type == LIGHT_DIRECTIONAL {
        let splits = shadow_csm_splits(light.shadow_index);
        return light.shadow_index + shadow_csm_select(length(p - eye), splits).cascade_a;
    }
    if light_shadow_is_cube(light) {
        return light.shadow_index + point_light_face(p - light.position_range.xyz);
    }
    return light.shadow_index;
}

// `p` moved toward `light` by `metres`: what a reader that sizes its own
// offset (a froxel by its width) asks before it picks the face.
fn shadow_map_offset_point(light: GpuLight, p: vec3<f32>, metres: f32) -> vec3<f32> {
    var toward: vec3<f32>;
    if light.light_type == LIGHT_DIRECTIONAL {
        toward = normalize(-light.direction_outer.xyz);
    } else {
        toward = normalize(light.position_range.xyz - p);
    }
    return p + toward * metres;
}

// `p` moved toward `light` by `texels` texels of face `face` at `p`, at least
// `floor_m` metres: a point lying in or beside a caster compares against its
// own depth and flips lit and shadowed by quantisation (acne stripes that
// crawl as the sample lattice moves), and this keeps it out of the caster
// without detaching the shaft from it.
fn shadow_map_query_point(light: GpuLight, face: u32, p: vec3<f32>, texels: f32, floor_m: f32) -> vec3<f32> {
    return shadow_map_offset_point(light, p, max(texels * shadow_texel_world(face, p), floor_m));
}

// One comparison of the projected point against the dynamic casters' atlas and
// the cached static casters' atlas: the least of the two (1 lit, 0 shadowed).
// `disabled` words are the atlases' caster-kind bits (32 dynamic, 16 static).
fn shadow_map_lit(
    dynamic_atlas: texture_depth_2d_array,
    static_atlas: texture_depth_2d_array,
    samp: sampler_comparison,
    uv: vec2<f32>,
    face: u32,
    depth: f32,
) -> f32 {
    return min(
        budget_compare(dynamic_atlas, samp, uv, face, depth, 32u),
        budget_compare(static_atlas, samp, uv, face, depth, 16u),
    );
}
