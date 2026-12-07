// `light_visibility` for a forward drawer that shadows what it lights
// (`helio_light_api::ForwardShadows`, which owns bind group 3 below; needs
// `//!use shadow_atlas`, `//!use shadow_lookup` and `//!use shadow_filter`).
// The drawer has its view's `cameras` and `globals.csm_splits`.
@group(3) @binding(0) var<uniform> shadow_config: ShadowConfig;
@group(3) @binding(1) var<storage, read> shadow_matrices: array<LightMatrix>;
@group(3) @binding(2) var shadow_atlas: texture_depth_2d_array;
@group(3) @binding(3) var static_shadow_atlas: texture_depth_2d_array;
@group(3) @binding(4) var shadow_sampler: sampler_comparison;
@group(3) @binding(5) var shadow_transmittance: texture_2d_array<f32>;

fn compare_shadow_atlases(uv: vec2<f32>, layer: u32, depth_ref: f32) -> f32 {
    return min(budget_compare(shadow_atlas, shadow_sampler, uv, layer, depth_ref, 32u),
               budget_compare(static_shadow_atlas, shadow_sampler, uv, layer, depth_ref, 16u));
}
fn load_shadow_occluder_depth(pixel: vec2<i32>, layer: u32) -> f32 {
    return min(budget_depth(shadow_atlas, pixel, layer, 32u),
               budget_depth(static_shadow_atlas, pixel, layer, 16u));
}

fn light_visibility(light: GpuLight, world_pos: vec3<f32>, N: vec3<f32>, frag_xy: vec2<f32>) -> vec3<f32> {
    if !light_casts_shadows(light) { return vec3<f32>(1.0); }
    let eye = cameras[0].position_near.xyz;
    let seen = ShadowLight(light.position_range.xyz, light.direction_outer.xyz, light.shadow_index, light.light_type, sun_penumbra(light.light_type, light.inner_angle));
    let factor = shadow_map_factor(seen, world_pos, N, eye, globals.csm_splits, frag_xy);
    if factor <= 0.0 { return vec3<f32>(0.0); }
    return factor * shadow_map_tint(seen, world_pos, N, eye, globals.csm_splits);
}
