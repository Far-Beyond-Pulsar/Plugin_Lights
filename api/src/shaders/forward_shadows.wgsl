// `light_visibility` for a forward drawer that shadows what it lights
// (`helio_light_api::ForwardShadows`, bind group 3 below; needs
// `//!use shadow_atlas`, `//!use shadow_lookup`, and `//!use shadow_filter`).
// The drawer has its view's `cameras`. Terrain sun occlusion is applied once
// in `light_forward.wgsl` (`//!use sun_occlusion`) for all forward drawers.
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
    let eye = cameras[helio_view].position_near.xyz;
    let seen = ShadowLight(light.position_range.xyz, light.direction_outer.xyz, light.shadow_index, light.light_type, light_shadow_size(light));
    let factor = shadow_map_factor(seen, world_pos, N, eye, frag_xy);
    if factor <= 0.0 { return vec3<f32>(0.0); }
    return vec3<f32>(factor) * shadow_map_tint(seen, world_pos, N, eye);
}

// Every light is asked for: a shadow map look-up costs no more than shading
// the light does.
fn light_visibility_samples() -> u32 {
    return 0u;
}
