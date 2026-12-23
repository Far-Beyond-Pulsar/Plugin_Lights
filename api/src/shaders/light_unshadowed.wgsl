// `light_visibility` for a forward drawer that reads no shadow maps
// (`helio_light_api::LIGHT_UNSHADOWED_SNIPPET`): every light reaches every
// surface. The shadowing one is `forward_shadows.wgsl`.
fn light_visibility(light: GpuLight, world_pos: vec3<f32>, N: vec3<f32>, frag_xy: vec2<f32>) -> vec3<f32> {
    return vec3<f32>(1.0);
}

// Every light is asked for: the answer is free.
fn light_visibility_samples() -> u32 {
    return 0u;
}
