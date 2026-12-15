/// Copies a tile of the back depth texture into the static atlas, texel for
/// texel: the viewport is the tile in both, so a fragment's position is its
/// texel in each. A depth texture cannot be copied in part.
@group(0) @binding(0) var back: texture_depth_2d;

@vertex
fn vs_main(@builtin(vertex_index) vid: u32) -> @builtin(position) vec4<f32> {
    let corner = vec2f(f32((vid << 1u) & 2u), f32(vid & 2u));
    return vec4f(corner * 2.0 - 1.0, 0.0, 1.0);
}

@fragment
fn fs_main(@builtin(position) at: vec4<f32>) -> @builtin(frag_depth) f32 {
    return textureLoad(back, vec2u(at.xy), 0);
}
