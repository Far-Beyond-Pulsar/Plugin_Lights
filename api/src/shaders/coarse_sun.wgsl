// The coarse sun map's lookup (helio-light-api `coarse_sun`, `//!use
// coarse_sun_visibility`, with `//!use coarse_sun_frame_row`). The reader
// declares `coarse_sun_frame` and `coarse_sun_map` (read-only storage).

// The share of the sun of `shadow_index` that reaches `p` past the casters the
// map holds: 1 without a map, for another sun, outside the window and near the
// eye, where the shadow maps have the casters themselves (they are never
// counted twice). Four texels, weighted by where `p` lies between them.
fn coarse_sun_visibility(shadow_index: u32, p: vec3<f32>, eye: vec3<f32>) -> f32 {
    if coarse_sun_frame.toward.w < 0.5 || shadow_index != coarse_sun_frame.sun.x {
        return 1.0;
    }
    if distance(p, eye) < coarse_sun_frame.window.w {
        return 1.0;
    }
    let side = u32(coarse_sun_frame.window.z);
    let at = (vec2<f32>(dot(p, coarse_sun_frame.u.xyz), dot(p, coarse_sun_frame.v.xyz)) - coarse_sun_frame.window.xy)
        / max(coarse_sun_frame.u.w, 1e-3) - 0.5;
    if any(at < vec2<f32>(0.0)) || any(at >= vec2<f32>(f32(side) - 1.0)) {
        return 1.0;
    }
    let base = vec2<u32>(at);
    if side < 2u || (base.y + 1u) * side + base.x + 1u >= arrayLength(&coarse_sun_map) {
        return 1.0;
    }
    let f = fract(at);
    let height = dot(p, coarse_sun_frame.toward.xyz);
    var stopped = 0.0;
    for (var k = 0u; k < 4u; k++) {
        let q = base + vec2<u32>(k & 1u, k >> 1u);
        let weight = select(1.0 - f.x, f.x, (k & 1u) == 1u) * select(1.0 - f.y, f.y, (k >> 1u) == 1u);
        let texel = coarse_sun_map[q.y * side + q.x];
        if texel.x > height {
            stopped += weight * texel.y;
        }
    }
    return 1.0 - clamp(stopped, 0.0, 1.0);
}
