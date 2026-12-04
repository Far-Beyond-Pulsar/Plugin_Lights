// Screen-space contact shadows (`helio_light_api`, `//!use contact_shadow`,
// over the prelude): a short march from a receiver toward a light through the
// frame's depth, for occluders a shadow map's texels and bias cannot hold.
// Every lighting pass traces them with this, for the lights that cast contact
// shadows. The reader binds `cameras` and `gbuf_depth` and says:
// `contact_position(pixel, depth) -> vec3<f32>`, the point at a pixel
// position and depth; and its nearest-depth pyramid, which lets the march skip
// empty cells: `contact_pyramid_levels() -> i32` (0: none),
// `contact_pyramid_cell() -> f32`, the pixels along a level 0 cell, and
// `contact_pyramid_nearest(cell, level) -> f32`.

// Samples a march without a pyramid spreads along its segment (at least a
// pixel apart), and the most steps any march takes.
const CONTACT_LINEAR_SAMPLES: f32 = 32.0;
const CONTACT_MAX_STEPS: u32 = 96u;

// The share of the light from `direction` (unit) that the depth on screen
// lets reach `position` (normal `normal`) along `ray_length` metres: 0 behind
// an occluder, fading to 1 where the occluder nears the screen's edge.
fn contact_shadow(position: vec3<f32>, normal: vec3<f32>, direction: vec3<f32>, ray_length: f32, screen: vec2<f32>) -> f32 {
    if ray_length < 0.025 || dot(normal, direction) <= 0.0 { return 1.0; }
    let origin = position + normal * 0.02;
    // NDC is linear along a projected segment, including perspective cameras.
    let clip0 = cameras[0].view_proj * vec4<f32>(origin, 1.0);
    let clip1 = cameras[0].view_proj * vec4<f32>(origin + direction * ray_length, 1.0);
    if clip0.w <= 0.0 || clip1.w <= 0.0 { return 1.0; }
    let ndc0 = clip0.xyz / clip0.w;
    let ndc1 = clip1.xyz / clip1.w;
    let start = (ndc0.xy * vec2<f32>(0.5, -0.5) + 0.5) * screen;
    let finish = (ndc1.xy * vec2<f32>(0.5, -0.5) + 0.5) * screen;
    let delta = finish - start;
    let span = max(abs(delta.x), abs(delta.y));
    if span < 0.5 { return 1.0; }
    let top = contact_pyramid_levels() - 1;
    var level = 0;
    var stride = 1.0;
    if top >= 0 {
        level = min(top, max(0, i32(floor(log2(max(span / 8.0, 1.0))))));
    } else {
        stride = max(span / CONTACT_LINEAR_SAMPLES, 1.0);
    }
    var t = min(0.5 * stride / span, 0.5);
    let moving = abs(delta) > vec2<f32>(1e-6);
    let ahead = select(vec2<f32>(0.0), vec2<f32>(1.0), delta >= vec2<f32>(0.0));
    let divisor = select(vec2<f32>(1.0), delta, moving);
    for (var step = 0u; step < CONTACT_MAX_STEPS; step++) {
        if t >= 1.0 { break; }
        let point = start + delta * t;
        if any(point < vec2<f32>(0.0)) || any(point >= screen) { break; }
        let z = mix(ndc0.z, ndc1.z, t);
        // Reversed depth: at or past infinity (0), or before the near plane (1).
        if z <= 0.0 || z > 1.0 { break; }
        var next = min(1.0, t + stride / span);
        if top >= 0 {
            // Nearest depths from large cells down to pixels.
            let size = contact_pyramid_cell() * exp2(f32(level));
            let cell = floor(point / size);
            let exits = select(vec2<f32>(1e20), ((cell + ahead) * size - point) / divisor, moving);
            let cell_end = min(1.0, t + max(min(exits.x, exits.y), 0.0));
            let nearest = contact_pyramid_nearest(vec2<i32>(cell), level);
            // The segment's farthest point is still in front of the cell's nearest surface.
            if !helio_depth_is_nearer(nearest, helio_depth_farthest(z, mix(ndc0.z, ndc1.z, cell_end))) {
                t = cell_end + 0.001 / span;
                level = min(level + 1, top);
                continue;
            }
            if level > 0 { level -= 1; continue; }
            let pixel_exits = select(vec2<f32>(1e20), (floor(point) + ahead - point) / divisor, moving);
            next = min(1.0, t + max(min(pixel_exits.x, pixel_exits.y), 0.0));
        }
        let depth = textureLoad(gbuf_depth, vec2<i32>(point), 0);
        if !helio_is_sky(depth) {
            let surface = contact_position(floor(point) + 0.5, depth);
            let ray_start = contact_position(point, z);
            let ray_end = contact_position(start + delta * next, mix(ndc0.z, ndc1.z, next));
            let surface_z = -(cameras[0].view * vec4<f32>(surface, 1.0)).z;
            let z0 = -(cameras[0].view * vec4<f32>(ray_start, 1.0)).z;
            let z1 = -(cameras[0].view * vec4<f32>(ray_end, 1.0)).z;
            let thickness = max(0.025, max(z0, z1) * 0.002);
            if max(z0, z1) - surface_z > 0.003 && min(z0, z1) - surface_z < thickness {
                let uv = point / screen;
                let edge = min(min(uv.x, 1.0 - uv.x), min(uv.y, 1.0 - uv.y));
                return 1.0 - smoothstep(0.0, 0.05, edge);
            }
        }
        t = next + 0.001 / span;
    }
    return 1.0;
}
