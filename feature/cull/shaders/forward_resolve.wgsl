// Lights what a forward frame's G-buffer holds: the surfaces of the kinds with
// no forward version, with the forward drawers' own light
// (`helio_light_api::ForwardLighting`, bind group 3, whose markers come before
// this).
@group(0) @binding(0) var<storage, read> cameras: array<Camera, 2>;
@group(0) @binding(1) var gbuf_albedo: texture_2d<f32>;
@group(0) @binding(2) var gbuf_normal: texture_2d<u32>;
@group(0) @binding(3) var gbuf_orm: texture_2d<f32>;
@group(0) @binding(4) var gbuf_emissive: texture_2d<u32>;
@group(0) @binding(5) var gbuf_lobes: texture_2d<u32>;
@group(0) @binding(6) var gbuf_specular: texture_2d<u32>;
@group(0) @binding(7) var gbuf_depth: texture_depth_2d;

@vertex
fn vs_main(@builtin(vertex_index) index: u32) -> @builtin(position) vec4<f32> {
    let corner = vec2<f32>(f32((index << 1u) & 2u), f32(index & 2u));
    return vec4<f32>(corner * 2.0 - 1.0, 0.0, 1.0);
}

fn resolved_surface(pix: vec2<i32>) -> SurfaceData {
    let orm = textureLoad(gbuf_orm, pix, 0);
    var lobes = vec2<u32>(0u);
    if gbuffer_has_lobes(orm) { lobes = textureLoad(gbuf_lobes, pix, 0).xy; }
    return gbuffer_surface_at(GBufferSurfaceTexels(
        textureLoad(gbuf_albedo, pix, 0),
        textureLoad(gbuf_normal, pix, 0).x,
        orm,
        textureLoad(gbuf_emissive, pix, 0).x,
        lobes,
        textureLoad(gbuf_specular, pix, 0).x,
    ));
}

fn world_at(pix: vec2<i32>, depth: f32, size: vec2<f32>) -> vec3<f32> {
    let uv = (vec2<f32>(pix) + 0.5) / size;
    let world = cameras[0].view_proj_inv * vec4<f32>(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0, depth, 1.0);
    return world.xyz / world.w;
}

// The normal of the drawn face, from the depths right of the pixel and below
// it, as the deferred lighting finds it; `N` across an edge.
fn drawn_face(pix: vec2<i32>, world_pos: vec3<f32>, N: vec3<f32>, size: vec2<f32>) -> vec3<f32> {
    let limit = 0.02 * length(world_pos - cameras[0].position_near.xyz);
    let last = vec2<i32>(size) - 1;
    let right = min(pix + vec2<i32>(1, 0), last);
    let below = min(pix + vec2<i32>(0, 1), last);
    let depths = vec2<f32>(textureLoad(gbuf_depth, right, 0), textureLoad(gbuf_depth, below, 0));
    if helio_is_sky(depths.x) || helio_is_sky(depths.y) { return N; }
    let step_x = world_at(right, depths.x, size) - world_pos;
    let step_y = world_at(below, depths.y, size) - world_pos;
    if length(step_x) > limit || length(step_y) > limit { return N; }
    let n = cross(step_y, step_x);
    let len = length(n);
    if len < 1e-12 { return N; }
    return select(-n, n, dot(n, N) >= 0.0) / len;
}

@fragment
fn fs_main(@builtin(position) at: vec4<f32>) -> @location(0) vec4<f32> {
    let pix = vec2<i32>(at.xy);
    let depth = textureLoad(gbuf_depth, pix, 0);
    if helio_is_sky(depth) { discard; }
    let size = vec2<f32>(textureDimensions(gbuf_depth));
    let surface = resolved_surface(pix);
    let world_pos = world_at(pix, depth, size);
    let face = drawn_face(pix, world_pos, surface.normal, size);
    return vec4<f32>(forward_light(surface, world_pos, face, at.xy), 1.0);
}
