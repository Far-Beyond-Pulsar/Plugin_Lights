//!use helio_prelude
//!use sun_occlusion
//!use sun_occlusion_requests

// The sun's occlusion pages the G-buffer's pixels read, found from the depth
// buffer: each pixel of a frame's turn (one of every 2x2 block, rotating: a
// page spans dozens of pixels) asks for the pages its surface reads at its
// own footprint (`sun_occlusion_request`), so a near surface asks for the
// level whose texel is about a pixel and a far one for a coarse level, and
// only those pages are resident. The request bitmap is the page manager's
// input (`SunPageRequests`).

struct RequestParams {
    size:        vec2<u32>,
    // The pixel of each 2x2 block this frame asks for: x bit 0, y bit 1.
    turn:        u32,
    // Metres a pixel spans per metre of distance.
    pixel_scale: f32,
}

@group(0) @binding(0) var<uniform> params: RequestParams;
@group(0) @binding(1) var<storage, read> cameras: array<Camera, 2>;
@group(0) @binding(2) var gbuf_depth: texture_depth_2d;
@group(0) @binding(3) var gbuf_normal: texture_2d<f32>;

@group(1) @binding(0) var<uniform> sun_occlusion_frame: SunOcclusionFrame;
@group(1) @binding(1) var sun_occlusion_maps: texture_2d<f32>;
@group(1) @binding(2) var<storage, read> sun_occlusion_pages: array<u32>;
@group(1) @binding(3) var<storage, read_write> sun_requests: SunOcclusionRequests;

@compute @workgroup_size(8, 8)
fn cs_sun_page_requests(@builtin(global_invocation_id) gid: vec3<u32>) {
    if gid.x >= params.size.x || gid.y >= params.size.y { return; }
    if any((gid.xy & vec2<u32>(1u)) != vec2<u32>(params.turn & 1u, (params.turn >> 1u) & 1u)) { return; }
    let px = vec2<i32>(gid.xy);
    let depth = textureLoad(gbuf_depth, px, 0);
    if helio_is_sky(depth) { return; }
    let uv = (vec2<f32>(gid.xy) + 0.5) / vec2<f32>(params.size);
    let world = helio_world_from_depth(cameras[0].view_proj_inv, uv, depth);
    let to_eye = cameras[0].position_near.xyz - world;
    let distance = length(to_eye);
    let n = helio_gbuffer_normal(textureLoad(gbuf_normal, px, 0).xyz);
    // The surface's width across a pixel: the pixel's, stretched by the
    // slope the eye sees it at (bounded: a plane edge-on asks for the
    // coarsest level its pixels need, not the finest).
    let facing = clamp(abs(dot(n, to_eye / max(distance, 1e-6))), 0.2, 1.0);
    let footprint = params.pixel_scale * distance / facing;
    sun_occlusion_request(-to_eye, footprint);
}
