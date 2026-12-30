// A drawn filler's view of a window (`SunPageDraw`) into the physical pages
// of its layer. The view is one depth map of the window's pages side by side;
// the atlas holds pages wherever the planner put them. Each page is one
// workgroup layer, and each texel takes the distance from the draw's near
// plane to the caster drawn there (0: none), as the pages hold it.

struct Params {
    // The metres between the near plane (depth 0) and the far one (depth 1).
    depth_span: f32,
    // Physical pages along the atlas's side.
    atlas_pages: u32,
    pad0: u32,
    pad1: u32,
}

// Where a page is in the drawn view (in pages) and in the atlas.
struct Page {
    tile: vec2<u32>,
    physical: u32,
    pad: u32,
}

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> pages: array<Page>;
@group(0) @binding(2) var drawn: texture_depth_2d;
@group(0) @binding(3) var atlas: texture_storage_2d<r32float, write>;

// `SUN_OCCLUSION_PAGE`.
const PAGE: u32 = 64u;

@compute @workgroup_size(8, 8, 1)
fn cs_sun_page_resolve(@builtin(global_invocation_id) id: vec3<u32>) {
    let page = pages[id.z];
    let depth = textureLoad(drawn, vec2<i32>(page.tile * PAGE + id.xy), 0);
    var distance = 0.0;
    if depth < 1.0 {
        // A caster on the near plane is still a caster, not "none".
        distance = max(depth * params.depth_span, 1.0e-6);
    }
    let corner = vec2<u32>(page.physical % params.atlas_pages, page.physical / params.atlas_pages) * PAGE;
    textureStore(atlas, vec2<i32>(corner + id.xy), vec4<f32>(distance, 0.0, 0.0, 0.0));
}
