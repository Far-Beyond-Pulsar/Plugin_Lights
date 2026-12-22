//!use helio_prelude
//!use frame_ray_transmission
//!use frame_ray_stream
//!use light_list
//!use mesh_ray_rows
//!use mesh_vertex_decode
//!use mesh_ray_surface
//!use mesh_ray_cut_out
enable wgpu_ray_query;

// The primary sun's shadow by rays (`ShadowSettings::sun_mode`, `SunRayPass`):
// from each surface of the G-buffer, `params.samples` rays towards points of
// the sun's disk against the frame's acceleration structure. A ray that
// reaches the sun adds its share; the frames' average (the lighting's
// temporal filter) is the penumbra of the disk's angular size at every
// distance, hard at contact, with no depth bias and no texel.
//
// Writes the occluders' `directional_visibility` (x the share of the sun,
// yzw the direction it holds for), times an earlier occluder's term for the
// same sun (terrain that is not in the acceleration structure).

struct SunRayParams {
    size:    vec2<u32>,
    frame:   u32,
    samples: u32,
    // x: 1 when `prior` holds an earlier occluder's term, y: 1 when the
    // frame has instance transmission rows.
    flags:   vec2<u32>,
    // Metres of view depth a pixel spans per metre of distance.
    pixel_scale: f32,
    // Cut-outs a ray alpha-tests at most (`shadows.sun_ray_cut_outs`, up to
    // `MAX_CUT_OUTS`); past them it is blocked. 0: every cut-out solid.
    cut_outs: u32,
    // Metres from the eye the sun is traced within (`shadows.sun_rays_within_shadow_distance`,
    // the shadow distance); 0: no limit.
    range: f32,
    // 1: past the range the canopy cover grid dims the sun (`shadows.sun_far_cover`).
    far_cover: u32,
    // 1: the sun's rays count the meshes' coarse canopy boxes (`shadows.sun_volume_shadows`).
    volumes: u32,
    // Metres past which the cover stand-in dims the sun (`shadows.sun_far_cover_from`, 0: everywhere): nearer,
    // the traced impostor casters are the canopy's shadow.
    cover_from: f32,
}

// `sun_rows` is `DIRECTIONAL_LIGHTS`; `penumbra` comes from `lights[row_id - 1]`
// via `directional_light_row_id(sun)` (or negative `sun.radiance.w` in synthetic tests).

@group(0) @binding(0) var<uniform> params: SunRayParams;
@group(0) @binding(1) var<storage, read> cameras: array<Camera, 2>;
@group(0) @binding(2) var gbuf_depth: texture_depth_2d;
@group(0) @binding(3) var gbuf_normal: texture_2d<f32>;
@group(0) @binding(4) var prior: texture_2d_array<f32>;
@group(0) @binding(5) var<storage, read> sun_rows: array<DirectionalLight>;
@group(0) @binding(6) var acc_struct: acceleration_structure;
@group(0) @binding(7) var<storage, read> ray_transmission: RayTransmissionData;
@group(0) @binding(8) var sun_visibility_out: texture_storage_2d_array<rgba16float, write>;
@group(0) @binding(9) var<storage, read> lights: array<GpuLight>;
@group(0) @binding(10) var<storage, read_write> dir_vis_lights: array<u32>;
// The meshes' ray rows and pools (`mesh_ray_surface`, helio-mesh-api), for the
// cut-out test (`cut_out_surface`); one-row stand-ins without the meshes.
@group(1) @binding(0) var<storage, read> instances: array<RayInstance>;
@group(1) @binding(1) var<storage, read> vertices: array<u32>;
@group(1) @binding(2) var<storage, read> indices: array<u32>;
@group(1) @binding(3) var<storage, read> proxy_vertices: array<f32>;
@group(1) @binding(4) var<storage, read> proxy_indices: array<u32>;
@group(1) @binding(5) var<storage, read> skinned_vertices: array<u32>;
// The meshes' canopy cover grid (`helio_mesh_api::RAY_CANOPY_COVER`): vec4 0 = (origin x, origin z, cell, side
// in cells; 0: none); then side x side cells of (canopy bottom, canopy top, cover 0..1, crowns), frame-relative
// metres. The sun reads the first three (the crowns are the canopy sky occlusion's).
@group(1) @binding(6) var<storage, read> canopy_cover: array<vec4<f32>>;
// Group 2: the material rows and the texture table for the cut-outs' alpha
// (`helio_mats::vg_alpha`, spliced in before this file, from binding 1).

// A ray's rays leave a surface by this much along its normal (m): the
// least the depth buffer's own error allows, and a pixel's footprint at
// distance (the reconstruction is no finer).
const MIN_OFFSET: f32 = 0.0005;
const OFFSET_PIXELS: f32 = 0.25;
const SUN_RAY_FAR: f32 = 100000.0;
// What a fully covered, fully deep cell takes of the sun past the range (the cover stand-in).
const FAR_CANOPY_ABSORB: f32 = 0.8;

// The sun at `p` past the traced range, from the canopy cover grid: the cell's cover dims it by how far down
// into the canopy `p` is (the ground fully, the tops not at all). 1 where there is no grid or no cover.
fn far_sun(p: vec3<f32>) -> f32 {
    if params.far_cover == 0u || arrayLength(&canopy_cover) < 2u { return 1.0; }
    // Within the traced casters' reach they are the canopy's shadow; the stand-in fades in over the fifth before.
    let share = select(1.0, smoothstep(0.8 * params.cover_from, params.cover_from, distance(p, cameras[0].position_near.xyz)), params.cover_from > 0.0);
    if share <= 0.0 { return 1.0; }
    let head = canopy_cover[0];
    let side = u32(head.w);
    if side == 0u || arrayLength(&canopy_cover) < 1u + side * side { return 1.0; }
    let g = (p.xz - head.xy) / head.z;
    if g.x < 0.0 || g.y < 0.0 || g.x >= f32(side) || g.y >= f32(side) { return 1.0; }
    // Bilinear between the four nearest cells' centres, each cell's dimming worked out at `p` first (as the
    // canopy sky's `canopy_above` reads the same grid): one nearest cell made a 31 m block of a hard edge
    // wherever the cover changes, a flat dark patch on a meadow beside a crown's cell. A cell off the grid
    // or without cover is open sky (1).
    let c = g - vec2<f32>(0.5);
    let base = floor(c);
    let f = c - base;
    var sun = 0.0;
    for (var k = 0; k < 4; k++) {
        let o = vec2<i32>(k & 1, k >> 1);
        let at = vec2<i32>(base) + o;
        let w = select(1.0 - f.x, f.x, o.x == 1) * select(1.0 - f.y, f.y, o.y == 1);
        var cell_sun = 1.0;
        if all(at >= vec2<i32>(0)) && all(at < vec2<i32>(i32(side))) {
            let cell = canopy_cover[1u + u32(at.y) * side + u32(at.x)];
            if cell.z > 0.0 {
                let deep = clamp((cell.y - p.y) / max(cell.y - cell.x, 1.0), 0.0, 1.0);
                cell_sun = 1.0 - FAR_CANOPY_ABSORB * clamp(cell.z, 0.0, 1.0) * deep;
            }
        }
        sun += w * cell_sun;
    }
    return mix(1.0, sun, share);
}

// Interleaved gradient noise (Jimenez 2014) of a pixel, advanced by the
// golden ratio each frame so the frames' samples tile the disk.
fn sun_noise(p: vec2<f32>, frame: u32, salt: f32) -> f32 {
    let ign = fract(52.9829189 * fract(dot(p + salt * vec2<f32>(5.588238, 5.588238), vec2<f32>(0.06711056, 0.00583715))));
    return fract(ign + 0.61803398875 * f32(frame % 4096u));
}

// Whether the sun's ray from `origin` along `dir` reaches it: 1 clear, 0
// blocked, and between where translucent sheets (the frame's thin-sheet
// transmission rows) tint it. Opaque triangles commit and end it; the
// non-opaque ones are candidates: a cut-out (leaves, a fence) stops it only
// where its alpha says the surface is, from either side (the meshes'
// `cut_out_shadow`, at the ray's footprint `width`, at most `params.cut_outs`
// tested), a sheet tints it.
fn sun_ray_clear(origin: vec3<f32>, dir: vec3<f32>, width: f32, seed: u32, far: f32) -> f32 {
    var query: ray_query;
    let rows = params.flags.y != 0u;
    // Rows whose BLAS opacity does not match them: every hit a candidate.
    let force = rows && (ray_transmission.header.x & RAY_TRANSMISSION_OPACITY_MATCHES) == 0u;
    var throughput = 1.0;
    var cut_outs = 0u;
    rayQueryInitialize(&query, acc_struct, RayDesc(
        select(0x04u, 0x02u, force),
        0x03u, 0.0, far, origin, dir));
    while rayQueryProceed(&query) {
        let hit = rayQueryGetCandidateIntersection(&query);
        if is_cut_out(ray_row(hit)) {
            cut_outs++;
            if cut_outs <= min(params.cut_outs, MAX_CUT_OUTS) && !cut_out_shadow(hit, dir, width, seed) { continue; }
            rayQueryTerminate(&query);
            return 0.0;
        }
        if !rows || hit.instance_index >= ray_transmission_count() {
            rayQueryTerminate(&query);
            return 0.0;
        }
        // A coarse volume (a cell's axis-aligned canopy box, which on a slope holds air above the crowns) is
        // passed unless asked for (`volumes`), and then it counts its front faces only: a surface inside it is
        // not shadowed by it, a surface outside is by the face its ray enters through.
        let row = ray_row(hit);
        if row < arrayLength(&instances) && (instances[row].flags & RAY_INSTANCE_VOLUME) != 0u && (params.volumes == 0u || !hit.front_face) {
            continue;
        }
        let tint = ray_transmission.rows[hit.instance_index].rgb;
        throughput *= dot(tint, vec3<f32>(0.2126, 0.7152, 0.0722));
        if throughput <= 0.0 {
            rayQueryTerminate(&query);
            return 0.0;
        }
    }
    if rayQueryGetCommittedIntersection(&query).kind != RAY_QUERY_INTERSECTION_NONE { return 0.0; }
    return throughput;
}

@compute @workgroup_size(8, 8)
fn cs_sun_rays(@builtin(global_invocation_id) gid: vec3<u32>) {
    if gid.x >= params.size.x || gid.y >= params.size.y { return; }
    let px = vec2<i32>(gid.xy);
    let sun = sun_rows[0];
    let toward = sun.toward.xyz;
    let row_id = directional_light_row_id(sun);
    if gid.x == 0u && gid.y == 0u {
        let light_id = select(0x80000000u, (row_id - 1u) | 0x80000000u, row_id > 0u);
        dir_vis_lights[0] = select(0u, 1u, sun.toward.w != 0.0);
        dir_vis_lights[4] = select(0u, light_id, sun.toward.w != 0.0);
    }
    var penumbra = 0.0;
    if sun.radiance.w < 0.0 {
        penumbra = -1.0;
    } else if row_id > 0u && row_id - 1u < arrayLength(&lights) {
        let light = lights[row_id - 1u];
        penumbra = select(-1.0, max(light.inner_angle, 0.0), light_traces_shadows(light));
    }
    let depth_01 = textureLoad(gbuf_depth, px, 0);
    // No sun, no shadow, or no surface: nothing to trace.
    if sun.toward.w == 0.0 || penumbra < 0.0 || helio_is_sky(depth_01) {
        textureStore(sun_visibility_out, px, 0, vec4<f32>(1.0, toward));
        return;
    }
    let uv = (vec2<f32>(gid.xy) + 0.5) / vec2<f32>(params.size);
    let world_pos = helio_world_from_depth(cameras[0].view_proj_inv, uv, depth_01);
    var N = helio_gbuffer_normal(textureLoad(gbuf_normal, px, 0).xyz);
    // A surface lit from behind (two-sided foliage) is traced from its lit side.
    N = select(N, -N, dot(N, toward) < 0.0);
    let distance = length(world_pos - cameras[0].position_near.xyz);
    // Past the range the sun is not shadowed here (the maps' own end): no trace, and the terrain
    // and hills there cast nothing onto the near scene by length either (`far`).
    if params.range > 0.0 && distance >= params.range {
        textureStore(sun_visibility_out, px, 0, vec4<f32>(far_sun(world_pos), toward));
        return;
    }
    let far = select(SUN_RAY_FAR, params.range, params.range > 0.0);
    let offset = max(MIN_OFFSET, OFFSET_PIXELS * params.pixel_scale * distance);
    let origin = world_pos + N * offset;

    // The disk, as a frame about the sun's direction: radius `penumbra` at
    // unit distance (the tangent of its angular radius).
    let t1 = normalize(cross(toward, select(vec3<f32>(0.0, 1.0, 0.0), vec3<f32>(1.0, 0.0, 0.0), abs(toward.y) > 0.99)));
    let t2 = cross(toward, t1);
    let angle0 = sun_noise(vec2<f32>(gid.xy), params.frame, 0.0) * 6.28318530718;
    let jitter = sun_noise(vec2<f32>(gid.xy), params.frame, 1.0);
    var lit = 0.0;
    let n = max(params.samples, 1u);
    for (var i = 0u; i < n; i++) {
        // Equal-area spiral: the samples' radii cover the disk evenly.
        let r = sqrt((f32(i) + jitter) / f32(n));
        let a = angle0 + f32(i) * 2.39996323;
        let d = normalize(toward + (t1 * cos(a) + t2 * sin(a)) * (r * penumbra));
        // A point ray (footprint 0): cut-outs are tested at their finest
        // alpha against their cutoff, as the raster and Cycles do. The pixel's
        // footprint is integrated by the frames' jitter (the temporal filter),
        // as the disk is; a footprint from the receiver blurred the alpha on
        // slanted cards (grass, leaves) into a mip where thin blades let most
        // rays through.
        let seed = helio_pcg(gid.x ^ (gid.y * 0x9e3779b9u) ^ (params.frame * 0x85ebca6bu) ^ i);
        lit += sun_ray_clear(origin, d, 0.0, seed, far);
    }
    var visibility = lit / f32(n) * far_sun(world_pos);
    // The last fifth of the range fades to unshadowed: no new edge at the range.
    if params.range > 0.0 {
        visibility = mix(visibility, far_sun(world_pos), smoothstep(0.8 * params.range, params.range, distance));
    }
    if params.flags.x != 0u {
        let before = textureLoad(prior, min(vec2<u32>(gid.xy), textureDimensions(prior) - vec2<u32>(1u)), 0, 0);
        if dot(before.yzw, before.yzw) > 0.5 && dot(normalize(before.yzw), toward) > 0.99999 {
            visibility *= clamp(before.x, 0.0, 1.0);
        }
    }
    textureStore(sun_visibility_out, px, 0, vec4<f32>(visibility, toward));
}
