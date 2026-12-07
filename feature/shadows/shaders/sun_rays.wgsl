//!use helio_prelude
//!use frame_ray_transmission
//!use frame_ray_stream
//!use mesh_ray_rows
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
}

// The primary sun, as the lights publish it (`DIRECTIONAL_LIGHTS`; read as
// raw vec4s: toward (w 1), radiance (w: the penumbra tangent, negative
// without shadows), the disk).
struct SunRow { toward: vec4<f32>, radiance: vec4<f32>, disk: vec4<f32> }

@group(0) @binding(0) var<uniform> params: SunRayParams;
@group(0) @binding(1) var<storage, read> cameras: array<Camera, 2>;
@group(0) @binding(2) var gbuf_depth: texture_depth_2d;
@group(0) @binding(3) var gbuf_normal: texture_2d<f32>;
@group(0) @binding(4) var prior: texture_2d<f32>;
@group(0) @binding(5) var<storage, read> sun_rows: array<SunRow>;
@group(0) @binding(6) var acc_struct: acceleration_structure;
@group(0) @binding(7) var<storage, read> ray_transmission: RayTransmissionData;
@group(0) @binding(8) var sun_visibility_out: texture_storage_2d<rgba16float, write>;
// The meshes' ray rows and pools (`mesh_ray_surface`, helio-mesh-api), for the
// cut-out test (`cut_out_surface`); one-row stand-ins without the meshes.
@group(1) @binding(0) var<storage, read> instances: array<RayInstance>;
@group(1) @binding(1) var<storage, read> vertices: array<u32>;
@group(1) @binding(2) var<storage, read> indices: array<u32>;
@group(1) @binding(3) var<storage, read> proxy_vertices: array<f32>;
@group(1) @binding(4) var<storage, read> proxy_indices: array<u32>;
@group(1) @binding(5) var<storage, read> skinned_vertices: array<u32>;
// Group 2: the material rows and the texture table for the cut-outs' alpha
// (`helio_mats::vg_alpha`, spliced in before this file, from binding 1).

// A ray's rays leave a surface by this much along its normal (m): the
// least the depth buffer's own error allows, and a pixel's footprint at
// distance (the reconstruction is no finer).
const MIN_OFFSET: f32 = 0.0005;
const OFFSET_PIXELS: f32 = 0.25;
const SUN_RAY_FAR: f32 = 100000.0;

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
fn sun_ray_clear(origin: vec3<f32>, dir: vec3<f32>, width: f32, seed: u32) -> f32 {
    var query: ray_query;
    let rows = params.flags.y != 0u;
    // Rows whose BLAS opacity does not match them: every hit a candidate.
    let force = rows && (ray_transmission.header.x & RAY_TRANSMISSION_OPACITY_MATCHES) == 0u;
    var throughput = 1.0;
    var cut_outs = 0u;
    rayQueryInitialize(&query, acc_struct, RayDesc(
        select(0x04u, 0x02u, force),
        0x03u, 0.0, SUN_RAY_FAR, origin, dir));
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
    let depth_01 = textureLoad(gbuf_depth, px, 0);
    // No sun, no shadow, or no surface: nothing to trace.
    if sun.toward.w == 0.0 || sun.radiance.w < 0.0 || helio_is_sky(depth_01) {
        textureStore(sun_visibility_out, px, vec4<f32>(1.0, toward));
        return;
    }
    let uv = (vec2<f32>(gid.xy) + 0.5) / vec2<f32>(params.size);
    let world_pos = helio_world_from_depth(cameras[0].view_proj_inv, uv, depth_01);
    var N = helio_gbuffer_normal(textureLoad(gbuf_normal, px, 0).xyz);
    // A surface lit from behind (two-sided foliage) is traced from its lit side.
    N = select(N, -N, dot(N, toward) < 0.0);
    let distance = length(world_pos - cameras[0].position_near.xyz);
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
        let d = normalize(toward + (t1 * cos(a) + t2 * sin(a)) * (r * sun.radiance.w));
        // A point ray (footprint 0): cut-outs are tested at their finest
        // alpha against their cutoff, as the raster and Cycles do. The pixel's
        // footprint is integrated by the frames' jitter (the temporal filter),
        // as the disk is; a footprint from the receiver blurred the alpha on
        // slanted cards (grass, leaves) into a mip where thin blades let most
        // rays through.
        let seed = hash(gid.x ^ (gid.y * 0x9e3779b9u) ^ (params.frame * 0x85ebca6bu) ^ i);
        lit += sun_ray_clear(origin, d, 0.0, seed);
    }
    var visibility = lit / f32(n);
    if params.flags.x != 0u {
        let before = textureLoad(prior, min(vec2<u32>(gid.xy), textureDimensions(prior) - vec2<u32>(1u)), 0);
        if dot(before.yzw, before.yzw) > 0.5 && dot(normalize(before.yzw), toward) > 0.99999 {
            visibility *= clamp(before.x, 0.0, 1.0);
        }
    }
    textureStore(sun_visibility_out, px, vec4<f32>(visibility, toward));
}
