// The lights' direct pass (`helio-pass-light-direct`): direct light at the
// traced pixels from every local light and emitter, ReSTIR DI over the
// frame's light contract. Evaluates candidates, temporal and spatial targets,
// and pairwise weights inline inside its compute kernels through
// `//!use frame_light_evaluate` (`@group(1)`), leaving only occlusion ray
// streams (`direct_visibility`, `direct_spatial`) and 1 exact-emission "at"
// row per traced pixel (`direct_exact` via `light_samples::sample`) between
// stages.
//
//!use helio_prelude
//!use frame_hash
//!use frame_ray_stream
//!use frame_light_samples
//!use frame_light_evaluate
//!use frame_surface
//!use frame_bsdf
//!use frame_history
//!use frame_surface_stops
//!use frame_surface_seen
//!use frame_denoise_irradiance
//!use frame_reservoir
//!use direct_face_normal
//
// A frame, a traced texel `i` (receiver `x`, normal `n`, its G-buffer
// surface), in six dispatches across four stages with traces/exact resolve
// between them:
//
// 1a. `direct_tile_presample`: for each 8x8 traced-texel screen tile (16x16
//     screen pixels at default `block = 4`), builds conservative 3D world-space
//     AABB(s) (splitting into near/far depth buckets at `sqrt(min_z * max_z)`
//     across depth discontinuities) with no normal culling and presamples 32
//     light candidates per bucket (32 unsplit on warp 0, 32 + 32 when split
//     across warps 0 and 1) via `light_tree_choose_box` with exact tile PMFs
//     into `tile_samples`.
// 1b. `direct_candidates`: loads its tile's presampled set into shared memory,
//     draws `C` distinct candidates per traced pixel, evaluates them inline
//     (`light_evaluate_draw`), resamples into 1 kept candidate, finds the
//     previous reservoir through history, evaluates the previous light at `x`,
//     and writes visibility stream V1 (`direct_visibility`, 2 rays/texel).
// 2.  `direct_temporal` + `direct_spatial_rows`: evaluates temporal "at"
//     answers inline (`light_evaluate_at`), combines candidate + temporal by
//     pairwise MIS into `current[i]`; selects `k` spatial neighbours and
//     writes visibility stream V2 (`direct_spatial`, 2k rays/texel). The
//     temporal stage limits a reservoir that outshines its 8x8 group.
// 3.  `direct_combine`: evaluates spatial "at" answers inline, combines `own`
//     with its neighbours by pairwise MIS, keeps winning `(light, point, vis,
//     weight)`, and writes 1 "at" row per traced pixel into `direct_exact`
//     (resolved by `light_samples::sample` for exact textured emission).
// 4.  `direct_shade`: reads `direct_exact` and shades diffuse & specular signals.

const DIRECT_NONE: u32 = 0xffffffffu;
const DIRECT_MAX_NEIGHBOURS: u32 = 4u;
const DIRECT_FAR_REACH: f32 = 1e6;
const DIRECT_NO_HIT: f32 = 65504.0;
const DIRECT_TILE_SIDE: u32 = 8u;
const DIRECT_TILE_SAMPLES: u32 = 64u;
const DIRECT_TILE_STRIDE: u32 = 65u;

const DIRECT_HAS_PREVIOUS: u32 = 1u;
const DIRECT_REUSE: u32 = 2u;

struct DirectFrame {
    // Internal size, traced size.
    size: vec4<u32>,
    // Block side, frame number, flags, the view's coordinate space.
    info: vec4<u32>,
    // Candidates C, neighbours k, the M cap, the neighbours' radius (texels).
    reuse: vec4<f32>,
    // The view's forward axis; a pixel's width a metre of view depth.
    forward: vec4<f32>,
    eye: vec4<f32>,
    // The previous frame's eye in this frame's space; w > 0.5 when infinite
    // lights are handled separately (`LIGHT_QUERY_NO_DIRECT_INFINITE`).
    previous_eye: vec4<f32>,
}

// A reservoir a traced texel (36 bytes).
struct DirectReservoir {
    light: u32,
    point: u32,
    weight: f32,
    target_here: f32,
    m_lum: u32,
    rx: f32,
    ry: f32,
    rz: f32,
    normal: u32,
}

const DIRECT_SURFACE: u32 = 0x10000u;

// Bitmask of samplers whose lights normal surface rays meet (emissive meshes),
// and the blend band start matching `helio_frame_api::lighting::traced_specular`.
override DIRECT_SURFACE_MET: u32 = 0u;
override DIRECT_TRACED_SPECULAR_BLEND_FROM: f32 = 0.75;

@group(0) @binding(0) var<uniform> direct: DirectFrame;
@group(0) @binding(1) var<storage, read> cameras: array<Camera>;
@group(0) @binding(2) var gbuf_depth: texture_depth_2d;
@group(0) @binding(3) var gbuf_albedo: texture_2d<f32>;
@group(0) @binding(4) var gbuf_normal: texture_2d<f32>;
@group(0) @binding(5) var gbuf_orm: texture_2d<f32>;
@group(0) @binding(6) var gbuf_emissive: texture_2d<f32>;
@group(0) @binding(7) var gbuf_sss: texture_2d<f32>;
@group(0) @binding(8) var gbuf_extra: texture_2d<f32>;
@group(0) @binding(9) var history_pixels: texture_2d<f32>;
@group(0) @binding(10) var<storage, read_write> previous: array<DirectReservoir>;
@group(0) @binding(11) var<storage, read_write> current: array<DirectReservoir>;
// Two vec4 a texel:
// [2*i]:   written by `direct_temporal` as temporal `vis`, overwritten by
//          `direct_combine` with `(win_vis.xyz, win_weight)`.
// [2*i+1]: written by `direct_candidates` as `(distance, light_bits, point_bits, mean)`.
@group(0) @binding(12) var<storage, read_write> picks: array<vec4<f32>>;
// Three vec4 a texel:
// [3*i]:   `(prev_index, confidence, the face's packed normal, 0)`.
// [3*i+1]: `(canonical_radiance * vis, dir_bits)`.
// [3*i+2]: `(distance, 0, 0, 0)`.
@group(0) @binding(13) var<storage, read_write> texels: array<vec4<f32>>;
@group(0) @binding(14) var<storage, read_write> neighbours: array<u32>;
@group(0) @binding(15) var<storage, read_write> queries_exact: array<LightQuery>;
@group(0) @binding(16) var<storage, read> samples_exact: array<LightSample>;
@group(0) @binding(17) var<storage, read_write> rays_1: array<SceneRay>;
@group(0) @binding(18) var<storage, read_write> hits_1: array<SceneHit>;
@group(0) @binding(19) var<storage, read_write> rays_2: array<SceneRay>;
@group(0) @binding(20) var<storage, read_write> hits_2: array<SceneHit>;
@group(0) @binding(21) var diffuse0: texture_storage_2d<rgba16float, write>;
@group(0) @binding(22) var diffuse1: texture_storage_2d<rgba16float, write>;
@group(0) @binding(23) var specular0: texture_storage_2d<rgba16float, write>;
@group(0) @binding(24) var specular1: texture_storage_2d<rgba16float, write>;
// Screen-tile presampled light sets (`DIRECT_TILE_STRIDE` vec2<u32> per 16x16
// traced tile): `[base]` holds `(bitcast<u32>(z_split), has_surface)`,
// `[base + 1 + m]` holds `(light_id, bitcast<u32>(p_tile))` for `m in 0..64`.
@group(0) @binding(25) var<storage, read_write> tile_samples: array<vec2<u32>>;

var<workgroup> wg_z: array<vec2<f32>, 64>;
var<workgroup> wg_lo0: array<vec3<f32>, 64>;
var<workgroup> wg_hi0: array<vec3<f32>, 64>;
var<workgroup> wg_lo1: array<vec3<f32>, 64>;
var<workgroup> wg_hi1: array<vec3<f32>, 64>;
var<workgroup> wg_tile_light: array<u32, 64>;
var<workgroup> wg_tile_prob: array<f32, 64>;
// What each texel of a group reflects, and 1 where that is anything.
var<workgroup> wg_reflects: array<vec2<f32>, 64>;

// ── The frame ───────────────────────────────────────────────────────────────

fn internal_size() -> vec2<u32> {
    return direct.size.xy;
}

fn traced_size() -> vec2<u32> {
    return direct.size.zw;
}

fn side() -> u32 {
    return direct.info.x;
}

fn candidates() -> u32 {
    return u32(direct.reuse.x);
}

fn neighbour_count() -> u32 {
    return min(u32(direct.reuse.y), DIRECT_MAX_NEIGHBOURS);
}

fn reusing() -> bool {
    return (direct.info.z & DIRECT_REUSE) != 0u;
}

fn traced_pixel(b: vec2<u32>) -> vec2<u32> {
    return denoise_traced_pixel(b, direct.info.y, side(), internal_size());
}

fn position_at(q: vec2<i32>) -> vec4<f32> {
    let depth = textureLoad(gbuf_depth, q, 0);
    if helio_is_sky(depth) { return vec4<f32>(0.0); }
    let uv = (vec2<f32>(q) + 0.5) / vec2<f32>(internal_size());
    let h = cameras[0].view_proj_inv * vec4<f32>(helio_uv_to_ndc(uv), depth, 1.0);
    return vec4<f32>(h.xyz / h.w, 1.0);
}

fn footprint_at(x: vec3<f32>) -> f32 {
    return direct.forward.w * max(dot(x - direct.eye.xyz, direct.forward.xyz), 0.0);
}

fn block_width(x: vec3<f32>) -> f32 {
    return f32(side()) * footprint_at(x);
}

fn surface_at(q: vec2<i32>) -> SurfaceData {
    return gbuffer_surface_at(GBufferSurfaceTexels(
        textureLoad(gbuf_albedo, q, 0),
        textureLoad(gbuf_normal, q, 0),
        textureLoad(gbuf_orm, q, 0),
        textureLoad(gbuf_emissive, q, 0),
        textureLoad(gbuf_sss, q, 0),
        textureLoad(gbuf_extra, q, 0),
    ));
}

fn surface_stops_point(q: vec2<i32>) -> vec4<f32> {
    let o = position_at(q);
    if o.w == 0.0 { return vec4<f32>(0.0); }
    return vec4<f32>(o.xyz, footprint_at(o.xyz));
}

fn screen_pixel(x: vec3<f32>) -> vec2<i32> {
    let clip = cameras[0].view_proj * vec4<f32>(x, 1.0);
    let uv = helio_ndc_to_uv(clip.xy / clip.w);
    return clamp(vec2<i32>(floor(uv * vec2<f32>(internal_size()))), vec2<i32>(0), vec2<i32>(internal_size()) - 1);
}

fn same_surface(x: vec3<f32>, n: vec3<f32>, q: vec3<f32>, nq: vec3<f32>, footprint: f32, reach: f32) -> bool {
    return distance(x, q) <= reach && surface_stops_weight(x, n, q, nq, footprint) > 0.0;
}

fn block_reach(footprint: f32) -> f32 {
    return (1.41421356 * f32(side()) + 1.0) * footprint;
}

fn choice(i: u32, k: u32) -> f32 {
    return f32(frame_hash(frame_hash(i ^ (k * 0x85ebca6bu)) ^ direct.info.y * 0x27d4eb2fu) >> 8u) / 16777216.0;
}

fn choice_bits(i: u32, k: u32) -> u32 {
    return frame_hash(frame_hash(i ^ (k * 0x85ebca6bu)) ^ (direct.info.y * 0x27d4eb2fu + 0x9e3779b9u));
}

// ── Reservoirs ──────────────────────────────────────────────────────────────

struct Res {
    surface: bool,
    light: u32,
    point: u32,
    weight: f32,
    target_here: f32,
    m: f32,
    lum: f32,
    x: vec3<f32>,
    n: vec3<f32>,
}

fn res_unpack(r: DirectReservoir, eye: vec3<f32>) -> Res {
    var o: Res;
    o.surface = (r.normal & DIRECT_SURFACE) != 0u;
    o.light = r.light;
    o.point = r.point;
    o.weight = r.weight;
    o.target_here = r.target_here;
    o.m = reservoir_m_of(r.m_lum);
    o.lum = unpack2x16float(r.m_lum >> 16u).x;
    o.x = vec3<f32>(r.rx, r.ry, r.rz) + eye;
    o.n = reservoir_normal(r.normal);
    return o;
}

fn res_pack(r: Res, eye: vec3<f32>) -> DirectReservoir {
    let x = reservoir_from_eye(r.x, eye);
    let lum = pack2x16float(vec2<f32>(min(r.lum, 65504.0), 0.0)) & 0xffffu;
    let flags = select(0u, DIRECT_SURFACE, r.surface);
    return DirectReservoir(r.light, r.point, r.weight, r.target_here, reservoir_m_bits(r.m) | (lum << 16u),
                           x.x, x.y, x.z, reservoir_normal_word(r.n) | flags);
}

fn no_res() -> Res {
    var o: Res;
    o.surface = false;
    o.light = 0u;
    return o;
}

// ── Light and visibility ────────────────────────────────────────────────────

fn at_query(x: vec3<f32>, width: f32, n: vec3<f32>, any_side: bool, light: u32, point: u32) -> LightQuery {
    return light_query_at(x, width, n, any_side, light, point, direct.info.w);
}

fn no_query() -> LightQuery {
    return light_query_at(vec3<f32>(0.0), 0.0, vec3<f32>(0.0, 0.0, 1.0), false, 0u, 0u, 0u);
}

fn lit_from_behind(s: SurfaceData) -> bool {
    return (s.flags & SURFACE_FLAG_TWO_SIDED) != 0u;
}

fn reflected(p: BsdfPrepared, s: LightSample) -> vec3<f32> {
    if !light_sample_found(s) { return vec3<f32>(0.0); }
    return bsdf_eval_prepared(p, light_sample_dir(s)) * light_sample_radiance(s);
}

fn reflected_draw(p: BsdfPrepared, d: LightDraw) -> vec3<f32> {
    if !any(d.radiance > vec3<f32>(0.0)) { return vec3<f32>(0.0); }
    return bsdf_eval_prepared(p, d.dir) * d.radiance;
}

fn no_ray() -> SceneRay {
    return SceneRay(vec3<f32>(0.0), 0.0, vec3<f32>(0.0, 1.0, 0.0), 0u);
}

struct VisibilityRow {
    ray: SceneRay,
    ask: SceneHit,
}

// The face a ray leaves its surface by: its normal (`direct_face_normal`, not the
// normal its pixel is shaded with), and whether light arrives through it from behind.
struct Leaves {
    n: vec3<f32>,
    both_sides: bool,
}

fn visibility_row_parts(x: vec3<f32>, from_face: Leaves, width: f32, light: u32, dir: vec3<f32>, distance: f32) -> VisibilityRow {
    let off = scene_surface_offset(x, width);
    let face = select(from_face.n, -from_face.n, from_face.both_sides && dot(dir, from_face.n) < 0.0);
    let reach = select(max(distance - 2.0 * off, 1e-4), DIRECT_FAR_REACH, distance >= LIGHT_SAMPLE_FAR);
    let cone = scene_cone_in_space(scene_ray_cone(width, 0.0, RAY_MASK_SURFACES), direct.info.w);
    return VisibilityRow(SceneRay(x + face * off, reach, dir, cone), scene_occlusion_ask(light, SCENE_ORIGIN_SURFACE));
}

fn no_row() -> VisibilityRow {
    return VisibilityRow(no_ray(), SceneHit(0.0, 0u, 0u, 0u));
}

fn visibility_row_sample(x: vec3<f32>, from_face: Leaves, width: f32, s: LightSample) -> VisibilityRow {
    if light_sample_found(s) {
        return visibility_row_parts(x, from_face, width, light_sample_light(s), light_sample_dir(s), light_sample_distance(s));
    }
    return no_row();
}

fn visibility_row_draw(x: vec3<f32>, from_face: Leaves, width: f32, light: u32, d: LightDraw) -> VisibilityRow {
    if light != 0u && !d.unshadowed && any(d.radiance > vec3<f32>(0.0)) {
        return visibility_row_parts(x, from_face, width, light, d.dir, d.distance);
    }
    return no_row();
}

fn write_ray_1(row: u32, v: VisibilityRow) {
    rays_1[row] = v.ray;
    hits_1[row] = v.ask;
}

fn write_ray_2(row: u32, v: VisibilityRow) {
    rays_2[row] = v.ray;
    hits_2[row] = v.ask;
}

// What the ray toward draw `d`'s light lets through: everything for a light
// nothing shadows (no ray traced), nothing for a row with no sample.
fn seen(d: LightDraw, ray: SceneRay, hit: SceneHit) -> vec3<f32> {
    if d.unshadowed { return vec3<f32>(1.0); }
    if ray.t_max <= 0.0 { return vec3<f32>(0.0); }
    return scene_occlusion_through(hit);
}

struct Receiver {
    p: vec2<i32>,
    x: vec3<f32>,
    n: vec3<f32>,
    width: f32,
    found: bool,
}

fn receiver_of(b: vec2<u32>) -> Receiver {
    var r: Receiver;
    r.p = vec2<i32>(traced_pixel(b));
    let at = position_at(r.p);
    r.found = at.w > 0.0;
    r.x = at.xyz;
    r.n = helio_gbuffer_normal(textureLoad(gbuf_normal, r.p, 0).xyz);
    r.width = block_width(at.xyz);
    return r;
}

// The face traced pixel `i` lies on, which `direct_candidates` kept.
fn leaves(i: u32, both_sides: bool) -> Leaves {
    return Leaves(face_of(i), both_sides);
}

fn face_of(i: u32) -> vec3<f32> {
    return scene_unpack_unit(bitcast<u32>(texels[3u * i].z));
}

// Traced pixel `i`'s surface `s` at `x` seen from `eye`, its clear coat on its
// face: every stage weighs a light by the lobes the last one shades with.
fn prepared_of(i: u32, s: SurfaceData, x: vec3<f32>, eye: vec3<f32>) -> BsdfPrepared {
    return bsdf_prepare_on(s, normalize(eye - x), face_of(i));
}

fn prepared_as(i: u32, p: vec2<i32>, x: vec3<f32>, n: vec3<f32>, eye: vec3<f32>) -> BsdfPrepared {
    var s = surface_at(p);
    s.normal = n;
    return prepared_of(i, s, x, eye);
}

// ── 1a. Screen-tile conservative AABB & light-tree presampling ──────────────

@compute @workgroup_size(8, 8)
fn direct_tile_presample(
    @builtin(global_invocation_id) id: vec3<u32>,
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let traced = traced_size();
    let tiles_x = (traced.x + DIRECT_TILE_SIDE - 1u) / DIRECT_TILE_SIDE;
    let tile = wid.y * tiles_x + wid.x;
    let tid = lid.y * 8u + lid.x;

    var min_z = 3.0e38;
    var max_z = -1.0;
    var p = vec3<f32>(0.0);
    var z = -1.0;
    var valid = false;

    if all(id.xy < traced) {
        let a = position_at(vec2<i32>(traced_pixel(id.xy)));
        if a.w > 0.0 {
            p = a.xyz;
            valid = true;
            z = max(dot(p - direct.eye.xyz, direct.forward.xyz), 0.0);
            min_z = z;
            max_z = z;
        }
    }

    wg_z[tid] = vec2<f32>(min_z, max_z);
    workgroupBarrier();
    for (var s = 32u; s > 0u; s >>= 1u) {
        if tid < s {
            wg_z[tid] = vec2<f32>(
                min(wg_z[tid].x, wg_z[tid + s].x),
                max(wg_z[tid].y, wg_z[tid + s].y),
            );
        }
        workgroupBarrier();
    }

    let tile_min_z = wg_z[0].x;
    let tile_max_z = wg_z[0].y;
    let has_surface = tile_max_z >= 0.0;
    let do_split = has_surface && tile_min_z > 1e-4 && tile_max_z > 1.5 * tile_min_z;
    let z_split = select(-1.0, sqrt(tile_min_z * tile_max_z), do_split);

    let inf_pos = vec3<f32>(3.0e38);
    let inf_neg = vec3<f32>(-3.0e38);
    var lo0 = inf_pos; var hi0 = inf_neg;
    var lo1 = inf_pos; var hi1 = inf_neg;
    if valid {
        if !do_split || z <= z_split { lo0 = p; hi0 = p; }
        else { lo1 = p; hi1 = p; }
    }

    wg_lo0[tid] = lo0; wg_hi0[tid] = hi0;
    wg_lo1[tid] = lo1; wg_hi1[tid] = hi1;
    workgroupBarrier();
    for (var s = 32u; s > 0u; s >>= 1u) {
        if tid < s {
            wg_lo0[tid] = min(wg_lo0[tid], wg_lo0[tid + s]);
            wg_hi0[tid] = max(wg_hi0[tid], wg_hi0[tid + s]);
            wg_lo1[tid] = min(wg_lo1[tid], wg_lo1[tid + s]);
            wg_hi1[tid] = max(wg_hi1[tid], wg_hi1[tid + s]);
        }
        workgroupBarrier();
    }

    let out_base = tile * DIRECT_TILE_STRIDE;
    if tid == 0u {
        tile_samples[out_base] = vec2<u32>(bitcast<u32>(z_split), select(0u, 1u, has_surface));
    }

    let use_far = do_split && tid >= 32u;
    let active_lane = do_split || tid < 32u;
    let box_lo = select(wg_lo0[0], wg_lo1[0], use_far);
    let box_hi = select(wg_hi0[0], wg_hi1[0], use_far);
    if active_lane {
        var ch = light_tree_none();
        if has_surface && box_lo.x <= box_hi.x {
            var space_flags = direct.info.w & 0xffffu;
            if direct.previous_eye.w > 0.5 {
                space_flags |= LIGHT_QUERY_NO_DIRECT_INFINITE;
            }
            let seed = frame_hash(frame_hash(tile ^ (tid * 0x85ebca6bu)) ^ (direct.info.y * 0x27d4eb2fu + 0x517cc1b7u));
            ch = light_tree_choose_box(box_lo, box_hi, space_flags, seed);
        }
        tile_samples[out_base + 1u + tid] = vec2<u32>(ch.light, bitcast<u32>(ch.probability));
    }
}

// ── 1b. Candidates + Pick (fused) ───────────────────────────────────────────

@compute @workgroup_size(8, 8)
fn direct_candidates(
    @builtin(global_invocation_id) id: vec3<u32>,
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let traced = traced_size();
    let tiles_x = (traced.x + DIRECT_TILE_SIDE - 1u) / DIRECT_TILE_SIDE;
    let tile = wid.y * tiles_x + wid.x;
    let tid = lid.y * 8u + lid.x;
    let tile_base = tile * DIRECT_TILE_STRIDE;
    let tile_z_split = bitcast<f32>(tile_samples[tile_base].x);
    if tid < 32u || tile_z_split > 0.0 {
        let entry = tile_samples[tile_base + 1u + tid];
        wg_tile_light[tid] = entry.x;
        wg_tile_prob[tid] = bitcast<f32>(entry.y);
    }
    workgroupBarrier();

    if any(id.xy >= traced) { return; }
    let i = id.y * traced.x + id.x;
    let c = candidates();
    let here = receiver_of(id.xy);
    texels[3u * i] = vec4<f32>(bitcast<f32>(DIRECT_NONE), 1.0, 0.0, 0.0);
    picks[2u * i] = vec4<f32>(0.0);
    picks[2u * i + 1u] = vec4<f32>(0.0);
    let none = LightSample(vec3<f32>(0.0), 0.0, 0u, 0.0, 0u, 0u);
    if !here.found {
        write_ray_1(2u * i, no_row());
        write_ray_1(2u * i + 1u, no_row());
        return;
    }
    let surface = surface_at(here.p);
    let behind = lit_from_behind(surface);
    let from_face = Leaves(
        direct_face_normal(here.p, here.x, here.n, internal_size(), direct.eye.xyz, direct.forward.xyz, here.width),
        behind,
    );
    let prepared = bsdf_prepare_on(surface, normalize(direct.eye.xyz - here.x), from_face.n);
    let here_z = max(dot(here.x - direct.eye.xyz, direct.forward.xyz), 0.0);
    let bucket_base = select(0u, 32u, tile_z_split > 0.0 && here_z > tile_z_split);
    let start = choice_bits(i, 200u) & 31u;
    let stride = choice_bits(i, 201u) | 1u;
    var sum = 0.0;
    var kept = none;
    var kept_unshadowed = false;
    for (var k = 0u; k < c; k++) {
        let slot = bucket_base + ((start + k * stride) & 31u);
        let cand_light = wg_tile_light[slot];
        let cand_prob = wg_tile_prob[slot];
        if cand_light == 0u || !(cand_prob > 0.0) { continue; }
        let u = vec2<f32>(choice(i, 3u * k + 1u), choice(i, 3u * k + 2u));
        var q = light_query_point(here.x, here.width, here.n, behind, u, choice_bits(i, 3u * k), direct.info.w);
        if direct.previous_eye.w > 0.5 {
            q.space |= LIGHT_QUERY_NO_DIRECT_INFINITE;
        }
        let d = light_evaluate_draw(q, cand_light);
        let s = light_sample_of(cand_light, cand_prob, d.radiance, d.dir, d.distance, d.density, d.point);
        let w = bsdf_luminance(reflected(prepared, s));
        if !(w > 0.0) { continue; }
        sum += w;
        if choice(i, 64u + k) * sum < w {
            kept = s;
            kept_unshadowed = d.unshadowed;
        }
    }
    let mean = sum / f32(c);

    // The previous reservoir where the traced pixel was.
    var prev_index = DIRECT_NONE;
    var prev = no_res();
    if reusing() && (direct.info.z & DIRECT_HAS_PREVIOUS) != 0u {
        let p = vec2<u32>(here.p);
        let taps = history_taps(history_pixel(textureLoad(history_pixels, here.p, 0), p));
        var best = 0u;
        for (var k = 1u; k < 4u; k++) {
            if taps.weights[k] > taps.weights[best] { best = k; }
        }
        if taps.weights[best] > 0.0 {
            let q = clamp(history_tap(taps, best), vec2<i32>(0), vec2<i32>(internal_size()) - 1);
            let b = vec2<u32>(q) / side();
            if all(b < traced) {
                let j = b.y * traced.x + b.x;
                let r = res_unpack(previous[j], direct.previous_eye.xyz);
                let footprint = footprint_at(here.x);
                if r.surface && r.m > 0.0 && same_surface(here.x, here.n, r.x, r.n, footprint, block_reach(footprint))
                    && surface_stops_seen(here.p, screen_pixel(r.x), here.x, here.n, r.x, r.n) {
                    prev_index = j;
                    prev = r;
                }
            }
        }
    }
    texels[3u * i].x = bitcast<f32>(prev_index);
    texels[3u * i].z = bitcast<f32>(scene_pack_unit(from_face.n));
    picks[2u * i] = vec4<f32>(light_sample_radiance(kept), bitcast<f32>(kept.dir));
    picks[2u * i + 1u] = vec4<f32>(light_sample_distance(kept), bitcast<f32>(kept.light), bitcast<f32>(kept.point), mean);
    if kept_unshadowed {
        write_ray_1(2u * i, no_row());
    } else {
        write_ray_1(2u * i, visibility_row_sample(here.x, from_face, here.width, kept));
    }
    if prev.light != 0u {
        let a_px = light_evaluate_at(at_query(here.x, here.width, here.n, behind, prev.light, prev.point), prev.light, prev.point);
        write_ray_1(2u * i + 1u, visibility_row_draw(here.x, from_face, here.width, prev.light, a_px));
    } else {
        write_ray_1(2u * i + 1u, no_row());
    }
}

// ── 2. Temporal reuse, and the spatial rows ─────────────────────────────────

// Resamples traced pixel `b`'s candidate with its previous reservoir into
// `current`; returns the luminance the kept sample reflects.
fn resample_temporal(b: vec2<u32>) -> f32 {
    let i = b.y * traced_size().x + b.x;
    let here = receiver_of(b);
    let eye = direct.eye.xyz;
    texels[3u * i + 1u] = vec4<f32>(0.0);
    texels[3u * i + 2u] = vec4<f32>(DIRECT_NO_HIT, 0.0, 0.0, 0.0);
    if !here.found {
        picks[2u * i] = vec4<f32>(0.0);
        current[i] = res_pack(no_res(), eye);
        return 0.0;
    }
    let surface = surface_at(here.p);
    let behind = lit_from_behind(surface);
    let prepared = prepared_of(i, surface, here.x, eye);
    let pick1 = picks[2u * i + 1u];
    let kept_light = bitcast<u32>(pick1.y);
    let kept_point = bitcast<u32>(pick1.z);
    var out = no_res();
    out.surface = true;
    out.x = here.x;
    out.n = here.n;

    var a_fx = light_draw_none();
    if kept_light != 0u {
        a_fx = light_evaluate_at(at_query(here.x, here.width, here.n, behind, kept_light, kept_point), kept_light, kept_point);
    }
    let fx_live = kept_light != 0u && any(a_fx.radiance > vec3<f32>(0.0));
    let vis_f = seen(a_fx, rays_1[2u * i], hits_1[2u * i]);
    let unshadowed_f = bsdf_luminance(reflected_draw(prepared, a_fx));
    let w_f = select(0.0, pick1.w / unshadowed_f, unshadowed_f > 0.0 && fx_live);

    if !reusing() {
        out.light = select(0u, kept_light, fx_live && w_f > 0.0);
        out.point = kept_point;
        out.m = 1.0;
        out.weight = w_f;
        out.target_here = bsdf_luminance(reflected_draw(prepared, a_fx) * vis_f);
        out.lum = bsdf_luminance(a_fx.radiance);
        let dir_bits = scene_pack_unit(a_fx.dir);
        texels[3u * i + 1u] = vec4<f32>(a_fx.radiance * vis_f, bitcast<f32>(dir_bits));
        texels[3u * i + 2u] = vec4<f32>(a_fx.distance, 0.0, 0.0, 0.0);
        picks[2u * i] = vec4<f32>(vis_f, 0.0);
        current[i] = res_pack(out, eye);
        return out.weight * out.target_here;
    }

    let pc_f = bsdf_luminance(reflected_draw(prepared, a_fx) * vis_f);
    let mf = 1.0;
    let j = bitcast<u32>(texels[3u * i].x);
    var mp = 0.0;
    var confidence = 1.0;
    var prev = no_res();
    var a_px = light_draw_none();
    var vis_p = vec3<f32>(0.0);
    var pc_p = 0.0;
    var pp_p = 0.0;
    var pp_f = 0.0;
    if j != DIRECT_NONE {
        prev = res_unpack(previous[j], direct.previous_eye.xyz);
        let previous_view = prepared_as(i, here.p, prev.x, prev.n, direct.previous_eye.xyz);
        if prev.light != 0u {
            let a_pp = light_evaluate_at(at_query(prev.x, here.width, prev.n, behind, prev.light, prev.point), prev.light, prev.point);
            a_px = light_evaluate_at(at_query(here.x, here.width, here.n, behind, prev.light, prev.point), prev.light, prev.point);
            vis_p = seen(a_px, rays_1[2u * i + 1u], hits_1[2u * i + 1u]);
            let now = bsdf_luminance(a_pp.radiance);
            let most = max(now, prev.lum);
            confidence = select(min(now, prev.lum) / most, 1.0, most <= 0.0);
            pc_p = bsdf_luminance(reflected_draw(prepared, a_px) * vis_p);
            pp_p = bsdf_luminance(reflected_draw(previous_view, a_pp) * vis_p);
        }
        mp = min(prev.m, direct.reuse.z) * confidence;
        if fx_live {
            let a_fp = light_evaluate_at(at_query(prev.x, here.width, prev.n, behind, kept_light, kept_point), kept_light, kept_point);
            pp_f = bsdf_luminance(reflected_draw(previous_view, a_fp) * vis_f);
        }
    }
    texels[3u * i].y = confidence;
    let has_prev = mp > 0.0;
    let share = select(1.0, reservoir_pair_share(mf, mp, 1.0, mf + mp), has_prev);
    var comb = reservoir_combine();
    let m_f = select(1.0, reservoir_pairwise(mf, pc_f, mp, pp_f, share), has_prev);
    comb = reservoir_add(comb, 0u, m_f * pc_f * w_f, pc_f, mf, 0.0);
    if has_prev {
        let m_p = reservoir_pairwise(mp, pp_p, mf, pc_p, share);
        comb = reservoir_add(comb, 1u, m_p * pc_p * prev.weight, pc_p, mp, choice(i, 90u));
    }
    out.m = reservoir_m(comb, direct.reuse.z);
    out.weight = reservoir_weight(comb);
    out.target_here = comb.target_here;
    var a = a_fx;
    var win_light = kept_light;
    var win_point = kept_point;
    var vis = vis_f;
    if comb.chosen == 1u {
        a = a_px;
        win_light = prev.light;
        win_point = prev.point;
        vis = vis_p;
    }
    if out.weight > 0.0 && win_light != 0u && any(a.radiance > vec3<f32>(0.0)) {
        out.light = win_light;
        out.point = win_point;
        out.lum = bsdf_luminance(a.radiance);
        texels[3u * i + 1u] = vec4<f32>(a.radiance * vis, bitcast<f32>(scene_pack_unit(a.dir)));
        texels[3u * i + 2u] = vec4<f32>(a.distance, 0.0, 0.0, 0.0);
        picks[2u * i] = vec4<f32>(vis, 0.0);
    } else {
        picks[2u * i] = vec4<f32>(0.0);
    }
    current[i] = res_pack(out, eye);
    return out.weight * out.target_here;
}

// A reservoir that reflects far more than its group's lit texels do is a rare
// sample whose weight reuse then hands on for `M` frames and to every
// neighbour: a speck that boils. It is limited where history takes it, and
// keeps one sample's confidence, so the next frames replace it (the boiling
// filter of RTXDI). Limiting it only where it is shaded would leave the stored
// weight to come back each frame.
const DIRECT_BOIL_RATIO: f32 = 20.0;
const DIRECT_BOIL_LIT: f32 = 8.0;

@compute @workgroup_size(8, 8)
fn direct_temporal(
    @builtin(global_invocation_id) id: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let traced = traced_size();
    let tid = lid.y * 8u + lid.x;
    var reflects = 0.0;
    if all(id.xy < traced) {
        reflects = resample_temporal(id.xy);
    }
    wg_reflects[tid] = vec2<f32>(reflects, select(0.0, 1.0, reflects > 0.0));
    workgroupBarrier();
    for (var s = 32u; s > 0u; s >>= 1u) {
        if tid < s {
            wg_reflects[tid] += wg_reflects[tid + s];
        }
        workgroupBarrier();
    }
    // Nothing boils without reuse: each frame's sample is its own.
    let lit = wg_reflects[0].y;
    if !reusing() || !(reflects > 0.0) || lit < DIRECT_BOIL_LIT { return; }
    let most = DIRECT_BOIL_RATIO * wg_reflects[0].x / lit;
    if reflects > most {
        let i = id.y * traced.x + id.x;
        let eye = direct.eye.xyz;
        var kept = res_unpack(current[i], eye);
        kept.weight *= most / reflects;
        kept.m = min(kept.m, 1.0);
        current[i] = res_pack(kept, eye);
    }
}

fn neighbour_at(i: u32, b: vec2<u32>, k: u32) -> vec2<i32> {
    let n = f32(neighbour_count());
    let angle = (f32(k) + choice(i, 7u)) * (6.28318530718 / n);
    let radius = direct.reuse.w * sqrt((f32(k) + choice(i, k + 100u)) / n);
    return vec2<i32>(b) + vec2<i32>(round(vec2<f32>(cos(angle), sin(angle)) * max(radius, 1.0)));
}

fn stride_c() -> u32 {
    return 2u * max(neighbour_count(), 1u);
}

@compute @workgroup_size(8, 8)
fn direct_spatial_rows(@builtin(global_invocation_id) id: vec3<u32>) {
    let traced = traced_size();
    if any(id.xy >= traced) { return; }
    let i = id.y * traced.x + id.x;
    let base = i * stride_c();
    let eye = direct.eye.xyz;
    let own = res_unpack(current[i], eye);
    let here = receiver_of(id.xy);
    let behind = here.found && lit_from_behind(surface_at(here.p));
    let footprint = footprint_at(own.x);
    let reach = (direct.reuse.w * f32(side()) * 1.41421356 + 1.0) * footprint;
    for (var k = 0u; k < DIRECT_MAX_NEIGHBOURS; k++) {
        var found = DIRECT_NONE;
        if own.surface && reusing() && k < neighbour_count() {
            let q = neighbour_at(i, id.xy, k);
            if all(q >= vec2<i32>(0)) && all(q < vec2<i32>(traced)) && any(q != vec2<i32>(id.xy)) {
                let qi = u32(q.y) * traced.x + u32(q.x);
                let r = res_unpack(current[qi], eye);
                if r.surface && r.m > 0.0 && same_surface(own.x, own.n, r.x, r.n, footprint, reach)
                    && surface_stops_seen(here.p, vec2<i32>(traced_pixel(vec2<u32>(q))), own.x, own.n, r.x, r.n) {
                    found = qi;
                }
            }
        }
        neighbours[DIRECT_MAX_NEIGHBOURS * i + k] = found;
        if k < neighbour_count() {
            if found != DIRECT_NONE {
                let r = res_unpack(current[found], eye);
                let width = block_width(r.x);
                if r.light != 0u {
                    let a_c = light_evaluate_at(at_query(own.x, here.width, own.n, behind, r.light, r.point), r.light, r.point);
                    write_ray_2(base + 2u * k, visibility_row_draw(own.x, leaves(i, behind), here.width, r.light, a_c));
                } else {
                    write_ray_2(base + 2u * k, no_row());
                }
                if own.light != 0u {
                    let a_n = light_evaluate_at(at_query(r.x, width, r.n, behind, own.light, own.point), own.light, own.point);
                    write_ray_2(base + 2u * k + 1u, visibility_row_draw(r.x, leaves(found, behind), width, own.light, a_n));
                } else {
                    write_ray_2(base + 2u * k + 1u, no_row());
                }
            } else {
                write_ray_2(base + 2u * k, no_row());
                write_ray_2(base + 2u * k + 1u, no_row());
            }
        }
    }
    if neighbour_count() == 0u {
        write_ray_2(base, no_row());
        write_ray_2(base + 1u, no_row());
    }
}

// ── 3. Spatial combine + 1 exact-emission "at" query per traced pixel ───────

@compute @workgroup_size(8, 8)
fn direct_combine(@builtin(global_invocation_id) id: vec3<u32>) {
    let traced = traced_size();
    if any(id.xy >= traced) { return; }
    let i = id.y * traced.x + id.x;
    let eye = direct.eye.xyz;
    let own = res_unpack(current[i], eye);
    if !own.surface {
        picks[2u * i] = vec4<f32>(0.0);
        queries_exact[i] = no_query();
        return;
    }
    let here = receiver_of(id.xy);
    let surface = surface_at(here.p);
    let behind = lit_from_behind(surface);
    let prepared = prepared_of(i, surface, own.x, eye);
    let base = i * stride_c();

    var count = 0u;
    var total = own.m;
    if reusing() {
        for (var k = 0u; k < neighbour_count(); k++) {
            let q = neighbours[DIRECT_MAX_NEIGHBOURS * i + k];
            if q != DIRECT_NONE {
                count += 1u;
                total += res_unpack(current[q], eye).m;
            }
        }
    }
    let others = f32(count);
    var win_light = own.light;
    var win_point = own.point;
    var win_vis = picks[2u * i].xyz;
    var weight = own.weight;

    if count > 0u {
        var own_m = 0.0;
        for (var k = 0u; k < neighbour_count(); k++) {
            let q = neighbours[DIRECT_MAX_NEIGHBOURS * i + k];
            if q == DIRECT_NONE { continue; }
            let r = res_unpack(current[q], eye);
            let qp = vec2<i32>(traced_pixel(vec2<u32>(q % traced.x, q / traced.x)));
            let theirs = prepared_of(q, surface_at(qp), r.x, eye);
            let row = base + 2u * k + 1u;
            var pj = 0.0;
            if own.light != 0u {
                let a_n = light_evaluate_at(at_query(r.x, block_width(r.x), r.n, behind, own.light, own.point), own.light, own.point);
                pj = bsdf_luminance(reflected_draw(theirs, a_n) * seen(a_n, rays_2[row], hits_2[row]));
            }
            let share = reservoir_pair_share(own.m, r.m, others, total);
            own_m += reservoir_pairwise(own.m / others, own.target_here, r.m, pj, share);
        }
        var comb = reservoir_combine();
        comb = reservoir_add(comb, 0u, own_m * own.target_here * own.weight, own.target_here, own.m, 0.0);
        for (var k = 0u; k < neighbour_count(); k++) {
            let q = neighbours[DIRECT_MAX_NEIGHBOURS * i + k];
            if q == DIRECT_NONE { continue; }
            let r = res_unpack(current[q], eye);
            let row = base + 2u * k;
            var a = light_draw_none();
            if r.light != 0u {
                a = light_evaluate_at(at_query(own.x, here.width, own.n, behind, r.light, r.point), r.light, r.point);
            }
            let vis = seen(a, rays_2[row], hits_2[row]);
            let pc = bsdf_luminance(reflected_draw(prepared, a) * vis);
            let share = reservoir_pair_share(own.m, r.m, others, total);
            let m = reservoir_pairwise(r.m, r.target_here, own.m / others, pc, share);
            let before = comb.chosen;
            comb = reservoir_add(comb, k + 1u, m * pc * r.weight, pc, r.m, choice(i, 120u + k));
            if comb.chosen != before {
                win_light = r.light;
                win_point = r.point;
                win_vis = vis;
            }
        }
        weight = reservoir_weight(comb);
    }

    picks[2u * i] = vec4<f32>(win_vis, weight);
    if win_light != 0u && weight > 0.0 && any(win_vis > vec3<f32>(0.0)) {
        queries_exact[i] = at_query(own.x, here.width, own.n, behind, win_light, win_point);
    } else {
        queries_exact[i] = no_query();
    }
}

// ── 4. Final shading from the exact-emission sample ─────────────────────────

@compute @workgroup_size(8, 8)
fn direct_shade(@builtin(global_invocation_id) id: vec3<u32>) {
    let traced = traced_size();
    if any(id.xy >= traced) { return; }
    let i = id.y * traced.x + id.x;
    let b = vec2<i32>(id.xy);
    let eye = direct.eye.xyz;
    let own = res_unpack(current[i], eye);
    let confidence = texels[3u * i].y;
    var d0 = vec4<f32>(0.0, 0.0, 0.0, DIRECT_NO_HIT);
    var d1 = vec4<f32>(0.0, 0.0, 0.0, confidence);
    // Unlit/shadowed surfaces write hit distance 0.0 so `radiance.wgsl` falls
    // back to surface motion instead of sky-distance virtual-point reprojection.
    var s0 = vec4<f32>(0.0, 0.0, 0.0, 0.0);
    var s1 = vec4<f32>(0.0, 0.0, 0.0, confidence);
    if !own.surface {
        textureStore(diffuse0, b, d0);
        textureStore(diffuse1, b, d1);
        textureStore(specular0, b, vec4<f32>(0.0, 0.0, 0.0, -1.0));
        textureStore(specular1, b, s1);
        return;
    }
    let here = receiver_of(id.xy);
    let prepared = prepared_of(i, surface_at(here.p), own.x, eye);
    let win = picks[2u * i];
    let win_vis = win.xyz;
    let weight = win.w;
    let exact = samples_exact[i];
    let light = light_sample_radiance(exact) * win_vis;
    if weight > 0.0 && light_sample_found(exact) && any(light > vec3<f32>(0.0)) {
        let wi = light_sample_dir(exact);
        let distance = light_sample_distance(exact);
        let cos_i = dot(own.n, wi);
        let s = prepared.s;
        let e = light * weight * bsdf_body_light(prepared, wi);
        if any(e > vec3<f32>(0.0)) {
            var input = DenoiseIrradianceInput(vec4<f32>(0.0), vec4<f32>(0.0));
            // Light through a leaf counts as arriving in front of it, mirrored:
            // the signal's direction is what a turned neighbour takes more
            // or less of it by.
            input = denoise_irradiance_add(input, e, wi + own.n * max(-2.0 * cos_i, 0.0));
            // `irradiance.wgsl` uses `d0.w` as the record's surface validity
            // radius (not light distance); capping to `here.width` preserves
            // sharp 1/r^2 light pools and spot cones while the denoiser's
            // `1.5 * side` floor keeps `block = 4` neighbors active.
            d0 = vec4<f32>(input.signal0.xyz, min(distance, here.width));
            d1 = vec4<f32>(input.signal1.xyz, confidence);
        }
        let albedo = bsdf_specular_albedo_of(prepared);
        var base_share = 1.0;
        if direct.eye.w > 0.0 && light_sample_met(exact, DIRECT_SURFACE_MET) {
            // The traced reflections show the light in the base's lobe; its
            // layers have none.
            base_share = smoothstep(
                direct.eye.w * DIRECT_TRACED_SPECULAR_BLEND_FROM,
                direct.eye.w,
                s.roughness,
            );
        }
        let spec = (bsdf_specular_base(prepared, wi) * base_share + bsdf_layers(prepared, wi)) * light * weight;
        let demodulated = select(vec3<f32>(0.0), spec / max(albedo, vec3<f32>(1e-4)), any(albedo > vec3<f32>(0.0)));
        s0 = vec4<f32>(demodulated, min(distance, DIRECT_NO_HIT));
        s1 = vec4<f32>(wi, confidence);
    }
    textureStore(diffuse0, b, d0);
    textureStore(diffuse1, b, d1);
    textureStore(specular0, b, s0);
    textureStore(specular1, b, s1);
}
