// The lights' direct pass (`helio-pass-light-direct`): direct light at the
// traced pixels from every local light and emitter, ReSTIR DI over the
// frame's light contract. Frame contracts only: the G-buffer, the frame's
// light samples ("at" queries for a kept point on a light), occlusion
// streams, the frame's history, its resampling (`frame_reservoir`) and BSDF.
//
//!use helio_prelude
//!use frame_hash
//!use frame_ray_stream
//!use frame_light_samples
//!use frame_surface
//!use frame_bsdf
//!use frame_history
//!use frame_surface_stops
//!use frame_surface_seen
//!use frame_denoise_irradiance
//!use frame_reservoir
//
// A frame, a traced texel `i` (receiver `x`, normal `n`, its G-buffer
// surface), in five dispatches with the frame's answers between them:
//
// 1. `direct_candidates`: light batch A, `C` drawing queries at `x`, and two
//    "at" rows for the previous reservoir's sample (found through the
//    frame's history): at `x` and at its own receiver `x_p`.
// 2. `direct_pick`: resampled importance sampling over the `C` draws (target
//    `lum(bsdf * radiance)`: the unshadowed light the surface reflects); the
//    visibility stream V1 (to the kept candidate, to the previous sample from
//    `x`); light batch B, the kept candidate "at" `x` (its target in the
//    light's own measure, which `W` is taken in) and at `x_p`.
// 3. `direct_temporal`: the candidate (zeroed where V1 stopped it) and the
//    previous reservoir (its M scaled by the confidence: its light at its
//    own receiver now against what it kept, its visibility now) combined by
//    the frame's pairwise MIS; kept as next frame's reservoir.
//    `direct_spatial_rows`: `k` neighbours by the surface stops; light batch
//    C, each neighbour's sample at `x` and this texel's at the neighbour's
//    receiver.
// 4. `direct_spatial_rays`: the visibility stream V2 of those `2k` points.
// 5. `direct_shade`: pairwise MIS over the texel's reservoir and its
//    neighbours', every target with the visibility V2 traced (unbiased: a
//    neighbour's reservoir only holds samples its receiver sees, so a weight
//    that took its target without visibility would give it a share of
//    samples it cannot produce), the two signals.
//
// Targets: `p(y) = lum(bsdf(x, wo, wi) * a(y) * V)`, `a` the "at" answer
// (the radiance a unit of the light's own measure sends `x`), so every `W`
// is in the light's own measure and reuse needs no Jacobian. A domain's
// target at a receiver other than this frame's G-buffer pixel (the previous
// reservoir's) is evaluated with this pixel's surface at that receiver's
// point, normal and view: the MIS weights only need one function per domain,
// used alike for every sample, to sum to one.

const DIRECT_NONE: u32 = 0xffffffffu;
const DIRECT_MAX_NEIGHBOURS: u32 = 4u;
// How far a ray to a directional light reaches (metres).
const DIRECT_FAR_REACH: f32 = 1e6;
// A signal's hit distance for no light: the largest a half holds.
const DIRECT_NO_HIT: f32 = 65504.0;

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
    // The previous frame's eye in this frame's space.
    previous_eye: vec4<f32>,
}

// A reservoir a traced texel (36 bytes): its sample (a light and its point
// in the light's own coordinates), W in the light's own measure, the target
// W was taken against, M (16ths, low half) and the luminance of the light at
// its receiver (half, high half: the confidence's comparison), the receiver
// from the eye at the frame's precision, its normal (8:8, low half; bit 16:
// a surface was here).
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
// Two a texel: the kept candidate's draw (radiance over its probability,
// direction) and (distance, light, point, the resampling weights' mean).
@group(0) @binding(12) var<storage, read_write> picks: array<vec4<f32>>;
// Three a texel: (the previous reservoir's index, the confidence, 0, 0),
// (the canonical sample's light at `x` through its visibility, direction),
// (its distance, 0, 0, 0).
@group(0) @binding(13) var<storage, read_write> texels: array<vec4<f32>>;
// DIRECT_MAX_NEIGHBOURS a texel: the neighbours' texels (DIRECT_NONE).
@group(0) @binding(14) var<storage, read_write> neighbours: array<u32>;
@group(0) @binding(15) var<storage, read_write> queries_a: array<LightQuery>;
@group(0) @binding(16) var<storage, read> samples_a: array<LightSample>;
@group(0) @binding(17) var<storage, read_write> queries_b: array<LightQuery>;
@group(0) @binding(18) var<storage, read> samples_b: array<LightSample>;
@group(0) @binding(19) var<storage, read_write> queries_c: array<LightQuery>;
@group(0) @binding(20) var<storage, read> samples_c: array<LightSample>;
@group(0) @binding(21) var<storage, read_write> rays_1: array<SceneRay>;
@group(0) @binding(22) var<storage, read_write> hits_1: array<SceneHit>;
@group(0) @binding(23) var<storage, read_write> rays_2: array<SceneRay>;
@group(0) @binding(24) var<storage, read_write> hits_2: array<SceneHit>;
@group(0) @binding(25) var diffuse0: texture_storage_2d<rgba16float, write>;
@group(0) @binding(26) var diffuse1: texture_storage_2d<rgba16float, write>;
@group(0) @binding(27) var specular0: texture_storage_2d<rgba16float, write>;
@group(0) @binding(28) var specular1: texture_storage_2d<rgba16float, write>;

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

// The frame point at pixel `q` and whether it holds a surface.
fn position_at(q: vec2<i32>) -> vec4<f32> {
    let depth = textureLoad(gbuf_depth, q, 0);
    if helio_is_sky(depth) { return vec4<f32>(0.0); }
    let uv = (vec2<f32>(q) + 0.5) / vec2<f32>(internal_size());
    let h = cameras[0].view_proj_inv * vec4<f32>(helio_uv_to_ndc(uv), depth, 1.0);
    return vec4<f32>(h.xyz / h.w, 1.0);
}

// A pixel's width at frame point `x`.
fn footprint_at(x: vec3<f32>) -> f32 {
    return direct.forward.w * max(dot(x - direct.eye.xyz, direct.forward.xyz), 0.0);
}

// The width a traced sample at `x` stands for.
fn block_width(x: vec3<f32>) -> f32 {
    return f32(side()) * footprint_at(x);
}

// The surface the G-buffer holds at pixel `q`.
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

// The surface stops' depth reader (`frame_surface_seen`).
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

// How far a previous receiver may be from this one and be its place: a
// block's diagonal and a pixel.
fn block_reach(footprint: f32) -> f32 {
    return (1.41421356 * f32(side()) + 1.0) * footprint;
}

// A random number in [0, 1) for texel `i`'s choice `k` this frame.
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
    // The receiver in frame space, its normal.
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

// The query asking light `light` at its point `point` for receiver `x`
// (normal `n`, footprint `width`); light 0: a row nothing answers.
fn at_query(x: vec3<f32>, width: f32, n: vec3<f32>, any_side: bool, light: u32, point: u32) -> LightQuery {
    return light_query_at(x, width, n, any_side, light, point, direct.info.w);
}

fn no_query() -> LightQuery {
    return light_query_at(vec3<f32>(0.0), 0.0, vec3<f32>(0.0, 0.0, 1.0), false, 0u, 0u, 0u);
}

fn lit_from_behind(s: SurfaceData) -> bool {
    return (s.flags & SURFACE_FLAG_TWO_SIDED) != 0u;
}

// The light `s` sends the surface prepared as `p` (`bsdf_eval` times the
// sample's radiance; 0 for no sample).
fn reflected(p: BsdfPrepared, s: LightSample) -> vec3<f32> {
    if !light_sample_found(s) { return vec3<f32>(0.0); }
    return bsdf_eval_prepared(p, light_sample_dir(s)) * light_sample_radiance(s);
}

// The occlusion ray from `x` (normal `n`, footprint `width`) to sample `s`,
// and its question (the light it is toward, from a G-buffer surface).
fn visibility_ray(x: vec3<f32>, n: vec3<f32>, width: f32, s: LightSample) -> SceneRay {
    let off = scene_surface_offset(x, width);
    let dir = light_sample_dir(s);
    let face = select(n, -n, dot(dir, n) < 0.0);
    let distance = light_sample_distance(s);
    let reach = select(max(distance - 2.0 * off, 1e-4), DIRECT_FAR_REACH, distance >= LIGHT_SAMPLE_FAR);
    let cone = scene_cone_in_space(scene_ray_cone(width, 0.0, RAY_MASK_ALL), direct.info.w);
    return SceneRay(x + face * off, reach, dir, cone);
}

fn no_ray() -> SceneRay {
    return SceneRay(vec3<f32>(0.0), 0.0, vec3<f32>(0.0, 1.0, 0.0), 0u);
}

// An occlusion row: the ray from `x` to sample `s` and its question (none
// where there is no sample).
struct VisibilityRow {
    ray: SceneRay,
    ask: SceneHit,
}

fn visibility_row(x: vec3<f32>, n: vec3<f32>, width: f32, s: LightSample) -> VisibilityRow {
    if light_sample_found(s) {
        return VisibilityRow(visibility_ray(x, n, width, s), scene_occlusion_ask(light_sample_light(s), SCENE_ORIGIN_SURFACE));
    }
    return VisibilityRow(no_ray(), SceneHit(0.0, 0u, 0u, 0u));
}

fn write_ray_1(row: u32, v: VisibilityRow) {
    rays_1[row] = v.ray;
    hits_1[row] = v.ask;
}

fn write_ray_2(row: u32, v: VisibilityRow) {
    rays_2[row] = v.ray;
    hits_2[row] = v.ask;
}

// What an occlusion row lets through (none where no ray was sent).
fn through(ray: SceneRay, hit: SceneHit) -> vec3<f32> {
    if ray.t_max <= 0.0 { return vec3<f32>(0.0); }
    return scene_occlusion_through(hit);
}

// The receiver at traced texel `b`: its pixel, frame point (w 0: none).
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

fn prepared_at(p: vec2<i32>, x: vec3<f32>, eye: vec3<f32>) -> BsdfPrepared {
    return bsdf_prepare(surface_at(p), normalize(eye - x));
}

// This pixel's surface at another receiver of the same place (its point,
// normal and view): the previous reservoir's target function.
fn prepared_as(p: vec2<i32>, x: vec3<f32>, n: vec3<f32>, eye: vec3<f32>) -> BsdfPrepared {
    var s = surface_at(p);
    s.normal = n;
    return bsdf_prepare(s, normalize(eye - x));
}

// ── 1. Candidates ───────────────────────────────────────────────────────────

fn stride_a() -> u32 {
    return candidates() + 2u;
}

@compute @workgroup_size(8, 8)
fn direct_candidates(@builtin(global_invocation_id) id: vec3<u32>) {
    let traced = traced_size();
    if any(id.xy >= traced) { return; }
    let i = id.y * traced.x + id.x;
    let base = i * stride_a();
    let c = candidates();
    let here = receiver_of(id.xy);
    texels[3u * i] = vec4<f32>(bitcast<f32>(DIRECT_NONE), 1.0, 0.0, 0.0);
    if !here.found {
        for (var k = 0u; k < c + 2u; k++) { queries_a[base + k] = no_query(); }
        return;
    }
    let behind = lit_from_behind(surface_at(here.p));
    for (var k = 0u; k < c; k++) {
        let u = vec2<f32>(choice(i, 3u * k + 1u), choice(i, 3u * k + 2u));
        queries_a[base + k] = light_query_point(here.x, here.width, here.n, behind, u, choice_bits(i, 3u * k), direct.info.w);
    }
    // The previous reservoir where the traced pixel was: the previous block
    // its footprint held most of, the same surface seen from here.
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
    if prev.light != 0u {
        queries_a[base + c] = at_query(here.x, here.width, here.n, behind, prev.light, prev.point);
        queries_a[base + c + 1u] = at_query(prev.x, here.width, prev.n, behind, prev.light, prev.point);
    } else {
        queries_a[base + c] = no_query();
        queries_a[base + c + 1u] = no_query();
    }
}

// ── 2. The pick ─────────────────────────────────────────────────────────────

@compute @workgroup_size(8, 8)
fn direct_pick(@builtin(global_invocation_id) id: vec3<u32>) {
    let traced = traced_size();
    if any(id.xy >= traced) { return; }
    let i = id.y * traced.x + id.x;
    let here = receiver_of(id.xy);
    let base = i * stride_a();
    let c = candidates();
    picks[2u * i] = vec4<f32>(0.0);
    picks[2u * i + 1u] = vec4<f32>(0.0);
    let none = LightSample(vec3<f32>(0.0), 0.0, 0u, 0.0, 0u, 0u);
    if !here.found {
        queries_b[2u * i] = no_query();
        queries_b[2u * i + 1u] = no_query();
        write_ray_1(2u * i, visibility_row(here.x, here.n, 0.0, none));
        write_ray_1(2u * i + 1u, visibility_row(here.x, here.n, 0.0, none));
        return;
    }
    let surface = surface_at(here.p);
    let prepared = bsdf_prepare(surface, normalize(direct.eye.xyz - here.x));
    // Resampled importance sampling over the draws: a draw's weight is its
    // target over its density, `lum(bsdf * radiance)` with the draw's
    // radiance already over the whole choice's probability.
    var sum = 0.0;
    var kept = none;
    for (var k = 0u; k < c; k++) {
        let s = samples_a[base + k];
        let w = bsdf_luminance(reflected(prepared, s));
        if !(w > 0.0) { continue; }
        sum += w;
        if choice(i, 64u + k) * sum < w { kept = s; }
    }
    let mean = sum / f32(c);
    picks[2u * i] = vec4<f32>(light_sample_radiance(kept), bitcast<f32>(kept.dir));
    picks[2u * i + 1u] = vec4<f32>(light_sample_distance(kept), bitcast<f32>(kept.light), bitcast<f32>(kept.point), mean);
    write_ray_1(2u * i, visibility_row(here.x, here.n, here.width, kept));
    write_ray_1(2u * i + 1u, visibility_row(here.x, here.n, here.width, samples_a[base + c]));
    let behind = lit_from_behind(surface);
    if light_sample_found(kept) && reusing() {
        queries_b[2u * i] = at_query(here.x, here.width, here.n, behind, kept.light, kept.point);
        let j = bitcast<u32>(texels[3u * i].x);
        if j != DIRECT_NONE {
            let r = res_unpack(previous[j], direct.previous_eye.xyz);
            queries_b[2u * i + 1u] = at_query(r.x, here.width, r.n, behind, kept.light, kept.point);
        } else {
            queries_b[2u * i + 1u] = no_query();
        }
    } else {
        queries_b[2u * i] = no_query();
        queries_b[2u * i + 1u] = no_query();
    }
}

// ── 3. Temporal reuse, and the spatial rows ─────────────────────────────────

@compute @workgroup_size(8, 8)
fn direct_temporal(@builtin(global_invocation_id) id: vec3<u32>) {
    let traced = traced_size();
    if any(id.xy >= traced) { return; }
    let i = id.y * traced.x + id.x;
    let here = receiver_of(id.xy);
    let eye = direct.eye.xyz;
    texels[3u * i + 1u] = vec4<f32>(0.0);
    texels[3u * i + 2u] = vec4<f32>(DIRECT_NO_HIT, 0.0, 0.0, 0.0);
    if !here.found {
        current[i] = res_pack(no_res(), eye);
        return;
    }
    let prepared = prepared_at(here.p, here.x, eye);
    let pick0 = picks[2u * i];
    let pick1 = picks[2u * i + 1u];
    let kept_light = bitcast<u32>(pick1.y);
    let vis_f = through(rays_1[2u * i], hits_1[2u * i]);
    var out = no_res();
    out.surface = true;
    out.x = here.x;
    out.n = here.n;
    if !reusing() {
        // This frame's resampled candidate alone, from its draw: its
        // estimate `bsdf a V W` is `bsdf r V mean / lum(bsdf r)`.
        let r = pick0.xyz;
        let dir = scene_unpack_unit(bitcast<u32>(pick0.w));
        let p = bsdf_luminance(bsdf_eval_prepared(prepared, dir) * r);
        out.light = kept_light;
        out.m = 1.0;
        out.weight = select(0.0, pick1.w / p, p > 0.0 && kept_light != 0u);
        texels[3u * i + 1u] = vec4<f32>(r * vis_f, pick0.w);
        texels[3u * i + 2u] = vec4<f32>(pick1.x, 0.0, 0.0, 0.0);
        current[i] = res_pack(out, eye);
        return;
    }
    // This frame's candidate: M 1, W in the light's own measure from its
    // target there, zeroed where its ray was stopped (visibility before
    // reuse).
    let a_fx = samples_b[2u * i];
    let a_fp = samples_b[2u * i + 1u];
    let unshadowed_f = bsdf_luminance(reflected(prepared, a_fx));
    let w_f = select(0.0, pick1.w / unshadowed_f, unshadowed_f > 0.0 && kept_light != 0u && light_sample_found(a_fx));
    let pc_f = bsdf_luminance(reflected(prepared, a_fx) * vis_f);
    let mf = 1.0;
    // The previous reservoir, its worth scaled by the confidence.
    let j = bitcast<u32>(texels[3u * i].x);
    var mp = 0.0;
    var confidence = 1.0;
    var prev = no_res();
    let base = i * stride_a();
    let c = candidates();
    let a_px = samples_a[base + c];
    let a_pp = samples_a[base + c + 1u];
    let vis_p = through(rays_1[2u * i + 1u], hits_1[2u * i + 1u]);
    var pc_p = 0.0;
    var pp_p = 0.0;
    var pp_f = 0.0;
    if j != DIRECT_NONE {
        prev = res_unpack(previous[j], direct.previous_eye.xyz);
        let previous_view = prepared_as(here.p, prev.x, prev.n, direct.previous_eye.xyz);
        if prev.light != 0u {
            // The light at the sample's own receiver now against what it
            // kept (the same row at the same receiver: unchanged light reads
            // the same value; a light gone answers nothing), and whether the
            // receiver still sees it.
            let now = bsdf_luminance(light_sample_radiance(a_pp));
            let most = max(now, prev.lum);
            confidence = select(min(now, prev.lum) / most, 1.0, most <= 0.0);
            if bsdf_luminance(vis_p) <= 0.0 { confidence = 0.0; }
            pc_p = bsdf_luminance(reflected(prepared, a_px) * vis_p);
            pp_p = bsdf_luminance(reflected(previous_view, a_pp) * vis_p);
        }
        mp = min(prev.m, direct.reuse.z) * confidence;
        pp_f = bsdf_luminance(reflected(previous_view, a_fp) * vis_f);
    }
    texels[3u * i].y = confidence;
    // The frame's combine over the two domains (pairwise MIS with one other
    // domain: the balance heuristic over both receivers' targets).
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
    var vis = vis_f;
    if comb.chosen == 1u {
        a = a_px;
        vis = vis_p;
    }
    if out.weight > 0.0 {
        out.light = a.light;
        out.point = a.point;
        out.lum = bsdf_luminance(light_sample_radiance(a));
        texels[3u * i + 1u] = vec4<f32>(light_sample_radiance(a) * vis, bitcast<f32>(a.dir));
        texels[3u * i + 2u] = vec4<f32>(light_sample_distance(a), 0.0, 0.0, 0.0);
    }
    current[i] = res_pack(out, eye);
}

// Texel `i`'s spatial neighbour `k` this frame: points of a disc of
// `direct.reuse.w` texels, turned each frame.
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
                queries_c[base + 2u * k] = at_query(own.x, here.width, own.n, behind, r.light, r.point);
                queries_c[base + 2u * k + 1u] = at_query(r.x, width, r.n, behind, own.light, own.point);
            } else {
                queries_c[base + 2u * k] = no_query();
                queries_c[base + 2u * k + 1u] = no_query();
            }
        }
    }
    if neighbour_count() == 0u {
        queries_c[base] = no_query();
        queries_c[base + 1u] = no_query();
    }
}

// ── 4. The spatial rays ─────────────────────────────────────────────────────

@compute @workgroup_size(8, 8)
fn direct_spatial_rays(@builtin(global_invocation_id) id: vec3<u32>) {
    let traced = traced_size();
    if any(id.xy >= traced) { return; }
    let i = id.y * traced.x + id.x;
    let base = i * stride_c();
    let eye = direct.eye.xyz;
    let own = res_unpack(current[i], eye);
    let none = LightSample(vec3<f32>(0.0), 0.0, 0u, 0.0, 0u, 0u);
    for (var k = 0u; k < stride_c() / 2u; k++) {
        let q = neighbours[DIRECT_MAX_NEIGHBOURS * i + k];
        if q == DIRECT_NONE || k >= neighbour_count() {
            write_ray_2(base + 2u * k, visibility_row(own.x, own.n, 0.0, none));
            write_ray_2(base + 2u * k + 1u, visibility_row(own.x, own.n, 0.0, none));
            continue;
        }
        let r = res_unpack(current[q], eye);
        write_ray_2(base + 2u * k, visibility_row(own.x, own.n, block_width(own.x), samples_c[base + 2u * k]));
        write_ray_2(base + 2u * k + 1u, visibility_row(r.x, r.n, block_width(r.x), samples_c[base + 2u * k + 1u]));
    }
}

// ── 5. The spatial combine and the signals ──────────────────────────────────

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
    var s0 = vec4<f32>(0.0, 0.0, 0.0, DIRECT_NO_HIT);
    var s1 = vec4<f32>(0.0, 0.0, 0.0, confidence);
    if !own.surface {
        textureStore(diffuse0, b, d0);
        textureStore(diffuse1, b, d1);
        textureStore(specular0, b, s0);
        textureStore(specular1, b, s1);
        return;
    }
    let here = receiver_of(id.xy);
    let prepared = prepared_at(here.p, own.x, eye);
    let base = i * stride_c();
    // The domains: the texel's reservoir (canonical), then its neighbours'.
    var count = 0u;
    var total = own.m;
    for (var k = 0u; k < neighbour_count(); k++) {
        let q = neighbours[DIRECT_MAX_NEIGHBOURS * i + k];
        if q != DIRECT_NONE {
            count += 1u;
            total += res_unpack(current[q], eye).m;
        }
    }
    let others = f32(count);
    var light = texels[3u * i + 1u].xyz;
    var dir_bits = bitcast<u32>(texels[3u * i + 1u].w);
    var distance = texels[3u * i + 2u].x;
    var weight = own.weight;
    if count > 0u {
        // The canonical sample's weight: a share of each pair's, against the
        // neighbour's target at it (with the neighbour's visibility of it).
        var own_m = 0.0;
        for (var k = 0u; k < neighbour_count(); k++) {
            let q = neighbours[DIRECT_MAX_NEIGHBOURS * i + k];
            if q == DIRECT_NONE { continue; }
            let r = res_unpack(current[q], eye);
            let qp = vec2<i32>(traced_pixel(vec2<u32>(q % traced.x, q / traced.x)));
            let theirs = prepared_at(qp, r.x, eye);
            let row = base + 2u * k + 1u;
            let pj = bsdf_luminance(reflected(theirs, samples_c[row]) * through(rays_2[row], hits_2[row]));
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
            let a = samples_c[row];
            let vis = through(rays_2[row], hits_2[row]);
            let pc = bsdf_luminance(reflected(prepared, a) * vis);
            let share = reservoir_pair_share(own.m, r.m, others, total);
            let m = reservoir_pairwise(r.m, r.target_here, own.m / others, pc, share);
            let before = comb.chosen;
            comb = reservoir_add(comb, k + 1u, m * pc * r.weight, pc, r.m, choice(i, 120u + k));
            if comb.chosen != before {
                light = light_sample_radiance(a) * vis;
                dir_bits = a.dir;
                distance = light_sample_distance(a);
            }
        }
        weight = reservoir_weight(comb);
    }
    if weight > 0.0 && any(light > vec3<f32>(0.0)) {
        let wi = scene_unpack_unit(dir_bits);
        let cos_i = dot(own.n, wi);
        let s = prepared.s;
        // Diffuse, demodulated by the lobe's reflectance (the irradiance the
        // diffuse lobe takes, `bsdf_diffuse_light_share` its angular share).
        if cos_i > 0.0 {
            let e = light * weight * cos_i * bsdf_diffuse_light_share(s, cos_i);
            var input = DenoiseIrradianceInput(vec4<f32>(0.0), vec4<f32>(0.0));
            input = denoise_irradiance_add(input, e, wi);
            d0 = vec4<f32>(input.signal0.xyz, min(distance, DIRECT_NO_HIT));
            d1 = vec4<f32>(input.signal1.xyz, confidence);
        }
        // Specular, the estimate over this pixel's own lobe demodulated by the
        // lobe's split-sum albedo.
        let albedo = bsdf_reflected(bsdf_albedo(prepared.lo.z, prepared.alpha), s.specular_f0);
        let spec = bsdf_eval_specular(prepared, wi) * light * weight;
        let demodulated = select(vec3<f32>(0.0), spec / max(albedo, vec3<f32>(1e-4)), any(albedo > vec3<f32>(0.0)));
        s0 = vec4<f32>(demodulated, min(distance, DIRECT_NO_HIT));
        s1 = vec4<f32>(wi, confidence);
    }
    textureStore(diffuse0, b, d0);
    textureStore(diffuse1, b, d1);
    textureStore(specular0, b, s0);
    textureStore(specular1, b, s1);
}
