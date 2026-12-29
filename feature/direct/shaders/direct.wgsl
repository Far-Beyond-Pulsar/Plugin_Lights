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
//
// A frame, a traced texel `i` (receiver `x`, normal `n`, its G-buffer
// surface), in six dispatches across four stages with traces/exact resolve
// between them:
//
// 1a. `direct_tile_bounds` notes each 8x8 screen tile's depth range and its
//     box each side of a depth split; `direct_tile_presample` then draws each
//     tile's set over the box(es) holding every surface of the tiles within
//     `DIRECT_SHARE_TILES` (split again across depth discontinuities), with no
//     normal culling: 32 light candidates per bucket (32 unsplit on warp 0,
//     32 + 32 when split across warps 0 and 1) via `light_tree_choose_box`,
//     each with the part of the light (a mesh's triangle:
//     `light_evaluate_part`), with exact PMFs into `tile_samples`.
// 1b. `direct_candidates`: draws `C` candidates per traced pixel, each from the
//     set of a tile picked at random within that reach, evaluates them inline
//     (`light_evaluate_draw_part`), resamples into 1 kept candidate, finds the
//     previous reservoir through history, evaluates the previous light at `x`,
//     and writes visibility stream V1 (`direct_visibility`, 2 rays/texel).
// 2.  `direct_temporal` + `direct_spatial_rows`: evaluates temporal "at"
//     answers inline (`light_evaluate_at`), combines candidate + temporal by
//     pairwise MIS into `current[i]`; selects `k` spatial neighbours for a
//     texel not yet settled (`takes_neighbours`) and writes their visibility
//     stream V2 (`direct_spatial`, 2k rays such a texel, compacted). The
//     temporal stage limits a reservoir that outshines its 8x8 group, and
//     means over the group by how much the kept lights changed.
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
// A tile's entries: the header, what its own surfaces span (depths, then two
// boxes' corners), then the samples.
const DIRECT_TILE_HEAD: u32 = 6u;
const DIRECT_TILE_STRIDE: u32 = 70u;
// How many tiles away, each way, a candidate's set may come from. One set of 32
// read by a whole tile makes its rare bright samples light the tile together,
// which reads as square clumps that reuse then holds; spread over the sets
// round about, they are single pixels the denoiser averages.
const DIRECT_SHARE_TILES: u32 = 6u;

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
// The reuse stages are built twice: with a surface's layers (sheen, clear
// coat) and without. The one without runs everywhere but where a surface has
// some, the other only there, and not at all in a frame without any
// (`layers_dispatch`): their code costs time by being in a shader, whether or
// not a surface enters it.
override DIRECT_LAYERS: bool = false;
// `texels[i].w`: the surface has layers; its tile holds one that has; it or a
// neighbour it combines with has.
const TEXEL_LAYERS: u32 = 1u;
const TEXEL_TILE_LAYERS: u32 = 2u;
const TEXEL_COMBINE_LAYERS: u32 = 4u;

@group(0) @binding(0) var<uniform> direct: DirectFrame;
@group(0) @binding(1) var<storage, read> cameras: array<Camera>;
@group(0) @binding(2) var gbuf_depth: texture_depth_2d;
@group(0) @binding(3) var gbuf_albedo: texture_2d<f32>;
@group(0) @binding(4) var gbuf_normal: texture_2d<u32>;
@group(0) @binding(5) var gbuf_orm: texture_2d<f32>;
@group(0) @binding(6) var gbuf_specular: texture_2d<u32>;
@group(0) @binding(7) var gbuf_lobes: texture_2d<u32>;
@group(0) @binding(9) var history_pixels: texture_2d<f32>;
@group(0) @binding(27) var guide_face: texture_2d<u32>;
@group(0) @binding(10) var<storage, read_write> previous: array<DirectReservoir>;
@group(0) @binding(11) var<storage, read_write> current: array<DirectReservoir>;
// What a texel's stage hands its next: `direct_candidates` the kept candidate
// `(light_bits, point_bits, mean, 0)`, `direct_temporal` what reaches its
// reservoir's light `(vis, 0)`, `direct_spatial_rows` its first row in V2 in the
// w, `direct_combine` the winner's `(vis, weight)`.
@group(0) @binding(12) var<storage, read_write> picks: array<vec4<f32>>;
// A texel's `(prev_index, confidence, the face's packed normal, TEXEL_* bits)`.
@group(0) @binding(13) var<storage, read_write> texels: array<vec4<f32>>;
// A texel's neighbours, ended by DIRECT_NONE where fewer than the most.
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
// Screen-tile presampled light sets (`DIRECT_TILE_STRIDE` a tile): `[base]`
// holds `z_split` in its value and in its part the change of the light over
// the tile, from `direct_temporal` on (`light_change`); `[base + 1]` to
// `[base + 5]` what its own surfaces span (`direct_tile_bounds`);
// `[base + DIRECT_TILE_HEAD + m]` sample `m in 0..64`.
struct TileSample {
    // The light (0: none) and its part (`light_evaluate_part`).
    light: u32,
    part: u32,
    // The probability the tile chose both with.
    value: f32,
}
@group(0) @binding(25) var<storage, read_write> tile_samples: array<TileSample>;
// The dispatch of the stages built with layers: every group, once a tile of
// the frame holds a surface that has some; else none.
@group(0) @binding(26) var<storage, read_write> layers_dispatch: array<atomic<u32>, 3>;

var<workgroup> wg_z: array<vec2<f32>, 64>;
var<workgroup> wg_lo0: array<vec3<f32>, 64>;
var<workgroup> wg_hi0: array<vec3<f32>, 64>;
var<workgroup> wg_lo1: array<vec3<f32>, 64>;
var<workgroup> wg_hi1: array<vec3<f32>, 64>;
// What each texel of a group reflects, and 1 where that is anything.
var<workgroup> wg_reflects: array<vec2<f32>, 64>;
// Whether a surface of the group's has layers.
// The spatial rays' stream header, counted as the rows are, and the frame's
// counters (`DIRECT_SPATIAL_STAT` this stream's).
@group(0) @binding(28) var<storage, read_write> rows_header: array<atomic<u32>, 4>;
@group(0) @binding(29) var<storage, read_write> stats: array<atomic<u32>>;
override DIRECT_SPATIAL_STAT: u32 = 0u;
var<workgroup> wg_rows: atomic<u32>;
var<workgroup> wg_rows_base: u32;
var<workgroup> wg_layers: atomic<u32>;
var<workgroup> wg_layers_run: u32;
// Each texel's `texel_change`.
var<workgroup> wg_changes: array<vec2<f32>, 64>;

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

// The lit surface: its emission is not a light's to read, and its lobes only
// where its flags give it any.
fn surface_at(q: vec2<i32>) -> SurfaceData {
    let orm = textureLoad(gbuf_orm, q, 0);
    var lobes = vec2<u32>(0u);
    if gbuffer_has_lobes(orm) { lobes = textureLoad(gbuf_lobes, q, 0).xy; }
    return gbuffer_surface_at(GBufferSurfaceTexels(
        textureLoad(gbuf_albedo, q, 0),
        textureLoad(gbuf_normal, q, 0).x,
        orm,
        0u,
        lobes,
        textureLoad(gbuf_specular, q, 0).x,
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

fn same_surface(x: vec3<f32>, n: vec3<f32>, face: vec3<f32>, q: vec3<f32>, nq: vec3<f32>, footprint: f32, reach: f32) -> bool {
    return distance(x, q) <= reach && surface_stops_weight(x, n, face, q, nq, footprint) > 0.0;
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

// What light `light` (its id and point) sends a place.
fn drawn(x: vec3<f32>, width: f32, n: vec3<f32>, any_side: bool, light: vec2<u32>) -> LightDraw {
    if light.x == 0u { return light_draw_none(); }
    return light_evaluate_at(at_query(x, width, n, any_side, light.x, light.y), light.x, light.y);
}

// A surface's layers as the reuse stages evaluate them: apart from its base
// (`bsdf_prepare_base`), and only where it has any.
struct Layers {
    on: bool,
    coat_n: vec3<f32>,
    keep: f32,
}

// Traced pixel `i`'s, for its surface `s` seen toward `wo`.
fn layers_of(i: u32, s: SurfaceData, wo: vec3<f32>) -> Layers {
    var l = Layers(DIRECT_LAYERS && bsdf_has_layers(s), s.normal, 1.0);
    if l.on {
        l.coat_n = bsdf_coat_normal(s, face_of(i));
        l.keep = bsdf_layers_keep(s, dot(l.coat_n, wo));
    }
    return l;
}

fn base_draw(p: BsdfPrepared, d: LightDraw) -> vec3<f32> {
    if !any(d.radiance > vec3<f32>(0.0)) { return vec3<f32>(0.0); }
    return bsdf_eval_base(p, d.dir);
}

// What traced pixel `i`'s surface `s` reflects of light `d` toward `wo`.
fn reflected_draw(i: u32, s: SurfaceData, wo: vec3<f32>, d: LightDraw) -> vec3<f32> {
    let base = base_draw(bsdf_prepare_base(s, wo), d);
    return with_layers(layers_of(i, s, wo), s, wo, base, d.dir) * d.radiance;
}

// The base's reflection `base` of light from `wi`, under the layers, and theirs.
fn with_layers(l: Layers, s: SurfaceData, wo: vec3<f32>, base: vec3<f32>, wi: vec3<f32>) -> vec3<f32> {
    if !l.on { return base; }
    return base * l.keep + bsdf_layers_lobe(s, l.coat_n, wo, wi);
}

// What traced pixel `i`'s surface `s` reflects of two lights toward `wo`, and
// the irradiance the second gives it (`bsdf_body_light`).
struct Reflected {
    shown: array<vec3<f32>, 2>,
    irradiance: vec3<f32>,
}

fn reflected_two(i: u32, s: SurfaceData, wo: vec3<f32>, a: LightDraw, b: LightDraw) -> Reflected {
    var r: Reflected;
    {
        let p = bsdf_prepare_base(s, wo);
        r.shown[0] = base_draw(p, a);
        r.shown[1] = base_draw(p, b);
        r.irradiance = bsdf_body_light(p, b.dir) * b.radiance;
    }
    let l = layers_of(i, s, wo);
    if l.on {
        var dirs = array<vec3<f32>, 2>(a.dir, b.dir);
        for (var k = 0u; k < 2u; k++) {
            r.shown[k] = r.shown[k] * l.keep + bsdf_layers_lobe(s, l.coat_n, wo, dirs[k]);
        }
    }
    r.shown[0] *= a.radiance;
    r.shown[1] *= b.radiance;
    return r;
}

fn no_ray() -> SceneRay {
    return SceneRay(vec3<f32>(0.0), 0.0, vec3<f32>(0.0, 1.0, 0.0), 0u);
}

struct VisibilityRow {
    ray: SceneRay,
    ask: SceneHit,
}

// The face a ray leaves its surface by: its normal (the frame's `history_face`,
// not the normal its pixel is shaded with: an origin moved along that one
// starts inside the neighbouring faces it leans over), and whether light arrives through it from behind.
struct Leaves {
    n: vec3<f32>,
    both_sides: bool,
}

fn visibility_row_parts(x: vec3<f32>, from_face: Leaves, width: f32, light: u32, dir: vec3<f32>, distance: f32) -> VisibilityRow {
    let face = select(from_face.n, -from_face.n, from_face.both_sides && dot(dir, from_face.n) < 0.0);
    let cone = scene_cone_in_space(scene_ray_cone(width, 0.0, RAY_MASK_SURFACES), direct.info.w);
    let ray = light_occlusion_ray(x, face, width, dir, distance, DIRECT_FAR_REACH, cone);
    return VisibilityRow(ray, scene_occlusion_ask(light, SCENE_ORIGIN_SURFACE));
}

fn no_row() -> VisibilityRow {
    return VisibilityRow(no_ray(), scene_occlusion_no_ray());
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
// nothing shadows (no ray traced), nothing for a row with no sample
// (`no_row`).
fn seen(d: LightDraw, hit: SceneHit) -> vec3<f32> {
    if d.unshadowed { return vec3<f32>(1.0); }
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
    r.n = helio_gbuffer_normal(textureLoad(gbuf_normal, r.p, 0));
    r.width = block_width(at.xyz);
    return r;
}

// The face traced pixel `i` lies on, which `direct_candidates` kept.
fn leaves(i: u32, both_sides: bool) -> Leaves {
    return Leaves(face_of(i), both_sides);
}

fn face_of(i: u32) -> vec3<f32> {
    return scene_unpack_unit(bitcast<u32>(texels[i].z));
}

// Traced pixel `i`'s surface `s` at `x` seen from `eye`, its clear coat on its
// face: every stage weighs a light by the lobes the last one shades with.
fn prepared_of(i: u32, s: SurfaceData, x: vec3<f32>, eye: vec3<f32>) -> BsdfPrepared {
    return bsdf_prepare_on(s, normalize(eye - x), face_of(i));
}

// ── 1a. Screen-tile bounds and light-tree presampling ──────────────────────

// One end of bucket `b`'s box.
fn corner_entry(c: vec3<f32>) -> TileSample {
    return TileSample(bitcast<u32>(c.x), bitcast<u32>(c.y), c.z);
}

fn corner_of(e: TileSample) -> vec3<f32> {
    return vec3<f32>(bitcast<f32>(e.light), bitcast<f32>(e.part), e.value);
}

// The depth two boxes part at: none (negative) while their near and far are
// within half as much again of each other.
fn depth_split(min_z: f32, max_z: f32) -> f32 {
    return select(-1.0, sqrt(min_z * max_z), min_z > 1e-4 && max_z > 1.5 * min_z);
}

// What each tile's own surfaces span, for the sets drawn over it and round it:
// its depths and split, and a box each side of the split.
@compute @workgroup_size(8, 8)
fn direct_tile_bounds(
    @builtin(global_invocation_id) id: vec3<u32>,
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let traced = traced_size();
    let tiles_x = (traced.x + DIRECT_TILE_SIDE - 1u) / DIRECT_TILE_SIDE;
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
    let z_split = depth_split(tile_min_z, tile_max_z);

    let inf_pos = vec3<f32>(3.0e38);
    let inf_neg = vec3<f32>(-3.0e38);
    var lo0 = inf_pos; var hi0 = inf_neg;
    var lo1 = inf_pos; var hi1 = inf_neg;
    if valid {
        if z_split < 0.0 || z <= z_split { lo0 = p; hi0 = p; }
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

    if tid == 0u {
        let at = (wid.y * tiles_x + wid.x) * DIRECT_TILE_STRIDE + 1u;
        tile_samples[at] = corner_entry(vec3<f32>(tile_min_z, z_split, tile_max_z));
        tile_samples[at + 1u] = corner_entry(wg_lo0[0]);
        tile_samples[at + 2u] = corner_entry(wg_hi0[0]);
        tile_samples[at + 3u] = corner_entry(wg_lo1[0]);
        tile_samples[at + 4u] = corner_entry(wg_hi1[0]);
    }
}

// A tile's set, drawn for every surface of the tiles `DIRECT_SHARE_TILES`
// round it: a texel of any of them may draw from it, because its point is
// inside one of the set's boxes, so every light that reaches it had a chance.
@compute @workgroup_size(8, 8)
fn direct_tile_presample(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let traced = traced_size();
    let tiles = vec2<u32>((traced + DIRECT_TILE_SIDE - 1u) / DIRECT_TILE_SIDE);
    let tile = wid.y * tiles.x + wid.x;
    let tid = lid.y * 8u + lid.x;

    // The tiles in reach, shared out over the group's lanes: their depths,
    // the set's split, then its two boxes.
    let first = vec2<u32>(max(vec2<i32>(wid.xy) - i32(DIRECT_SHARE_TILES), vec2<i32>(0)));
    let count = min(wid.xy + DIRECT_SHARE_TILES, tiles - 1u) - first + 1u;
    var z = vec2<f32>(3.0e38, -1.0);
    for (var k = tid; k < count.x * count.y; k += 64u) {
        let t = first + vec2<u32>(k % count.x, k / count.x);
        let d = corner_of(tile_samples[(t.y * tiles.x + t.x) * DIRECT_TILE_STRIDE + 1u]);
        z = vec2<f32>(min(z.x, d.x), max(z.y, d.z));
    }
    wg_z[tid] = z;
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
    let max_z = wg_z[0].y;
    let split = depth_split(wg_z[0].x, max_z);

    var lo0 = vec3<f32>(3.0e38); var hi0 = vec3<f32>(-3.0e38);
    var lo1 = vec3<f32>(3.0e38); var hi1 = vec3<f32>(-3.0e38);
    for (var k = tid; k < count.x * count.y; k += 64u) {
        let t = first + vec2<u32>(k % count.x, k / count.x);
        let at = (t.y * tiles.x + t.x) * DIRECT_TILE_STRIDE + 1u;
        let d = corner_of(tile_samples[at]);
        for (var b = 0u; b < 2u; b++) {
            // The depths the neighbour's box holds; it goes into every box of
            // this set whose side of the split they reach.
            let parted = d.y > 0.0;
            if b == 1u && !parted { continue; }
            let near_end = select(d.x, d.y, b == 1u);
            let far_end = select(d.z, d.y, b == 0u && parted);
            let lo = corner_of(tile_samples[at + 1u + 2u * b]);
            let hi = corner_of(tile_samples[at + 2u + 2u * b]);
            if split < 0.0 || near_end <= split { lo0 = min(lo0, lo); hi0 = max(hi0, hi); }
            if split >= 0.0 && far_end > split { lo1 = min(lo1, lo); hi1 = max(hi1, hi); }
        }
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
    if tid == 0u {
        wg_z[0] = vec2<f32>(split, max_z);
        tile_samples[tile * DIRECT_TILE_STRIDE] = TileSample(0u, 0u, split);
    }
    workgroupBarrier();

    let z_split = wg_z[0].x;
    let has_surface = wg_z[0].y >= 0.0;
    let do_split = z_split >= 0.0;
    let out_base = tile * DIRECT_TILE_STRIDE;
    let use_far = do_split && tid >= 32u;
    let active_lane = do_split || tid < 32u;
    let box_lo = select(wg_lo0[0], wg_lo1[0], use_far);
    let box_hi = select(wg_hi0[0], wg_hi1[0], use_far);
    if active_lane {
        var ch = light_tree_none();
        var part = LightPart(0u, 0.0);
        if has_surface && box_lo.x <= box_hi.x {
            var space_flags = direct.info.w & 0xffffu;
            if direct.previous_eye.w > 0.5 {
                space_flags |= LIGHT_QUERY_NO_DIRECT_INFINITE;
            }
            // The bucket's 32 samples are spread evenly over what lights it,
            // from one random start: 32 independent ones leave a tile's texels
            // a light too bright or too dark together, which no filter of a
            // few tiles takes out.
            let bucket = tid >> 5u;
            let shift = f32(frame_hash(frame_hash((2u * tile + bucket)) ^ (direct.info.y * 0x27d4eb2fu + 0x517cc1b7u)) >> 8u) / 16777216.0;
            var draw = light_box_draw(
                (f32(tid & 31u) + shift) / 32.0,
                frame_hash(frame_hash(tile ^ (tid * 0x85ebca6bu)) ^ (direct.info.y * 0x27d4eb2fu + 0x517cc1b7u)),
            );
            let b = light_tree_box(box_lo, box_hi);
            ch = light_tree_choose_box(b, space_flags, &draw);
            if ch.light != 0u {
                part = light_evaluate_part(b, space_flags, &draw, ch.light);
            }
        }
        tile_samples[out_base + DIRECT_TILE_HEAD + tid] = TileSample(ch.light, part.part, ch.probability * part.probability);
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
    let here = receiver_of(min(id.xy, traced - 1u));
    let layered = here.found && bsdf_has_layers(surface_at(here.p));
    if layered { atomicStore(&wg_layers, 1u); }
    workgroupBarrier();

    if any(id.xy >= traced) { return; }
    let i = id.y * traced.x + id.x;
    let c = candidates();
    let tile_layered = atomicLoad(&wg_layers) != 0u;
    if layered {
        atomicStore(&layers_dispatch[0], (traced.x + 7u) / 8u);
        atomicStore(&layers_dispatch[1], (traced.y + 7u) / 8u);
        atomicStore(&layers_dispatch[2], 1u);
    }
    let layers = select(0u, TEXEL_LAYERS, layered) | select(0u, TEXEL_TILE_LAYERS, tile_layered);
    let none = LightSample(vec3<f32>(0.0), 0.0, 0u, 0.0, 0u, 0u);
    if !here.found {
        texels[i] = vec4<f32>(bitcast<f32>(DIRECT_NONE), 1.0, 0.0, bitcast<f32>(layers));
        picks[i] = vec4<f32>(0.0);
        write_ray_1(2u * i, no_row());
        write_ray_1(2u * i + 1u, no_row());
        return;
    }
    let surface = surface_at(here.p);
    let behind = lit_from_behind(surface);
    let from_face = Leaves(
        history_face(textureLoad(guide_face, here.p, 0).r),
        behind,
    );
    let prepared = bsdf_prepare_on(surface, normalize(direct.eye.xyz - here.x), from_face.n);
    let here_z = max(dot(here.x - direct.eye.xyz, direct.forward.xyz), 0.0);
    let last_tile = vec2<u32>(tiles_x, (traced.y + DIRECT_TILE_SIDE - 1u) / DIRECT_TILE_SIDE) - 1u;
    let first_near = vec2<u32>(max(vec2<i32>(wid.xy) - i32(DIRECT_SHARE_TILES), vec2<i32>(0)));
    let near_count = min(wid.xy + DIRECT_SHARE_TILES, last_tile) - first_near + 1u;
    // The texel's candidates are as evenly spread over a set's slots.
    let start = choice_bits(i, 200u) & 31u;
    var sum = 0.0;
    var kept = none;
    var kept_unshadowed = false;
    for (var k = 0u; k < c; k++) {
        let slot = (start + k * 32u / c) & 31u;
        // Each from the set of a tile picked at random round about. The pick
        // does not look at what the set holds, and every such set was drawn
        // for this point, so the estimate stays unbiased.
        let jitter = vec2<f32>(choice(i, 210u + 2u * k), choice(i, 211u + 2u * k));
        // Among the tiles in reach that exist: a pick clamped back from off
        // the screen would pile an edge's texels onto the edge's sets.
        let near = first_near + min(vec2<u32>(jitter * vec2<f32>(near_count)), near_count - 1u);
        let set_base = (near.y * tiles_x + near.x) * DIRECT_TILE_STRIDE;
        let split = tile_samples[set_base].value;
        let bucket = select(0u, 32u, split >= 0.0 && here_z > split);
        let entry = tile_samples[set_base + DIRECT_TILE_HEAD + bucket + slot];
        let cand_light = entry.light;
        let cand_prob = entry.value;
        if cand_light == 0u || !(cand_prob > 0.0) { continue; }
        let u = vec2<f32>(choice(i, 3u * k + 1u), choice(i, 3u * k + 2u));
        var q = light_query_point(here.x, here.width, here.n, behind, u, choice_bits(i, 3u * k), direct.info.w);
        if direct.previous_eye.w > 0.5 {
            q.space |= LIGHT_QUERY_NO_DIRECT_INFINITE;
        }
        let d = light_evaluate_draw_part(q, cand_light, entry.part);
        let s = light_sample_of(cand_light, cand_prob, d.radiance, d.dir, d.distance, d.density, d.point);
        if !light_sample_found(s) { continue; }
        let w = bsdf_luminance(reflected(prepared, s));
        if !(w > 0.0) { continue; }
        sum += w;
        if choice(i, 64u + k) * sum < w {
            kept = s;
            kept_unshadowed = d.unshadowed;
        }
    }
    // The candidates' mean: what the kept one stands for, over its own weight.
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
                if r.surface && r.m > 0.0 && same_surface(here.x, here.n, from_face.n, r.x, r.n, footprint, block_reach(footprint))
                    && surface_stops_seen(here.p, screen_pixel(r.x), here.x, here.n, r.x, r.n) {
                    prev_index = j;
                    prev = r;
                }
            }
        }
    }
    texels[i] = vec4<f32>(bitcast<f32>(prev_index), 1.0, bitcast<f32>(scene_pack_unit(from_face.n)), bitcast<f32>(layers));
    picks[i] = vec4<f32>(bitcast<f32>(kept.light), bitcast<f32>(kept.point), mean, 0.0);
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

// By how much the luminance arriving at `resample_temporal`'s texel changed
// since the last frame, as its kept light tells it: the estimate that light
// gives of all of them (`prev.weight`), now less then; and 1 where the texel
// has a surface.
var<private> texel_change: vec2<f32> = vec2<f32>(0.0);

// The luminance a light sends a place of normal `n`, by its incidence: what a
// reservoir keeps of its sample (`Res::lum`), to tell next frame's change by.
// `n` as a reservoir holds it, or its rounding would be a change.
fn arriving(d: LightDraw, n: vec3<f32>) -> f32 {
    return bsdf_luminance(d.radiance) * abs(dot(n, d.dir));
}

// The step between two half floats, a share of their value.
const DIRECT_HALF_STEP: f32 = 1.0 / 1024.0;

// Resamples traced pixel `b`'s candidate with its previous reservoir into
// `current`; returns the luminance the kept sample reflects.
fn resample_temporal(b: vec2<u32>) -> f32 {
    let i = b.y * traced_size().x + b.x;
    let here = receiver_of(b);
    let eye = direct.eye.xyz;
    if !here.found {
        picks[i] = vec4<f32>(0.0);
        current[i] = res_pack(no_res(), eye);
        return 0.0;
    }
    texel_change.y = 1.0;
    let surface = surface_at(here.p);
    let behind = lit_from_behind(surface);
    let pick = picks[i];
    var out = no_res();
    out.surface = true;
    out.x = here.x;
    out.n = here.n;
    let stored_n = reservoir_normal(reservoir_normal_word(here.n));

    let j = bitcast<u32>(texels[i].x);
    let has_history = reusing() && j != DIRECT_NONE;
    var prev = no_res();
    if has_history { prev = res_unpack(previous[j], direct.previous_eye.xyz); }

    // Two lights, this frame's candidate and the kept one, from two places:
    // where the kept one was found, then here. The lights are evaluated before
    // the surface is prepared, so neither holds registers while the other works.
    let lights = array<vec2<u32>, 2>(bitcast<vec2<u32>>(pick.xy), vec2<u32>(prev.light, prev.point));
    var draws = array<LightDraw, 2>(light_draw_none(), light_draw_none());
    var there: Reflected;
    var confidence = 1.0;
    // The share of the kept light's irradiance there that is new since the last
    // frame; the light gone, that is all it gave, less.
    var newer = 0.0;
    if has_history {
        draws[0] = drawn(prev.x, here.width, prev.n, behind, lights[0]);
        draws[1] = drawn(prev.x, here.width, prev.n, behind, lights[1]);
        if prev.light != 0u {
            let now = arriving(draws[1], prev.n);
            let most = max(now, prev.lum);
            // A light that stays changes by nothing: the reservoir's half float
            // is a step from it at most.
            if abs(now - prev.lum) > most * DIRECT_HALF_STEP {
                confidence = min(now, prev.lum) / most;
                newer = select(0.0, 1.0 - prev.lum / now, now > 0.0);
            }
        }
        var then = surface;
        then.normal = prev.n;
        there = reflected_two(i, then, normalize(direct.previous_eye.xyz - prev.x), draws[0], draws[1]);
        draws[1] = drawn(here.x, here.width, here.n, behind, lights[1]);
    }
    draws[0] = drawn(here.x, here.width, here.n, behind, lights[0]);
    let reflects = reflected_two(i, surface, normalize(eye - here.x), draws[0], draws[1]);
    // The luminances that reach the eye: through what lies between each light
    // and here.
    var lit = array<vec3<f32>, 2>(seen(draws[0], hits_1[2u * i]), vec3<f32>(0.0));
    if prev.light != 0u { lit[1] = seen(draws[1], hits_1[2u * i + 1u]); }
    let unshadowed_f = bsdf_luminance(reflects.shown[0]);
    let fx_live = any(draws[0].radiance > vec3<f32>(0.0));
    let w_f = select(0.0, pick.z / unshadowed_f, unshadowed_f > 0.0 && fx_live);
    let pc_f = bsdf_luminance(reflects.shown[0] * lit[0]);

    if !reusing() {
        out.light = select(0u, lights[0].x, fx_live && w_f > 0.0);
        out.point = lights[0].y;
        out.m = 1.0;
        out.weight = w_f;
        out.target_here = pc_f;
        out.lum = arriving(draws[0], stored_n);
        picks[i] = vec4<f32>(lit[0], 0.0);
        current[i] = res_pack(out, eye);
        return out.weight * out.target_here;
    }

    let mf = 1.0;
    let mp = select(0.0, min(prev.m, direct.reuse.z) * confidence, has_history);
    texels[i].y = confidence;
    texel_change.x = prev.weight * bsdf_luminance(there.irradiance * lit[1]) * newer;
    if confidence == 0.0 && newer == 0.0 {
        // A light gone has no direction either: what it gave is told from what
        // was reflected of it, by what the surface reflects of all light.
        let albedo = bsdf_luminance(bsdf_directional_albedo(surface, max(dot(here.n, normalize(eye - here.x)), 0.0)));
        texel_change.x = -prev.weight * prev.target_here * BSDF_PI / max(albedo, 1e-20);
    }
    let has_prev = mp > 0.0;
    let share = select(1.0, reservoir_pair_share(mf, mp, 1.0, mf + mp), has_prev);
    var comb = reservoir_combine();
    let m_f = select(1.0, reservoir_pairwise(mf, pc_f, mp, bsdf_luminance(there.shown[0] * lit[0]), share), has_prev);
    comb = reservoir_add(comb, 0u, m_f * pc_f * w_f, pc_f, mf, 0.0);
    if has_prev {
        let pc_p = bsdf_luminance(reflects.shown[1] * lit[1]);
        let m_p = reservoir_pairwise(mp, bsdf_luminance(there.shown[1] * lit[1]), mf, pc_p, share);
        comb = reservoir_add(comb, 1u, m_p * pc_p * prev.weight, pc_p, mp, choice(i, 90u));
    }
    out.m = reservoir_m(comb, direct.reuse.z);
    out.weight = reservoir_weight(comb);
    out.target_here = comb.target_here;
    let won = min(comb.chosen, 1u);
    let a = draws[won];
    if out.weight > 0.0 && lights[won].x != 0u && any(a.radiance > vec3<f32>(0.0)) {
        out.light = lights[won].x;
        out.point = lights[won].y;
        out.lum = arriving(a, stored_n);
        picks[i] = vec4<f32>(lit[won], 0.0);
    } else {
        picks[i] = vec4<f32>(0.0);
    }
    current[i] = res_pack(out, eye);
    return out.weight * out.target_here;
}

@compute @workgroup_size(8, 8)
fn direct_temporal(
    @builtin(global_invocation_id) id: vec3<u32>,
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let traced = traced_size();
    let tid = lid.y * 8u + lid.x;
    if tid == 0u { wg_layers_run = bitcast<u32>(texels[id.y * traced.x + id.x].w) & TEXEL_TILE_LAYERS; }
    if (workgroupUniformLoad(&wg_layers_run) != 0u) != DIRECT_LAYERS { return; }
    var reflects = 0.0;
    if all(id.xy < traced) {
        reflects = resample_temporal(id.xy);
    }
    wg_reflects[tid] = vec2<f32>(reflects, select(0.0, 1.0, reflects > 0.0));
    wg_changes[tid] = texel_change;
    workgroupBarrier();
    for (var s = 32u; s > 0u; s >>= 1u) {
        if tid < s {
            wg_reflects[tid] += wg_reflects[tid + s];
            wg_changes[tid] += wg_changes[tid + s];
        }
        workgroupBarrier();
    }
    if tid == 0u {
        let tiles_x = (traced.x + DIRECT_TILE_SIDE - 1u) / DIRECT_TILE_SIDE;
        let change = wg_changes[0].x / max(wg_changes[0].y, 1.0);
        tile_samples[(wid.y * tiles_x + wid.x) * DIRECT_TILE_STRIDE].part = bitcast<u32>(change);
    }
    // A reservoir that boils (`frame_reservoir`).
    let most = reservoir_boil_limit(wg_reflects[0].x, wg_reflects[0].y);
    if reusing() && reflects > most {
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

// Whether a texel's reservoir combines its neighbours': one that rests on fewer
// samples than a settled estimate (after a turn, where a light changed). A
// settled one is as good without them once the denoiser has filtered it, and
// what they cost, two evaluations and two rays each, is most of a pixel's
// reuse.
fn takes_neighbours(own: Res) -> bool {
    return own.surface && reusing() && own.m < DENOISE_SETTLED_SAMPLES;
}

// Compacts the workgroup's rays into the stream: rows of the texels that take
// neighbours alone, `picks[i].w` a texel's first.
@compute @workgroup_size(8, 8)
fn direct_spatial_rows(@builtin(global_invocation_id) id: vec3<u32>, @builtin(local_invocation_index) li: u32) {
    let traced = traced_size();
    let live = all(id.xy < traced);
    let i = id.y * traced.x + id.x;
    let eye = direct.eye.xyz;
    var own = no_res();
    var here: Receiver;
    var footprint = 0.0;
    var behind = false;
    var layered = 0u;
    var found: array<u32, DIRECT_MAX_NEIGHBOURS>;
    var count = 0u;
    if live {
        own = res_unpack(current[i], eye);
        layered = bitcast<u32>(texels[i].w) & TEXEL_LAYERS;
    }
    if takes_neighbours(own) {
        here = receiver_of(id.xy);
        behind = here.found && lit_from_behind(surface_at(here.p));
        footprint = footprint_at(own.x);
        let reach = (direct.reuse.w * f32(side()) * 1.41421356 + 1.0) * footprint;
        for (var k = 0u; k < neighbour_count(); k++) {
            let q = neighbour_at(i, id.xy, k);
            if any(q < vec2<i32>(0)) || any(q >= vec2<i32>(traced)) || all(q == vec2<i32>(id.xy)) { continue; }
            let qi = u32(q.y) * traced.x + u32(q.x);
            let r = res_unpack(current[qi], eye);
            if r.surface && r.m > 0.0 && same_surface(own.x, own.n, face_of(i), r.x, r.n, footprint, reach)
                && surface_stops_seen(here.p, vec2<i32>(traced_pixel(vec2<u32>(q))), own.x, own.n, r.x, r.n) {
                found[count] = qi;
                count += 1u;
                layered |= bitcast<u32>(texels[qi].w) & TEXEL_LAYERS;
            }
        }
    }
    var row = 0u;
    if count > 0u { row = atomicAdd(&wg_rows, 2u * count); }
    workgroupBarrier();
    if li == 0u {
        let rows = atomicLoad(&wg_rows);
        if rows > 0u {
            wg_rows_base = atomicAdd(&rows_header[3], rows);
            // The header the last workgroup's count makes, whichever is last.
            let groups = ray_stream_groups(wg_rows_base + rows);
            atomicMax(&rows_header[0], groups.x);
            atomicMax(&rows_header[1], groups.y);
            atomicAdd(&stats[DIRECT_SPATIAL_STAT], rows);
        }
    }
    workgroupBarrier();
    if !live { return; }
    if count < DIRECT_MAX_NEIGHBOURS { neighbours[DIRECT_MAX_NEIGHBOURS * i + count] = DIRECT_NONE; }
    if layered != 0u {
        // The two bits of its own that its neighbours read stay as they are.
        texels[i].w = bitcast<f32>(bitcast<u32>(texels[i].w) | TEXEL_COMBINE_LAYERS);
    }
    row += wg_rows_base;
    picks[i].w = bitcast<f32>(row);
    for (var k = 0u; k < count; k++) {
        let r = res_unpack(current[found[k]], eye);
        let width = block_width(r.x);
        neighbours[DIRECT_MAX_NEIGHBOURS * i + k] = found[k];
        var theirs = no_row();
        if r.light != 0u {
            let a_c = light_evaluate_at(at_query(own.x, here.width, own.n, behind, r.light, r.point), r.light, r.point);
            theirs = visibility_row_draw(own.x, leaves(i, behind), here.width, r.light, a_c);
        }
        write_ray_2(row + 2u * k, theirs);
        var mine = no_row();
        if own.light != 0u {
            let a_n = light_evaluate_at(at_query(r.x, width, r.n, behind, own.light, own.point), own.light, own.point);
            mine = visibility_row_draw(r.x, leaves(found[k], behind), width, own.light, a_n);
        }
        write_ray_2(row + 2u * k + 1u, mine);
    }
}

// ── 3. Spatial combine + 1 exact-emission "at" query per traced pixel ───────

@compute @workgroup_size(8, 8)
fn direct_combine(@builtin(global_invocation_id) id: vec3<u32>) {
    let traced = traced_size();
    if any(id.xy >= traced) { return; }
    let i = id.y * traced.x + id.x;
    if ((bitcast<u32>(texels[i].w) & TEXEL_COMBINE_LAYERS) != 0u) != DIRECT_LAYERS { return; }
    let eye = direct.eye.xyz;
    let own = res_unpack(current[i], eye);
    if !own.surface {
        picks[i] = vec4<f32>(0.0);
        queries_exact[i] = no_query();
        return;
    }
    let here = receiver_of(id.xy);
    let surface = surface_at(here.p);
    let behind = lit_from_behind(surface);
    let wo = normalize(eye - own.x);
    let base = bitcast<u32>(picks[i].w);

    var count = 0u;
    var total = own.m;
    for (; count < DIRECT_MAX_NEIGHBOURS; count++) {
        let q = neighbours[DIRECT_MAX_NEIGHBOURS * i + count];
        if q == DIRECT_NONE { break; }
        total += res_unpack(current[q], eye).m;
    }
    let others = f32(count);
    var win_light = own.light;
    var win_point = own.point;
    var win_vis = picks[i].xyz;
    var weight = own.weight;

    if count > 0u {
        let prepared = bsdf_prepare_base(surface, wo);
        let layers = layers_of(i, surface, wo);
        var own_m = 0.0;
        for (var k = 0u; k < count; k++) {
            let q = neighbours[DIRECT_MAX_NEIGHBOURS * i + k];
            let r = res_unpack(current[q], eye);
            let qp = vec2<i32>(traced_pixel(vec2<u32>(q % traced.x, q / traced.x)));
            let row = base + 2u * k + 1u;
            var pj = 0.0;
            if own.light != 0u {
                let a_n = light_evaluate_at(at_query(r.x, block_width(r.x), r.n, behind, own.light, own.point), own.light, own.point);
                pj = bsdf_luminance(reflected_draw(q, surface_at(qp), normalize(eye - r.x), a_n) * seen(a_n, hits_2[row]));
            }
            let share = reservoir_pair_share(own.m, r.m, others, total);
            own_m += reservoir_pairwise(own.m / others, own.target_here, r.m, pj, share);
        }
        var comb = reservoir_combine();
        comb = reservoir_add(comb, 0u, own_m * own.target_here * own.weight, own.target_here, own.m, 0.0);
        for (var k = 0u; k < count; k++) {
            let q = neighbours[DIRECT_MAX_NEIGHBOURS * i + k];
            let r = res_unpack(current[q], eye);
            let row = base + 2u * k;
            var a = light_draw_none();
            if r.light != 0u {
                a = light_evaluate_at(at_query(own.x, here.width, own.n, behind, r.light, r.point), r.light, r.point);
            }
            let vis = seen(a, hits_2[row]);
            let reflects = with_layers(layers, surface, wo, base_draw(prepared, a), a.dir) * a.radiance;
            let pc = bsdf_luminance(reflects * vis);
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

    picks[i] = vec4<f32>(win_vis, weight);
    if win_light != 0u && weight > 0.0 && any(win_vis > vec3<f32>(0.0)) {
        queries_exact[i] = at_query(own.x, here.width, own.n, behind, win_light, win_point);
    } else {
        queries_exact[i] = no_query();
    }
}

// ── 4. Final shading from the exact-emission sample ─────────────────────────

// By how much the light arriving around traced pixel `b` changed since the
// last frame (`denoise::Signal::change`): the means of the four nearest tiles,
// each over its reservoirs, joined bilinearly. One reservoir names one lamp of
// many, so one alone would move its pixel's history by that lamp's change
// times all the lamps' light.
fn light_change(b: vec2<u32>) -> f32 {
    let traced = traced_size();
    let last = (traced - 1u) / DIRECT_TILE_SIDE;
    let tiles_x = last.x + 1u;
    let at = max((vec2<f32>(b) + 0.5) / f32(DIRECT_TILE_SIDE) - 0.5, vec2<f32>(0.0));
    let first = vec2<u32>(at);
    let f = at - vec2<f32>(first);
    var change = 0.0;
    for (var k = 0u; k < 4u; k++) {
        let o = vec2<u32>(k & 1u, k >> 1u);
        let t = min(first + o, last);
        let w = select(1.0 - f, f, o == vec2<u32>(1u));
        change += w.x * w.y * bitcast<f32>(tile_samples[(t.y * tiles_x + t.x) * DIRECT_TILE_STRIDE].part);
    }
    return change;
}

@compute @workgroup_size(8, 8)
fn direct_shade(@builtin(global_invocation_id) id: vec3<u32>) {
    let traced = traced_size();
    if any(id.xy >= traced) { return; }
    let i = id.y * traced.x + id.x;
    let b = vec2<i32>(id.xy);
    let eye = direct.eye.xyz;
    let own = res_unpack(current[i], eye);
    let confidence = texels[i].y;
    let change = light_change(id.xy);
    var d0 = vec4<f32>(0.0, 0.0, 0.0, DIRECT_NO_HIT);
    var d1 = vec4<f32>(0.0, 0.0, 0.0, change);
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
    let win = picks[i];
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
            d1 = vec4<f32>(input.signal1.xyz, change);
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
