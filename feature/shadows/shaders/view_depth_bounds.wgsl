//!use helio_prelude

/// The sun's cascade splits (`depth_bounds[0]`), from what the view saw last
/// frame: `measure_view_range` finds the distances of the nearest and the
/// farthest surface in the `HIZ` (farthest) and `HIZ_NEAREST` (nearest)
/// reversed-Z depth pyramids, `split_view_range` turns them into PSSM splits.
///
/// Distances are from the eye, as a reader picks its cascade
/// (`shadow_csm_select`), not along the view axis: at the corner of a wide view
/// the two are tens of percent apart, and a surface there would lie past the
/// last split.
///
/// The range is exact at the sky's edge. A pyramid cell that holds any sky says
/// 0 for its farthest surface, and the horizon, the farthest there is, lies in
/// just such cells; those are read texel by texel.
///
/// When nothing but sky was seen (first frame, captures without a pyramid) the
/// range is `[max(near, 0.5), 1400.0]`. Both ends are quantized onto an 8-steps-
/// per-octave lattice so a stationary camera produces bit-identical splits and
/// cached cascades are never redrawn unnecessarily.

@group(0) @binding(0) var hiz_far: texture_2d<f32>;
@group(0) @binding(1) var hiz_near: texture_2d<f32>;
@group(0) @binding(2) var<storage, read> cameras: array<Camera, 2>;
@group(0) @binding(3) var<storage, read_write> depth_bounds: array<vec4<f32>>;

/// The shadow matrices' params; `split_hold` is
/// `ShadowBudget::cascade_split_hold`.
struct BoundsParams {
    light_count: u32,
    shadow_atlas_size: u32,
    split_hold: u32,
    /// How far from the eye media sample the maps, m (0: none do).
    media_reach: f32,
}
@group(0) @binding(4) var<uniform> bounds_params: BoundsParams;

// The nearest and the farthest distance measured, as float bits (positive
// floats order as their bits do); `RANGE_NONE` while nothing was.
struct ViewRange {
    nearest: atomic<u32>,
    farthest: atomic<u32>,
}
const RANGE_NONE: vec2<u32> = vec2<u32>(0xffffffffu, 0u);
@group(0) @binding(5) var<storage, read_write> view_range: ViewRange;

const PSSM_LAMBDA: f32 = 0.92;
const FALLBACK_NEAR: f32 = 0.5;
const FALLBACK_FAR: f32 = 1400.0;
const MIN_NEAR: f32 = 0.25;
const MAX_NEAR: f32 = 50.0;
const MIN_SPAN: f32 = 8.0;
const MAX_FAR: f32 = 2000.0;

// The pyramid level measured: its cells are 4x4 texels, few enough to read
// where one touches the sky.
const MEASURE_LEVEL: u32 = 2u;

var<workgroup> wg_nearest: atomic<u32>;
var<workgroup> wg_farthest: atomic<u32>;

fn view_depth(ndc_z: f32) -> f32 {
    let p22 = cameras[0].proj[2][2];
    let p32 = cameras[0].proj[3][2];
    return max(abs(p32) / max(ndc_z + p22, 1e-7), 0.01);
}

// Distance from the eye over depth along the view axis, `ndc` off the centre.
fn distance_over_depth(ndc: vec2<f32>) -> f32 {
    return length(vec3<f32>(ndc / vec2<f32>(cameras[0].proj[0][0], cameras[0].proj[1][1]), 1.0));
}

fn is_surface(ndc_z: f32) -> bool {
    return ndc_z > 1e-6 && ndc_z <= 1.0;
}

@compute @workgroup_size(8, 8)
fn measure_view_range(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
    if lid == 0u {
        atomicStore(&wg_nearest, RANGE_NONE.x);
        atomicStore(&wg_farthest, RANGE_NONE.y);
    }
    workgroupBarrier();
    let level = min(MEASURE_LEVEL, min(textureNumLevels(hiz_far), textureNumLevels(hiz_near)) - 1u);
    let cells = min(textureDimensions(hiz_far, level), textureDimensions(hiz_near, level));
    if all(gid.xy < cells) {
        let nearest = textureLoad(hiz_near, gid.xy, level).r;
        // Nothing but sky where the nearest is sky.
        if is_surface(nearest) {
            let size = textureDimensions(hiz_far, 0);
            let at = gid.xy << vec2<u32>(level);
            // The last cells take the texels a halved size left over.
            let end = select((gid.xy + 1u) << vec2<u32>(level), size, gid.xy + 1u == cells);
            let ndc_a = abs(vec2<f32>(at) / vec2<f32>(size) * 2.0 - 1.0);
            let ndc_b = abs(vec2<f32>(end) / vec2<f32>(size) * 2.0 - 1.0);
            // At least its depth: exact enough for the near end, which only
            // sharpens the first cascade.
            atomicMin(&wg_nearest, bitcast<u32>(view_depth(nearest)));
            let farthest = textureLoad(hiz_far, gid.xy, level).r;
            if is_surface(farthest) {
                atomicMax(&wg_farthest, bitcast<u32>(view_depth(farthest) * distance_over_depth(max(ndc_a, ndc_b))));
            } else {
                for (var y = at.y; y < end.y; y++) {
                    for (var x = at.x; x < end.x; x++) {
                        let ndc_z = textureLoad(hiz_far, vec2<u32>(x, y), 0).r;
                        if is_surface(ndc_z) {
                            let ndc = (vec2<f32>(vec2<u32>(x, y)) + 0.5) / vec2<f32>(size) * 2.0 - 1.0;
                            atomicMax(&wg_farthest, bitcast<u32>(view_depth(ndc_z) * distance_over_depth(ndc)));
                        }
                    }
                }
            }
        }
    }
    workgroupBarrier();
    if lid == 0u {
        atomicMin(&view_range.nearest, atomicLoad(&wg_nearest));
        atomicMax(&view_range.farthest, atomicLoad(&wg_farthest));
    }
}

fn stable_ceil(v: f32) -> f32 {
    let x = max(v, 1.0e-3);
    let step = exp2(floor(log2(x)) - 3.0);
    return ceil(x / step) * step;
}

fn stable_floor(v: f32) -> f32 {
    let x = max(v, 1.0e-3);
    let step = exp2(floor(log2(x)) - 3.0);
    return max(floor(x / step) * step, 1.0e-3);
}

fn pssm_splits(d_near: f32, d_far: f32) -> vec4<f32> {
    var out = vec4<f32>(0.0);
    let ratio_base = d_far / max(d_near, 1e-3);
    for (var i = 0u; i < 4u; i++) {
        let frac = f32(i + 1u) * 0.25;
        let c_uni = d_near + (d_far - d_near) * frac;
        let c_log = d_near * pow(ratio_base, frac);
        out[i] = mix(c_uni, c_log, PSSM_LAMBDA);
    }
    return out;
}

@compute @workgroup_size(1)
fn split_view_range() {
    // Taken, and left empty for the next frame.
    let nearest = atomicExchange(&view_range.nearest, RANGE_NONE.x);
    let farthest = atomicExchange(&view_range.farthest, RANGE_NONE.y);
    let cam_near = max(cameras[0].position_near.w, MIN_NEAR);
    var d_near = max(cam_near, FALLBACK_NEAR);
    var d_far = FALLBACK_FAR;
    if farthest != RANGE_NONE.y {
        d_near = clamp(stable_floor(bitcast<f32>(nearest)), cam_near, MAX_NEAR);
        d_far = clamp(stable_ceil(bitcast<f32>(farthest) * 1.1), d_near + MIN_SPAN, MAX_FAR);
    }
    // `depth_bounds[1]` holds the range in use: near stays within the
    // band either way, far only shrinks past it (it covers the view).
    if bounds_params.split_hold > 0u {
        let band = 1.0 + 0.125 * f32(bounds_params.split_hold);
        let held = depth_bounds[1].xy;
        if held.x > 0.0 && d_near * band >= held.x && d_near <= held.x * band {
            d_near = held.x;
        }
        if held.y >= d_far && d_far * band >= held.y {
            d_far = held.y;
        }
        d_far = max(d_far, d_near + MIN_SPAN);
        depth_bounds[1] = vec4<f32>(d_near, d_far, 0.0, 0.0);
    }
    // The range above is the visible surfaces'. A medium samples the maps
    // in mid-air past the farthest of them (rays against the sky), and
    // outside every cascade reads as lit, with a straight edge where the
    // ray leaves the last one's box. Only the last split is raised, so the
    // nearer cascades keep the surfaces' resolution.
    var splits = pssm_splits(d_near, d_far);
    splits.w = max(splits.w, bounds_params.media_reach);
    depth_bounds[0] = splits;
}
