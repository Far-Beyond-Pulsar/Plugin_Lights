//!use helio_prelude

/// Reduces a coarse mip (`<= 16x16`) of the previous frame's `HIZ` (farthest)
/// and `HIZ_NEAREST` (nearest) reversed-Z depth pyramids into view-depth PSSM
/// cascade split distances (`depth_bounds[0]`).
///
/// Reversed-Z sky is `0.0`: sky texels are skipped so open sky never collapses
/// the farthest split to infinity or zero. When no non-sky texels exist (first
/// frame, captures without HiZ, or sky-only views), writes the fallback PSSM
/// range `[max(near, 0.5), 1400.0]`. Both ends are quantized onto an 8-steps-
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

const PSSM_LAMBDA: f32 = 0.92;
const FALLBACK_NEAR: f32 = 0.5;
const FALLBACK_FAR: f32 = 1400.0;
const MIN_NEAR: f32 = 0.25;
const MAX_NEAR: f32 = 50.0;
const MIN_SPAN: f32 = 8.0;
const MAX_FAR: f32 = 2000.0;

var<workgroup> wg_max_z: array<f32, 64>;
var<workgroup> wg_min_z: array<f32, 64>;

fn linear_dist_from_ndc(ndc_z: f32) -> f32 {
    let p22 = cameras[0].proj[2][2];
    let p32 = cameras[0].proj[3][2];
    let denom = max(ndc_z + p22, 1e-7);
    return max(abs(p32) / denom, 0.01);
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

@compute @workgroup_size(64)
fn reduce_view_depth(@builtin(local_invocation_id) lid: vec3<u32>) {
    let tid = lid.x;
    let dim_far = textureDimensions(hiz_far, 0);
    let dim_near = textureDimensions(hiz_near, 0);
    let w = max(dim_far.x, dim_near.x);
    let h = max(dim_far.y, dim_near.y);
    let total = w * h;

    // Reversed-Z: larger NDC z = nearer; smaller positive NDC z = farther; 0 = sky.
    var local_max_z = 0.0;
    var local_min_z = 2.0;

    for (var idx = tid; idx < total; idx += 64u) {
        let px = vec2<u32>(idx % w, idx / w);
        if px.x < dim_near.x && px.y < dim_near.y {
            let dn = textureLoad(hiz_near, vec2<i32>(px), 0).r;
            if dn > 1e-6 && dn <= 1.0 {
                local_max_z = max(local_max_z, dn);
                local_min_z = min(local_min_z, dn);
            }
        }
        if px.x < dim_far.x && px.y < dim_far.y {
            let df = textureLoad(hiz_far, vec2<i32>(px), 0).r;
            if df > 1e-6 && df <= 1.0 {
                local_max_z = max(local_max_z, df);
                local_min_z = min(local_min_z, df);
            }
        }
    }

    wg_max_z[tid] = local_max_z;
    wg_min_z[tid] = local_min_z;
    workgroupBarrier();

    for (var stride = 32u; stride > 0u; stride >>= 1u) {
        if tid < stride {
            wg_max_z[tid] = max(wg_max_z[tid], wg_max_z[tid + stride]);
            wg_min_z[tid] = min(wg_min_z[tid], wg_min_z[tid + stride]);
        }
        workgroupBarrier();
    }

    if tid == 0u {
        let cam_near = max(cameras[0].position_near.w, MIN_NEAR);
        let max_z = wg_max_z[0];
        let min_z = wg_min_z[0];
        var d_near = max(cam_near, FALLBACK_NEAR);
        var d_far = FALLBACK_FAR;
        if max_z > 1e-6 && min_z <= 1.0 && min_z <= max_z {
            let measured_near = linear_dist_from_ndc(max_z);
            let measured_far = linear_dist_from_ndc(min_z);
            d_near = clamp(stable_floor(measured_near), cam_near, MAX_NEAR);
            d_far = clamp(stable_ceil(measured_far * 1.1), d_near + MIN_SPAN, MAX_FAR);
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
}
