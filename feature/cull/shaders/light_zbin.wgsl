//!use helio_prelude
//!use light_list

/// Three-stage O(lights) GPU z-binned light culler with per-tile bitmasks:
///
/// 1. `zbin_prep` (O(light_rows)): filters live lights, records directional
///    lights into the header table, records all live local lights into the
///    remapped section (for portal-remapped pixels), frustum-culls and projects
///    visible local lights to screen tiles (analytical sphere tangent planes)
///    and logarithmic z-bins, and counts per-min-bin histogram buckets.
/// 2. `zbin_prefix` (1 workgroup of 64): exclusive prefix sum over the 64 z-bin
///    counts, initializes z-bin `(min, max)` sentinels, writes the header words
///    into `zbin_data[0..16]`, and writes the indirect dispatch for stage 3.
/// 3. `zbin_scatter` (indirect O(visible_lights)): scatters visible local lights
///    into sorted order by `min_bin`, updates `zbins[b]` `(min, max)` for every
///    overlapped bin `b`, sets each light's bit in `tile_masks`, and increments
///    per-16px-tile `tile_light_counts` for the perf overlay / cost view.

struct ZBinCullParams {
    num_tiles_x:      u32,
    num_tiles_y:      u32,
    tile_shift:       u32,
    words_per_tile:   u32,
    num_lights:       u32,
    max_local:        u32,
    screen_width:     u32,
    screen_height:    u32,
    counts_tiles_x:   u32,
    counts_tiles_y:   u32,
    sorted_offset:    u32,
    masks_offset:     u32,
    remapped_offset:  u32,
    z_bin_count:      u32,
    z_near:           f32,
    z_far:            f32,
    z_inv_log_span:   f32,
    _pad0:            u32,
    _pad1:            u32,
    _pad2:            u32,
}

struct VisibleLight {
    light_idx:   u32,
    min_max_bin: u32, // low 16: min_bin, high 16: max_bin
    tile_x:      u32, // low 16: tx_min, high 16: tx_max
    tile_y:      u32, // low 16: ty_min, high 16: ty_max
}

@group(0) @binding(0) var<storage, read>       cameras:           array<Camera, 2>;
@group(0) @binding(1) var<uniform>             params:            ZBinCullParams;
@group(0) @binding(2) var<storage, read>       lights:            array<GpuLight>;
@group(0) @binding(3) var<storage, read_write> zbin_data:         array<atomic<u32>>;
@group(0) @binding(4) var<storage, read_write> visible_lights:    array<VisibleLight>;
@group(0) @binding(5) var<storage, read_write> bin_counts:        array<atomic<u32>>;
@group(0) @binding(6) var<storage, read_write> bin_offsets:       array<atomic<u32>>;
@group(0) @binding(7) var<storage, read_write> tile_light_counts: array<atomic<u32>>;
// Bound only by `zbin_prefix` so `zbin_scatter` can dispatch indirectly from
// `scatter_indirect` in a separate compute pass with no STORAGE + INDIRECT
// usage conflict.
@group(1) @binding(0) var<storage, read_write> scatter_indirect:  array<u32>;

const DIR_OFFSET: u32 = 16u;
const DIR_CAPACITY: u32 = 32u;
const BINS_OFFSET: u32 = 48u;
const ZBIN_COUNT: u32 = 64u;

fn view_z_to_bin(view_z: f32) -> u32 {
    let z = max(view_z, params.z_near);
    let b = floor(log2(z / params.z_near) * params.z_inv_log_span);
    return u32(clamp(b, 0.0, f32(params.z_bin_count - 1u)));
}

// Analytical NDC interval `[min_ndc, max_ndc]` of a sphere of radius `r` at
// `(coord, cz)` (where `cz > r > 0` in front of the camera) projected with
// perspective scale `scale` (`proj[0][0]` or `proj[1][1]`) and off-center term
// `center_offset` (`proj[2][0]` or `proj[2][1]`).
fn project_sphere_axis(coord: f32, cz: f32, r: f32, scale: f32, center_offset: f32) -> vec2<f32> {
    let d2 = coord * coord + cz * cz;
    let r2 = r * r;
    if r2 >= d2 {
        return vec2<f32>(-1.0, 1.0);
    }
    let t = sqrt(d2 - r2);
    let inv_d2 = 1.0 / d2;
    let x_l = (coord * t - cz * r) * inv_d2;
    let z_l = (cz * t + coord * r) * inv_d2;
    let x_r = (coord * t + cz * r) * inv_d2;
    let z_r = (cz * t - coord * r) * inv_d2;

    var lo = -2.0;
    var hi = 2.0;
    if z_l > 1e-5 {
        lo = (x_l / z_l) * scale - center_offset;
    } else if scale < 0.0 {
        lo = 2.0;
    }
    if z_r > 1e-5 {
        hi = (x_r / z_r) * scale - center_offset;
    } else if scale < 0.0 {
        hi = -2.0;
    }
    return vec2<f32>(min(lo, hi), max(lo, hi));
}

// ── Stage 1: O(light_rows) classify, cull, project & histogram ───────────────

@compute @workgroup_size(256)
fn zbin_prep(@builtin(global_invocation_id) gid: vec3<u32>) {
    let light_idx = gid.x;
    if light_idx >= params.num_lights { return; }

    let light = lights[light_idx];
    if light.color_intensity.w <= 0.0 { return; }

    if light.light_type == LIGHT_DIRECTIONAL {
        let slot = atomicAdd(&zbin_data[4u], 1u);
        if slot < DIR_CAPACITY {
            atomicStore(&zbin_data[DIR_OFFSET + slot], light_idx);
        }
        return;
    }

    // Record every live local light for portal-remapped pixels.
    let rslot = atomicAdd(&zbin_data[6u], 1u);
    if rslot < params.max_local {
        atomicStore(&zbin_data[params.remapped_offset + rslot], light_idx);
    }

    // Coordinate space filter for the view's own screen tiles.
    let cam_space = cameras[0].view_info.w;
    if cam_space != 0u && light_space(light) != cam_space - 1u {
        return;
    }

    let radius = max(light.position_range.w, 0.01);
    let v = (cameras[0].view * vec4<f32>(light.position_range.xyz, 1.0)).xyz;
    let cz = -v.z;

    if cz + radius < params.z_near || cz - radius > params.z_far {
        return;
    }

    var tx_min = 0u;
    var tx_max = params.num_tiles_x - 1u;
    var ty_min = 0u;
    var ty_max = params.num_tiles_y - 1u;

    if cz - radius > params.z_near {
        let ndc_x = project_sphere_axis(v.x, cz, radius, cameras[0].proj[0][0], cameras[0].proj[2][0]);
        let ndc_y = project_sphere_axis(v.y, cz, radius, cameras[0].proj[1][1], cameras[0].proj[2][1]);
        if ndc_x.y < -1.0 || ndc_x.x > 1.0 || ndc_y.y < -1.0 || ndc_y.x > 1.0 {
            return;
        }
        let uv_x_min = clamp(ndc_x.x * 0.5 + 0.5, 0.0, 1.0);
        let uv_x_max = clamp(ndc_x.y * 0.5 + 0.5, 0.0, 1.0);
        // NDC +Y is top of screen (UV Y = 0), NDC -Y is bottom (UV Y = 1).
        let uv_y_min = clamp(0.5 - ndc_y.y * 0.5, 0.0, 1.0);
        let uv_y_max = clamp(0.5 - ndc_y.x * 0.5, 0.0, 1.0);

        let sw = f32(params.screen_width);
        let sh = f32(params.screen_height);
        let px_min_x = u32(max(floor(uv_x_min * sw) - 1.0, 0.0));
        let px_max_x = u32(min(ceil(uv_x_max * sw) + 1.0, max(sw - 1.0, 0.0)));
        let px_min_y = u32(max(floor(uv_y_min * sh) - 1.0, 0.0));
        let px_max_y = u32(min(ceil(uv_y_max * sh) + 1.0, max(sh - 1.0, 0.0)));

        tx_min = min(px_min_x >> params.tile_shift, params.num_tiles_x - 1u);
        tx_max = min(px_max_x >> params.tile_shift, params.num_tiles_x - 1u);
        ty_min = min(px_min_y >> params.tile_shift, params.num_tiles_y - 1u);
        ty_max = min(px_max_y >> params.tile_shift, params.num_tiles_y - 1u);
    }

    let min_bin = view_z_to_bin(max(cz - radius, params.z_near));
    let max_bin = view_z_to_bin(min(cz + radius, params.z_far));

    let vslot = atomicAdd(&zbin_data[5u], 1u);
    if vslot < params.max_local {
        visible_lights[vslot] = VisibleLight(
            light_idx,
            min_bin | (max_bin << 16u),
            tx_min | (tx_max << 16u),
            ty_min | (ty_max << 16u),
        );
        atomicAdd(&bin_counts[min_bin], 1u);
    }
}

// ── Stage 2: 1-workgroup prefix sum, header finalize & indirect dispatch ────

var<workgroup> wg_prefix: array<u32, 64>;

@compute @workgroup_size(64)
fn zbin_prefix(@builtin(local_invocation_id) lid: vec3<u32>) {
    let b = lid.x;
    let count = atomicLoad(&bin_counts[b]);
    wg_prefix[b] = count;
    workgroupBarrier();

    // Inclusive Hillis-Steele scan across 64 bins.
    for (var stride = 1u; stride < 64u; stride <<= 1u) {
        var add = 0u;
        if b >= stride {
            add = wg_prefix[b - stride];
        }
        workgroupBarrier();
        wg_prefix[b] += add;
        workgroupBarrier();
    }

    let exclusive = wg_prefix[b] - count;
    atomicStore(&bin_offsets[b], exclusive);

    // Initialize z-bin range sentinels (min = 0xffffffff, max = 0).
    atomicStore(&zbin_data[BINS_OFFSET + b * 2u], 0xffffffffu);
    atomicStore(&zbin_data[BINS_OFFSET + b * 2u + 1u], 0u);

    if b == 0u {
        let dir_count = min(atomicLoad(&zbin_data[4u]), DIR_CAPACITY);
        let local_count = min(atomicLoad(&zbin_data[5u]), params.max_local);
        let remapped_count = min(atomicLoad(&zbin_data[6u]), params.max_local);

        atomicStore(&zbin_data[0u], params.num_tiles_x);
        atomicStore(&zbin_data[1u], params.num_tiles_y);
        atomicStore(&zbin_data[2u], params.tile_shift);
        atomicStore(&zbin_data[3u], params.words_per_tile);
        atomicStore(&zbin_data[4u], dir_count);
        atomicStore(&zbin_data[5u], local_count);
        atomicStore(&zbin_data[6u], remapped_count);
        atomicStore(&zbin_data[7u], params.z_bin_count);
        atomicStore(&zbin_data[8u], bitcast<u32>(params.z_near));
        atomicStore(&zbin_data[9u], bitcast<u32>(params.z_inv_log_span));
        atomicStore(&zbin_data[10u], params.sorted_offset);
        atomicStore(&zbin_data[11u], params.masks_offset);
        atomicStore(&zbin_data[12u], params.remapped_offset);
        atomicStore(&zbin_data[13u], 0u);
        atomicStore(&zbin_data[14u], 0u);
        atomicStore(&zbin_data[15u], 0u);

        scatter_indirect[0u] = (local_count + 63u) / 64u;
        scatter_indirect[1u] = 1u;
        scatter_indirect[2u] = 1u;
    }
}

// ── Stage 2b: seed per-16px-tile counts with dir_count ──────────────────────

@compute @workgroup_size(64)
fn zbin_seed_counts(@builtin(global_invocation_id) gid: vec3<u32>) {
    let total = params.counts_tiles_x * params.counts_tiles_y;
    if gid.x >= total { return; }
    let dir_count = atomicLoad(&zbin_data[4u]);
    atomicStore(&tile_light_counts[gid.x], dir_count);
}

// ── Stage 3: indirect O(visible_lights) sort scatter & bitmask stamp ────────

@compute @workgroup_size(64)
fn zbin_scatter(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    let local_count = atomicLoad(&zbin_data[5u]);
    if idx >= local_count { return; }

    let v = visible_lights[idx];
    let min_bin = v.min_max_bin & 0xffffu;
    let max_bin = v.min_max_bin >> 16u;
    let tx_min = v.tile_x & 0xffffu;
    let tx_max = v.tile_x >> 16u;
    let ty_min = v.tile_y & 0xffffu;
    let ty_max = v.tile_y >> 16u;

    let s = atomicAdd(&bin_offsets[min_bin], 1u);
    if s >= params.max_local { return; }

    atomicStore(&zbin_data[params.sorted_offset + s], v.light_idx);

    for (var b = min_bin; b <= max_bin; b++) {
        atomicMin(&zbin_data[BINS_OFFSET + b * 2u], s);
        atomicMax(&zbin_data[BINS_OFFSET + b * 2u + 1u], s);
    }

    let word = s >> 5u;
    let bit = 1u << (s & 31u);
    let extra_shift = select(0u, params.tile_shift - 4u, params.tile_shift > 4u);
    let scale = 1u << extra_shift;

    for (var ty = ty_min; ty <= ty_max; ty++) {
        let row_base = ty * params.num_tiles_x;
        for (var tx = tx_min; tx <= tx_max; tx++) {
            let tile = row_base + tx;
            atomicOr(&zbin_data[params.masks_offset + tile * params.words_per_tile + word], bit);
            if extra_shift == 0u {
                atomicAdd(&tile_light_counts[tile], 1u);
            } else {
                let cy0 = ty * scale;
                let cy1 = min(cy0 + scale, params.counts_tiles_y);
                let cx0 = tx * scale;
                let cx1 = min(cx0 + scale, params.counts_tiles_x);
                for (var cy = cy0; cy < cy1; cy++) {
                    for (var cx = cx0; cx < cx1; cx++) {
                        atomicAdd(&tile_light_counts[cy * params.counts_tiles_x + cx], 1u);
                    }
                }
            }
        }
    }
}
