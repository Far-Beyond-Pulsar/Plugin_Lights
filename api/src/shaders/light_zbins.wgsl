// Z-binned light list + screen-tile bitmasks (`helio_light_api`, `//!use light_zbins`).
//
// Readers bind `light_zbin_data: array<u32>` (one storage buffer). All header
// offsets, directional indices, 64 logarithmic z-bins, sorted local indices,
// tile bitmasks, and portal-remapped live local indices live in this one
// buffer, supporting unlimited overlapping lights per tile with zero CPU
// readback and O(lights) GPU culling.

const LIGHT_ZBIN_DIR_OFFSET: u32 = 16u;
const LIGHT_ZBIN_BINS_OFFSET: u32 = 48u;
const LIGHT_ZBINS_COUNT: u32 = 64u;
// What bounds every reader's loops over the lists (`helio_light_api::
// LIGHT_ZBIN_DIR_CAPACITY` and `LIGHT_ZBIN_MAX_LOCAL`): the culler never
// writes more, so they only cut a header that is not the culler's.
const LIGHT_ZBIN_DIR_CAPACITY: u32 = 32u;
const LIGHT_ZBIN_MAX_LOCAL: u32 = 65536u;

struct LightZBinHeader {
    num_tiles_x:     u32,
    num_tiles_y:     u32,
    tile_shift:      u32,
    words_per_tile:  u32,
    dir_count:       u32,
    local_count:     u32,
    remapped_count:  u32,
    z_bin_count:     u32,
    z_near:          f32,
    z_inv_log_span:  f32,
    sorted_offset:   u32,
    masks_offset:    u32,
    remapped_offset: u32,
}

fn light_zbin_header() -> LightZBinHeader {
    if arrayLength(&light_zbin_data) < 176u {
        return LightZBinHeader(0u, 0u, 4u, 0u, 0u, 0u, 0u, 64u, 0.1, 1.0, 176u, 176u, 176u);
    }
    return LightZBinHeader(
        light_zbin_data[0u],
        light_zbin_data[1u],
        light_zbin_data[2u],
        min(light_zbin_data[3u], LIGHT_ZBIN_MAX_LOCAL / 32u),
        min(light_zbin_data[4u], LIGHT_ZBIN_DIR_CAPACITY),
        min(light_zbin_data[5u], LIGHT_ZBIN_MAX_LOCAL),
        min(light_zbin_data[6u], LIGHT_ZBIN_MAX_LOCAL),
        light_zbin_data[7u],
        bitcast<f32>(light_zbin_data[8u]),
        bitcast<f32>(light_zbin_data[9u]),
        light_zbin_data[10u],
        light_zbin_data[11u],
        light_zbin_data[12u],
    );
}

fn light_zbin_dir_index(i: u32) -> u32 {
    return light_zbin_data[LIGHT_ZBIN_DIR_OFFSET + i];
}

// The tile of the pixel at `frag_xy`, for `light_zbin_tile_word`: its column in
// the low 16 bits, its row in the high 16.
fn light_zbin_tile(h: LightZBinHeader, frag_xy: vec2<f32>) -> u32 {
    let tx = min(u32(max(frag_xy.x, 0.0)) >> h.tile_shift, max(h.num_tiles_x, 1u) - 1u);
    let ty = min(u32(max(frag_xy.y, 0.0)) >> h.tile_shift, max(h.num_tiles_y, 1u) - 1u);
    return tx | (ty << 16u);
}

// Positive camera-forward view depth `view_z` -> z-bin index `[0, z_bin_count - 1]`.
fn light_zbin_of(h: LightZBinHeader, view_z: f32) -> u32 {
    let z = max(view_z, h.z_near);
    let b = floor(log2(z / h.z_near) * h.z_inv_log_span);
    return u32(clamp(b, 0.0, f32(max(h.z_bin_count, 1u) - 1u)));
}

// Returns `(min_sorted_idx, max_sorted_idx)` for z-bin `bin`. When `x > y`,
// no local light overlaps this depth slice.
fn light_zbin_range(bin: u32) -> vec2<u32> {
    let base = LIGHT_ZBIN_BINS_OFFSET + bin * 2u;
    return vec2<u32>(light_zbin_data[base], light_zbin_data[base + 1u]);
}

// Bitmask word `word_idx` for `tile`, masked to `[min_sorted, max_sorted]`: the
// lights whose screen rectangle spans both the tile's column and its row.
fn light_zbin_tile_word(h: LightZBinHeader, tile: u32, word_idx: u32, min_sorted: u32, max_sorted: u32) -> u32 {
    let column = tile & 0xffffu;
    let row = h.num_tiles_x + (tile >> 16u);
    var mask = light_zbin_data[h.masks_offset + column * h.words_per_tile + word_idx]
        & light_zbin_data[h.masks_offset + row * h.words_per_tile + word_idx];
    let word_start = word_idx * 32u;
    if min_sorted > word_start {
        let lo = min_sorted - word_start;
        if lo >= 32u { return 0u; }
        mask &= (~0u << lo);
    }
    let word_end = word_start + 31u;
    if max_sorted < word_end {
        let hi = max_sorted - word_start;
        let hi_mask = select((1u << (hi + 1u)) - 1u, 0xffffffffu, hi >= 31u);
        mask &= hi_mask;
    }
    return mask;
}

fn light_zbin_sorted_light(h: LightZBinHeader, sorted_idx: u32) -> u32 {
    return light_zbin_data[h.sorted_offset + sorted_idx];
}

fn light_zbin_remapped_light(h: LightZBinHeader, idx: u32) -> u32 {
    return light_zbin_data[h.remapped_offset + idx];
}

// The lights of one point in words of 32, whichever list they come from, so that
// a reader lights it in one loop with one call (a driver writes a call's whole
// body out at each place that makes it):
//
//     for (var w = 0u; w < walk.words; w++) {
//         var mask = light_zbin_walk_word(h, walk, w);
//         while mask != 0u {
//             let light = light_zbin_walk_light(h, walk, w, countTrailingZeros(mask));
//             mask &= mask - 1u;
//
// The words are the reader's loop, not a "next light" of the walk: neighbouring
// pixels run together, and a word is where those with fewer lights wait for the
// others. Without it they go on apart, each at another light, and pay for every
// kind of light at every step.
struct LightZBinWalk {
    // The lights listed one by one, and the words they fill.
    listed: u32,
    listed_words: u32,
    // All words: theirs, then the tile's.
    words: u32,
    // The tile, its first word, and its depth's first and last sorted light.
    tile: u32,
    first_word: u32,
    range: vec2<u32>,
}

// The directional lights, then the local ones of the tile at `frag_xy` and the depth `view_z`.
fn light_zbin_walk(h: LightZBinHeader, frag_xy: vec2<f32>, view_z: f32) -> LightZBinWalk {
    let listed_words = (h.dir_count + 31u) / 32u;
    var walk = LightZBinWalk(h.dir_count, listed_words, listed_words, 0u, 0u, vec2<u32>(0u));
    if h.local_count == 0u || h.num_tiles_x == 0u || h.words_per_tile == 0u { return walk; }
    let range = light_zbin_range(light_zbin_of(h, view_z));
    if range.x > range.y || range.x >= h.local_count { return walk; }
    walk.range = vec2<u32>(range.x, min(range.y, h.local_count - 1u));
    walk.tile = light_zbin_tile(h, frag_xy);
    walk.first_word = walk.range.x >> 5u;
    walk.words += (walk.range.y >> 5u) - walk.first_word + 1u;
    return walk;
}

// The directional lights, then every local light a portal's other side may see.
fn light_zbin_walk_remapped(h: LightZBinHeader) -> LightZBinWalk {
    let listed = h.dir_count + h.remapped_count;
    let words = (listed + 31u) / 32u;
    return LightZBinWalk(listed, words, words, 0u, 0u, vec2<u32>(0u));
}

// Which of the walk's 32 lights in word `w` there are.
fn light_zbin_walk_word(h: LightZBinHeader, walk: LightZBinWalk, w: u32) -> u32 {
    if w < walk.listed_words {
        let left = walk.listed - w * 32u;
        return select((1u << left) - 1u, 0xffffffffu, left >= 32u);
    }
    return light_zbin_tile_word(h, walk.tile, walk.first_word + w - walk.listed_words, walk.range.x, walk.range.y);
}

// The row of the light at `bit` of the walk's word `w`.
fn light_zbin_walk_light(h: LightZBinHeader, walk: LightZBinWalk, w: u32, bit: u32) -> u32 {
    if w < walk.listed_words {
        let at = w * 32u + bit;
        if at < h.dir_count { return light_zbin_dir_index(at); }
        return light_zbin_remapped_light(h, at - h.dir_count);
    }
    return light_zbin_sorted_light(h, (walk.first_word + w - walk.listed_words) * 32u + bit);
}

// Exact count of lights overlapping `(frag_xy, view_z)` (directional + local).
fn light_zbin_pixel_count(frag_xy: vec2<f32>, view_z: f32) -> u32 {
    let h = light_zbin_header();
    var count = h.dir_count;
    if h.local_count == 0u || h.num_tiles_x == 0u || h.words_per_tile == 0u {
        return count;
    }
    let range = light_zbin_range(light_zbin_of(h, view_z));
    if range.x > range.y || range.x >= h.local_count {
        return count;
    }
    let max_s = min(range.y, h.local_count - 1u);
    let tile = light_zbin_tile(h, frag_xy);
    let w_first = range.x >> 5u;
    let w_last = max_s >> 5u;
    for (var w = w_first; w <= w_last; w++) {
        let mask = light_zbin_tile_word(h, tile, w, range.x, max_s);
        count += countOneBits(mask);
    }
    return count;
}
