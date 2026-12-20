//!use light_list
//!use light_incidence
//!use light_shapes
//!use frame_sky
//!use frame_ray_stream
//!use frame_hash
//!use frame_light_samples
//!use frame_light_records
// The lights' records (`helio_pass_light_sampler::LightRecordsPass`): one
// record a light-list row, at its row (the row is the light instance's,
// stable while the light lives), for the frame's light tree. Written on a
// frame the light list or the frame's origin changed; each row's record is
// compared with the one it replaces (moved by the origin move) and listed
// when it changed, the set flagged when a light appeared, left, or turned
// between local and directional.

// `rows`: the light list's rows. `sampler`: this sampler's number.
// `moved`: 1 on an origin move, `delta` its shift of frame positions.
// `direct_budget`: top infinite lights handled directly (flagged with
// `LIGHT_RECORD_DIRECT_INFINITE`).
struct Params {
    rows: u32,
    sampler: u32,
    moved: u32,
    direct_budget: u32,
    delta: vec4<f32>,
}

struct InfiniteCandidate {
    row: u32,
    power_bits: u32,
    // bit 0: live infinite (`is_inf && power > 0`); bit 1: was budgeted;
    // bit 2: already emitted to `changes`; bit 3: picked for `direct_budget`.
    state: u32,
    _pad: u32,
}

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> lights: array<GpuLight>;
@group(0) @binding(2) var<storage, read_write> records: array<LightRecord>;
// How many changed, whether the set changed, then the changed rows.
@group(0) @binding(3) var<storage, read_write> changes: array<atomic<u32>>;
// `met[0]`: lights a ray can meet; `met[1]`: tracked infinite candidates;
// `met[2]`: live local lights; `met[3]`: live directional lights.
@group(0) @binding(4) var<storage, read_write> met: array<atomic<u32>, 4>;
@group(0) @binding(5) var<storage, read_write> infinite_candidates: array<InfiniteCandidate>;
// Declared for the shapes' snippet; this pass samples nothing.
@group(1) @binding(0) var<uniform> sky_frame: SkyFrame;
@group(1) @binding(1) var ies_textures: texture_2d_array<f32>;
@group(1) @binding(2) var ies_sampler: sampler;

// Light-list row `row`'s record: its shape's bounding box, its axial
// intensity's luminance, its range from the centre, its cones (a point,
// sphere or tube light emits every way; a spot within its outer cone; a rect
// or disk over its face's hemisphere, both faces when two-sided; a
// directional light from its disc), its space slot. No light (black, no
// range, no direction): power 0, and never an infinite record: an empty row
// of the list is zeroed, which reads as a directional light, and counted as
// infinite the empty rows would fill the budget's candidates (dropping the
// real sun) and every choice would walk them.
fn record_of(light: GpuLight, row: u32) -> LightRecord {
    let id = light_id(params.sampler, row);
    let power = light_luminance(light.color_intensity.rgb) * light.color_intensity.w;
    let live = light.color_intensity.w > 0.0 && any(light.color_intensity.rgb > vec3<f32>(0.0)) && power > 0.0;
    let slot = light_space(light);
    var flags = select(LIGHT_RECORD_DELTA, 0u, light_has_extent(light));
    if light.light_type == LIGHT_DIRECTIONAL {
        let towards = -light.direction_outer.xyz;
        let lit = live && dot(towards, towards) > 0.0;
        let axis = scene_pack_unit(select(vec3<f32>(0.0, 0.0, 1.0), normalize(towards), lit));
        if !lit {
            return LightRecord(vec3<f32>(0.0), 0.0, vec3<f32>(0.0), 0.0, axis, light_record_cones(1.0, 0.0), id, light_record_info(flags, slot));
        }
        return LightRecord(vec3<f32>(0.0), power, vec3<f32>(0.0), LIGHT_RECORD_FAR, axis, light_record_cones(cos(light.shape.y), 0.0), id, light_record_info(flags | LIGHT_RECORD_INFINITE, slot));
    }
    let c = light.position_range.xyz;
    let range = light.position_range.w;
    let bound = vec3<f32>(light_shape_bound_radius(light));
    let along = light.direction_outer.xyz;
    let axis = scene_pack_unit(select(vec3<f32>(0.0, 0.0, 1.0), normalize(along), dot(along, along) > 0.0));
    let kind = light_shape(light);
    let flat = kind == LIGHT_SHAPE_RECT || kind == LIGHT_SHAPE_DISK;
    let spot = light.light_type == LIGHT_SPOT;
    var cos_o = -1.0;
    var cos_e = 0.0;
    if flat || spot {
        cos_o = 1.0;
        cos_e = select(0.0, light.direction_outer.w, spot);
        if flat { cos_e = max(cos_e, 0.0); }
    }
    if flat && light.tangent.w > 0.5 { flags |= LIGHT_RECORD_TWO_SIDED; }
    let power_live = select(0.0, power, live && range > 0.0);
    return LightRecord(c - bound, power_live, c + bound, range, axis, light_record_cones(cos_o, cos_e), id, light_record_info(flags, slot));
}

// Whether two positions are one, up to the rounding an origin move gives
// (the moved record is the old one plus the shift; the new one is the
// light's world position less the new origin).
fn same_place(a: vec3<f32>, b: vec3<f32>) -> bool {
    if params.moved == 0u { return all(a == b); }
    let scale = max(max(abs(a), abs(b)), vec3<f32>(1.0));
    return all(abs(a - b) <= 2e-6 * scale);
}

@compute @workgroup_size(64)
fn light_records(@builtin(global_invocation_id) id: vec3<u32>) {
    let row = id.x;
    if row >= params.rows { return; }
    var fresh = record_of(lights[row], row);
    if fresh.power > 0.0 && (light_record_flags(fresh.info) & LIGHT_RECORD_DELTA) == 0u {
        atomicAdd(&met[0], 1u);
    }
    var held = records[row];
    let infinite = (light_record_flags(held.info) & LIGHT_RECORD_INFINITE) != 0u;
    if params.moved != 0u && !infinite {
        held.lo += params.delta.xyz;
        held.hi += params.delta.xyz;
    }
    let is_inf = (light_record_flags(fresh.info) & LIGHT_RECORD_INFINITE) != 0u;
    if fresh.power > 0.0 {
        if is_inf {
            atomicAdd(&met[3], 1u);
        } else {
            atomicAdd(&met[2], 1u);
        }
    }
    let was_budgeted = (light_record_flags(held.info) & LIGHT_RECORD_DIRECT_INFINITE) != 0u;
    let held_info = held.info & ~LIGHT_RECORD_DIRECT_INFINITE;
    records[row] = fresh;
    let same = same_place(held.lo, fresh.lo) && same_place(held.hi, fresh.hi) && held.power == fresh.power
        && held.range == fresh.range && held.axis == fresh.axis && held.cones == fresh.cones
        && held.light == fresh.light && held_info == fresh.info;
    var emitted = false;
    if !same {
        emitted = true;
        let lived = held.power > 0.0;
        let lives = fresh.power > 0.0;
        let turned = (held.info ^ fresh.info) & LIGHT_RECORD_INFINITE;
        if lived != lives || turned != 0u {
            atomicStore(&changes[1], 1u);
        }
        let at = atomicAdd(&changes[0], 1u);
        atomicStore(&changes[4u + at], row);
    }
    if is_inf || was_budgeted {
        let idx = atomicAdd(&met[1], 1u);
        if idx < arrayLength(&infinite_candidates) {
            let live_inf = is_inf && fresh.power > 0.0;
            let state = u32(live_inf) | (u32(was_budgeted) << 1u) | (u32(emitted) << 2u);
            infinite_candidates[idx] = InfiniteCandidate(row, bitcast<u32>(fresh.power), state, 0u);
        }
    }
}

@compute @workgroup_size(1)
fn light_records_budget() {
    let count = min(atomicLoad(&met[1]), arrayLength(&infinite_candidates));
    if count == 0u {
        return;
    }
    let budget = params.direct_budget;
    for (var k = 0u; k < budget; k++) {
        var best_idx = 0xffffffffu;
        var best_power = -1.0;
        var best_row = 0xffffffffu;
        for (var i = 0u; i < count; i++) {
            let c = infinite_candidates[i];
            let live_inf = (c.state & 1u) != 0u;
            let picked = (c.state & 8u) != 0u;
            if !live_inf || picked {
                continue;
            }
            let p = bitcast<f32>(c.power_bits);
            if p > best_power || (p == best_power && c.row < best_row) {
                best_power = p;
                best_idx = i;
                best_row = c.row;
            }
        }
        if best_idx == 0xffffffffu {
            break;
        }
        infinite_candidates[best_idx].state |= 8u;
    }
    for (var i = 0u; i < count; i++) {
        let c = infinite_candidates[i];
        let live_inf = (c.state & 1u) != 0u;
        let was_budgeted = (c.state & 2u) != 0u;
        let already_changed = (c.state & 4u) != 0u;
        let now_budgeted = live_inf && (c.state & 8u) != 0u;
        if now_budgeted {
            records[c.row].info |= LIGHT_RECORD_DIRECT_INFINITE;
        }
        if !already_changed && now_budgeted != was_budgeted {
            let at = atomicAdd(&changes[0], 1u);
            atomicStore(&changes[4u + at], c.row);
        }
    }
}
