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
struct Params {
    rows: u32,
    sampler: u32,
    moved: u32,
    _pad: u32,
    delta: vec4<f32>,
}

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> lights: array<GpuLight>;
@group(0) @binding(2) var<storage, read_write> records: array<LightRecord>;
// How many changed, whether the set changed, then the changed rows.
@group(0) @binding(3) var<storage, read_write> changes: array<atomic<u32>>;
// How many lights a ray can meet (a shaped light or a sun with a disc): the
// lights' tracer runs only while there is one.
@group(0) @binding(4) var<storage, read_write> met: array<atomic<u32>, 4>;
// Declared for the shapes' snippet; this pass samples nothing.
@group(1) @binding(0) var<uniform> sky_frame: SkyFrame;
@group(1) @binding(1) var ies_textures: texture_2d_array<f32>;
@group(1) @binding(2) var ies_sampler: sampler;

// Light-list row `row`'s record: its shape's bounding box, its axial
// intensity's luminance, its range from the centre, its cones (a point,
// sphere or tube light emits every way; a spot within its outer cone; a rect
// or disk over its face's hemisphere, both faces when two-sided; a
// directional light from its disc), its space slot. No light (black, no
// range, no direction): power 0.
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
        return LightRecord(vec3<f32>(0.0), select(0.0, power, lit), vec3<f32>(0.0), LIGHT_RECORD_FAR, axis, light_record_cones(cos(light.shape.y), 0.0), id, light_record_info(flags | LIGHT_RECORD_INFINITE, slot));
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
    let fresh = record_of(lights[row], row);
    if fresh.power > 0.0 && (light_record_flags(fresh.info) & LIGHT_RECORD_DELTA) == 0u {
        atomicAdd(&met[0], 1u);
    }
    var held = records[row];
    let infinite = (light_record_flags(held.info) & LIGHT_RECORD_INFINITE) != 0u;
    if params.moved != 0u && !infinite {
        held.lo += params.delta.xyz;
        held.hi += params.delta.xyz;
    }
    records[row] = fresh;
    let same = same_place(held.lo, fresh.lo) && same_place(held.hi, fresh.hi) && held.power == fresh.power
        && held.range == fresh.range && held.axis == fresh.axis && held.cones == fresh.cones
        && held.light == fresh.light && held.info == fresh.info;
    if same { return; }
    let lived = held.power > 0.0;
    let lives = fresh.power > 0.0;
    let turned = (held.info ^ fresh.info) & LIGHT_RECORD_INFINITE;
    if lived != lives || turned != 0u {
        atomicStore(&changes[1], 1u);
    }
    let at = atomicAdd(&changes[0], 1u);
    atomicStore(&changes[4u + at], row);
}
