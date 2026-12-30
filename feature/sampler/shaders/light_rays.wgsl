//!use light_list
//!use light_incidence
//!use light_shapes
//!use frame_sky
//!use frame_ray_stream
//!use frame_ray_surface
//!use frame_surface
//!use frame_hash
//!use frame_light_samples
//!use frame_light_records
//!use frame_light_tree
//!use sun_transmittance
// The lights' tracer (`helio_pass_light_sampler::tracer`): the rays of a
// stream that meets lights (`Stream::meeting_lights`) against the lights'
// own surfaces, so a BSDF-sampled ray can find a rect light's face or a
// sun's disc and the light's density at its direction has a meaning.
//
// - `light_rays_nearest`: the frame's light tree's nodes whose box the ray
//   crosses are walked (a stack, nearest child first), and each leaf that is
//   one of the lights with an extent is met analytically (`light_shape_hit`,
//   on a side that emits toward the ray's origin, in the ray's space); a ray
//   that met nothing nearer and goes toward a sun's disc meets it at its
//   whole length (a miss's direction). The nearer of that and the row's hit
//   stands (`scene_nearest`); the payload is the light's row. A ray that does
//   not ask for them (`RAY_MASK_LIGHTS`) passes them all, one that asks for no
//   mover those that may move.
// - `light_rays_surface`: every row whose hit stayed the lights' gets the
//   light's surface: black, no reflectance, emitting what a light sample of
//   that direction carries times its density (`light_seen`, the clouds'
//   transmittance on the sun as the sampler takes it).
// - `light_rays_density`: a density question about a hit on a light
//   (`LightPdfQuery`): the tree's probability of the light's record at the
//   question's point times the light's density of the direction
//   (`light_shape_pdf`), what the sampler would have drawn it with.
//
// No occlusion: lights cast no shadow.

// `eye`: the frame's eye (frame space). `info`: x this tracer's id, y the
// lights' sampler's number.
struct Params {
    eye: vec4<f32>,
    info: vec4<u32>,
}

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> lights: array<GpuLight>;
@group(0) @binding(2) var<storage, read> header: RayStreamHeader;
@group(0) @binding(3) var<storage, read> rays: array<SceneRay>;
@group(0) @binding(4) var<storage, read_write> hits: array<SceneHit>;
@group(0) @binding(5) var<storage, read_write> surfaces: array<SceneSurface>;
@group(0) @binding(6) var<storage, read> light_tree_nodes: array<LightTreeNode>;
@group(0) @binding(7) var<storage, read> light_tree_leaves: array<u32>;
@group(0) @binding(8) var<storage, read> light_tree_info: LightTreeInfo;
@group(0) @binding(9) var<storage, read> pdf_queries: array<LightPdfQuery>;
@group(0) @binding(10) var<storage, read_write> densities: array<f32>;
@group(0) @binding(11) var<uniform> sky_frame: SkyFrame;
@group(0) @binding(12) var ies_textures: texture_2d_array<f32>;
@group(0) @binding(13) var ies_sampler: sampler;
@group(0) @binding(14) var sun_transmittance_map: texture_2d<f32>;
@group(0) @binding(15) var<uniform> sun_transmittance_frame: SunTransmittanceFrame;
@group(0) @binding(16) var<storage, read_write> pdf_radiances: array<vec4<f32>>;

// The deepest walk (the tree's depth is at most 96).
const STACK: u32 = 96u;

// Where the ray `o + t d` enters and leaves box `lo..hi` (`inv` = 1/d).
fn box_span(o: vec3<f32>, inv: vec3<f32>, lo: vec3<f32>, hi: vec3<f32>) -> vec2<f32> {
    let a = (lo - o) * inv;
    let b = (hi - o) * inv;
    let near = min(a, b);
    let far = max(a, b);
    return vec2<f32>(max(max(near.x, near.y), max(near.z, 0.0)), min(far.x, min(far.y, far.z)));
}

// The light of leaf node `n` if it is one of this sampler's with an extent
// (its row), else none.
fn leaf_light(n: LightTreeNode) -> u32 {
    if light_id_sampler(n.first) != params.info.y { return 0xffffffffu; }
    let row = light_id_local(n.first);
    if row >= arrayLength(&lights) { return 0xffffffffu; }
    return row;
}

// Whether the ray sees `light`: in its space, of the casters it asks for.
fn sees_light(ray: SceneRay, light: GpuLight) -> bool {
    return scene_ray_sees_space(ray, light_space(light))
        && (!light_is_movable(light) || (scene_ray_mask(ray) & RAY_MASK_MOVABLE) != 0u);
}

// The nearest light's surface a ray meets (its row, 0xffffffff: none, and
// distance).
struct Met {
    row: u32,
    t: f32,
}

// The nearest light's surface the ray meets before `reach`.
fn nearest_light(ray: SceneRay, reach: f32) -> Met {
    var best = reach;
    var row = 0xffffffffu;
    if light_tree_info.finite == 0u { return Met(row, best); }
    let inv = 1.0 / select(ray.dir, vec3<f32>(1e-30), ray.dir == vec3<f32>(0.0));
    var stack: array<u32, STACK>;
    var top = 1u;
    stack[0] = light_tree_info.root;
    for (var steps = 0u; steps < 4096u && top > 0u; steps++) {
        top -= 1u;
        let n = light_tree_nodes[stack[top]];
        if !(n.power > 0.0) { continue; }
        let span = box_span(ray.origin, inv, n.lo, n.hi);
        if span.x > span.y || span.x >= best { continue; }
        if (n.second & LIGHT_TREE_LEAF) != 0u {
            let r = leaf_light(n);
            if r == 0xffffffffu { continue; }
            let light = lights[r];
            if !light_has_extent(light) || !sees_light(ray, light) { continue; }
            let h = light_shape_hit(light, ray.origin, ray.dir);
            if h.t > 0.0 && h.t < best && h.cos_l > 0.0 && any(light_shape_radiance(light, ray.origin) > vec3<f32>(0.0)) {
                best = h.t;
                row = r;
            }
            continue;
        }
        if top + 2u > STACK { continue; }
        // The nearer child last, so it is walked first.
        let a = light_tree_nodes[n.first];
        let b = light_tree_nodes[n.second];
        let sa = box_span(ray.origin, inv, a.lo, a.hi).x;
        let sb = box_span(ray.origin, inv, b.lo, b.hi).x;
        if sa <= sb {
            stack[top] = n.second;
            stack[top + 1u] = n.first;
        } else {
            stack[top] = n.first;
            stack[top + 1u] = n.second;
        }
        top += 2u;
    }
    return Met(row, best);
}

// The sun whose disc a ray along `dir` meets (its row; 0xffffffff: none).
fn disc_light(ray: SceneRay) -> u32 {
    let first = light_tree_info.leaf_base + light_tree_info.finite;
    for (var k = 0u; k < light_tree_info.infinite; k++) {
        let r = leaf_light(light_tree_nodes[first + k]);
        if r == 0xffffffffu { continue; }
        let light = lights[r];
        if light_disc_hit(light, ray.dir) && sees_light(ray, light) { return r; }
    }
    return 0xffffffffu;
}

@compute @workgroup_size(RAY_STREAM_GROUP)
fn light_rays_nearest(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = ray_stream_row(id);
    if i >= header.count || i >= arrayLength(&rays) { return; }
    let ray = rays[i];
    if (scene_ray_mask(ray) & RAY_MASK_LIGHTS) == 0u { return; }
    let held = hits[i];
    let reach = scene_hit_reach(ray, held);
    let found = nearest_light(ray, reach);
    if found.row != 0xffffffffu {
        hits[i] = scene_nearest(params.info.x, found.t, false, found.row, 0u, 0u);
        return;
    }
    // Nothing met yet: a sun's disc at the ray's whole length.
    if held.t <= 0.0 {
        let sun = disc_light(ray);
        if sun != 0xffffffffu { hits[i] = scene_nearest(params.info.x, ray.t_max, false, sun, 0u, 0u); }
    }
}

// The radiance a ray from `o` along `dir` sees of light row `row`, in linear
// `f32` directly from the light's sampler (never clamped by `SceneSurface`).
fn seen_radiance(row: u32, o: vec3<f32>, dir: vec3<f32>) -> vec3<f32> {
    let light = lights[row];
    var radiance = light_seen(light, o, dir, params.eye.xyz);
    if light.light_type == LIGHT_DIRECTIONAL {
        // What the media take from the sun, as the sampler takes it.
        radiance *= sun_transmittance_towards(normalize(-light.direction_outer.xyz), o - params.eye.xyz);
    }
    return radiance;
}

// What a ray from `o` along `dir` sees of light row `row`: its radiance and
// the normal it met (toward the ray).
fn seen(row: u32, o: vec3<f32>, dir: vec3<f32>) -> SurfaceData {
    let light = lights[row];
    let radiance = seen_radiance(row, o, dir);
    var n = -dir;
    if light.light_type != LIGHT_DIRECTIONAL {
        let h = light_shape_hit(light, o, dir);
        if h.t > 0.0 { n = h.n; }
    }
    var s = surface_data(vec3<f32>(0.0), n, 1.0, 0.0, radiance);
    s.specular_f0 = vec3<f32>(0.0);
    return s;
}

@compute @workgroup_size(RAY_STREAM_GROUP)
fn light_rays_surface(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = ray_stream_row(id);
    if i >= header.count || i >= arrayLength(&rays) { return; }
    let hit = hits[i];
    if hit.t <= 0.0 || scene_hit_tracer(hit) != params.info.x { return; }
    let row = scene_hit_payload(hit);
    if row >= arrayLength(&lights) { return; }
    let ray = rays[i];
    let s = seen(row, ray.origin, ray.dir);
    surfaces[i] = scene_surface_pack(s, s.normal);
}

@compute @workgroup_size(RAY_STREAM_GROUP)
fn light_rays_density(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = ray_stream_row(id);
    if i >= header.count { return; }
    let question = pdf_queries[i];
    let hit = hits[question.row];
    if hit.t <= 0.0 || scene_hit_tracer(hit) != params.info.x { return; }
    let row = scene_hit_payload(hit);
    if row >= arrayLength(&lights) { return; }
    let q = light_pdf_query_point(question);
    let chosen = light_tree_probability(q, light_tree_record(params.info.y, row));
    let ray = rays[question.row];
    densities[i] = chosen * light_shape_pdf(lights[row], q.position, ray.dir);
    // As the sampler's own draws give it to the point (`lights_share`).
    let share = select(1.0, lights[row].indirect_intensity, light_query_is_bounced(q));
    pdf_radiances[i] = vec4<f32>(seen_radiance(row, ray.origin, ray.dir) * share, 1.0);
}
