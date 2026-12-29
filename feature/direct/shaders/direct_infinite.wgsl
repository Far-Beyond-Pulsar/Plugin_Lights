//!use helio_prelude
//!use frame_hash
//!use frame_sampling
//!use frame_ray_stream
//!use frame_light_samples
//!use frame_light_evaluate
//!use frame_surface
//!use frame_denoise_irradiance
//!use frame_denoise_visibility
//!use light_list
//!use frame_history

const DIRECT_INF_FAR_REACH: f32 = 1e6;

struct DirectInfiniteFrame {
    // Internal size, traced size.
    size: vec4<u32>,
    // Block side, frame number, active slots, view coordinate space.
    info: vec4<u32>,
    // x: infinite budget, y: lights sampler id, z: 1 once every tracer
    // answered the frame's rays, w: unused.
    budget: vec4<u32>,
    // View forward axis, pixel_scale.
    forward: vec4<f32>,
    // Eye position (xyz).
    eye: vec4<f32>,
}

struct SelectedInfinite {
    toward: vec4<f32>,
    // x: angular radius (rad), y: bitcast<u32>(1-based light row),
    // z: bitcast<u32>(LightSample::light id), w: unused.
    disk: vec4<f32>,
}

struct InfiniteSelection {
    count: u32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
    lights: array<SelectedInfinite, 32>,
}

@group(0) @binding(0) var<uniform> inf: DirectInfiniteFrame;
@group(0) @binding(1) var<storage, read> cameras: array<Camera>;
@group(0) @binding(2) var gbuf_depth: texture_depth_2d;
@group(0) @binding(3) var gbuf_albedo: texture_2d<f32>;
@group(0) @binding(4) var gbuf_normal: texture_2d<u32>;
@group(0) @binding(5) var gbuf_orm: texture_2d<f32>;
@group(0) @binding(6) var gbuf_specular: texture_2d<u32>;
@group(0) @binding(7) var gbuf_lobes: texture_2d<u32>;
@group(0) @binding(9) var<storage, read> dir_lights: DirectionalLights;
@group(0) @binding(10) var<storage, read_write> selection: InfiniteSelection;
@group(0) @binding(11) var<storage, read_write> dir_vis_lights: array<u32>;
// The rays that are traced, one after another: a pixel that faces away from a
// light, or that it reaches whatever stands between, has none, and its signal
// is written at once. `inf_pixels` says whose a row is (`pixel_row`).
@group(0) @binding(12) var<storage, read_write> inf_rays: array<SceneRay>;
@group(0) @binding(13) var<storage, read_write> inf_hits: array<SceneHit>;
@group(0) @binding(14) var<storage, read_write> inf_pixels: array<u32>;
@group(0) @binding(15) var vis_signals: texture_storage_2d_array<rgba16float, write>;
@group(0) @binding(16) var vis_scales: texture_storage_2d_array<rgba16float, write>;
@group(0) @binding(17) var frame_sampling_scalar: texture_2d_array<u32>;
@group(0) @binding(18) var frame_sampling_vec2: texture_2d_array<u32>;
// The drawn face (`history::FACE`): what a shadow ray leaves its surface along.
@group(0) @binding(19) var guide_face: texture_2d<u32>;
// The stream's header as `direct_infinite_prepare` counts it (the three groups,
// the count), as the resolve reads it, and the frame's counters.
@group(0) @binding(20) var<storage, read_write> rows_header: array<atomic<u32>, 4>;
@group(0) @binding(21) var<storage, read> header: RayStreamHeader;
@group(0) @binding(22) var<storage, read_write> stats: array<atomic<u32>>;
override DIRECT_INFINITE_STAT: u32 = 0u;
var<workgroup> wg_rows: atomic<u32>;
var<workgroup> wg_rows_base: u32;

fn position_at(q: vec2<i32>) -> vec4<f32> {
    let depth = textureLoad(gbuf_depth, q, 0);
    if helio_is_sky(depth) {
        return vec4<f32>(0.0);
    }
    let uv = (vec2<f32>(q) + 0.5) / vec2<f32>(inf.size.xy);
    let h = cameras[0].view_proj_inv * vec4<f32>(helio_uv_to_ndc(uv), depth, 1.0);
    return vec4<f32>(h.xyz / h.w, 1.0);
}

fn block_width(x: vec3<f32>) -> f32 {
    let footprint = inf.forward.w * max(dot(x - inf.eye.xyz, inf.forward.xyz), 0.0);
    return f32(inf.info.x) * footprint;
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

// Traced pixel `id.xy` under light slot `id.z`, among all of them.
fn pixel_row(id: vec3<u32>) -> u32 {
    return (id.z * inf.size.w + id.y) * inf.size.z + id.x;
}

// What a pixel asks of a light: `says` in full where it is known without a
// ray, else a ray leaving `origin` along `dir`.
struct InfiniteAsk {
    traced: bool,
    says: vec4<f32>,
    origin: vec3<f32>,
    dir: vec3<f32>,
    cone: u32,
    light: u32,
}

// Nothing to light: no visibility, which the denoiser leaves out (a zero would
// bleed into the neighbours' pool).
fn unlit() -> InfiniteAsk {
    return InfiniteAsk(false, DENOISE_VISIBILITY_NONE, vec3<f32>(0.0), vec3<f32>(0.0), 0u, 0u);
}

@compute @workgroup_size(1)
fn direct_infinite_select() {
    let total = min(dir_lights.count.x, MAX_DIRECTIONAL_LIGHTS);
    let budget = min(inf.budget.x, total);
    let sampler_id = inf.budget.y;
    var used = 0u;
    var chosen = 0u;
    for (var k = 0u; k < budget; k++) {
        var best_idx = 0xffffffffu;
        var best_lum = -1.0;
        var best_tie = 0xffffffffu;
        for (var i = 0u; i < total; i++) {
            if (used & (1u << i)) != 0u {
                continue;
            }
            let l = dir_lights.lights[i];
            let lum = light_luminance(l.radiance.rgb);
            if !(lum > 0.0) {
                continue;
            }
            let row_id = directional_light_row_id(l);
            let tie = select(i, row_id, row_id > 0u);
            if lum > best_lum || (lum == best_lum && tie < best_tie) {
                best_lum = lum;
                best_idx = i;
                best_tie = tie;
            }
        }
        if best_idx == 0xffffffffu {
            break;
        }
        used |= 1u << best_idx;
        let l = dir_lights.lights[best_idx];
        let row_id = directional_light_row_id(l);
        let lid = select(0u, light_id(sampler_id, row_id - 1u), row_id > 0u);
        let toward = select(
            vec3<f32>(0.0, 1.0, 0.0),
            normalize(l.toward.xyz),
            dot(l.toward.xyz, l.toward.xyz) > 0.0,
        );
        let alpha = clamp(l.disk.x, 0.0, 1.56);
        selection.lights[chosen] = SelectedInfinite(
            vec4<f32>(toward, 1.0),
            vec4<f32>(alpha, bitcast<f32>(row_id), bitcast<f32>(lid), 0.0),
        );
        dir_vis_lights[4u + chosen] = lid;
        if chosen < inf.budget.x {
            textureStore(
                vis_scales,
                vec2<i32>(0, 0),
                i32(chosen),
                vec4<f32>(2.0 * tan(alpha), 1.0, 0.0, 0.0),
            );
        }
        chosen += 1u;
    }
    selection.count = chosen;
    dir_vis_lights[0] = chosen;
    dir_vis_lights[1] = 0u;
    dir_vis_lights[2] = 0u;
    dir_vis_lights[3] = 0u;
}

// Pixel `id.xy`'s ask of slot `id.z`'s light.
fn ask_of(id: vec3<u32>) -> InfiniteAsk {
    let slot = id.z;
    if slot >= selection.count {
        return unlit();
    }
    let p = vec2<i32>(denoise_traced_pixel(id.xy, inf.info.y, inf.info.x, inf.size.xy));
    let at = position_at(p);
    if at.w <= 0.0 {
        return unlit();
    }
    let n = helio_gbuffer_normal(textureLoad(gbuf_normal, p, 0));
    let surface = surface_at(p);
    let two_sided = (surface.flags & SURFACE_FLAG_TWO_SIDED) != 0u;
    let sel = selection.lights[slot];
    let toward = sel.toward.xyz;
    let alpha = sel.disk.x;
    let lid = bitcast<u32>(sel.disk.z);
    if !two_sided && dot(n, toward) <= -sin(alpha) {
        return unlit();
    }
    let width = block_width(at.xyz);
    let seed = frame_hash((pixel_row(id) ^ (inf.info.y * 0x27d4eb2fu)) + slot * 0x9e3779b9u);
    let u = frame_sample2(vec2<u32>(p), inf.info.y, 100u + slot);
    var wi = toward;
    var unshadowed = false;
    if lid != 0u {
        let q = light_query_point(at.xyz, width, n, two_sided, u, seed, inf.info.w);
        let d = light_evaluate_draw(q, lid);
        unshadowed = d.unshadowed;
        if dot(d.dir, d.dir) > 0.0 {
            wi = normalize(d.dir);
        }
    }
    if !two_sided && dot(n, wi) <= 0.0 {
        return unlit();
    }
    if unshadowed {
        // The light reaches the pixel whatever stands between.
        var lit = unlit();
        lit.says = vec4<f32>(vec3<f32>(1.0), DENOISE_VISIBILITY_MISS);
        return lit;
    }
    let n_geo = history_face(textureLoad(guide_face, p, 0).r);
    let off = scene_surface_offset(at.xyz, width);
    // Only flip onto the back face for thin two-sided surfaces (e.g. leaves);
    // opaque surfaces with tilted shading normals (sloped terrain steps, normal
    // maps) must always offset strictly outward along `n_geo`.
    let face = select(n_geo, -n_geo, two_sided && dot(wi, n_geo) < 0.0);
    let cone = scene_cone_in_space(scene_ray_cone(width, 0.0, RAY_MASK_SURFACES), inf.info.w);
    return InfiniteAsk(true, vec4<f32>(0.0), at.xyz + face * off, wi, cone, lid);
}

@compute @workgroup_size(8, 8, 1)
fn direct_infinite_prepare(@builtin(global_invocation_id) id: vec3<u32>, @builtin(local_invocation_index) li: u32) {
    let live = all(id.xy < inf.size.zw) && id.z < inf.info.z;
    var ask = unlit();
    if live { ask = ask_of(id); }
    var row = 0u;
    if ask.traced { row = atomicAdd(&wg_rows, 1u); }
    workgroupBarrier();
    if li == 0u {
        let rows = atomicLoad(&wg_rows);
        if rows > 0u {
            wg_rows_base = atomicAdd(&rows_header[3], rows);
            // The header the last workgroup's count makes, whichever is last.
            let groups = ray_stream_groups(wg_rows_base + rows);
            atomicMax(&rows_header[0], groups.x);
            atomicMax(&rows_header[1], groups.y);
            atomicAdd(&stats[DIRECT_INFINITE_STAT], rows);
        }
    }
    workgroupBarrier();
    if !live { return; }
    if !ask.traced {
        textureStore(vis_signals, vec2<i32>(id.xy), i32(id.z), ask.says);
        return;
    }
    row += wg_rows_base;
    inf_rays[row] = SceneRay(ask.origin, DIRECT_INF_FAR_REACH, ask.dir, ask.cone);
    inf_hits[row] = scene_occlusion_ask(ask.light, SCENE_ORIGIN_SURFACE);
    inf_pixels[row] = pixel_row(id);
}

@compute @workgroup_size(RAY_STREAM_GROUP)
fn direct_infinite_resolve(@builtin(global_invocation_id) id: vec3<u32>) {
    let row = ray_stream_row(id);
    if row >= header.count {
        return;
    }
    let pixel = inf_pixels[row];
    let traced = inf.size.zw;
    let slot = i32(pixel / (traced.x * traced.y));
    let b = vec2<i32>(vec2<u32>(pixel % traced.x, (pixel / traced.x) % traced.y));
    if inf.budget.z == 0u {
        textureStore(vis_signals, b, slot, DENOISE_VISIBILITY_NONE);
        return;
    }
    let hit = inf_hits[row];
    let tr = scene_occlusion_through(hit);
    let blocker_t = scene_occlusion_distance(hit);
    let dist = select(
        select(
            DENOISE_VISIBILITY_MISS,
            DENOISE_VISIBILITY_FAR,
            scene_occlusion_far_answered(hit) && any(tr < vec3<f32>(1.0)),
        ),
        blocker_t,
        blocker_t > 0.0,
    );
    textureStore(vis_signals, b, slot, vec4<f32>(tr, dist));
}
