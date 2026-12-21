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

const DIRECT_INF_FAR_REACH: f32 = 1e6;

struct DirectInfiniteFrame {
    // Internal size, traced size.
    size: vec4<u32>,
    // Block side, frame number, active slots, view coordinate space.
    info: vec4<u32>,
    // x: infinite budget, y: lights sampler id, z..w: unused.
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
@group(0) @binding(4) var gbuf_normal: texture_2d<f32>;
@group(0) @binding(5) var gbuf_orm: texture_2d<f32>;
@group(0) @binding(6) var gbuf_emissive: texture_2d<f32>;
@group(0) @binding(7) var gbuf_sss: texture_2d<f32>;
@group(0) @binding(8) var gbuf_extra: texture_2d<f32>;
@group(0) @binding(9) var<storage, read> dir_lights: DirectionalLights;
@group(0) @binding(10) var<storage, read_write> selection: InfiniteSelection;
@group(0) @binding(11) var<storage, read_write> dir_vis_lights: array<u32>;
@group(0) @binding(12) var<storage, read_write> inf_rays: array<SceneRay>;
@group(0) @binding(13) var<storage, read_write> inf_hits: array<SceneHit>;
@group(0) @binding(14) var<storage, read_write> inf_meta: array<vec4<f32>>;
@group(0) @binding(15) var vis_signals: texture_storage_2d_array<rgba16float, write>;
@group(0) @binding(16) var vis_scales: texture_storage_2d_array<rgba16float, write>;
@group(0) @binding(17) var frame_sampling_scalar: texture_2d_array<u32>;
@group(0) @binding(18) var frame_sampling_vec2: texture_2d_array<u32>;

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

// Reconstructs the geometric face normal from minimum-view-depth-gradient
// finite differences so sun shadow rays offset strictly along the true
// surface face rather than a tilted shading/normal-map normal.
fn geometric_normal_at(p: vec2<i32>, center: vec3<f32>, shading: vec3<f32>) -> vec3<f32> {
    let max_p = vec2<i32>(inf.size.xy) - vec2<i32>(1);
    let eye_dist = max(length(center - inf.eye.xyz), 1e-3);
    let fwd = inf.forward.xyz;
    let pl = position_at(max(p - vec2<i32>(1, 0), vec2<i32>(0)));
    let pr = position_at(min(p + vec2<i32>(1, 0), max_p));
    let pd = position_at(max(p - vec2<i32>(0, 1), vec2<i32>(0)));
    let pu = position_at(min(p + vec2<i32>(0, 1), max_p));
    let dl = select(1e30, abs(dot(pl.xyz - center, fwd)), pl.w > 0.0);
    let dr = select(1e30, abs(dot(pr.xyz - center, fwd)), pr.w > 0.0);
    let dd = select(1e30, abs(dot(pd.xyz - center, fwd)), pd.w > 0.0);
    let du = select(1e30, abs(dot(pu.xyz - center, fwd)), pu.w > 0.0);
    let edge_limit = min(0.05 * eye_dist, max(3.0 * block_width(center), 0.2));
    if min(dl, dr) > edge_limit || min(dd, du) > edge_limit {
        return shading;
    }
    let dx = select(center - pl.xyz, pr.xyz - center, dr < dl);
    let dy = select(center - pd.xyz, pu.xyz - center, du < dd);
    let g = cross(dy, dx);
    let len2 = dot(g, g);
    if len2 < 1e-12 {
        return shading;
    }
    let n_geo = g * inverseSqrt(len2);
    return select(-n_geo, n_geo, dot(n_geo, shading) >= 0.0);
}

fn no_ray() -> SceneRay {
    return SceneRay(vec3<f32>(0.0), 0.0, vec3<f32>(0.0, 1.0, 0.0), 0u);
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

@compute @workgroup_size(8, 8, 1)
fn direct_infinite_prepare(@builtin(global_invocation_id) id: vec3<u32>) {
    let traced = inf.size.zw;
    if any(id.xy >= traced) || id.z >= inf.info.z {
        return;
    }
    let slot = id.z;
    let row = slot * (traced.x * traced.y) + id.y * traced.x + id.x;
    if slot >= selection.count {
        inf_rays[row] = no_ray();
        inf_hits[row] = SceneHit(0.0, 0u, 0u, 0u);
        inf_meta[row] = vec4<f32>(0.0);
        return;
    }
    let p = vec2<i32>(denoise_traced_pixel(id.xy, inf.info.y, inf.info.x, inf.size.xy));
    let at = position_at(p);
    if at.w <= 0.0 {
        inf_rays[row] = no_ray();
        inf_hits[row] = SceneHit(0.0, 0u, 0u, 0u);
        inf_meta[row] = vec4<f32>(0.0);
        return;
    }
    let n = helio_gbuffer_normal(textureLoad(gbuf_normal, p, 0).xyz);
    let surface = surface_at(p);
    let two_sided = (surface.flags & SURFACE_FLAG_TWO_SIDED) != 0u;
    let sel = selection.lights[slot];
    let toward = sel.toward.xyz;
    let alpha = sel.disk.x;
    let lid = bitcast<u32>(sel.disk.z);
    if !two_sided && dot(n, toward) <= -sin(alpha) {
        inf_rays[row] = no_ray();
        inf_hits[row] = SceneHit(0.0, 0u, 0u, 0u);
        inf_meta[row] = vec4<f32>(0.0, 0.0, 0.0, 1.0);
        return;
    }
    let width = block_width(at.xyz);
    let seed = frame_hash((row ^ (inf.info.y * 0x27d4eb2fu)) + slot * 0x9e3779b9u);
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
        inf_rays[row] = no_ray();
        inf_hits[row] = SceneHit(0.0, 0u, 0u, 0u);
        // Backface-culled samples emit U = 0 so the visibility denoiser excludes
        // them from neighbour pooling instead of bleeding zero visibility.
        inf_meta[row] = vec4<f32>(0.0, 0.0, 0.0, 1.0);
        return;
    }
    if unshadowed {
        inf_rays[row] = no_ray();
        inf_hits[row] = SceneHit(0.0, 0u, 0u, 0u);
        inf_meta[row] = vec4<f32>(1.0, 1.0, 0.0, 1.0);
        return;
    }
    let n_geo = geometric_normal_at(p, at.xyz, n);
    let off = scene_surface_offset(at.xyz, width);
    // Only flip onto the back face for thin two-sided surfaces (e.g. leaves);
    // opaque surfaces with tilted shading normals (sloped terrain steps, normal
    // maps) must always offset strictly outward along `n_geo`.
    let face = select(n_geo, -n_geo, two_sided && dot(wi, n_geo) < 0.0);
    let cone = scene_cone_in_space(scene_ray_cone(width, 0.0, RAY_MASK_ALL), inf.info.w);
    inf_rays[row] = SceneRay(at.xyz + face * off, DIRECT_INF_FAR_REACH, wi, cone);
    inf_hits[row] = scene_occlusion_ask(lid, SCENE_ORIGIN_SURFACE);
    inf_meta[row] = vec4<f32>(1.0, 1.0, 0.0, 2.0);
}

@compute @workgroup_size(8, 8, 1)
fn direct_infinite_resolve(@builtin(global_invocation_id) id: vec3<u32>) {
    let traced = inf.size.zw;
    if any(id.xy >= traced) || id.z >= inf.info.z {
        return;
    }
    let slot = id.z;
    let row = slot * (traced.x * traced.y) + id.y * traced.x + id.x;
    let light_meta = inf_meta[row];
    let b = vec2<i32>(id.xy);
    if inf.budget.z == 0u || light_meta.w < 0.5 {
        textureStore(vis_signals, b, i32(slot), vec4<f32>(0.0, 0.0, DENOISE_VISIBILITY_MISS, 1.0));
        return;
    }
    if light_meta.w < 1.5 {
        textureStore(vis_signals, b, i32(slot), vec4<f32>(light_meta.x, light_meta.y, DENOISE_VISIBILITY_MISS, 1.0));
        return;
    }
    let ray = inf_rays[row];
    let hit = inf_hits[row];
    let tr = select(vec3<f32>(0.0), scene_occlusion_through(hit), ray.t_max > 0.0);
    let vis = saturate(light_luminance(tr));
    let blocker_t = scene_occlusion_distance(hit);
    let dist = select(
        select(
            DENOISE_VISIBILITY_MISS,
            DENOISE_VISIBILITY_FAR,
            scene_occlusion_far_answered(hit) && vis < 1.0,
        ),
        blocker_t,
        blocker_t > 0.0,
    );
    textureStore(vis_signals, b, i32(slot), vec4<f32>(vis, 1.0, dist, 1.0));
}
