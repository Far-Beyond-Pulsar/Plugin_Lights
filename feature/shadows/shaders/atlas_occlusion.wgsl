//!use helio_prelude
//!use frame_ray_stream
//!use light_list
//!use shadow_atlas
//!use shadow_lookup

/// Shadow-atlas occlusion tracer (`lights` plugin, active on the no-ray-query
/// tier): answers `RayClass::Occlusion` streams for rays naming a light owned
/// by the lights sampler (`scene_occlusion_light(hit)`).
///
/// Combines:
/// 1. Shadow-map ray march along the sampled ray direction (`ray.dir`, up to
///    `ray.t_max`): rays aimed across a directional sun disk or an area light's
///    shape shift laterally across shadow-map texels with march distance, so
///    penumbras come from the light's sampled points rather than a PCSS guess.
/// 2. Receiver-point depth test against both `shadow_atlas` (dynamic casters)
///    and `static_shadow_atlas` (static casters) so thin walls and distant
///    casters beyond the march reach are never missed.
/// 3. Coloured glass transmittance (`shadow_transmittance`) for unblocked rays.

struct AtlasOcclusionParams {
    lights_sampler_id: u32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
}

@group(0) @binding(0) var<storage, read>       header:               RayStreamHeader;
@group(0) @binding(1) var<storage, read>       rays:                 array<SceneRay>;
@group(0) @binding(2) var<storage, read_write> hits:                 array<SceneHit>;
@group(0) @binding(3) var<storage, read>       lights:               array<GpuLight>;
@group(0) @binding(4) var<storage, read>       shadow_matrices:      array<LightMatrix>;
@group(0) @binding(5) var                      shadow_atlas:         texture_depth_2d_array;
@group(0) @binding(6) var                      static_shadow_atlas:  texture_depth_2d_array;
@group(0) @binding(7) var                      shadow_transmittance: texture_2d_array<f32>;
@group(0) @binding(8) var<storage, read>       cameras:              array<Camera, 2>;
@group(0) @binding(9) var<uniform>             params:               AtlasOcclusionParams;

const MARCH_STEPS: u32 = 8u;

fn load_atlas_depth(uv: vec2<f32>, face: u32) -> f32 {
    let res = budget_resolution(face);
    let pixel = clamp(vec2<i32>(uv * res), vec2<i32>(0), vec2<i32>(i32(res) - 1));
    let d_dyn = budget_depth(shadow_atlas, pixel, face, 32u);
    let d_sta = budget_depth(static_shadow_atlas, pixel, face, 16u);
    return min(d_dyn, d_sta);
}

fn select_face_for_point(light: GpuLight, p: vec3<f32>, eye: vec3<f32>) -> u32 {
    if light.light_type == LIGHT_DIRECTIONAL {
        let splits = shadow_csm_splits(light.shadow_index);
        var c = shadow_csm_select(length(p - eye), splits).cascade_a;
        if c < 3u && light.shadow_index + c < arrayLength(&shadow_matrices)
            && !shadow_project(shadow_matrices[light.shadow_index + c].mat, p).valid {
            c += 1u;
        }
        return light.shadow_index + c;
    }
    if light_shadow_is_cube(light) {
        return light.shadow_index + point_light_face(p - light.position_range.xyz);
    }
    return light.shadow_index;
}

@compute @workgroup_size(64)
fn atlas_occlusion(@builtin(global_invocation_id) gid: vec3<u32>) {
    let row = ray_stream_row(gid);
    if row >= header.count { return; }

    let ray = rays[row];
    if ray.t_max <= 0.0 { return; }

    let hit = hits[row];
    if all(scene_occlusion_through(hit) <= vec3<f32>(0.0)) { return; }

    let packed_light = scene_occlusion_light(hit);
    if packed_light == 0u { return; }
    let sampler_id = packed_light >> 28u;
    if sampler_id != params.lights_sampler_id { return; }
    let light_idx = packed_light & 0x0fffffffu;
    if light_idx >= arrayLength(&lights) { return; }

    let light = lights[light_idx];
    if !light_casts_shadows(light) || light.shadow_index >= arrayLength(&shadow_matrices) {
        return;
    }

    let eye = cameras[0].position_near.xyz;
    let face = select_face_for_point(light, ray.origin, eye);
    if face >= arrayLength(&shadow_matrices) { return; }
    if !budget_valid(face, 16u) && !budget_valid(face, 32u) { return; }

    let m = shadow_matrices[face].mat;
    let origin_texel = shadow_texel_world(face, ray.origin);
    let step_start = max(origin_texel * 1.5, 0.03);
    let max_march = select(min(ray.t_max * 0.98, 64.0), min(ray.t_max * 0.98, 16.0), light.light_type != LIGHT_DIRECTIONAL);

    // 1. Exponential ray march along the sampled `ray.dir` (softens directional
    //    sun-disc and area-light shadows physically along the sampled ray).
    var blocked = false;
    var blocker_t = 0.0;
    if max_march > step_start {
        let ratio = pow(max_march / step_start, 1.0 / f32(MARCH_STEPS));
        var t = step_start;
        for (var i = 0u; i < MARCH_STEPS; i++) {
            let p = ray.origin + ray.dir * t;
            let step_face = select_face_for_point(light, p, eye);
            if step_face < arrayLength(&shadow_matrices) {
                let proj = shadow_project(shadow_matrices[step_face].mat, p);
                if proj.valid {
                    let occ = load_atlas_depth(proj.uv, step_face);
                    let ref_z = shadow_receiver_depth(step_face, p);
                    if occ < ref_z {
                        blocked = true;
                        blocker_t = t;
                        break;
                    }
                }
            }
            t *= ratio;
        }
    }

    // 2. Origin depth check (catches distant occluders beyond `max_march` and
    //    thin casters skipped between exponential march taps).
    let biased_origin = ray.origin + ray.dir * (origin_texel * 1.5);
    let orig_proj = shadow_project(m, biased_origin);
    if !blocked && orig_proj.valid {
        let occ = load_atlas_depth(orig_proj.uv, face);
        let ref_z = shadow_receiver_depth(face, biased_origin);
        if occ < ref_z {
            blocked = true;
            if light.light_type == LIGHT_DIRECTIONAL {
                let depth_per_metre = max(length(vec3<f32>(m[0][2], m[1][2], m[2][2])), 1e-6);
                blocker_t = clamp((ref_z - occ) / depth_per_metre, 0.05, ray.t_max);
            } else {
                blocker_t = clamp(ray.t_max * 0.5, 0.05, ray.t_max);
            }
        }
    }

    if blocked {
        let strength = budget_strength(face);
        let through = vec3<f32>(1.0 - strength);
        hits[row] = scene_occlusion_at(hit, through, blocker_t);
        return;
    }

    // 3. Unblocked: multiply by stained-glass transmittance if any pane sits
    //    between the receiver and the light.
    if orig_proj.valid {
        let tint = budget_glass_tint(shadow_transmittance, orig_proj.uv, i32(face), 1.0 - orig_proj.depth);
        if any(tint < vec3<f32>(0.999)) {
            hits[row] = scene_occlusion_at(hit, tint, 0.0);
        }
    }
}
