// How a light reaches a point, in full (`helio_light_api`, `//!use
// light_incidence`, with `//!use light_list` and `//!use frame_sky`): the
// light's own falloff (`light_arrival`), its IES profile and its light
// function (gobo), and for a directional light of the world the air between
// the point and space. What a lighting model multiplies by the surface's
// BSDF, shadow and visibility, and what the lights' sampler offers: one
// function, so a pixel's light and a sampled light are the same.
//
// The reader binds the profiles as `ies_textures` (texture_2d_array<f32>,
// R8Unorm, `helio_light_api::IesProfiles` or the stand-in
// `helio_light_api::ies_stand_in`) with `ies_sampler`, and the frame's sky as
// `sky_frame` (a zeroed frame without one).

// `light`'s incidence at frame point `p`, the eye at frame point `eye` (the
// sky frame is the eye's): as a point at its centre (`light_arrival`, a
// shape's far field). `light_sample_evaluate` (`//!use light_shapes`) is a
// shaped light's near field, sampled; `light_ltc` (`//!use light_ltc`) its
// closed form.
fn light_directional_incidence(light: GpuLight, p: vec3<f32>, eye: vec3<f32>) -> LightIncidence {
    var r = light_arrival(light, p);
    r.radiance *= light_air(light, p, eye, r.L);
    return r;
}

fn light_incidence_at(light: GpuLight, p: vec3<f32>, eye: vec3<f32>, width: f32) -> LightIncidence {
    if light.light_type == LIGHT_DIRECTIONAL {
        return light_directional_incidence(light, p, eye);
    }
    var r = light_arrival_at(light, p, width);
    if all(r.radiance <= vec3<f32>(0.0)) { return r; }
    r.radiance *= light_profile(light, -r.L, p);
    return r;
}

fn light_incidence(light: GpuLight, p: vec3<f32>, eye: vec3<f32>) -> LightIncidence {
    return light_incidence_at(light, p, eye, 0.0);
}

// The air a directional light crosses to reach frame point `p` toward unit
// `L` (the atmosphere's transmittance, for a light of the world's space; 1
// for others).
fn light_air(light: GpuLight, p: vec3<f32>, eye: vec3<f32>, L: vec3<f32>) -> vec3<f32> {
    if light_space(light) != 0u { return vec3<f32>(1.0); }
    return sky_transmittance_towards(sky_frame, (p - eye) * 0.001, L);
}

// A local light's profile toward frame point `p`, unit `from_light` the
// direction it leaves the light along: its IES profile (the angular
// distribution about its axis) times its light function (a gobo projected
// along the axis over its range). 1 without either.
fn light_profile(light: GpuLight, from_light: vec3<f32>, p: vec3<f32>) -> f32 {
    var f = 1.0;
    let axis = normalize(light.direction_outer.xyz);
    if light.ies_profile_index >= 0 {
        let theta = acos(clamp(dot(from_light, axis), -1.0, 1.0));
        let across = cross(from_light, axis);
        let phi = atan2(across.x, across.y);
        let uv = vec2<f32>(phi / 6.2831853 + 0.5, theta * 0.6366198) * light.ies_angle_scale
            + vec2<f32>(light.ies_angle_offset / 360.0, 0.0);
        f *= textureSampleLevel(ies_textures, ies_sampler, uv, u32(light.ies_profile_index), 0.0).r;
    }
    if light.light_function_index >= 0 {
        let from_light_p = p - light.position_range.xyz;
        let projected = from_light_p - dot(from_light_p, axis) * axis;
        let up_ref = select(vec3<f32>(0.0, 1.0, 0.0), vec3<f32>(0.0, 0.0, 1.0), abs(dot(axis, vec3<f32>(0.0, 1.0, 0.0))) > 0.99);
        let right = normalize(cross(axis, up_ref));
        let up = cross(right, axis);
        let uv = vec2<f32>(dot(projected, right), dot(projected, up)) / (light.position_range.w * 0.5) + 0.5;
        f *= textureSampleLevel(ies_textures, ies_sampler, clamp(uv, vec2<f32>(0.0), vec2<f32>(1.0)), u32(light.light_function_index), 0.0).r;
    }
    return f;
}
