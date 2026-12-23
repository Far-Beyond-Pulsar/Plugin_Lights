// One light on a forward drawn surface, in full (`helio_light_api`, `//!use
// light_forward_lamp`, for `//!use light_forward`): the evaluation the deferred
// lighting gives a surface in the G-buffer. A shaped light is its closed form
// (`//!use light_ltc`: the highlight has the lamp's shape), any other its full
// incidence (`//!use light_incidence`: the IES profile, the light function and
// the air a directional light crosses), and the sun loses what the media above
// the scene take (`//!use sun_transmittance`: the clouds' shadow). A drawer
// without room for what this reads takes `light_forward_point.wgsl` instead.
//
// The drawer binds `ies_textures`, `ies_sampler`, `ltc_table`,
// `sun_transmittance_map` and `sun_transmittance_frame`
// (`helio_light_api::ForwardLamps`), and `sky_frame`.
fn light_forward_lamp(light: GpuLight, world_pos: vec3<f32>, surface: ForwardSurface) -> ForwardLight {
    if light.light_type != LIGHT_DIRECTIONAL && light_has_extent(light) {
        let lobes = light_ltc_lobes(light, world_pos, surface.prepared.s, surface.prepared.wo);
        return ForwardLight(lobes.body, lobes.specular);
    }
    let eye = cameras[0].position_near.xyz;
    var incidence = light_incidence(light, world_pos, eye);
    // The media's map is along one light, the sky's sun.
    if light.light_type == LIGHT_DIRECTIONAL && dot(-sun_transmittance_frame.forward.xyz, incidence.L) > 0.99999 {
        incidence.radiance *= sun_transmittance_at(world_pos - eye);
    }
    return light_forward_incident(surface, incidence);
}
