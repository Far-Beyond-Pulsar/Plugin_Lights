// The sun of the frame's sun transmittance (`helio_light_api`, `//!use
// light_main_sun`, with `light_list` and the frame's `frame_sky`): the sky's sun,
// or without a sky the brightest directional light. The clouds' part of that map
// is along the first. The reader binds `directional: DirectionalLights`
// (`DIRECTIONAL_LIGHTS`) and `sky_frame: SkyFrame`, zeroed without a sky.

// Toward it, unit; zero where nothing shines.
fn light_main_sun() -> vec3<f32> {
    var toward = vec3<f32>(0.0);
    if sky_frame.planet.w > 0.5 && sky_frame.directional_light_count.y != 0u {
        toward = sky_frame.sun.xyz;
    } else {
        var brightest = 0.0;
        for (var i = 0u; i < MAX_DIRECTIONAL_LIGHTS; i++) {
            if i >= directional.count.x { break; }
            let light = directional.lights[i];
            let luminance = dot(light.radiance.rgb, vec3<f32>(0.2126, 0.7152, 0.0722));
            if luminance > brightest {
                brightest = luminance;
                toward = light.toward.xyz;
            }
        }
    }
    if !(dot(toward, toward) > 0.0) { return vec3<f32>(0.0); }
    return normalize(toward);
}
