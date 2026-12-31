//!use helio_prelude
//!use light_list
//!use frame_sky
//!use sun_transmittance
//!use sun_transmittance_writer
// The low part of the frame's sun transmittance (`low_media.rs`): its maps
// placed round the camera along the sun, then emptied for the casters.

@group(0) @binding(0) var<storage, read> cameras: array<Camera, 2>;
@group(0) @binding(1) var<storage, read> directional: DirectionalLights;
@group(0) @binding(2) var<uniform> sky_frame: SkyFrame;
@group(0) @binding(3) var<storage, read_write> sun_transmittance_frame: SunTransmittanceFrame;
// Declared for the shared lookup, which this module never calls.
@group(0) @binding(4) var sun_transmittance_map: texture_2d<f32>;

// Half the near and the far cascade's extent, km (`LOW_HALF_METRES`).
const LOW_NEAR_KM: f32 = 0.032;
const LOW_FAR_KM: f32 = 0.256;

// The sky's sun, or without a sky the brightest directional light: the light
// the high part's maps are along too.
@compute @workgroup_size(1)
fn cs_place() {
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
    if !(dot(toward, toward) > 0.0) {
        sun_transmittance_frame.low.right = vec4<f32>(0.0);
        return;
    }
    sun_transmittance_frame.low = sun_maps_placed(cameras[0].position_near.xyz * 0.001, normalize(toward),
        LOW_NEAR_KM, LOW_FAR_KM, SUN_LOW_SIDE, SUN_LOW_ROW);
}

@vertex
fn vs_empty(@builtin(vertex_index) i: u32) -> @builtin(position) vec4<f32> {
    return vec4<f32>(f32((i << 1u) & 2u) * 2.0 - 1.0, f32(i & 2u) * 2.0 - 1.0, 0.0, 1.0);
}

@fragment
fn fs_empty() -> @location(0) vec4<f32> {
    return sun_low_nothing();
}
