// All the light an opaque surface sends to the eye, for a drawer of the
// forward phase (`helio_light_api::ForwardLighting`, `//!use forward_light`):
// the lights of its tile with their shadows, the sky's ambient and what its
// highlights reflect of the sky, its own emission. The deferred lighting's
// terms, from the surface itself instead of a G-buffer.
//
// Bind group 3 is all of it; the drawer binds only its view's
// `cameras: array<Camera, 2>`. Bindings 0 to 5 are the shadow maps'
// (`forward_shadows.wgsl`), on a device with room for them.
struct ForwardLightFrame {
    // rgb: the environment's ambient light, for a frame without an atmosphere.
    ambient: vec4<f32>,
    // x: 1 where highlights reflect the sky (`LightingSettings::environment_reflections`).
    flags: vec4<u32>,
}

@group(3) @binding(6) var<storage, read> lights: array<GpuLight>;
@group(3) @binding(7) var<storage, read> light_zbin_data: array<u32>;
@group(3) @binding(8) var<storage, read> sun_occlusion_pages: array<u32>;
@group(3) @binding(9) var sun_occlusion_maps: texture_2d<f32>;
@group(3) @binding(10) var<uniform> sun_occlusion_frame: SunOcclusionFrame;
@group(3) @binding(11) var<uniform> sky_frame: SkyFrame;
@group(3) @binding(12) var<uniform> sky_table: array<vec4<f32>, SKY_TABLE_VEC4S>;
@group(3) @binding(13) var sky_radiance: texture_3d<f32>;
@group(3) @binding(14) var sky_radiance_sampler: sampler;
@group(3) @binding(15) var<uniform> forward_light_frame: ForwardLightFrame;
// `ForwardLamps`.
@group(3) @binding(16) var ies_textures: texture_2d_array<f32>;
@group(3) @binding(17) var ies_sampler: sampler;
@group(3) @binding(18) var ltc_table: texture_2d<f32>;
@group(3) @binding(19) var sun_transmittance_map: texture_2d<f32>;
@group(3) @binding(20) var<uniform> sun_transmittance_frame: SunTransmittanceFrame;

// The normal of the drawn face at `world_pos`, on the side of the shading
// normal `N`; `N` where the pixel is too small a part of the face to tell.
// Takes derivatives: call it in uniform control flow, before any discard.
fn forward_light_face(world_pos: vec3<f32>, N: vec3<f32>) -> vec3<f32> {
    let n = cross(dpdx(world_pos), dpdy(world_pos));
    let size = dot(n, n);
    if !(size > 1.0e-24) { return N; }
    let face = n / sqrt(size);
    return select(-face, face, dot(face, N) >= 0.0);
}

// The radiance surface `s` at `world_pos` (frame space), drawn at fragment
// `frag_xy` on a face of normal `face`, sends to the eye.
fn forward_light(s: SurfaceData, world_pos: vec3<f32>, face: vec3<f32>, frag_xy: vec2<f32>) -> vec3<f32> {
    let from_camera = world_pos - cameras[0].position_near.xyz;
    let V = -normalize(from_camera);
    let NdV = max(dot(s.normal, V), 0.0);
    let ambient = forward_light_frame.ambient.rgb;

    let direct = light_forward_on(frag_xy, world_pos, face, light_forward_prepare(s, V, face));
    var out = direct.diffuse + direct.specular + s.emissive;

    // What the material paints as hidden is all that is known to hide the sky.
    var occlusion = indirect_occlusion_none(s.normal);
    occlusion.visibility = s.ao;
    let open = surface_ambient(from_camera, s.normal, ambient, true);
    var around = open * bsdf_diffuse_reflectance(s, NdV);
    if (s.flags & SURFACE_FLAG_SHEEN) != 0u {
        around += open * bsdf_layers_albedo(s, NdV);
    }
    if (s.flags & SURFACE_FLAG_TWO_SIDED) != 0u {
        around += surface_ambient(from_camera, -s.normal, ambient, true) * bsdf_through_reflectance(s, NdV);
    }
    out += around * indirect_occlusion_diffuse(occlusion, s.albedo.rgb);

    // As the deferred lighting, a frame without an atmosphere has no sky to
    // reflect.
    if forward_light_frame.flags.x == 0u || sky_frame.planet.w <= 0.5 { return out; }
    let R = reflect(-V, s.normal);
    let lobe = bsdf_specular_reflectance(NdV, s.roughness * s.roughness, s.specular_f0);
    var mirrored = lobe * surface_sky(from_camera, R, specular_lobe_bands(s.roughness), ambient, true)
        * indirect_specular_occlusion(occlusion, R, s.roughness);
    if (s.flags & SURFACE_FLAG_CLEARCOAT) != 0u {
        let coat_n = bsdf_coat_normal(s, face);
        let cos_coat = max(dot(coat_n, V), 0.0);
        let coat_bands = specular_lobe_bands(sqrt(bsdf_coat_alpha(s).x));
        mirrored = mirrored * bsdf_layers_keep(s, cos_coat)
            + surface_sky(from_camera, reflect(-V, coat_n), coat_bands, ambient, true)
                * bsdf_layers_albedo(s, cos_coat) * s.ao;
    } else if (s.flags & SURFACE_FLAG_SHEEN) != 0u {
        mirrored *= bsdf_layers_keep(s, NdV);
    }
    return out + mirrored;
}
