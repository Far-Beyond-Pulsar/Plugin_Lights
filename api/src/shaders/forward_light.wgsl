// All the light an opaque surface sends to the eye, for a drawer of the
// forward phase (`helio_light_api::ForwardLighting`, `//!use forward_light`):
// the lights of its tile with their shadows, the sky's ambient and what its
// highlights reflect of the sky, the light the surfaces round it bounce
// (`forward_bounced`), its own emission. The deferred lighting's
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

// The light a highlight of `roughness` about unit `r` gathers at a surface of
// normal `n`: the sky as far as `bounced` (`forward_bounced`) says it reaches,
// and the light of the surfaces round it for the rest.
fn forward_mirrored(from_camera: vec3<f32>, n: vec3<f32>, r: vec3<f32>, roughness: f32, ambient: vec3<f32>, bounced: vec4<f32>) -> vec3<f32> {
    let bands = specular_lobe_bands(roughness);
    let reached = surface_sky_share(from_camera, n, bands, ambient, true, bounced);
    var light = bounced.rgb * reached.around;
    // A frame without an atmosphere has no sky there; the surfaces round it
    // still reflect.
    if reached.share > 0.0 && sky_frame.planet.w > 0.5 {
        light += surface_sky(from_camera, r, bands, ambient, true) * reached.share;
    }
    return light;
}

// The radiance `surface`, with what other kinds paint on it (`surface_changes`),
// at `world_pos` (frame space), drawn at fragment `frag_xy` on a face of normal
// `face`, sends to the eye.
fn forward_light(surface: SurfaceData, world_pos: vec3<f32>, face: vec3<f32>, frag_xy: vec2<f32>) -> vec3<f32> {
    let s = surface_changes(surface, world_pos, frag_xy);
    let from_camera = world_pos - cameras[0].position_near.xyz;
    let V = -normalize(from_camera);
    let NdV = max(dot(s.normal, V), 0.0);
    let ambient = forward_light_frame.ambient.rgb;

    let direct = light_forward_on(frag_xy, world_pos, face, light_forward_prepare(s, V, face));
    var out = direct.diffuse + direct.specular + s.emissive;

    // What the material paints as hidden is all that is known to hide the sky.
    var occlusion = indirect_occlusion_none(s.normal);
    occlusion.visibility = s.ao;
    let bounced = forward_bounced(from_camera, s.normal, face);
    let arriving = mix(surface_ambient(from_camera, s.normal, ambient, true), bounced.rgb, bounced.w);
    var around = arriving * bsdf_diffuse_reflectance(s, NdV);
    if (s.flags & SURFACE_FLAG_SHEEN) != 0u {
        around += arriving * bsdf_layers_albedo(s, NdV);
    }
    if (s.flags & SURFACE_FLAG_TWO_SIDED) != 0u {
        let behind = forward_bounced(from_camera, -s.normal, -face);
        around += mix(surface_ambient(from_camera, -s.normal, ambient, true), behind.rgb, behind.w)
            * bsdf_through_reflectance(s, NdV);
    }
    out += around * indirect_occlusion_diffuse(occlusion, s.albedo.rgb);

    // Environment reflections are switched off.
    if forward_light_frame.flags.x == 0u { return out; }
    let R = reflect(-V, s.normal);
    let lobe = bsdf_specular_reflectance(NdV, s.roughness * s.roughness, s.specular_f0);
    var mirrored = lobe * forward_mirrored(from_camera, s.normal, R, s.roughness, ambient, bounced)
        * indirect_specular_occlusion(occlusion, R, s.roughness);
    if (s.flags & SURFACE_FLAG_CLEARCOAT) != 0u {
        let coat_n = bsdf_coat_normal(s, face);
        let cos_coat = max(dot(coat_n, V), 0.0);
        mirrored = mirrored * bsdf_layers_keep(s, cos_coat)
            + forward_mirrored(from_camera, coat_n, reflect(-V, coat_n), sqrt(bsdf_coat_alpha(s).x), ambient, bounced)
                * bsdf_layers_albedo(s, cos_coat) * s.ao;
    } else if (s.flags & SURFACE_FLAG_SHEEN) != 0u {
        mirrored *= bsdf_layers_keep(s, NdV);
    }
    return out + mirrored;
}
