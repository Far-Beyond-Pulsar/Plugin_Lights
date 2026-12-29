// The lights' forward light function (`helio_light_api`, `//!use
// light_forward`; needs `//!use light_list`, `//!use light_zbins`,
// `//!use sun_occlusion`, `//!use frame_surface`, `//!use frame_bsdf`,
// `//!use light_forward_lamp` and `//!use light_visibility`): the direct light
// a surface point receives from the Z-binned light list and screen-tile
// bitmasks, for drawers that light what they draw (the forward and transparent
// phases). `light_forward_lamp` is one light on the surface, unshadowed;
// `light_visibility` is asked last, for a light whose light the surface would
// show. The drawer binds
// `cameras: array<Camera, 2>`, `lights: array<GpuLight>`,
// `light_zbin_data: array<u32>`, and `sun_occlusion_{maps,pages,frame}`.

fn light_forward_terrain_sun_occ(world_pos: vec3<f32>, N: vec3<f32>) -> f32 {
    if sun_occlusion_frame.info.x <= 0.0 {
        return 1.0;
    }
    let p_rel = world_pos - cameras[0].position_near.xyz;
    let footprint = max(length(p_rel) * 0.002, 0.05);
    return sun_occlusion(p_rel, N, footprint);
}

fn light_forward_sun_factor(light: GpuLight, terrain_sun_occ: f32) -> f32 {
    if sun_occlusion_frame.info.x <= 0.0 {
        return 1.0;
    }
    let to_light = normalize(-light.direction_outer.xyz);
    let epoch_sun = -sun_occlusion_frame.epochs[0].forward.xyz;
    return select(1.0, terrain_sun_occ, dot(to_light, epoch_sun) > 0.99);
}

// The direct light of a forward drawn surface, with the highlights (the
// specular lobe) apart from the body's light: a blended surface keeps its
// highlights at full strength whatever its opacity (a clear pane is glossy),
// and scales only the body by it. An opaque one adds them.
struct ForwardLight {
    diffuse:  vec3<f32>,
    specular: vec3<f32>,
}

const LIGHT_FORWARD_NONE: ForwardLight = ForwardLight(vec3<f32>(0.0), vec3<f32>(0.0));

// The lit surface with what every light on it shares worked out once.
struct ForwardSurface {
    prepared: BsdfPrepared,
    body:     vec3<f32>,
}

fn light_forward_surface(N: vec3<f32>, V: vec3<f32>, F0: vec3<f32>, albedo: vec3<f32>, roughness: f32, metallic: f32) -> ForwardSurface {
    var surface = surface_data(albedo, N, roughness, metallic, vec3<f32>(0.0));
    surface.specular_f0 = F0;
    let prepared = bsdf_prepare(surface, V);
    return ForwardSurface(prepared, bsdf_body_reflectance(prepared) / BSDF_PI);
}

// What the surface sends to the eye of light arriving along one direction.
fn light_forward_incident(surface: ForwardSurface, incidence: LightIncidence) -> ForwardLight {
    if all(incidence.radiance <= vec3<f32>(0.0)) { return LIGHT_FORWARD_NONE; }
    return ForwardLight(
        surface.body * bsdf_body_light(surface.prepared, incidence.L) * incidence.radiance,
        bsdf_eval_specular(surface.prepared, incidence.L) * incidence.radiance,
    );
}

// What `light` gives the surface with nothing between them
// (`light_forward_lamp`), where the camera sees the light's space.
fn light_forward_open(light: GpuLight, world_pos: vec3<f32>, surface: ForwardSurface) -> ForwardLight {
    if light.color_intensity.w <= 0.0 || !helio_camera_sees_space(cameras[0], light_space(light)) {
        return LIGHT_FORWARD_NONE;
    }
    return light_forward_lamp(light, world_pos, surface);
}

fn light_forward_add(acc: ForwardLight, light: ForwardLight, share: vec3<f32>) -> ForwardLight {
    return ForwardLight(acc.diffuse + light.diffuse * share, acc.specular + light.specular * share);
}

// The most local lights whose visibility a bounded `light_visibility`
// (`light_visibility_samples` above zero) is asked for at a point.
const LIGHT_FORWARD_MAX_SAMPLES: u32 = 8u;

// The direct light at `world_pos` (seen from `V`, normal `N`) from every
// directional light and every local light overlapping `(frag_xy, view_z)` in
// `light_zbin_data`.
fn light_forward(
    frag_xy:     vec2<f32>,
    world_pos:   vec3<f32>,
    N:           vec3<f32>,
    V:           vec3<f32>,
    F0:          vec3<f32>,
    albedo:      vec3<f32>,
    roughness:   f32,
    metallic:    f32,
) -> ForwardLight {
    let h = light_zbin_header();
    let surface = light_forward_surface(N, V, F0, albedo, roughness, metallic);
    var terrain_sun_occ = 1.0;
    if h.dir_count > 0u { terrain_sun_occ = light_forward_terrain_sun_occ(world_pos, N); }
    let view_z = -(cameras[0].view * vec4<f32>(world_pos, 1.0)).z;
    // Where visibility has a cost a light (a ray), a point asks for `samples`
    // local lights at most: every light that lights it while they are that
    // few, else that many drawn by what each would give unoccluded (weighted
    // reservoirs, so the sum stays right on average), whatever the count of
    // lights here.
    let samples = min(light_visibility_samples(), LIGHT_FORWARD_MAX_SAMPLES);
    var first: array<u32, LIGHT_FORWARD_MAX_SAMPLES>;
    var drawn: array<u32, LIGHT_FORWARD_MAX_SAMPLES>;
    var drawn_weight: array<f32, LIGHT_FORWARD_MAX_SAMPLES>;
    var count = 0u;
    var total = 0.0;
    var seed = helio_pcg(u32(frag_xy.x) ^ helio_pcg(u32(frag_xy.y) ^ helio_pcg(u32(cameras[0].jitter_frame.z) ^ bitcast<u32>(view_z))));
    // The choice, which only weighs lights, and then the lighting of the
    // directional lights and the chosen (or of every light): one place asks for
    // visibility, because a driver writes a call out wherever it is made.
    let walk = light_zbin_walk(h, frag_xy, view_z);
    var words = walk.words;
    if samples > 0u {
        for (var w = walk.listed_words; w < walk.words; w++) {
            var mask = light_zbin_walk_word(h, walk, w);
            while mask != 0u {
                let index = light_zbin_walk_light(h, walk, w, countTrailingZeros(mask));
                mask &= mask - 1u;
                let open = light_forward_open(lights[index], world_pos, surface);
                let weight = dot(open.diffuse + open.specular, vec3<f32>(0.2126, 0.7152, 0.0722));
                if weight <= 0.0 { continue; }
                if count < samples { first[count] = index; }
                count++;
                total += weight;
                for (var k = 0u; k < samples; k++) {
                    seed = helio_pcg(seed);
                    if f32(seed >> 8u) / 16777216.0 * total < weight {
                        drawn[k] = index;
                        drawn_weight[k] = weight;
                    }
                }
            }
        }
        // The chosen are a word of their own, after the directional lights'.
        words = walk.listed_words + 1u;
    }
    var out = LIGHT_FORWARD_NONE;
    for (var w = 0u; w < words; w++) {
        let chosen = samples > 0u && w == walk.listed_words;
        var mask: u32;
        if chosen { mask = (1u << min(count, samples)) - 1u; } else { mask = light_zbin_walk_word(h, walk, w); }
        while mask != 0u {
            let bit = countTrailingZeros(mask);
            mask &= mask - 1u;
            var index: u32;
            var share = 1.0;
            if !chosen {
                index = light_zbin_walk_light(h, walk, w, bit);
            } else if count <= samples {
                index = first[bit];
            } else {
                index = drawn[bit];
                share = total / (f32(samples) * drawn_weight[bit]);
            }
            let light = lights[index];
            if light.light_type == LIGHT_DIRECTIONAL {
                share = light_forward_sun_factor(light, terrain_sun_occ);
                if share <= 0.0 { continue; }
            }
            let open = light_forward_open(light, world_pos, surface);
            if all(open.diffuse + open.specular <= vec3<f32>(0.0)) { continue; }
            out = light_forward_add(out, open, light_visibility(light, world_pos, N, frag_xy) * share);
        }
    }
    return out;
}
