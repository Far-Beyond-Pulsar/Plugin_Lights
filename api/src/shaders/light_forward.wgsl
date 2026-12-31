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
    if light.light_type != LIGHT_DIRECTIONAL || sun_occlusion_frame.info.x <= 0.0 {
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
    return light_forward_prepare(surface, V, N);
}

// The same of a whole surface, with its layers and what it lets through, drawn
// on a face of normal `face` (which a clear coat follows).
fn light_forward_prepare(surface: SurfaceData, V: vec3<f32>, face: vec3<f32>) -> ForwardSurface {
    let prepared = bsdf_prepare_on(surface, V, face);
    return ForwardSurface(prepared, bsdf_body_reflectance(prepared) / BSDF_PI);
}

// The normal of the side of the surface `light` falls on: a thin two-sided
// surface is lit through from behind, and its shadow is looked up there.
fn light_forward_receiver(light: GpuLight, world_pos: vec3<f32>, face: vec3<f32>, surface: ForwardSurface) -> vec3<f32> {
    if (surface.prepared.s.flags & SURFACE_FLAG_TWO_SIDED) == 0u { return face; }
    let to_light = select(light.position_range.xyz - world_pos, -light.direction_outer.xyz, light.light_type == LIGHT_DIRECTIONAL);
    return select(face, -face, dot(face, to_light) < 0.0);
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
    return light_forward_on(frag_xy, world_pos, N, light_forward_surface(N, V, F0, albedo, roughness, metallic));
}

// The same for a prepared surface, whose shadows are looked up off a face of
// normal `N`.
fn light_forward_on(frag_xy: vec2<f32>, world_pos: vec3<f32>, N: vec3<f32>, surface: ForwardSurface) -> ForwardLight {
    let h = light_zbin_header();
    var out = LIGHT_FORWARD_NONE;
    if h.dir_count > 0u {
        let terrain_sun_occ = light_forward_terrain_sun_occ(world_pos, N);
        for (var i = 0u; i < h.dir_count; i++) {
            let light = lights[light_zbin_dir_index(i)];
            let open = light_forward_open(light, world_pos, surface);
            let sun_occ = light_forward_sun_factor(light, terrain_sun_occ);
            if sun_occ <= 0.0 || all(open.diffuse + open.specular <= vec3<f32>(0.0)) { continue; }
            out = light_forward_add(out, open, light_visibility(light, world_pos, light_forward_receiver(light, world_pos, N, surface), frag_xy) * sun_occ);
        }
    }
    if h.local_count == 0u || h.num_tiles_x == 0u || h.words_per_tile == 0u {
        return out;
    }
    let view_z = -(cameras[0].view * vec4<f32>(world_pos, 1.0)).z;
    let range = light_zbin_range(light_zbin_of(h, view_z));
    if range.x > range.y || range.x >= h.local_count {
        return out;
    }
    let max_s = min(range.y, h.local_count - 1u);
    let tile = light_zbin_tile(h, frag_xy);
    let w_first = range.x >> 5u;
    let w_last = max_s >> 5u;
    // Where visibility has a cost a light (a ray), a point asks for `samples`
    // lights at most: every light that lights it while they are that few,
    // else that many drawn by what each would give unoccluded (weighted
    // reservoirs, so the sum stays right on average), whatever the count of
    // lights here.
    let samples = min(light_visibility_samples(), LIGHT_FORWARD_MAX_SAMPLES);
    var first: array<u32, LIGHT_FORWARD_MAX_SAMPLES>;
    var drawn: array<u32, LIGHT_FORWARD_MAX_SAMPLES>;
    var drawn_weight: array<f32, LIGHT_FORWARD_MAX_SAMPLES>;
    var count = 0u;
    var total = 0.0;
    var seed = helio_pcg(u32(frag_xy.x) ^ helio_pcg(u32(frag_xy.y) ^ helio_pcg(u32(cameras[0].jitter_frame.z) ^ bitcast<u32>(view_z))));
    for (var w = w_first; w <= w_last; w++) {
        var mask = light_zbin_tile_word(h, tile, w, range.x, max_s);
        while mask != 0u {
            let bit = countTrailingZeros(mask);
            mask &= mask - 1u;
            let index = light_zbin_sorted_light(h, w * 32u + bit);
            let light = lights[index];
            let open = light_forward_open(light, world_pos, surface);
            let weight = dot(open.diffuse + open.specular, vec3<f32>(0.2126, 0.7152, 0.0722));
            if weight <= 0.0 { continue; }
            if samples == 0u {
                out = light_forward_add(out, open, light_visibility(light, world_pos, light_forward_receiver(light, world_pos, N, surface), frag_xy));
                continue;
            }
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
    for (var k = 0u; k < min(count, samples); k++) {
        let every = count <= samples;
        let light = lights[select(drawn[k], first[k], every)];
        let share = select(total / (f32(samples) * drawn_weight[k]), 1.0, every);
        let open = light_forward_open(light, world_pos, surface);
        out = light_forward_add(out, open, light_visibility(light, world_pos, light_forward_receiver(light, world_pos, N, surface), frag_xy) * share);
    }
    return out;
}
