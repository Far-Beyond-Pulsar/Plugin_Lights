// The lights' forward light function (`helio_light_api`, `//!use
// light_forward`; needs `//!use light_list`, `//!use light_zbins`,
// `//!use sun_occlusion`, `//!use frame_surface`, `//!use frame_bsdf`, and
// `//!use light_visibility`): the direct light a surface point receives from
// the Z-binned light list and screen-tile bitmasks, for drawers that light
// what they draw (the forward and transparent phases). `light_visibility` is
// asked last, for a light whose light the surface would show. The drawer binds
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

// One light's direct radiance at `world_pos`: its falloff (`light_arrival`)
// times the surface's BSDF (`bsdf_eval`) times shadow & terrain sun occlusion.
fn light_forward_one(
    light:           GpuLight,
    frag_xy:         vec2<f32>,
    world_pos:       vec3<f32>,
    N:               vec3<f32>,
    V:               vec3<f32>,
    F0:              vec3<f32>,
    albedo:          vec3<f32>,
    roughness:       f32,
    metallic:        f32,
    terrain_sun_occ: f32,
) -> vec3<f32> {
    if light.color_intensity.w <= 0.0 || !helio_camera_sees_space(cameras[0], light_space(light)) {
        return vec3<f32>(0.0);
    }
    let sun_occ = light_forward_sun_factor(light, terrain_sun_occ);
    if sun_occ <= 0.0 { return vec3<f32>(0.0); }
    let incidence = light_arrival(light, world_pos);
    var surface = surface_data(albedo, N, roughness, metallic, vec3<f32>(0.0));
    surface.specular_f0 = F0;
    let lit = bsdf_eval(surface, V, incidence.L) * incidence.radiance * sun_occ;
    if all(lit <= vec3<f32>(0.0)) { return vec3<f32>(0.0); }
    return lit * light_visibility(light, world_pos, N, frag_xy);
}

// The direct light at `world_pos` (seen from `V`, normal `N`) from every
// directional light and every local light overlapping `(frag_xy, view_z)` in
// `light_zbin_data`.
fn light_forward(
    frag_xy:     vec2<f32>,
    _num_tiles_x: u32,
    world_pos:   vec3<f32>,
    N:           vec3<f32>,
    V:           vec3<f32>,
    F0:          vec3<f32>,
    albedo:      vec3<f32>,
    roughness:   f32,
    metallic:    f32,
) -> vec3<f32> {
    let h = light_zbin_header();
    var lit = vec3<f32>(0.0);
    if h.dir_count > 0u {
        let terrain_sun_occ = light_forward_terrain_sun_occ(world_pos, N);
        for (var i = 0u; i < h.dir_count; i++) {
            let light = lights[light_zbin_dir_index(i)];
            lit += light_forward_one(light, frag_xy, world_pos, N, V, F0, albedo, roughness, metallic, terrain_sun_occ);
        }
    }
    if h.local_count == 0u || h.num_tiles_x == 0u || h.words_per_tile == 0u {
        return lit;
    }
    let view_z = -(cameras[0].view * vec4<f32>(world_pos, 1.0)).z;
    let range = light_zbin_range(light_zbin_of(h, view_z));
    if range.x > range.y || range.x >= h.local_count {
        return lit;
    }
    let max_s = min(range.y, h.local_count - 1u);
    let tile = light_zbin_tile(h, frag_xy);
    let w_first = range.x >> 5u;
    let w_last = max_s >> 5u;
    for (var w = w_first; w <= w_last; w++) {
        var mask = light_zbin_tile_word(h, tile, w, range.x, max_s);
        while mask != 0u {
            let bit = countTrailingZeros(mask);
            mask &= mask - 1u;
            let light = lights[light_zbin_sorted_light(h, w * 32u + bit)];
            lit += light_forward_one(light, frag_xy, world_pos, N, V, F0, albedo, roughness, metallic, 1.0);
        }
    }
    return lit;
}

// The direct light of `light_forward`, with the specular lobe apart from the
// rest: a blended surface keeps its highlights at full strength whatever its
// opacity (a clear pane is glossy), and scales only the diffuse by it.
struct ForwardLight {
    diffuse:  vec3<f32>,
    specular: vec3<f32>,
}

// What `light` gives the surface with nothing between them.
fn light_forward_split_open(
    light:     GpuLight,
    world_pos: vec3<f32>,
    V:         vec3<f32>,
    surface:   SurfaceData,
    gloss:     SurfaceData,
) -> ForwardLight {
    if light.color_intensity.w <= 0.0 || !helio_camera_sees_space(cameras[0], light_space(light)) {
        return ForwardLight(vec3<f32>(0.0), vec3<f32>(0.0));
    }
    let incidence = light_arrival(light, world_pos);
    let full = bsdf_eval(surface, V, incidence.L);
    let spec = bsdf_eval(gloss, V, incidence.L);
    return ForwardLight(max(full - spec, vec3<f32>(0.0)) * incidence.radiance, spec * incidence.radiance);
}

fn light_forward_add(acc: ForwardLight, light: ForwardLight, share: vec3<f32>) -> ForwardLight {
    return ForwardLight(acc.diffuse + light.diffuse * share, acc.specular + light.specular * share);
}

// The most local lights whose visibility a bounded `light_visibility`
// (`light_visibility_samples` above zero) is asked for at a point.
const LIGHT_FORWARD_MAX_SAMPLES: u32 = 8u;

fn light_forward_split(
    frag_xy:     vec2<f32>,
    _num_tiles_x: u32,
    world_pos:   vec3<f32>,
    N:           vec3<f32>,
    V:           vec3<f32>,
    F0:          vec3<f32>,
    albedo:      vec3<f32>,
    roughness:   f32,
    metallic:    f32,
) -> ForwardLight {
    let h = light_zbin_header();
    var out = ForwardLight(vec3<f32>(0.0), vec3<f32>(0.0));
    var surface = surface_data(albedo, N, roughness, metallic, vec3<f32>(0.0));
    surface.specular_f0 = F0;
    var gloss = surface;
    gloss.albedo = vec4<f32>(0.0, 0.0, 0.0, gloss.albedo.a);
    if h.dir_count > 0u {
        let terrain_sun_occ = light_forward_terrain_sun_occ(world_pos, N);
        for (var i = 0u; i < h.dir_count; i++) {
            let light = lights[light_zbin_dir_index(i)];
            let open = light_forward_split_open(light, world_pos, V, surface, gloss);
            let sun_occ = light_forward_sun_factor(light, terrain_sun_occ);
            if sun_occ <= 0.0 || all(open.diffuse + open.specular <= vec3<f32>(0.0)) { continue; }
            out = light_forward_add(out, open, light_visibility(light, world_pos, N, frag_xy) * sun_occ);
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
            let open = light_forward_split_open(light, world_pos, V, surface, gloss);
            let weight = dot(open.diffuse + open.specular, vec3<f32>(0.2126, 0.7152, 0.0722));
            if weight <= 0.0 { continue; }
            if samples == 0u {
                out = light_forward_add(out, open, light_visibility(light, world_pos, N, frag_xy));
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
        let open = light_forward_split_open(light, world_pos, V, surface, gloss);
        out = light_forward_add(out, open, light_visibility(light, world_pos, N, frag_xy) * share);
    }
    return out;
}
