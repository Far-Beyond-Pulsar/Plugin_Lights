// The lights' forward light function (`helio_light_api`, `//!use
// light_forward`; needs `//!use light_list`, `//!use light_zbins`,
// `//!use sun_occlusion`, `//!use frame_surface`, `//!use frame_bsdf`, and
// `//!use light_visibility`): the direct light a surface point receives from
// the Z-binned light list and screen-tile bitmasks, for drawers that light
// what they draw (the forward and transparent phases). The drawer binds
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
    return bsdf_eval(surface, V, incidence.L) * incidence.radiance
        * light_visibility(light, world_pos, N, frag_xy) * sun_occ;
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

fn light_forward_split_one(
    light:           GpuLight,
    frag_xy:         vec2<f32>,
    world_pos:       vec3<f32>,
    N:               vec3<f32>,
    V:               vec3<f32>,
    surface:         SurfaceData,
    gloss:           SurfaceData,
    terrain_sun_occ: f32,
    acc:             ForwardLight,
) -> ForwardLight {
    if light.color_intensity.w <= 0.0 || !helio_camera_sees_space(cameras[0], light_space(light)) {
        return acc;
    }
    let sun_occ = light_forward_sun_factor(light, terrain_sun_occ);
    if sun_occ <= 0.0 { return acc; }
    let incidence = light_arrival(light, world_pos);
    let visible = incidence.radiance * light_visibility(light, world_pos, N, frag_xy) * sun_occ;
    let full = bsdf_eval(surface, V, incidence.L);
    let spec = bsdf_eval(gloss, V, incidence.L);
    var out = acc;
    out.diffuse += max(full - spec, vec3<f32>(0.0)) * visible;
    out.specular += spec * visible;
    return out;
}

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
            out = light_forward_split_one(light, frag_xy, world_pos, N, V, surface, gloss, terrain_sun_occ, out);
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
    for (var w = w_first; w <= w_last; w++) {
        var mask = light_zbin_tile_word(h, tile, w, range.x, max_s);
        while mask != 0u {
            let bit = countTrailingZeros(mask);
            mask &= mask - 1u;
            let light = lights[light_zbin_sorted_light(h, w * 32u + bit)];
            out = light_forward_split_one(light, frag_xy, world_pos, N, V, surface, gloss, 1.0, out);
        }
    }
    return out;
}
