//!use shadow_atlas
//!use shadow_lookup
//!use shadow_filter
//!use contact_shadow
// The views' rows (`LightMatrix`), the cube-face order and the budgeted
// atlas's addressing are the shadow atlas's (`//!use shadow_atlas`).

@group(0) @binding(3) var<uniform> shadow_config: ShadowConfig;
@group(0) @binding(4) var shadow_atlas: texture_depth_2d_array;
@group(0) @binding(5) var shadow_sampler: sampler_comparison;
@group(0) @binding(6) var <storage, read> shadow_matrices: array<LightMatrix>;
// Static casters are cached in their own atlas; visibility is the min of both.
@group(0) @binding(8) var static_shadow_atlas: texture_depth_2d_array;
// Translucent casters (stained glass): rgb = 1 - T, a = 1 - nearest pane depth.
@group(0) @binding(9) var shadow_transmittance: texture_2d_array<f32>;
@group(0) @binding(10) var transmittance_sampler: sampler;

// The lights' filtering (`//!use shadow_filter`) over HLFS's rows, reading
// both atlases.
fn shadow_light(id: u32) -> ShadowLight {
    let light = lights[id];
    return ShadowLight(light.position_range.xyz, light.direction_outer.xyz, light.shadow_index, light.light_type, sun_penumbra(light.light_type, light.inner_angle));
}
fn compare_shadow_atlases(uv: vec2<f32>, layer: u32, depth_ref: f32) -> f32 {
    return min(budget_compare(shadow_atlas, shadow_sampler, uv, layer, depth_ref, 32u),
               budget_compare(static_shadow_atlas, shadow_sampler, uv, layer, depth_ref, 16u));
}
fn load_shadow_occluder_depth(pixel: vec2<i32>, layer: u32) -> f32 {
    return min(budget_depth(shadow_atlas, pixel, layer, 32u),
               budget_depth(static_shadow_atlas, pixel, layer, 16u));
}

// The contact shadows' march (`//!use contact_shadow`) over the per-tile
// depth bounds' pyramid.
fn contact_position(pixel: vec2<f32>, depth: f32) -> vec3<f32> { return world_position(pixel, depth); }
fn contact_pyramid_levels() -> i32 { return i32(textureNumLevels(screen_depth_bounds)); }
fn contact_pyramid_cell() -> f32 { return f32(TILE_SIZE); }
fn contact_pyramid_nearest(cell: vec2<i32>, level: i32) -> f32 { return textureLoad(screen_depth_bounds, cell, level).r; }

fn contact_visibility(light: CompactLight, position: vec3<f32>, normal: vec3<f32>) -> f32 {
    if globals.ambient.w<=0.0 || (light._pad&64u)!=0u { return 1.0; }
    let inc=incident(light,position);
    var reach=globals.ambient.w;
    if light.light_type!=0u { reach=min(reach,length(light.position_range.xyz-position)); }
    return contact_shadow(position,normal,inc.direction,reach,vec2<f32>(globals.screen_size));
}

fn scalar_shadow_factor(light_idx: u32, world_pos: vec3<f32>, N: vec3<f32>, frag_coord: vec2<f32>) -> f32 {
    if !ENABLE_SHADOWS { return 1.0; }
    if light_idx >= globals.light_count { return 1.0; }

    let light = lights[light_idx];
    let requested=select(light.shadow_index!=0xffffffffu,(light._pad&4u)!=0u,(light._pad&8u)!=0u);
    if !requested || (light._pad&48u)==48u {return 1.0;}
    let contact = contact_visibility(light,world_pos,N);
    if contact <= 0.0 || light.shadow_index == 4294967295u { return contact; }

    return min(contact, shadow_map_factor(shadow_light(light_idx), world_pos, N, cameras[0].position_near.xyz, globals.csm_splits, frag_coord));
}

fn shadow_factor(id: u32, position: vec3<f32>, normal: vec3<f32>, pixel: vec2<f32>, frame: u32) -> Visibility {
    let lit = scalar_shadow_factor(id,position,normal,pixel);
    // The RGB-visibility pipelines run only while glass casters exist.
    if USE_RAY_TRANSMISSION && lit > 0.0 {
        return visibility_from_rgb(lit * shadow_map_tint(shadow_light(id), position, normal, cameras[0].position_near.xyz, globals.csm_splits));
    }
    return Visibility(lit);
}

fn shadow_receiver(position: vec3<f32>, normal: vec3<f32>, pixel: vec2<f32>) -> vec3<f32> {
    return position;
}
fn shadow_factor_from_receiver(id: u32, origin: vec3<f32>, position: vec3<f32>, normal: vec3<f32>, pixel: vec2<f32>, frame: u32) -> Visibility {
    return shadow_factor(id,position,normal,pixel,frame);
}
