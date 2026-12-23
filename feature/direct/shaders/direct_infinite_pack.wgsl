//!use helio_prelude
//!use frame_denoise_visibility
//!use frame_hash
//!use frame_ray_stream
//!use frame_light_samples
//!use light_list
//!use mesh_canopy_cover

struct PackParams {
    size: vec2<u32>,
    slot: u32,
    src_scale: u32,
    // Metres from the eye past which the canopy's cover grid dims the light
    // (`shadows.sun_far_cover_from`; 0: everywhere); below 0: it never does.
    cover_from: f32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
}

struct SelectedInfinite {
    toward: vec4<f32>,
    disk: vec4<f32>,
}

struct InfiniteSelection {
    count: u32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
    lights: array<SelectedInfinite, 32>,
}

@group(0) @binding(0) var denoised_vis: texture_2d<f32>;
@group(0) @binding(1) var out_layer: texture_storage_2d<rgba16float, write>;
@group(0) @binding(2) var<uniform> pack: PackParams;
@group(0) @binding(3) var<storage, read> selection: InfiniteSelection;
// What an earlier occluder (the impostors' traced casters) published as
// `directional_visibility`; a zeroed stand-in where none did.
@group(0) @binding(4) var prior: texture_2d_array<f32>;
@group(0) @binding(5) var gbuf_depth: texture_depth_2d;
@group(0) @binding(6) var<storage, read> cameras: array<Camera>;
// `helio_mesh_api::RAY_CANOPY_COVER`; one zeroed row where the frame has none.
@group(0) @binding(7) var<storage, read> canopy_cover: array<vec4<f32>>;
@group(0) @binding(8) var<storage, read> lights: array<GpuLight>;
// The lights `prior`'s layers are for (`directional_visibility_lights`).
@group(0) @binding(9) var<storage, read> prior_lights: array<u32>;

// The earlier occluders' share of light `light_row` (one-based), 1 where none
// holds a term for it.
fn prior_visibility(p: vec2<i32>, light_row: u32) -> vec3<f32> {
    let at = min(p, vec2<i32>(textureDimensions(prior)) - 1);
    let count = min(prior_lights[0], min(textureNumLayers(prior), arrayLength(&prior_lights) - 4u));
    for (var layer = 0u; layer < count; layer++) {
        let id = prior_lights[4u + layer];
        if id == 0u || light_id_local(id) + 1u != light_row { continue; }
        let before = textureLoad(prior, at, i32(layer), 0);
        if before.a > 0.5 { return saturate(before.rgb); }
    }
    return vec3<f32>(1.0);
}

// The far canopy's share of light `light_row` (one-based) at pixel `p`: past
// the reach of the traced crowns the cover grid stands in for them, fading in
// over the fifth before it so a crown is not counted twice. Here and not in
// the traced signal: it is exact at every pixel, nothing to filter.
fn far_canopy(p: vec2<i32>, light_row: u32) -> f32 {
    if pack.cover_from < 0.0 || arrayLength(&canopy_cover) < 2u { return 1.0; }
    if light_row == 0u || light_row > arrayLength(&lights) || !light_traces_shadows(lights[light_row - 1u]) { return 1.0; }
    let depth = textureLoad(gbuf_depth, p, 0);
    if helio_is_sky(depth) { return 1.0; }
    let at = helio_world_from_depth(cameras[0].view_proj_inv, (vec2<f32>(p) + 0.5) / vec2<f32>(pack.size), depth);
    let away = distance(at, cameras[0].position_near.xyz);
    let share = select(1.0, smoothstep(0.8 * pack.cover_from, pack.cover_from, away), pack.cover_from > 0.0);
    if share <= 0.0 { return 1.0; }
    return mix(1.0, canopy_cover_sun(at), share);
}

@compute @workgroup_size(8, 8)
fn direct_infinite_pack(@builtin(global_invocation_id) id: vec3<u32>) {
    if any(id.xy >= pack.size) {
        return;
    }
    let p = vec2<i32>(id.xy);
    if pack.slot >= selection.count {
        textureStore(out_layer, p, vec4<f32>(1.0, 1.0, 1.0, 0.0));
        return;
    }
    let dims = vec2<i32>(textureDimensions(denoised_vis, 0));
    let src = min(p / i32(max(pack.src_scale, 1u)), dims - 1);
    let vis = denoise_visibility(textureLoad(denoised_vis, src, 0));
    let light_row = bitcast<u32>(selection.lights[pack.slot].disk.y);
    let stand_ins = prior_visibility(p, light_row) * far_canopy(p, light_row);
    textureStore(out_layer, p, vec4<f32>(vis * stand_ins, 1.0));
}
