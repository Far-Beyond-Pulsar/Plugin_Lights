//!use frame_denoise_visibility

struct PackParams {
    size: vec2<u32>,
    slot: u32,
    src_scale: u32,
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

// The earlier occluders' share of the light towards `toward`, 1 where none
// holds a term for it.
fn prior_visibility(p: vec2<i32>, toward: vec3<f32>) -> f32 {
    let at = min(p, vec2<i32>(textureDimensions(prior)) - 1);
    for (var layer = 0u; layer < textureNumLayers(prior); layer++) {
        let before = textureLoad(prior, at, i32(layer), 0);
        if dot(before.yzw, before.yzw) > 0.5 && dot(normalize(before.yzw), toward) > 0.99999 {
            return clamp(before.x, 0.0, 1.0);
        }
    }
    return 1.0;
}

@compute @workgroup_size(8, 8)
fn direct_infinite_pack(@builtin(global_invocation_id) id: vec3<u32>) {
    if any(id.xy >= pack.size) {
        return;
    }
    let p = vec2<i32>(id.xy);
    if pack.slot >= selection.count {
        textureStore(out_layer, p, vec4<f32>(1.0, 0.0, 1.0, 0.0));
        return;
    }
    let dims = vec2<i32>(textureDimensions(denoised_vis, 0));
    let src = min(p / i32(max(pack.src_scale, 1u)), dims - 1);
    let out0 = textureLoad(denoised_vis, src, 0);
    let vis = denoise_visibility_ratio(out0);
    let toward = selection.lights[pack.slot].toward.xyz;
    textureStore(out_layer, p, vec4<f32>(vis * prior_visibility(p, toward), toward));
}
