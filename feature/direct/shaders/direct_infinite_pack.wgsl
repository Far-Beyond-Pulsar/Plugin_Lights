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
    textureStore(out_layer, p, vec4<f32>(vis, toward));
}
