// The pages of the sun's occlusion clipmap (`sun_occlusion.wgsl`) a reader
// reads, as a request bitmap the page manager reads back: a bit a page of
// each level's window (`SUN_OCCLUSION_REQUEST_BYTES`), set by whatever
// shades a point of the sun's light: the voxel terrain's hits, the G-buffer's
// pixels (`SunPageRequests`). A reader opts into it after `sun_occlusion`
// and binds `sun_requests` (read_write `array<atomic<u32>>`).

// Asks for the pages camera-relative `p` reads at `footprint` (m): its
// level's (`sun_occlusion_level`) under its filter's taps, in the current
// epoch. Nothing without an epoch (no producer publishes pages).
fn sun_occlusion_request(p: vec3<f32>, footprint: f32) {
    if sun_occlusion_frame.epochs[0].right.w == 0.0 { return; }
    let level = sun_occlusion_level(footprint);
    let at = sun_occlusion_texel(p, 0u, level);
    let base = at.texel + select(vec2<i32>(0), vec2<i32>(-1), at.frac < vec2<f32>(0.5));
    let eye = sun_occlusion_frame.epochs[0].levels[level].texel >> vec2<u32>(SUN_OCCLUSION_PAGE_SHIFT);
    let side = 1 << SUN_OCCLUSION_WINDOW_SHIFT;
    let lo = (base >> vec2<u32>(SUN_OCCLUSION_PAGE_SHIFT)) - eye + side / 2;
    let hi = ((base + 1) >> vec2<u32>(SUN_OCCLUSION_PAGE_SHIFT)) - eye + side / 2;
    for (var y = lo.y; y <= hi.y; y++) {
        for (var x = lo.x; x <= hi.x; x++) {
            if x < 0 || y < 0 || x >= side || y >= side { continue; }
            let bit = (level * u32(side) + u32(y)) * u32(side) + u32(x);
            let mask = 1u << (bit & 31u);
            if (atomicLoad(&sun_requests[bit >> 5u]) & mask) == 0u {
                atomicOr(&sun_requests[bit >> 5u], mask);
            }
        }
    }
}
