// The pages of the sun's occlusion clipmap (`sun_occlusion.wgsl`) a reader
// reads, as a self-describing request buffer the page manager reads back:
// a header carrying the epoch, frame and per-level eye pages the bitmap was
// stamped for, followed by a bit per page of each level's window
// (`SUN_OCCLUSION_REQUEST_BYTES`), set by whatever shades a point of the
// sun's light: the voxel terrain's occlusion rays, the G-buffer's pixels
// (`SunPageRequests`). A reader opts into it after `sun_occlusion` and binds
// `sun_requests` (`var<storage, read_write> sun_requests: SunOcclusionRequests`).

struct SunOcclusionRequests {
    epoch: vec2<u32>,
    frame: vec2<u32>,
    eye_pages: array<vec2<i32>, 20>,
    words: array<atomic<u32>>,
}

// Asks for the pages camera-relative `p` reads at `footprint` (m): its
// level's (`sun_occlusion_level`) under its filter's taps, in the current
// epoch. Nothing without an epoch (no producer publishes pages) or when the
// request buffer was stamped for a different epoch or eye page window.
fn sun_occlusion_request(p: vec3<f32>, footprint: f32) {
    if sun_occlusion_frame.epochs[0].right.w == 0.0 { return; }
    if any(sun_requests.epoch != sun_occlusion_frame.atlas.zw) { return; }
    let level = max(sun_occlusion_level(footprint), sun_occlusion_min_level());
    let at = sun_occlusion_texel(p, 0u, level);
    let base = at.texel + select(vec2<i32>(0), vec2<i32>(-1), at.frac < vec2<f32>(0.5));
    let eye = sun_occlusion_frame.epochs[0].levels[level].texel >> vec2<u32>(SUN_OCCLUSION_PAGE_SHIFT);
    if any(sun_requests.eye_pages[level] != eye) { return; }
    let side = 1 << SUN_OCCLUSION_WINDOW_SHIFT;
    let lo = (base >> vec2<u32>(SUN_OCCLUSION_PAGE_SHIFT)) - eye + side / 2;
    let hi = ((base + 1) >> vec2<u32>(SUN_OCCLUSION_PAGE_SHIFT)) - eye + side / 2;
    for (var y = lo.y; y <= hi.y; y++) {
        for (var x = lo.x; x <= hi.x; x++) {
            if x < 0 || y < 0 || x >= side || y >= side { continue; }
            let bit = (level * u32(side) + u32(y)) * u32(side) + u32(x);
            let mask = 1u << (bit & 31u);
            if (atomicLoad(&sun_requests.words[bit >> 5u]) & mask) == 0u {
                atomicOr(&sun_requests.words[bit >> 5u], mask);
            }
        }
    }
}
