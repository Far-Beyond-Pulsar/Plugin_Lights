// The indirect light at a surface of the forward phase, from GI's probes: the
// sky's as far as it reaches the point, and what the surfaces round it bounce.
// Bindings of `ForwardLighting`'s group.
@group(3) @binding(21) var<uniform> frame_gi: GiFrame;
// One record where GI does not run, all of them where it does.
@group(3) @binding(22) var<storage, read> gi_probes: array<u32>;

// The indirect irradiance / pi at `from_camera` (metres, relative to the
// camera) on a surface of normal `n` that a normal map turned off its drawn
// face `face`, and in `w` how much the probes hold the point: the sky's ambient
// stands in for the rest. The glow of surfaces is in it, as nothing else lights
// a forward surface with it.
fn forward_bounced(from_camera: vec3<f32>, n: vec3<f32>, face: vec3<f32>) -> vec4<f32> {
    if arrayLength(&gi_probes) <= GI_PROBE_WORDS { return vec4<f32>(0.0); }
    let seen = gi_irradiance_on(from_camera, n, face, true, true);
    if seen.w >= 1.0 { return seen; }
    // Hidden from the probes round it (a crease, the foot of a wall): their
    // light without the visibility test, not the open sky's.
    let open = gi_irradiance_on(from_camera, n, face, false, true);
    if open.w <= seen.w { return seen; }
    return vec4<f32>(mix(open.rgb, seen.rgb, seen.w / open.w), open.w);
}
