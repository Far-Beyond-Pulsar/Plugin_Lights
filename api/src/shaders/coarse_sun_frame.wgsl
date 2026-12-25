// The coarse sun map's frame row (helio-light-api `coarse_sun`, `//!use
// coarse_sun_frame_row`): what its producer writes and its readers read.

struct CoarseSunFrame {
    // xyz towards the sun; w above 0.5 while the map holds it.
    toward: vec4<f32>,
    // xyz the map's first axis; w a texel's side (m).
    u: vec4<f32>,
    // xyz its second axis.
    v: vec4<f32>,
    // xy the window's lower corner, z texels along a side, w the distance from
    // the eye within which the shadow maps still hold the casters (m).
    window: vec4<f32>,
    // x the `shadow_index` of the sun the map is of.
    sun: vec4<u32>,
}
