// The normal of the face a G-buffer pixel lies on (`//!use
// direct_face_normal`): what a shadow ray leaves its surface along. A smooth
// or mapped shading normal leans over the face's neighbours, and an origin
// moved along it starts inside them (black bands on low-poly meshes and steep
// terrain). The reader has `position_at(pixel)`: xyz the frame-space point,
// w 0 for the sky.
//
// From the pixel at `p` (its point `center`, its shading normal `shading`) and
// its nearer neighbour in depth along each axis, in an image of `size` seen
// from `eye` along `forward`; `shading` where no neighbour is on the surface
// (`width`: a traced block's there).
fn direct_face_normal(p: vec2<i32>, center: vec3<f32>, shading: vec3<f32>, size: vec2<u32>, eye: vec3<f32>, forward: vec3<f32>, width: f32) -> vec3<f32> {
    let max_p = vec2<i32>(size) - vec2<i32>(1);
    let eye_dist = max(length(center - eye), 1e-3);
    let pl = position_at(max(p - vec2<i32>(1, 0), vec2<i32>(0)));
    let pr = position_at(min(p + vec2<i32>(1, 0), max_p));
    let pd = position_at(max(p - vec2<i32>(0, 1), vec2<i32>(0)));
    let pu = position_at(min(p + vec2<i32>(0, 1), max_p));
    let dl = select(1e30, abs(dot(pl.xyz - center, forward)), pl.w > 0.0);
    let dr = select(1e30, abs(dot(pr.xyz - center, forward)), pr.w > 0.0);
    let dd = select(1e30, abs(dot(pd.xyz - center, forward)), pd.w > 0.0);
    let du = select(1e30, abs(dot(pu.xyz - center, forward)), pu.w > 0.0);
    let edge_limit = min(0.05 * eye_dist, max(3.0 * width, 0.2));
    if min(dl, dr) > edge_limit || min(dd, du) > edge_limit {
        return shading;
    }
    let dx = select(center - pl.xyz, pr.xyz - center, dr < dl);
    let dy = select(center - pd.xyz, pu.xyz - center, du < dd);
    let g = cross(dy, dx);
    let len2 = dot(g, g);
    if len2 < 1e-12 {
        return shading;
    }
    let face = g * inverseSqrt(len2);
    return select(-face, face, dot(face, shading) >= 0.0);
}
