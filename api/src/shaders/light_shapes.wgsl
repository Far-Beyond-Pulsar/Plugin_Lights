// A light's shape, sampled (`helio_light_api`, `//!use light_shapes`, with
// `//!use light_list` and `//!use light_incidence`): a point on a light seen
// from a point, the radiance it sends there over the density it was drawn
// with, and that density for any direction (`light_shape_pdf`). The lights'
// one evaluation of a sampled light: the sampler of the frame's light
// samples calls it for the light a query chose, and a pass that samples an
// infinite light on its own calls it for that light.
//
// - **Sphere** (a point or spot light of nonzero radius, an area sphere): a
//   direction uniform in the cone the sphere subtends; the exact solid-angle
//   density.
// - **Rect**: uniform in the solid angle the rectangle subtends (Urena,
//   Fajardo and King, "An Area-Preserving Parametrization for Spherical
//   Rectangles", EGSR 2013); by area where that solid angle is under
//   `LIGHT_RECT_SOLID_MIN` (f32 cannot resolve it there).
// - **Disk**: uniform by area, the density converted to solid angle.
// - **Tube** (a capsule): uniform by area over the part of its cylinder the
//   point sees and over each end's sphere cap toward the point; a cap's
//   point inside the cylinder is a null sample (radiance and density 0), so
//   a tube's density integrates to the share of samples that are not null.
// - **Directional** with a disc: uniform in the disc's cone; without one, a
//   delta.
//
// A light without extent (`light_has_extent`) is a delta: its incidence at
// the point (`light_incidence`) and density 0. A light's range, its spot
// cone and its colour and intensity shape it as a whole, from its centre (as
// `light_arrival` does); its IES profile and light function are taken along
// the direction from the sampled point, the air a directional light crosses
// along its centre's direction. Radiance is the axial intensity over the
// projected area (`light_projected_area`): far away, any shape lights as
// the point it shrinks to.
//
// **A point in the light's own coordinates** (`LightSample::point` of the
// frame's light contract): a sample names its point by a word the same from
// every receiver, which follows the light as it moves or turns. Two 16-bit
// numbers in [0, 1) (`light_point_numbers`): a rect's place on its face along
// its two edges; a disk's (radius squared over the radius's, angle) in its
// axis's basis; a tube's (along its whole length with the caps, around) in
// its axis's basis, uniform in area over the capsule (the caps by
// Archimedes' hat-box rule); a directional light's place in its disc's cone
// in its direction's basis; a sphere's direction from its centre in its
// axis's basis (`scene_pack_unit`). A delta light's word is 0. A draw encodes
// the point it drew and evaluates at the decoded one (`light_shape_at`), so
// the word is exactly what was evaluated: a point drawn continuously lands
// on a lattice of 1/65536 of the shape, a bias of that order. Disks, suns and
// a rect drawn by area draw from the word itself.

const LIGHT_SHAPE_PI: f32 = 3.14159265358979;
// A rectangle that subtends less solid angle than this is sampled by area.
const LIGHT_RECT_SOLID_MIN: f32 = 1e-3;
// The thinnest tube radius taken (m): a tube of radius 0 is a line, which
// emits nothing by area.
const LIGHT_TUBE_RADIUS_MIN: f32 = 1e-4;

// A sample of a light from a point: toward the point on the light (`L`,
// unit) and how far it is (`distance`; a directional light: 1e30), the
// radiance it sends to the point over the density it was drawn with
// (`radiance`; a delta light's: its incidence), that solid-angle density
// (`pdf`; 0: a delta light) and the point in the light's own coordinates
// (`point`, the file's head). Zero radiance: no light from it there.
struct LightShapeSample {
    L: vec3<f32>,
    radiance: vec3<f32>,
    distance: f32,
    pdf: f32,
    point: u32,
}

fn light_shape_none() -> LightShapeSample {
    return LightShapeSample(vec3<f32>(0.0, 0.0, 1.0), vec3<f32>(0.0), 0.0, 0.0, 0u);
}

// An orthonormal basis about unit `n` (columns: two tangents, `n`).
fn light_shape_basis(n: vec3<f32>) -> mat3x3<f32> {
    let s = select(-1.0, 1.0, n.z >= 0.0);
    let a = -1.0 / (s + n.z);
    let b = n.x * n.y * a;
    return mat3x3<f32>(
        vec3<f32>(1.0 + s * n.x * n.x * a, s * b, -s * n.x),
        vec3<f32>(b, s + n.y * n.y * a, -n.y),
        n,
    );
}

// The light's axis (unit) and its rect's height axis.
fn light_shape_axis(light: GpuLight) -> vec3<f32> {
    return normalize(light.direction_outer.xyz);
}

// The radius of a sphere about a local light's centre that holds its shape
// (what bounds where it can be seen from).
fn light_shape_bound_radius(light: GpuLight) -> f32 {
    switch light_shape(light) {
        case 1u: { return 0.5 * length(light.shape.zw); }
        case 3u: { return light.shape.y + 0.5 * light.shape.z; }
        default: { return light.shape.y; }
    }
}

// What a local light sends from any point of its shape toward frame point
// `p` before its profile: colour times intensity over the projected area
// (its radiance), windowed by the range and shaped by the spot cone, both
// from its centre. Zero past its range.
fn light_shape_radiance(light: GpuLight, p: vec3<f32>) -> vec3<f32> {
    let to_c = light.position_range.xyz - p;
    let d = length(to_c);
    if !(d <= light.position_range.w) { return vec3<f32>(0.0); }
    let x = d / light.position_range.w;
    var w = max(0.0, 1.0 - x * x * x * x);
    if light.light_type == LIGHT_SPOT {
        w *= smoothstep(light.direction_outer.w, light.inner_angle, dot(-to_c / max(d, 1e-6), light.direction_outer.xyz));
    }
    return light.color_intensity.xyz * light.color_intensity.w * w / max(light_projected_area(light), 1e-12);
}

// The share of a cone's solid angle over 2 pi for a cone of half-angle
// sine squared `sin2`: `1 - cos`, without f32 cancellation.
fn light_cone_one_minus_cos(sin2: f32) -> f32 {
    return sin2 / (1.0 + sqrt(max(1.0 - sin2, 0.0)));
}

// A direction uniform in the cone about unit `axis` whose `1 - cos` is
// `one_minus`, from two uniform numbers.
fn light_cone_direction(axis: vec3<f32>, one_minus: f32, u: vec2<f32>) -> vec3<f32> {
    let k = u.x * one_minus;
    let cos_t = 1.0 - k;
    let sin_t = sqrt(max(k * (2.0 - k), 0.0));
    let phi = 2.0 * LIGHT_SHAPE_PI * u.y;
    return light_shape_basis(axis) * vec3<f32>(sin_t * cos(phi), sin_t * sin(phi), cos_t);
}

// ── The spherical rectangle (Urena et al. 2013) ─────────────────────────────

// A rectangle seen from a point: its corner and axes in the point's frame
// (`x0..x1` along `ex`, `y0..y1` along `ey`, at depth `z0 < 0` along `ez`)
// and what its sampling needs (`b0`, `b1`, `k`, `solid` the solid angle).
struct LightSphRect {
    o: vec3<f32>,
    ex: vec3<f32>,
    ey: vec3<f32>,
    ez: vec3<f32>,
    x0: f32,
    x1: f32,
    y0: f32,
    y1: f32,
    z0: f32,
    b0: f32,
    b1: f32,
    k: f32,
    solid: f32,
}

// `asin` of `x` in -1..1 to f32's precision (Cephes' `asinf`). A driver's
// `asin` and `acos` may be a short polynomial, off by about 1e-4 radians, which
// a rectangle's solid angle (a sum of four angles, small for a small or far
// rectangle) cannot take: it is the sample's density.
fn light_asin(x: f32) -> f32 {
    let a = min(abs(x), 1.0);
    let steep = a > 0.5;
    let z = select(a * a, 0.5 * (1.0 - a), steep);
    let s = select(a, sqrt(z), steep);
    let y = s + s * z * (0.16666752 + z * (0.07495300 + z * (0.04547003 + z * (0.02418131 + z * 0.04216320))));
    return sign(x) * select(y, 0.5 * LIGHT_SHAPE_PI - 2.0 * y, steep);
}

// The rectangle with corner `s`, edges `ex` (length `w`) and `ey` (length
// `h`, unit axes), from point `o`.
fn light_sph_rect(s: vec3<f32>, ex: vec3<f32>, ey: vec3<f32>, w: f32, h: f32, o: vec3<f32>) -> LightSphRect {
    var ez = cross(ex, ey);
    let d = s - o;
    let x0 = dot(d, ex);
    let y0 = dot(d, ey);
    var z0 = dot(d, ez);
    if z0 > 0.0 {
        ez = -ez;
        z0 = -z0;
    }
    let x1 = x0 + w;
    let y1 = y0 + h;
    let v00 = vec3<f32>(x0, y0, z0);
    let v01 = vec3<f32>(x0, y1, z0);
    let v10 = vec3<f32>(x1, y0, z0);
    let v11 = vec3<f32>(x1, y1, z0);
    let n0 = normalize(cross(v00, v10));
    let n1 = normalize(cross(v10, v11));
    let n2 = normalize(cross(v11, v01));
    let n3 = normalize(cross(v01, v00));
    // Each inner angle of the spherical quadrilateral is pi/2 plus `a`, so
    // the solid angle (their sum less 2 pi) is the sum of the `a`: no
    // difference of near equal numbers.
    let a0 = light_asin(dot(n0, n1));
    let a1 = light_asin(dot(n1, n2));
    let a2 = light_asin(dot(n2, n3));
    let a3 = light_asin(dot(n3, n0));
    let k = LIGHT_SHAPE_PI - a2 - a3;
    return LightSphRect(o, ex, ey, ez, x0, x1, y0, y1, z0, n0.z, n2.z, k, a0 + a1 + a2 + a3);
}

// The point of the rectangle at uniform numbers `u`: uniform in its solid
// angle.
fn light_sph_rect_point(r: LightSphRect, u: vec2<f32>) -> vec3<f32> {
    let au = u.x * r.solid + r.k;
    let fu = (cos(au) * r.b0 - r.b1) / sin(au);
    var cu = select(-1.0, 1.0, fu > 0.0) / sqrt(fu * fu + r.b0 * r.b0);
    cu = clamp(cu, -1.0, 1.0);
    let xu = clamp(-(cu * r.z0) / max(sqrt(1.0 - cu * cu), 1e-7), r.x0, r.x1);
    let dd = sqrt(xu * xu + r.z0 * r.z0);
    let h0 = r.y0 / sqrt(dd * dd + r.y0 * r.y0);
    let h1 = r.y1 / sqrt(dd * dd + r.y1 * r.y1);
    let hv = h0 + u.y * (h1 - h0);
    let hv2 = hv * hv;
    let yv = select(r.y1, (hv * dd) / sqrt(max(1.0 - hv2, 1e-12)), hv2 < 1.0 - 1e-6);
    return r.o + xu * r.ex + yv * r.ey + r.z0 * r.ez;
}

// ── Each shape's frame ──────────────────────────────────────────────────────

// A flat shape (rect, disk) seen from `p`: whether it emits toward `p`.
fn light_flat_faces(light: GpuLight, p: vec3<f32>) -> bool {
    let side = dot(light_shape_axis(light), p - light.position_range.xyz);
    return select(side > 0.0, side != 0.0, light.tangent.w > 0.5);
}

// The rectangle's corner, emission axis and tangent axes.
struct LightRectFrame {
    corner: vec3<f32>,
    axis: vec3<f32>,
    ex: vec3<f32>,
    ey: vec3<f32>,
    w: f32,
    h: f32,
}

fn light_rect_frame(light: GpuLight) -> LightRectFrame {
    let axis = light_shape_axis(light);
    let ex = normalize(light.tangent.xyz - dot(light.tangent.xyz, axis) * axis);
    let ey = cross(axis, ex);
    let w = light.shape.z;
    let h = light.shape.w;
    return LightRectFrame(light.position_range.xyz - 0.5 * w * ex - 0.5 * h * ey, axis, ex, ey, w, h);
}

// Whether the rectangle is sampled by its solid angle from `p` (else by
// area), and that spherical rectangle.
fn light_rect_spherical(f: LightRectFrame, p: vec3<f32>) -> LightSphRect {
    return light_sph_rect(f.corner, f.ex, f.ey, f.w, f.h, p);
}

// The tube seen from `p`: its axis, the part of its cylinder `p` sees
// (azimuth `phi0 +- half` about the axis from `e1`), the visible areas, the
// chance a sample takes the cylinder.
struct LightTubeView {
    axis: vec3<f32>,
    e1: vec3<f32>,
    e2: vec3<f32>,
    radius: f32,
    length: f32,
    half: f32,
    cylinder_area: f32,
    cap_area: f32,
    p_cylinder: f32,
}

fn light_tube_view(light: GpuLight, p: vec3<f32>) -> LightTubeView {
    let axis = normalize(light.tangent.xyz);
    let r = max(light.shape.y, LIGHT_TUBE_RADIUS_MIN);
    let len = light.shape.z;
    let rel = p - light.position_range.xyz;
    let across = rel - dot(rel, axis) * axis;
    let dist = length(across);
    var e1: vec3<f32>;
    if dist > 1e-6 {
        e1 = across / dist;
    } else {
        e1 = light_shape_basis(axis)[0];
    }
    let e2 = cross(axis, e1);
    // The cylinder's points facing `p`: cos(phi) > r / dist.
    let half = select(0.0, acos(clamp(r / max(dist, 1e-9), 0.0, 1.0)), dist > r);
    let cylinder_area = 2.0 * half * r * len;
    // Each cap is sampled over the sphere cap toward `p` (cos > r / D), whose
    // area is 2 pi r^2 (1 - r / D); the two caps together at most 4 pi r^2.
    let a = light.position_range.xyz + 0.5 * len * axis;
    let b = light.position_range.xyz - 0.5 * len * axis;
    let cap_a = 2.0 * LIGHT_SHAPE_PI * r * r * max(1.0 - r / max(length(p - a), r), 0.0);
    let cap_b = 2.0 * LIGHT_SHAPE_PI * r * r * max(1.0 - r / max(length(p - b), r), 0.0);
    let cap_area = cap_a + cap_b;
    let total = cylinder_area + cap_area;
    return LightTubeView(axis, e1, e2, r, len, half, cylinder_area, cap_area, select(0.0, cylinder_area / total, total > 0.0));
}

// The area density (per m^2) a tube's sample lands at point `y` with, from
// `p`: the cylinder's and the caps' each uniform over what is sampled.
fn light_tube_area_density(light: GpuLight, v: LightTubeView, p: vec3<f32>, y: vec3<f32>) -> f32 {
    let along = dot(y - light.position_range.xyz, v.axis);
    if abs(along) < 0.5 * v.length - 1e-6 * max(v.length, 1.0) || v.cap_area <= 0.0 {
        return select(0.0, v.p_cylinder / v.cylinder_area, v.cylinder_area > 0.0);
    }
    let end = light.position_range.xyz + sign(along) * 0.5 * v.length * v.axis;
    let r = v.radius;
    let cap = 2.0 * LIGHT_SHAPE_PI * r * r * max(1.0 - r / max(length(p - end), r), 0.0);
    // The cap's sphere cap is chosen in proportion to its area, then sampled
    // uniformly over it.
    return (1.0 - v.p_cylinder) / v.cap_area * select(0.0, 1.0, cap > 0.0);
}

// ── Points in the light's own coordinates ──────────────────────────────────

// A number in [0, 1) as 16 bits, and back (the middle of its step, as
// `light_query_position_uniforms` reads a query's numbers: a word a draw
// took from a query is its own encoding).
fn light_point_bits(x: f32) -> u32 {
    return u32(clamp(x * 65536.0, 0.0, 65535.0));
}

fn light_point_word(a: f32, b: f32) -> u32 {
    return light_point_bits(a) | (light_point_bits(b) << 16u);
}

fn light_point_numbers(word: u32) -> vec2<f32> {
    return (vec2<f32>(f32(word & 0xffffu), f32(word >> 16u)) + 0.5) / 65536.0;
}

// An angle about an axis as a number in [0, 1).
fn light_point_turn(x: f32, y: f32) -> f32 {
    let t = atan2(y, x) / (2.0 * LIGHT_SHAPE_PI);
    return select(t, t + 1.0, t < 0.0);
}

// A sphere's basis: its axis's, or the frame's where it has none.
fn light_sphere_basis(light: GpuLight) -> mat3x3<f32> {
    let a = light.direction_outer.xyz;
    if !(dot(a, a) > 1e-12) { return mat3x3<f32>(vec3<f32>(1.0, 0.0, 0.0), vec3<f32>(0.0, 1.0, 0.0), vec3<f32>(0.0, 0.0, 1.0)); }
    return light_shape_basis(normalize(a));
}

// Single-basis encode/decode helpers shared by `light_shape_word`,
// `light_shape_point`, `light_shape_at` and `light_sample_evaluate`.
fn light_rect_word_of(f: LightRectFrame, y: vec3<f32>) -> u32 {
    return light_point_word(dot(y - f.corner, f.ex) / f.w, dot(y - f.corner, f.ey) / f.h);
}

fn light_tube_word_of(c: vec3<f32>, axis: vec3<f32>, basis: mat3x3<f32>, r: f32, len: f32, y: vec3<f32>) -> u32 {
    let half = 0.5 * len + r;
    let rel = y - c;
    return light_point_word(0.5 + 0.5 * dot(rel, axis) / half, light_point_turn(dot(rel, basis[0]), dot(rel, basis[1])));
}

fn light_sphere_word_of(c: vec3<f32>, basis: mat3x3<f32>, r: f32, y: vec3<f32>) -> u32 {
    let to_y = (y - c) / r;
    return scene_pack_unit(normalize(to_y * basis));
}

// The word of point `y` of `light`'s shape (a local light of extent).
fn light_shape_word(light: GpuLight, y: vec3<f32>) -> u32 {
    let c = light.position_range.xyz;
    let kind = light_shape(light);
    if kind == LIGHT_SHAPE_RECT {
        return light_rect_word_of(light_rect_frame(light), y);
    }
    if kind == LIGHT_SHAPE_DISK {
        let basis = light_shape_basis(light_shape_axis(light));
        let rel = y - c;
        let r = light.shape.y;
        return light_point_word(dot(rel, rel) / (r * r), light_point_turn(dot(rel, basis[0]), dot(rel, basis[1])));
    }
    if kind == LIGHT_SHAPE_TUBE {
        let axis = normalize(light.tangent.xyz);
        let basis = light_shape_basis(axis);
        let r = max(light.shape.y, LIGHT_TUBE_RADIUS_MIN);
        return light_tube_word_of(c, axis, basis, r, light.shape.z, y);
    }
    return light_sphere_word_of(c, light_sphere_basis(light), light.shape.y, y);
}

// The point of `light`'s shape a word names, and its outward normal there
// (a flat shape's: its side toward `p`).
struct LightShapePoint {
    y: vec3<f32>,
    n: vec3<f32>,
}

fn light_rect_point_of(f: LightRectFrame, c: vec3<f32>, u: vec2<f32>, p: vec3<f32>) -> LightShapePoint {
    let n = f.axis * sign(dot(f.axis, p - c));
    return LightShapePoint(f.corner + u.x * f.w * f.ex + u.y * f.h * f.ey, n);
}

fn light_disk_point_of(c: vec3<f32>, axis: vec3<f32>, basis: mat3x3<f32>, radius: f32, u: vec2<f32>, p: vec3<f32>) -> LightShapePoint {
    let r = radius * sqrt(u.x);
    let phi = 2.0 * LIGHT_SHAPE_PI * u.y;
    return LightShapePoint(c + r * (cos(phi) * basis[0] + sin(phi) * basis[1]), axis * sign(dot(axis, p - c)));
}

fn light_tube_point_of(c: vec3<f32>, axis: vec3<f32>, basis: mat3x3<f32>, r: f32, len: f32, u: vec2<f32>) -> LightShapePoint {
    let h = (2.0 * u.x - 1.0) * (0.5 * len + r);
    let phi = 2.0 * LIGHT_SHAPE_PI * u.y;
    let around = cos(phi) * basis[0] + sin(phi) * basis[1];
    if abs(h) <= 0.5 * len {
        return LightShapePoint(c + h * axis + r * around, around);
    }
    // A cap: its height above the end, its ring's radius there.
    let z = min(abs(h) - 0.5 * len, r);
    let n = (sign(h) * z * axis + sqrt(max(r * r - z * z, 0.0)) * around) / r;
    return LightShapePoint(c + sign(h) * 0.5 * len * axis + r * n, n);
}

fn light_sphere_point_of(c: vec3<f32>, basis: mat3x3<f32>, r: f32, word: u32) -> LightShapePoint {
    let n = basis * scene_unpack_unit(word);
    return LightShapePoint(c + r * n, n);
}

fn light_shape_point(light: GpuLight, word: u32, p: vec3<f32>) -> LightShapePoint {
    let c = light.position_range.xyz;
    let kind = light_shape(light);
    let u = light_point_numbers(word);
    if kind == LIGHT_SHAPE_RECT {
        return light_rect_point_of(light_rect_frame(light), c, u, p);
    }
    if kind == LIGHT_SHAPE_DISK {
        let axis = light_shape_axis(light);
        return light_disk_point_of(c, axis, light_shape_basis(axis), light.shape.y, u, p);
    }
    if kind == LIGHT_SHAPE_TUBE {
        let axis = normalize(light.tangent.xyz);
        let r = max(light.shape.y, LIGHT_TUBE_RADIUS_MIN);
        return light_tube_point_of(c, axis, light_shape_basis(axis), r, light.shape.z, u);
    }
    return light_sphere_point_of(c, light_sphere_basis(light), light.shape.y, word);
}

// `light` at the point `word` names, seen from frame point `p` (the eye at
// `eye`): toward it (`L`) and how far (`distance`), the radiance it sends
// along `L` (`seen`: what a ray meeting it there sees, `light_seen`), the
// share of the light's own measure a unit of solid angle holds there
// (`measure`, d(solid angle)/d(measure): `cos_l / d^2` for a surface, 1 for
// a directional light's disc and for a delta light, whose `seen` is its
// incidence), and the solid-angle density `light_sample_evaluate` draws `L`
// with (`pdf`, as `light_shape_pdf`; 0: a delta light). `seen` 0: no light
// from that point here (behind, out of range, not facing `p`).
struct LightShapeAt {
    L: vec3<f32>,
    distance: f32,
    seen: vec3<f32>,
    measure: f32,
    pdf: f32,
}

fn light_shape_at_none() -> LightShapeAt {
    return LightShapeAt(vec3<f32>(0.0, 0.0, 1.0), 0.0, vec3<f32>(0.0), 0.0, 0.0);
}

fn light_shape_at(light: GpuLight, p: vec3<f32>, word: u32, eye: vec3<f32>) -> LightShapeAt {
    if !light_has_extent(light) {
        let r = light_incidence(light, p, eye);
        return LightShapeAt(r.L, select(r.distance, 1e30, light.light_type == LIGHT_DIRECTIONAL), r.radiance, 1.0, 0.0);
    }
    if light.light_type == LIGHT_DIRECTIONAL {
        let toward = normalize(-light.direction_outer.xyz);
        let s = sin(0.5 * light.shape.y);
        let one_minus = 2.0 * s * s;
        let solid = 2.0 * LIGHT_SHAPE_PI * one_minus;
        let L = light_cone_direction(toward, one_minus, light_point_numbers(word));
        let seen = light.color_intensity.xyz * light.color_intensity.w * light_air(light, p, eye, toward) / solid;
        return LightShapeAt(L, 1e30, seen, 1.0, 1.0 / solid);
    }
    let kind = light_shape(light);
    if (kind == LIGHT_SHAPE_RECT || kind == LIGHT_SHAPE_DISK) && !light_flat_faces(light, p) { return light_shape_at_none(); }
    let le = light_shape_radiance(light, p);
    if all(le <= vec3<f32>(0.0)) { return light_shape_at_none(); }
    let c = light.position_range.xyz;
    let u = light_point_numbers(word);
    if kind == LIGHT_SHAPE_RECT {
        let f = light_rect_frame(light);
        let at = light_rect_point_of(f, c, u, p);
        let gap = at.y - p;
        let d2 = dot(gap, gap);
        let d = sqrt(d2);
        if !(d > 0.0) { return light_shape_at_none(); }
        let L = gap / d;
        let cos_l = dot(at.n, -L);
        if !(cos_l > 0.0) { return light_shape_at_none(); }
        let measure = cos_l / d2;
        let sr = light_rect_spherical(f, p);
        let pdf = select(1.0 / (measure * f.w * f.h), 1.0 / sr.solid, sr.solid >= LIGHT_RECT_SOLID_MIN);
        return LightShapeAt(L, d, le * light_profile(light, -L, p), measure, pdf);
    }
    if kind == LIGHT_SHAPE_DISK {
        let axis = light_shape_axis(light);
        let r = light.shape.y;
        let at = light_disk_point_of(c, axis, light_shape_basis(axis), r, u, p);
        let gap = at.y - p;
        let d2 = dot(gap, gap);
        let d = sqrt(d2);
        if !(d > 0.0) { return light_shape_at_none(); }
        let L = gap / d;
        let cos_l = dot(at.n, -L);
        if !(cos_l > 0.0) { return light_shape_at_none(); }
        let measure = cos_l / d2;
        let pdf = 1.0 / (measure * LIGHT_SHAPE_PI * r * r);
        return LightShapeAt(L, d, le * light_profile(light, -L, p), measure, pdf);
    }
    if kind == LIGHT_SHAPE_TUBE {
        let v = light_tube_view(light, p);
        let at = light_tube_point_of(c, v.axis, light_shape_basis(v.axis), v.radius, v.length, u);
        let gap = at.y - p;
        let d2 = dot(gap, gap);
        let d = sqrt(d2);
        if !(d > 0.0) { return light_shape_at_none(); }
        let L = gap / d;
        let cos_l = dot(at.n, -L);
        if !(cos_l > 0.0) { return light_shape_at_none(); }
        let measure = cos_l / d2;
        let pdf = light_tube_area_density(light, v, p, at.y) / measure;
        return LightShapeAt(L, d, le * light_profile(light, -L, p), measure, pdf);
    }
    // Sphere: build basis once and handle inside/outside.
    let r = light.shape.y;
    let at = light_sphere_point_of(c, light_sphere_basis(light), r, word);
    let gap = at.y - p;
    let d2 = dot(gap, gap);
    let d = sqrt(d2);
    if !(d > 0.0) { return light_shape_at_none(); }
    let L = gap / d;
    let to_c = c - p;
    let to_c2 = dot(to_c, to_c);
    let inside = to_c2 <= r * r;
    // From inside a sphere its far side faces in; elsewhere a point facing
    // away is on the far side of a convex shape (not the first a ray meets).
    let cos_l = select(dot(at.n, -L), abs(dot(at.n, L)), inside);
    if !(cos_l > 0.0) { return light_shape_at_none(); }
    let measure = cos_l / d2;
    let pdf = select(
        1.0 / (2.0 * LIGHT_SHAPE_PI * light_cone_one_minus_cos(r * r / to_c2)),
        1.0 / (4.0 * LIGHT_SHAPE_PI),
        inside,
    );
    return LightShapeAt(L, d, le * light_profile(light, -L, p), measure, pdf);
}

// ── Sampling ────────────────────────────────────────────────────────────────

// The word of a point drawn on a local light of extent from frame point `p`
// with uniform numbers `u` and the query's own word `random` (their 16-bit
// form); `found` false: no point (a tube's cap point inside its cylinder).
struct LightShapeDrawn {
    word: u32,
    found: bool,
}

fn light_tube_draw_with(c: vec3<f32>, v: LightTubeView, basis: mat3x3<f32>, p: vec3<f32>, u: vec2<f32>) -> LightShapeDrawn {
    if v.cylinder_area + v.cap_area <= 0.0 { return LightShapeDrawn(0u, false); }
    if u.x < v.p_cylinder {
        // The visible strip of the cylinder: uniform in azimuth and along.
        let s = u.x / v.p_cylinder;
        let phi = (2.0 * s - 1.0) * v.half;
        let n = cos(phi) * v.e1 + sin(phi) * v.e2;
        return LightShapeDrawn(light_tube_word_of(c, v.axis, basis, v.radius, v.length, c + (u.y - 0.5) * v.length * v.axis + v.radius * n), true);
    }
    // A cap: one of the two ends in proportion to its sampled area, then
    // uniform over the sphere cap facing `p`.
    let s = (u.x - v.p_cylinder) / (1.0 - v.p_cylinder);
    let a = c + 0.5 * v.length * v.axis;
    let b = c - 0.5 * v.length * v.axis;
    let r = v.radius;
    let cap_a = 2.0 * LIGHT_SHAPE_PI * r * r * max(1.0 - r / max(length(p - a), r), 0.0);
    let pick_a = s * v.cap_area < cap_a;
    let end = select(b, a, pick_a);
    let outward = select(-v.axis, v.axis, pick_a);
    let t = select((s * v.cap_area - cap_a) / max(v.cap_area - cap_a, 1e-30), s * v.cap_area / max(cap_a, 1e-30), pick_a);
    let to_p = p - end;
    let dp = length(to_p);
    let n = light_cone_direction(to_p / dp, 1.0 - r / dp, vec2<f32>(clamp(t, 0.0, 1.0), u.y));
    // A point of the sphere inside the cylinder is not on the tube.
    if dot(n, outward) < 0.0 { return LightShapeDrawn(0u, false); }
    return LightShapeDrawn(light_tube_word_of(c, v.axis, basis, v.radius, v.length, end + r * n), true);
}

fn light_shape_draw(light: GpuLight, p: vec3<f32>, u: vec2<f32>, random: u32) -> LightShapeDrawn {
    let c = light.position_range.xyz;
    let kind = light_shape(light);
    if kind == LIGHT_SHAPE_RECT {
        let f = light_rect_frame(light);
        let sr = light_rect_spherical(f, p);
        if sr.solid >= LIGHT_RECT_SOLID_MIN {
            return LightShapeDrawn(light_rect_word_of(f, light_sph_rect_point(sr, u)), true);
        }
        // By area: uniform over the face, the query's numbers themselves.
        return LightShapeDrawn(random, true);
    }
    if kind == LIGHT_SHAPE_DISK {
        // Uniform by area: radius squared and angle, the query's numbers.
        return LightShapeDrawn(random, true);
    }
    if kind == LIGHT_SHAPE_TUBE {
        let v = light_tube_view(light, p);
        return light_tube_draw_with(c, v, light_shape_basis(v.axis), p, u);
    }
    // A sphere: uniform in the cone it subtends (every direction from
    // inside it), the point where that direction meets it.
    let r = light.shape.y;
    let to_c = c - p;
    let d2 = dot(to_c, to_c);
    let basis = light_sphere_basis(light);
    if d2 <= r * r {
        let z = 1.0 - 2.0 * u.x;
        let s = sqrt(max(1.0 - z * z, 0.0));
        let phi = 2.0 * LIGHT_SHAPE_PI * u.y;
        let L = vec3<f32>(s * cos(phi), s * sin(phi), z);
        let along = dot(L, to_c);
        return LightShapeDrawn(light_sphere_word_of(c, basis, r, p + (along + sqrt(max(r * r - (d2 - along * along), 0.0))) * L), true);
    }
    let one_minus = light_cone_one_minus_cos(r * r / d2);
    let L = light_cone_direction(to_c / sqrt(d2), one_minus, u);
    let along = dot(L, to_c);
    return LightShapeDrawn(light_sphere_word_of(c, basis, r, p + (along - sqrt(max(r * r - (d2 - along * along), 0.0))) * L), true);
}

// One sample of `light` seen from frame point `p` (the eye at `eye`), from a
// query's position word `random` (two 16-bit uniform numbers, low first:
// `light_query_position_uniforms`). Builds each shape's basis and spherical
// parametrization once, encodes the drawn point in the light's own coordinates
// and evaluates at the decoded lattice point (exact parity with `light_shape_at`).
fn light_sample_evaluate(light: GpuLight, p: vec3<f32>, random: u32, eye: vec3<f32>) -> LightShapeSample {
    if !light_has_extent(light) {
        let r = light_incidence(light, p, eye);
        return LightShapeSample(r.L, r.radiance, select(r.distance, 1e30, light.light_type == LIGHT_DIRECTIONAL), 0.0, 0u);
    }
    if light.light_type == LIGHT_DIRECTIONAL {
        let at = light_shape_at(light, p, random, eye);
        if !(at.pdf > 0.0) || all(at.seen <= vec3<f32>(0.0)) { return light_shape_none(); }
        return LightShapeSample(at.L, at.seen / at.pdf, at.distance, at.pdf, random);
    }
    let kind = light_shape(light);
    if (kind == LIGHT_SHAPE_RECT || kind == LIGHT_SHAPE_DISK) && !light_flat_faces(light, p) { return light_shape_none(); }
    let le = light_shape_radiance(light, p);
    if all(le <= vec3<f32>(0.0)) { return light_shape_none(); }
    let c = light.position_range.xyz;
    let u_draw = light_point_numbers(random);
    if kind == LIGHT_SHAPE_RECT {
        let f = light_rect_frame(light);
        let sr = light_rect_spherical(f, p);
        var word = random;
        if sr.solid >= LIGHT_RECT_SOLID_MIN {
            word = light_rect_word_of(f, light_sph_rect_point(sr, u_draw));
        }
        let at = light_rect_point_of(f, c, light_point_numbers(word), p);
        let gap = at.y - p;
        let d2 = dot(gap, gap);
        let d = sqrt(d2);
        if !(d > 0.0) { return light_shape_none(); }
        let L = gap / d;
        let cos_l = dot(at.n, -L);
        if !(cos_l > 0.0) { return light_shape_none(); }
        let measure = cos_l / d2;
        let pdf = select(1.0 / (measure * f.w * f.h), 1.0 / sr.solid, sr.solid >= LIGHT_RECT_SOLID_MIN);
        if !(pdf > 0.0) { return light_shape_none(); }
        let seen = le * light_profile(light, -L, p);
        if all(seen <= vec3<f32>(0.0)) { return light_shape_none(); }
        return LightShapeSample(L, seen / pdf, d, pdf, word);
    }
    if kind == LIGHT_SHAPE_DISK {
        let axis = light_shape_axis(light);
        let r = light.shape.y;
        let at = light_disk_point_of(c, axis, light_shape_basis(axis), r, u_draw, p);
        let gap = at.y - p;
        let d2 = dot(gap, gap);
        let d = sqrt(d2);
        if !(d > 0.0) { return light_shape_none(); }
        let L = gap / d;
        let cos_l = dot(at.n, -L);
        if !(cos_l > 0.0) { return light_shape_none(); }
        let measure = cos_l / d2;
        let pdf = 1.0 / (measure * LIGHT_SHAPE_PI * r * r);
        if !(pdf > 0.0) { return light_shape_none(); }
        let seen = le * light_profile(light, -L, p);
        if all(seen <= vec3<f32>(0.0)) { return light_shape_none(); }
        return LightShapeSample(L, seen / pdf, d, pdf, random);
    }
    if kind == LIGHT_SHAPE_TUBE {
        let v = light_tube_view(light, p);
        let basis = light_shape_basis(v.axis);
        let drawn = light_tube_draw_with(c, v, basis, p, u_draw);
        if !drawn.found { return light_shape_none(); }
        let at = light_tube_point_of(c, v.axis, basis, v.radius, v.length, light_point_numbers(drawn.word));
        let gap = at.y - p;
        let d2 = dot(gap, gap);
        let d = sqrt(d2);
        if !(d > 0.0) { return light_shape_none(); }
        let L = gap / d;
        let cos_l = dot(at.n, -L);
        if !(cos_l > 0.0) { return light_shape_none(); }
        let measure = cos_l / d2;
        let pdf = light_tube_area_density(light, v, p, at.y) / measure;
        if !(pdf > 0.0) { return light_shape_none(); }
        let seen = le * light_profile(light, -L, p);
        if all(seen <= vec3<f32>(0.0)) { return light_shape_none(); }
        return LightShapeSample(L, seen / pdf, d, pdf, drawn.word);
    }
    // Sphere: build basis and cone angle once.
    let r = light.shape.y;
    let to_c = c - p;
    let to_c2 = dot(to_c, to_c);
    let inside = to_c2 <= r * r;
    let basis = light_sphere_basis(light);
    var word: u32;
    var pdf: f32;
    if inside {
        let z = 1.0 - 2.0 * u_draw.x;
        let s = sqrt(max(1.0 - z * z, 0.0));
        let phi = 2.0 * LIGHT_SHAPE_PI * u_draw.y;
        let L_draw = vec3<f32>(s * cos(phi), s * sin(phi), z);
        let along = dot(L_draw, to_c);
        word = light_sphere_word_of(c, basis, r, p + (along + sqrt(max(r * r - (to_c2 - along * along), 0.0))) * L_draw);
        pdf = 1.0 / (4.0 * LIGHT_SHAPE_PI);
    } else {
        let one_minus = light_cone_one_minus_cos(r * r / to_c2);
        let L_draw = light_cone_direction(to_c / sqrt(to_c2), one_minus, u_draw);
        let along = dot(L_draw, to_c);
        word = light_sphere_word_of(c, basis, r, p + (along - sqrt(max(r * r - (to_c2 - along * along), 0.0))) * L_draw);
        pdf = 1.0 / (2.0 * LIGHT_SHAPE_PI * one_minus);
    }
    let at = light_sphere_point_of(c, basis, r, word);
    let gap = at.y - p;
    let d2 = dot(gap, gap);
    let d = sqrt(d2);
    if !(d > 0.0) { return light_shape_none(); }
    let L = gap / d;
    let cos_l = select(dot(at.n, -L), abs(dot(at.n, L)), inside);
    if !(cos_l > 0.0) || !(pdf > 0.0) { return light_shape_none(); }
    let seen = le * light_profile(light, -L, p);
    if all(seen <= vec3<f32>(0.0)) { return light_shape_none(); }
    return LightShapeSample(L, seen / pdf, d, pdf, word);
}

// ── Densities ───────────────────────────────────────────────────────────────

// The nearest positive distance along unit `dir` from `o` to the sphere of
// centre `c` and radius `r`, or -1.
// The discriminant is taken from the closest approach (r^2 less its squared
// distance), not as `b^2 - c`, which cancels in f32 (Haines et al., "Precision
// Improvements for Ray/Sphere Intersection", Ray Tracing Gems 2019).
fn light_ray_sphere(o: vec3<f32>, dir: vec3<f32>, c: vec3<f32>, r: f32) -> f32 {
    let oc = o - c;
    let b = dot(oc, dir);
    let closest = oc - b * dir;
    let h = r * r - dot(closest, closest);
    if h < 0.0 { return -1.0; }
    let s = sqrt(h);
    let t0 = -b - s;
    if t0 > 0.0 { return t0; }
    let t1 = -b + s;
    return select(-1.0, t1, t1 > 0.0);
}

// Where a ray from frame point `p` along unit `dir` first meets a local
// light's shape on a side that emits toward `p` (`t` its distance, -1: it
// does not; `y` the point, `n` the outward normal there, `cos_l` the
// cosine between them and the way back to `p`, exact where a dot product
// would cancel). Geometry only: range and spot cone are the radiance's.
struct LightShapeHit {
    t: f32,
    y: vec3<f32>,
    n: vec3<f32>,
    cos_l: f32,
}

fn light_shape_miss() -> LightShapeHit {
    return LightShapeHit(-1.0, vec3<f32>(0.0), vec3<f32>(0.0, 0.0, 1.0), 0.0);
}

fn light_shape_hit(light: GpuLight, p: vec3<f32>, dir: vec3<f32>) -> LightShapeHit {
    let c = light.position_range.xyz;
    let kind = light_shape(light);
    if kind == LIGHT_SHAPE_RECT || kind == LIGHT_SHAPE_DISK {
        if !light_flat_faces(light, p) { return light_shape_miss(); }
        let axis = light_shape_axis(light);
        let denom = dot(dir, axis);
        if abs(denom) < 1e-9 { return light_shape_miss(); }
        let t = dot(c - p, axis) / denom;
        if !(t > 0.0) { return light_shape_miss(); }
        let y = p + t * dir;
        let n = axis * sign(dot(axis, p - c));
        // A sample on the rim must find itself: a margin of 1e-4 of the size.
        if kind == LIGHT_SHAPE_DISK {
            let r = light.shape.y;
            if dot(y - c, y - c) > r * r * 1.0002 { return light_shape_miss(); }
            return LightShapeHit(t, y, n, abs(denom));
        }
        let f = light_rect_frame(light);
        let local = vec2<f32>(dot(y - f.corner, f.ex), dot(y - f.corner, f.ey));
        let margin = 1e-4 * max(f.w, f.h);
        if any(local < vec2<f32>(-margin)) || local.x > f.w + margin || local.y > f.h + margin { return light_shape_miss(); }
        return LightShapeHit(t, y, n, abs(denom));
    }
    if kind == LIGHT_SHAPE_TUBE {
        let v = light_tube_view(light, p);
        // The capsule's nearest point along `dir`: the cylinder or a cap.
        var hit = light_shape_miss();
        var t = 1e30;
        let rel = p - c;
        let dp = dir - dot(dir, v.axis) * v.axis;
        let op = rel - dot(rel, v.axis) * v.axis;
        // The closest approach across the axis, its discriminant without
        // cancellation (as `light_ray_sphere`); the cylinder's cosine at its
        // hit from it (the hit's radius has no part along the ray's closest
        // approach): exact where the normal's dot product would cancel.
        let qa = dot(dp, dp);
        let mid = -dot(op, dp) / max(qa, 1e-12);
        let closest = op + mid * dp;
        let h = v.radius * v.radius - dot(closest, closest);
        if qa > 1e-12 && h >= 0.0 {
            let tc = mid - sqrt(h / qa);
            let along = dot(rel + tc * dir, v.axis);
            if tc > 0.0 && abs(along) <= 0.5 * v.length * (1.0 + 1e-5) {
                t = tc;
                hit = LightShapeHit(tc, p + tc * dir, normalize(op + tc * dp), sqrt(h * qa) / v.radius);
            }
        }
        for (var e = 0; e < 2; e++) {
            let end = c + select(-0.5, 0.5, e == 0) * v.length * v.axis;
            let te = light_ray_sphere(p, dir, end, v.radius);
            if te > 0.0 && te < t {
                let ye = p + te * dir;
                // Only the end's half outside the cylinder is the tube's.
                if dot(ye - end, v.axis) * select(-1.0, 1.0, e == 0) >= 0.0 {
                    t = te;
                    let n = (ye - end) / v.radius;
                    hit = LightShapeHit(te, ye, n, dot(n, -dir));
                }
            }
        }
        if !(hit.cos_l > 0.0) { return light_shape_miss(); }
        return hit;
    }
    // A sphere: its near side, or its far side from inside it.
    let r = light.shape.y;
    let t = light_ray_sphere(p, dir, c, r);
    if !(t > 0.0) { return light_shape_miss(); }
    let y = p + t * dir;
    let n = (y - c) / r;
    return LightShapeHit(t, y, n, abs(dot(n, dir)));
}

// The solid-angle density `light_sample_evaluate` draws unit direction `dir`
// from frame point `p` with (0 for a delta light, or a direction that does
// not meet the light where it emits toward `p`).
fn light_shape_pdf(light: GpuLight, p: vec3<f32>, dir: vec3<f32>) -> f32 {
    if !light_has_extent(light) { return 0.0; }
    if light.light_type == LIGHT_DIRECTIONAL {
        let toward = normalize(-light.direction_outer.xyz);
        let s = sin(0.5 * light.shape.y);
        let one_minus = 2.0 * s * s;
        return select(0.0, 1.0 / (2.0 * LIGHT_SHAPE_PI * one_minus), 1.0 - dot(dir, toward) <= one_minus);
    }
    if all(light_shape_radiance(light, p) <= vec3<f32>(0.0)) { return 0.0; }
    let c = light.position_range.xyz;
    let kind = light_shape(light);
    if kind == LIGHT_SHAPE_SPHERE {
        let r = light.shape.y;
        let to_c = c - p;
        let d2 = dot(to_c, to_c);
        if d2 <= r * r { return 1.0 / (4.0 * LIGHT_SHAPE_PI); }
        let one_minus = light_cone_one_minus_cos(r * r / d2);
        return select(0.0, 1.0 / (2.0 * LIGHT_SHAPE_PI * one_minus), 1.0 - dot(dir, to_c / sqrt(d2)) <= one_minus);
    }
    let h = light_shape_hit(light, p, dir);
    if !(h.t > 0.0) || !(h.cos_l > 0.0) { return 0.0; }
    if kind == LIGHT_SHAPE_DISK {
        let r = light.shape.y;
        return h.t * h.t / (h.cos_l * LIGHT_SHAPE_PI * r * r);
    }
    if kind == LIGHT_SHAPE_RECT {
        let f = light_rect_frame(light);
        let sr = light_rect_spherical(f, p);
        if sr.solid >= LIGHT_RECT_SOLID_MIN { return 1.0 / sr.solid; }
        return h.t * h.t / (h.cos_l * f.w * f.h);
    }
    let v = light_tube_view(light, p);
    return light_tube_area_density(light, v, p, h.y) * h.t * h.t / h.cos_l;
}

// Whether a ray along unit `dir` meets a directional light's disc.
fn light_disc_hit(light: GpuLight, dir: vec3<f32>) -> bool {
    if light.light_type != LIGHT_DIRECTIONAL || !light_has_extent(light) { return false; }
    let toward = normalize(-light.direction_outer.xyz);
    let s = sin(0.5 * light.shape.y);
    return 1.0 - dot(dir, toward) <= 2.0 * s * s;
}

// The radiance a ray from `p` (the eye at `eye`) along unit `dir` sees on
// `light` where it meets it (`light_shape_hit`, `light_disc_hit`): what a
// light sample of that direction carries times its density (the sampled
// estimate's integrand), so the two techniques count one light alike.
fn light_seen(light: GpuLight, p: vec3<f32>, dir: vec3<f32>, eye: vec3<f32>) -> vec3<f32> {
    if light.light_type == LIGHT_DIRECTIONAL {
        let toward = normalize(-light.direction_outer.xyz);
        let s = sin(0.5 * light.shape.y);
        let solid = 2.0 * LIGHT_SHAPE_PI * 2.0 * s * s;
        return light.color_intensity.xyz * light.color_intensity.w * light_air(light, p, eye, toward) / solid;
    }
    return light_shape_radiance(light, p) * light_profile(light, -dir, p);
}
