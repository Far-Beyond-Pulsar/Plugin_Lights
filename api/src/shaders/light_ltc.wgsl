// A shaped light's closed form (`helio_light_api`, `//!use light_ltc`, with
// `//!use light_list`, `//!use light_incidence`, `//!use light_shapes` and
// the frame's `frame_surface` and `frame_bsdf`): what a surface returns of a
// rect, disk, sphere or tube light toward the eye, unshadowed, without
// sampling. The lighting models' shading of a shaped light where nothing is
// sampled (the deferred lighting's tier without rays and
// `direct.quality = analytic`, and the forward function).
//
// Linearly transformed cosines (Heitz, Dupuy, Hill and Neubelt, SIGGRAPH
// 2016): the light's outline seen from the point is a polygon of directions;
// the diffuse lobe takes the polygon's cosine form factor (exact), the
// specular lobe its integral under the clamped cosine that the table's
// `M^-1` turns the frame's specular lobe into (`helio_light_api::ltc`, our
// own fit of `bsdf_specular`, table bound as `ltc_table`). The outlines:
//
// - **Rect**: its four corners (exact).
// - **Disk**: an octagon of the disk's area (within 0.1% of the disk's form
//   factor).
// - **Sphere**: the octagon of its silhouette circle (the cap it subtends is
//   exactly a disk's), its whole lobe from inside it.
// - **Tube**: the capsule's silhouette, exact where it is straight (the
//   cylinder's two silhouette lines end on the end spheres' silhouette
//   circles) and four chords of each end's outer arc pushed out to the arc's
//   area (within 2% of the capsule's form factor, 0.5% typical).
//
// Each lobe is clipped to its own horizon. The lobes' magnitudes are the
// frame's: the diffuse lobe's reflectance under light from every direction
// (`bsdf_diffuse_reflectance`) times its share of light from the light's
// centre (`bsdf_diffuse_light_share`: the reciprocal lobe takes what the
// specular one leaves of light from there), the specular lobe's reflectance
// with multiple scattering (`bsdf_reflected` of `bsdf_albedo`: the table
// holds the lobe's shape only); a thin two-sided surface passes the light
// behind it by the back hemisphere's form factor (`subsurface_color`). The
// light's range, cone and profile are taken from its centre.

const LIGHT_LTC_SIZE: u32 = 64u;
const LIGHT_LTC_MIN_COS: f32 = 0.001;
const LIGHT_LTC_MAX_VERTICES: u32 = 12u;
const LIGHT_LTC_PI: f32 = 3.14159265358979;

// The table at `roughness` and view cosine `cos_o` (`M^-1`'s four numbers),
// bilinear between entries (the texels are `Rgba32Float`, loaded: no
// filtering needed).
fn light_ltc_fetch(roughness: f32, cos_o: f32) -> vec4<f32> {
    let last = f32(LIGHT_LTC_SIZE - 1u);
    let x = clamp(roughness, 0.0, 1.0) * last;
    let y = sqrt(clamp(1.0 - cos_o, 0.0, 1.0)) * last;
    let x0 = min(u32(x), LIGHT_LTC_SIZE - 2u);
    let y0 = min(u32(y), LIGHT_LTC_SIZE - 2u);
    let f = vec2<f32>(x - f32(x0), y - f32(y0));
    let a = textureLoad(ltc_table, vec2<u32>(x0, y0), 0);
    let b = textureLoad(ltc_table, vec2<u32>(x0 + 1u, y0), 0);
    let c = textureLoad(ltc_table, vec2<u32>(x0, y0 + 1u), 0);
    let d = textureLoad(ltc_table, vec2<u32>(x0 + 1u, y0 + 1u), 0);
    return mix(mix(a, b, f.x), mix(c, d, f.x), f.y);
}

// `M^-1` from the table's texel `t` (as columns).
fn light_ltc_matrix(t: vec4<f32>) -> mat3x3<f32> {
    return mat3x3<f32>(vec3<f32>(t.x, 0.0, t.z), vec3<f32>(0.0, 1.0, 0.0), vec3<f32>(t.y, 0.0, t.w));
}

// A light's outline: frame-space vertices relative to the shading point.
// Written at constant indices only: FXC unrolls every loop around a write at
// an index it cannot fold, the lights' own loop included, and gives up (X3511).
struct LightLtcPolygon {
    v: array<vec3<f32>, 12>,
    n: u32,
    // The point is inside the light (a sphere): every direction sees it.
    inside: bool,
}

// The z part of the integral of the cosine over the arc from unit `a` to
// unit `b` (an edge of the polygon), `theta / sin(theta)` times `a x b`.
fn light_ltc_edge(a: vec3<f32>, b: vec3<f32>) -> f32 {
    let c = cross(a, b);
    let x = dot(a, b);
    var f: f32;
    if x > 0.9999 {
        // theta^2 is 2 (1 - x): theta / sin(theta) is 1 + theta^2 / 6.
        f = 1.0 + (1.0 - x) / 3.0;
    } else {
        f = acos(clamp(x, -1.0, 1.0)) / max(length(c), 1e-7);
    }
    return c.z * f;
}

// The form factor of the polygon under the clamped cosine about +z after
// the polygon is moved by `m`: the polygon clipped to the horizon (z >= 0),
// its edges' integrals summed over 2 pi.
fn light_ltc_integrate(poly: LightLtcPolygon, m: mat3x3<f32>) -> f32 {
    if poly.n < 3u { return 0.0; }
    var sum = 0.0;
    var exit = vec3<f32>(0.0);
    var entry = vec3<f32>(0.0);
    var crossed = 0u;
    var prev = m * poly.v[poly.n - 1u];
    for (var i = 0u; i < poly.n; i++) {
        let cur = m * poly.v[i];
        if prev.z >= 0.0 && cur.z >= 0.0 {
            sum += light_ltc_edge(normalize(prev), normalize(cur));
        } else if prev.z >= 0.0 {
            var q = prev + (cur - prev) * (prev.z / (prev.z - cur.z));
            q.z = 0.0;
            if dot(q, q) > 0.0 { sum += light_ltc_edge(normalize(prev), normalize(q)); exit = q; crossed |= 1u; }
        } else if cur.z >= 0.0 {
            var q = prev + (cur - prev) * (prev.z / (prev.z - cur.z));
            q.z = 0.0;
            if dot(q, q) > 0.0 { sum += light_ltc_edge(normalize(q), normalize(cur)); entry = q; crossed |= 2u; }
        }
        prev = cur;
    }
    if crossed == 3u {
        sum += light_ltc_edge(normalize(exit), normalize(entry));
    }
    return abs(sum) / (2.0 * LIGHT_LTC_PI);
}

// The octagon of the circle of centre `c` (relative to the point), radius
// `r`, in the plane across unit `n`, of the circle's area.
fn light_ltc_circle(c: vec3<f32>, r: f32, n: vec3<f32>) -> LightLtcPolygon {
    var poly: LightLtcPolygon;
    let basis = light_shape_basis(n);
    // An octagon of circumradius r' has area 2 sqrt(2) r'^2: pi r^2 at
    // r' = r sqrt(pi / (2 sqrt(2))).
    let rr = r * 1.0539080;
    let x = rr * basis[0];
    let y = rr * basis[1];
    let half = 0.70710678;
    poly.v[0] = c + x;
    poly.v[1] = c + half * (x + y);
    poly.v[2] = c + y;
    poly.v[3] = c + half * (y - x);
    poly.v[4] = c - x;
    poly.v[5] = c - half * (x + y);
    poly.v[6] = c - y;
    poly.v[7] = c + half * (x - y);
    poly.n = 8u;
    poly.inside = false;
    return poly;
}

// A sphere's silhouette circle from point `p`: centre (relative to `p`) and
// radius, about the direction to it. `inside`: `p` is in the sphere.
fn light_ltc_sphere(centre: vec3<f32>, r: f32, p: vec3<f32>) -> LightLtcPolygon {
    let gap = centre - p;
    let d2 = dot(gap, gap);
    if d2 <= r * r {
        var poly: LightLtcPolygon;
        poly.n = 0u;
        poly.inside = true;
        return poly;
    }
    return light_ltc_circle(gap * (1.0 - r * r / d2), r * sqrt(d2 - r * r) / sqrt(d2), gap / sqrt(d2));
}

// The outer arc of a tube's end at `end` (its silhouette circle seen from
// `p`, sphere radius `r`) from `first` to `last` through the side `outward`
// points to: the three points between, relative to `p`, of four chords pushed
// out so that their fan has the arc's sector's area.
fn light_ltc_arc(p: vec3<f32>, end: vec3<f32>, r: f32, first: vec3<f32>, last: vec3<f32>, outward: vec3<f32>) -> mat3x3<f32> {
    let w = end - p;
    let d2 = dot(w, w);
    let s = p + w * (1.0 - r * r / d2);
    let rho = r * sqrt(max(d2 - r * r, 0.0)) / sqrt(d2);
    let u = normalize(first - s);
    let v = cross(w / sqrt(d2), u);
    // Go the way that passes the outward side.
    let t_end = atan2(dot(last - s, v), dot(last - s, u));
    var span = select(t_end + 2.0 * LIGHT_LTC_PI, t_end, t_end > 0.0);
    if dot(cos(0.5 * span) * u + sin(0.5 * span) * v, outward) < 0.0 {
        span -= 2.0 * LIGHT_LTC_PI;
    }
    let sweep = abs(span);
    let push = rho * sqrt(0.5 * sweep / (2.0 * sin(0.25 * sweep)));
    let t = span * vec3<f32>(0.25, 0.5, 0.75);
    let x = push * cos(t);
    let y = push * sin(t);
    let o = s - p;
    return mat3x3<f32>(o + x.x * u + y.x * v, o + x.y * u + y.y * v, o + x.z * u + y.z * v);
}

// `light`'s outline from frame point `p`.
fn light_ltc_polygon(light: GpuLight, p: vec3<f32>) -> LightLtcPolygon {
    let c = light.position_range.xyz;
    let kind = light_shape(light);
    if kind == LIGHT_SHAPE_RECT {
        let f = light_rect_frame(light);
        var poly: LightLtcPolygon;
        let o = f.corner - p;
        poly.v[0] = o;
        poly.v[1] = o + f.w * f.ex;
        poly.v[2] = o + f.w * f.ex + f.h * f.ey;
        poly.v[3] = o + f.h * f.ey;
        poly.n = 4u;
        poly.inside = false;
        return poly;
    }
    if kind == LIGHT_SHAPE_DISK {
        return light_ltc_circle(c - p, light.shape.y, light_shape_axis(light));
    }
    if kind == LIGHT_SHAPE_TUBE {
        let v = light_tube_view(light, p);
        let r = v.radius;
        let a = c + 0.5 * v.length * v.axis;
        let b = c - 0.5 * v.length * v.axis;
        let rel = p - c;
        let dist = length(rel - dot(rel, v.axis) * v.axis);
        if dist <= r {
            // Along the axis: the nearer end's sphere hides the rest.
            return light_ltc_sphere(select(b, a, dot(rel, v.axis) > 0.0), r, p);
        }
        // The cylinder's silhouette lines, from end to end.
        let ch = r / dist;
        let sh = sqrt(max(1.0 - ch * ch, 0.0));
        let up = r * (ch * v.e1 + sh * v.e2);
        let down = r * (ch * v.e1 - sh * v.e2);
        var poly: LightLtcPolygon;
        poly.inside = false;
        let far = light_ltc_arc(p, a, r, a + up, a + down, v.axis);
        let near = light_ltc_arc(p, b, r, b + down, b + up, -v.axis);
        poly.v[0] = b + up - p;
        poly.v[1] = a + up - p;
        poly.v[2] = far[0];
        poly.v[3] = far[1];
        poly.v[4] = far[2];
        poly.v[5] = a + down - p;
        poly.v[6] = b + down - p;
        // The last arc ends at the first vertex (`b + up`).
        poly.v[7] = near[0];
        poly.v[8] = near[1];
        poly.v[9] = near[2];
        poly.n = 10u;
        return poly;
    }
    return light_ltc_sphere(c, light.shape.y, p);
}

// What surface `s` at frame point `p` sends toward unit `wo` of shaped
// light `light`, unshadowed: its body's light (diffuse and, for a thin
// two-sided surface, what passes through) and its highlights' (the specular
// lobe and the layers).
struct LightLtcLobes {
    body:     vec3<f32>,
    specular: vec3<f32>,
}

fn light_ltc(light: GpuLight, p: vec3<f32>, s: SurfaceData, wo: vec3<f32>) -> vec3<f32> {
    let lobes = light_ltc_lobes(light, p, s, wo);
    return lobes.body + lobes.specular;
}

fn light_ltc_lobes(light: GpuLight, p: vec3<f32>, s: SurfaceData, wo: vec3<f32>) -> LightLtcLobes {
    let dark = LightLtcLobes(vec3<f32>(0.0), vec3<f32>(0.0));
    var le = light_shape_radiance(light, p);
    let kind = light_shape(light);
    if (kind == LIGHT_SHAPE_RECT || kind == LIGHT_SHAPE_DISK) && !light_flat_faces(light, p) { return dark; }
    let from_light = p - light.position_range.xyz;
    le *= light_profile(light, from_light / max(length(from_light), 1e-9), p);
    if all(le <= vec3<f32>(0.0)) { return dark; }
    let n = s.normal;
    let cos_o = clamp(dot(n, wo), LIGHT_LTC_MIN_COS, 1.0);
    var roughness = s.roughness;
    if (s.flags & SURFACE_FLAG_ANISOTROPIC) != 0u {
        roughness = sqrt(sqrt(s.roughness_aniso_x * s.roughness_aniso_y));
    }
    let keep = bsdf_layers_keep(s, cos_o);
    let layers = bsdf_layers_albedo(s, cos_o);
    let specular_albedo = bsdf_reflected(bsdf_albedo(cos_o, bsdf_alphas(s)), s.specular_f0) * keep;
    let diffuse = bsdf_diffuse_reflectance(s, cos_o);
    let two_sided = (s.flags & SURFACE_FLAG_TWO_SIDED) != 0u;
    let poly = light_ltc_polygon(light, p);
    if poly.inside {
        return LightLtcLobes(le * (diffuse + bsdf_through_reflectance(s, cos_o)), le * (specular_albedo + layers));
    }
    // The surface's frame with the view in its x-z plane, as the table was
    // fitted.
    var t1 = wo - n * dot(wo, n);
    if dot(t1, t1) < 1e-10 {
        t1 = light_shape_basis(n)[0];
    }
    t1 = normalize(t1);
    let t2 = cross(n, t1);
    let to_local = transpose(mat3x3<f32>(t1, t2, n));
    let form = light_ltc_integrate(poly, to_local);
    let lobe = light_ltc_integrate(poly, light_ltc_matrix(light_ltc_fetch(roughness, cos_o)) * to_local);
    // The diffuse lobe's share of light from the light's centre (inside a
    // sphere every direction's: the mean share, 1).
    let centre = light.position_range.xyz - p;
    let share = bsdf_diffuse_light_share(s, max(dot(n, centre) / max(length(centre), 1e-9), 0.0));
    var body = diffuse * share * form;
    var specular = specular_albedo * lobe;
    if (s.flags & SURFACE_FLAG_CLEARCOAT) != 0u {
        specular += layers * light_ltc_integrate(poly, light_ltc_matrix(light_ltc_fetch(s.subsurface_radius, cos_o)) * to_local);
    } else {
        // A sheen is as wide as the cosine and has no table of its own.
        specular += layers * form;
    }
    if two_sided {
        let behind = light_ltc_integrate(poly, transpose(mat3x3<f32>(t1, t2, -n)));
        let directional = surface_transmission_directional(s);
        if directional > 0.0 {
            // The directional lobe has no closed form: its value toward the light's centre while the light is
            // small, and what it returns of light from everywhere as the light comes to fill the view from here.
            let toward = centre / max(length(centre), 1e-9);
            let across = light_shape_basis(toward);
            let form_centre = light_ltc_integrate(poly, transpose(mat3x3<f32>(across[0], across[1], toward)));
            let crown = bsdf_is_crown(s);
            let whole = select(BSDF_THROUGH_LEAF_SHARE, BSDF_THROUGH_CROWN_SHARE, crown);
            let at_centre = bsdf_through_directional(crown, wo, toward, dot(n, toward));
            let lobe_light = mix(at_centre, whole.x + whole.y * cos_o, clamp(form_centre, 0.0, 1.0)) * form_centre;
            let reflected = bsdf_reflected(bsdf_albedo(cos_o, bsdf_alphas(s)), s.specular_f0);
            body += bsdf_through_colour(s, reflected) * mix(behind, lobe_light, directional);
        } else {
            body += s.subsurface_color * behind;
        }
    }
    return LightLtcLobes(le * body, le * specular);
}
