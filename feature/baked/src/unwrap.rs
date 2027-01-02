//! Lightmap layouts (UV1) for meshes that come without one: the surface cut
//! into charts that lie nearly flat, each laid down as it is, side by side.

use std::collections::HashMap;

use glam::{Vec2, Vec3};
use half::f16;
use serde::{Deserialize, Serialize};

use crate::lightmap::{nearest, shelves};

/// How far a triangle may lean from its chart's middle, as a cosine: 45
/// degrees, so each keeps two thirds of its texels.
const LEAN: f32 = 0.7;
/// Texels free between two charts, at the size the layout is made for.
const GAP: f32 = 2.0;
/// Units a side that charts are placed in.
const SIDE: u32 = 1 << 13;
/// A chart is looked at this many texels across to see whether it lies over
/// itself.
const LOOK: f32 = 64.0;

/// A mesh's lightmap layout: the same triangles in the same order, with a
/// vertex more wherever two charts part.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Layout {
    /// The mesh's own vertex each vertex is, and its lightmap UV as half floats
    /// ([`Self::uv`]).
    pub vertices: Vec<(u32, [u16; 2])>,
    pub indices: Vec<u32>,
}

impl Layout {
    /// Lays out the mesh of `positions` and triangles `indices`, each range of
    /// `sections` (first index and count) on its own, for lightmaps of about
    /// `texels` a side.
    pub fn new(
        positions: &[Vec3],
        indices: &[u32],
        sections: impl IntoIterator<Item = [usize; 2]>,
        texels: f32,
    ) -> Self {
        let mut layout = Self {
            vertices: Vec::with_capacity(positions.len()),
            // What no section has keeps a vertex, if any will do.
            indices: vec![0; indices.len()],
        };
        for [first, count] in sections {
            let triangles = indices[first..first + count].as_chunks::<3>().0;
            let mut at = first;
            for corners in lay(positions, triangles, texels, &mut layout.vertices) {
                layout.indices[at..at + 3].copy_from_slice(&corners);
                at += 3;
            }
        }
        layout
    }

    /// The lightmap UV `packed` holds.
    pub fn uv(packed: [u16; 2]) -> [f32; 2] {
        packed.map(|half| f16::from_bits(half).to_f32())
    }

    /// Whether it is one of a mesh with this many vertices and indices.
    pub fn fits(&self, vertices: usize, indices: usize) -> bool {
        self.indices.len() == indices
            && self
                .vertices
                .iter()
                .all(|(own, _)| (*own as usize) < vertices)
            && self
                .indices
                .iter()
                .all(|at| (*at as usize) < self.vertices.len())
    }
}

struct Chart {
    /// Its triangles, and their corners as they lie, from `[0, 0]` on.
    triangles: Vec<u32>,
    corners: Vec<[Vec2; 3]>,
    size: Vec2,
}

/// The triangles of one section with the vertices they get, which go to
/// `vertices`.
fn lay(
    positions: &[Vec3],
    triangles: &[[u32; 3]],
    texels: f32,
    vertices: &mut Vec<(u32, [u16; 2])>,
) -> Vec<[u32; 3]> {
    let corners: Vec<[Vec3; 3]> = triangles
        .iter()
        .map(|t| t.map(|vertex| positions[vertex as usize]))
        .collect();
    let mut charts: Vec<Chart> = Vec::new();
    let mut waiting = grow(&corners);
    while let Some(group) = waiting.pop() {
        let chart = Chart::new(&corners, group);
        if chart.triangles.len() > 1 && chart.lies_over_itself() {
            let mut rest = chart.triangles;
            let half = rest.split_off(rest.len() / 2);
            waiting.extend([half, rest]);
        } else {
            charts.push(chart);
        }
    }
    charts.sort_by(|a, b| {
        let order = b.size.y.total_cmp(&a.size.y);
        order.then(a.triangles[0].cmp(&b.triangles[0]))
    });
    let (places, scale) = place(&charts, texels);
    let mut laid = vec![[0; 3]; triangles.len()];
    for (chart, at) in charts.iter().zip(places) {
        let mut known = HashMap::new();
        for (triangle, corners) in chart.triangles.iter().zip(&chart.corners) {
            let own = triangles[*triangle as usize];
            laid[*triangle as usize] = std::array::from_fn(|k| {
                let uv = (at + corners[k] * scale).to_array();
                let uv = uv.map(|x| f16::from_f32(x).to_bits());
                *known.entry((own[k], uv)).or_insert_with(|| {
                    vertices.push((own[k], uv));
                    vertices.len() as u32 - 1
                })
            });
        }
    }
    laid
}

/// Twice the area of a triangle along its normal.
fn normal([a, b, c]: [Vec3; 3]) -> Vec3 {
    (b - a).cross(c - a)
}

/// The triangles in groups that hang together and lean little from the first,
/// the largest of those left.
fn grow(corners: &[[Vec3; 3]]) -> Vec<Vec<u32>> {
    // By where they are: a hard edge has its vertices twice.
    let place = |p: Vec3| (p + 0.0).to_array().map(f32::to_bits);
    let mut beside: HashMap<[[u32; 3]; 2], Vec<u32>> = HashMap::new();
    let edges = |t: &[Vec3; 3]| {
        let at = t.map(place);
        [[at[0], at[1]], [at[1], at[2]], [at[2], at[0]]].map(|mut edge| {
            edge.sort_unstable();
            edge
        })
    };
    for (index, triangle) in (0..).zip(corners) {
        for edge in edges(triangle) {
            beside.entry(edge).or_default().push(index);
        }
    }
    let normals: Vec<Vec3> = corners.iter().map(|t| normal(*t)).collect();
    let mut order: Vec<u32> = (0..corners.len() as u32).collect();
    let area = |t: u32| normals[t as usize].length_squared();
    order.sort_by(|a, b| area(*b).total_cmp(&area(*a)).then(a.cmp(b)));
    let mut taken = vec![false; corners.len()];
    let mut groups = Vec::new();
    for first in order {
        if std::mem::replace(&mut taken[first as usize], true) {
            continue;
        }
        let lean = normals[first as usize].normalize_or_zero();
        let mut group = vec![first];
        let mut next = 0;
        while let Some(&triangle) = group.get(next) {
            next += 1;
            for edge in edges(&corners[triangle as usize]) {
                for &other in &beside[&edge] {
                    let own = normals[other as usize].normalize_or_zero();
                    // One without an area goes with any.
                    let fits = own == Vec3::ZERO || own.dot(lean) > LEAN;
                    if fits && !std::mem::replace(&mut taken[other as usize], true) {
                        group.push(other);
                    }
                }
            }
        }
        groups.push(group);
    }
    groups
}

impl Chart {
    fn new(corners: &[[Vec3; 3]], triangles: Vec<u32>) -> Self {
        let of = |t: &u32| corners[*t as usize];
        let up: Vec3 = triangles.iter().map(|t| normal(of(t))).sum();
        let up = up.normalize_or(Vec3::Y);
        // Along its longest edge a wall lies straight.
        let longest = triangles
            .iter()
            .flat_map(|t| {
                let [a, b, c] = of(t);
                [b - a, c - b, a - c]
            })
            .map(|edge| edge.reject_from_normalized(up))
            .max_by(|a, b| a.length_squared().total_cmp(&b.length_squared()));
        let along = longest.unwrap_or_default();
        let along = along
            .try_normalize()
            .unwrap_or_else(|| up.any_orthonormal_vector());
        let across = up.cross(along);
        let mut flat: Vec<[Vec2; 3]> = triangles
            .iter()
            .map(|t| of(t).map(|p| Vec2::new(p.dot(along), p.dot(across))))
            .collect();
        let points = || flat.iter().flatten().copied();
        let min = points().fold(Vec2::INFINITY, Vec2::min);
        let size = points().fold(Vec2::NEG_INFINITY, Vec2::max) - min;
        // Lying down, so shelves are low.
        let stands = size.y > size.x;
        for corner in flat.iter_mut().flatten() {
            *corner -= min;
            if stands {
                *corner = Vec2::new(corner.y, size.x - corner.x);
            }
        }
        Self {
            triangles,
            corners: flat,
            size: if stands {
                Vec2::new(size.y, size.x)
            } else {
                size
            },
        }
    }

    fn lies_over_itself(&self) -> bool {
        let scale = LOOK / self.size.max_element();
        if !scale.is_finite() {
            return false;
        }
        let width = LOOK as usize + 1;
        let mut covered = vec![false; width * width];
        let mut twice = 0;
        for triangle in &self.corners {
            let t = triangle.map(|corner| corner * scale);
            if (t[1] - t[0]).perp_dot(t[2] - t[0]).abs() < 1e-6 {
                continue;
            }
            let lo = t[0].min(t[1]).min(t[2]).as_uvec2();
            let hi = t[0].max(t[1]).max(t[2]).as_uvec2();
            for y in lo.y..=hi.y {
                for x in lo.x..=hi.x {
                    let (_, distance) = nearest(t, Vec2::new(x as f32, y as f32) + 0.5);
                    if distance < -1e-3 {
                        let seen = &mut covered[y as usize * width + x as usize];
                        twice += u32::from(std::mem::replace(seen, true));
                    }
                }
            }
        }
        twice > 1
    }
}

/// Where each of `charts` lies in the unit square, and what a unit of them is
/// there.
fn place(charts: &[Chart], texels: f32) -> (Vec<Vec2>, f32) {
    let area: f32 = charts.iter().map(|c| c.size.element_product()).sum();
    let widest = charts.iter().map(|c| c.size.x).fold(0.0, f32::max);
    // Charts too many for their gaps to fit take more texels.
    let gap = GAP / texels.max(4.0 * GAP * (charts.len() as f32).sqrt());
    // The side of the square, in the charts' own unit.
    let mut side = area.sqrt().max(widest).max(f32::MIN_POSITIVE);
    loop {
        let units = SIDE as f32 / side;
        let gap = (gap * SIDE as f32) as u32;
        let sizes: Vec<[u32; 2]> = charts
            .iter()
            .map(|chart| {
                (chart.size * units)
                    .to_array()
                    .map(|x| x.ceil() as u32 + gap)
            })
            .collect();
        // The last of a row and the last row need no gap after them.
        let within = SIDE + gap;
        let fits = sizes.iter().all(|size| size[0] <= within);
        let (places, height) = shelves(&sizes, within);
        if fits && height <= within {
            let places = places.iter().map(|at| Vec2::from(at.map(|x| x as f32)));
            return (places.map(|at| at / SIDE as f32).collect(), 1.0 / side);
        }
        side *= 1.03;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::lightmap::is_laid_out;
    use crate::{BakeSurface, SurfaceKey};

    /// `layout` of a mesh as a surface.
    fn surface(positions: &[Vec3], layout: &Layout) -> BakeSurface {
        BakeSurface {
            key: SurfaceKey {
                object: 0,
                section: 0,
            },
            positions: layout
                .vertices
                .iter()
                .map(|(own, _)| positions[*own as usize].to_array())
                .collect(),
            normals: vec![[0.0, 1.0, 0.0]; layout.vertices.len()],
            uvs: layout
                .vertices
                .iter()
                .map(|(_, uv)| Layout::uv(*uv))
                .collect(),
            indices: layout.indices.clone(),
        }
    }

    fn lay_out(positions: &[Vec3], indices: &[u32]) -> Layout {
        let layout = Layout::new(positions, indices, [[0, indices.len()]], 128.0);
        assert!(layout.fits(positions.len(), indices.len()));
        let own: Vec<u32> = layout
            .indices
            .iter()
            .map(|at| layout.vertices[*at as usize].0)
            .collect();
        assert_eq!(own, indices, "the same triangles in the same order");
        let within = |uv: [u16; 2]| Layout::uv(uv).iter().all(|x| (0.0..=1.0).contains(x));
        assert!(layout.vertices.iter().all(|(_, uv)| within(*uv)));
        assert!(is_laid_out(&surface(positions, &layout)));
        layout
    }

    /// A box with a vertex a corner, as a mesh without hard edges has it.
    fn cube(size: Vec3) -> (Vec<Vec3>, Vec<u32>) {
        let corner = |i: u32| Vec3::new((i & 1) as f32, (i >> 1 & 1) as f32, (i >> 2) as f32);
        let quads = [
            [0, 2, 3, 1],
            [4, 5, 7, 6],
            [0, 1, 5, 4],
            [2, 6, 7, 3],
            [0, 4, 6, 2],
            [1, 3, 7, 5],
        ];
        let indices = quads
            .iter()
            .flat_map(|[a, b, c, d]| [*a, *b, *c, *a, *c, *d]);
        (
            (0..8).map(|i| corner(i) * size).collect(),
            indices.collect(),
        )
    }

    #[test]
    fn a_wall_gets_a_chart_a_side_each_as_large_as_it_is() {
        let size = Vec3::new(10.0, 5.0, 0.25);
        let (positions, indices) = cube(size);
        let layout = lay_out(&positions, &indices);
        assert_eq!(layout.vertices.len(), 24);
        // Every edge is as long in the layout as in the mesh, times one number.
        let mut scales = Vec::new();
        for corners in layout.indices.as_chunks::<3>().0 {
            let [a, b, _] = corners.map(|i| layout.vertices[i as usize]);
            let long = positions[a.0 as usize].distance(positions[b.0 as usize]);
            let laid = Vec2::from(Layout::uv(a.1)).distance(Vec2::from(Layout::uv(b.1)));
            scales.push(laid / long);
        }
        let (min, max) = scales.iter().fold((f32::MAX, 0.0f32), |(min, max), s| {
            (min.min(*s), max.max(*s))
        });
        assert!(max / min < 1.05, "{min} {max}");
    }

    /// A ribbon that winds twice round and rises: flat enough throughout, and
    /// over itself seen from above.
    #[test]
    fn what_would_lie_over_itself_is_cut() {
        let steps = 48;
        let positions: Vec<Vec3> = (0..=steps)
            .flat_map(|step| {
                let turn = step as f32 / 24.0 * std::f32::consts::TAU;
                [1.0, 2.0].map(|r| Vec3::new(r * turn.cos(), step as f32 * 0.02, r * turn.sin()))
            })
            .collect();
        let indices: Vec<u32> = (0..steps)
            .map(|step| step * 2)
            .flat_map(|a| [a, a + 2, a + 1, a + 1, a + 2, a + 3])
            .collect();
        lay_out(&positions, &indices);
    }

    #[test]
    fn a_ball_and_triangles_without_area_are_laid_out() {
        let (rings, around) = (12u32, 24u32);
        let positions: Vec<Vec3> = (0..=rings)
            .flat_map(|ring| {
                let down = ring as f32 / rings as f32 * std::f32::consts::PI;
                (0..around).map(move |step| {
                    let turn = step as f32 / around as f32 * std::f32::consts::TAU;
                    Vec3::new(down.sin() * turn.cos(), down.cos(), down.sin() * turn.sin())
                })
            })
            .collect();
        let mut indices = Vec::new();
        for ring in 0..rings {
            for step in 0..around {
                let next = (step + 1) % around;
                let [a, b] = [ring * around + step, ring * around + next];
                let [c, d] = [a + around, b + around];
                indices.extend([a, b, c, b, d, c]);
            }
        }
        indices.extend([5, 5, 5]);
        lay_out(&positions, &indices);
    }
}
