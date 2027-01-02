//! The lightmap's texels: which points of the surfaces an atlas holds
//! ([`Atlas::lay_out`]), and the atlas from the light traced at them
//! ([`Atlas::image`]).

use glam::{Vec2, Vec3};
use helio_mesh_api::LightmapRegion;
use rayon::prelude::*;

use crate::filter::{denoise, luminance, Halves, Pixel};
use crate::scene::{BakeSurface, SurfaceKey};

/// Texels kept free round a region's charts, so what bilinear filtering reads
/// at its edge is its own.
const BORDER: u32 = 1;
/// How far from a triangle a texel may lie and still stand for it, in texels:
/// every texel bilinear filtering reads inside a chart is one it covers.
const REACH: f32 = 1.0;
/// How far within the surface's edge a texel past it stands, in texels: on the
/// very edge it would see past whatever the surface ends flush with.
const WITHIN: f32 = 0.1;
/// Light this many times the darkest beside a buried texel is another place's.
const ELSEWHERE: f32 = 2.0;
/// The largest side of one region.
const MAX_REGION: u32 = 2048;
/// The share of a surface's texels that may lie in two of its triangles: past
/// it, its UVs are a tiled layout, not a lightmap's.
const MAX_OVERLAP: f32 = 0.05;
/// Atlas sides are multiples of this.
const ALIGN: u32 = 64;

/// A point of a surface an atlas texel stands for.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Texel {
    pub position: Vec3,
    pub normal: Vec3,
}

struct Region {
    key: SurfaceKey,
    /// Its place in the atlas, border included.
    at: [u32; 2],
    size: [u32; 2],
    /// Texels a unit of UV, and the UV of the first texel past the border.
    scale: f32,
    from: Vec2,
    /// Metres a texel spans.
    span: f32,
    /// Its texels in rows, by index into [`Atlas::texels`].
    map: Vec<Option<u32>>,
}

/// Where the surfaces' lightmaps lie in one atlas.
#[derive(Default)]
pub(crate) struct Atlas {
    pub size: [u32; 2],
    pub texels_per_metre: f32,
    pub texels: Vec<Texel>,
    regions: Vec<Region>,
    /// The surfaces whose UVs are no lightmap layout.
    pub skipped: Vec<SurfaceKey>,
}

/// A surface's extent: what sizes its region.
struct Extent {
    min: Vec2,
    max: Vec2,
    /// Metres a unit of UV spans.
    metres: f32,
}

fn extent(surface: &BakeSurface) -> Option<Extent> {
    let (mut area, mut uv_area) = (0.0f64, 0.0f64);
    let (mut min, mut max) = (Vec2::INFINITY, Vec2::NEG_INFINITY);
    for corners in surface.indices.as_chunks::<3>().0 {
        let [a, b, c] = corners.map(|i| Vec3::from(surface.positions[i as usize]));
        let uv = corners.map(|i| Vec2::from(surface.uvs[i as usize]));
        area += f64::from((b - a).cross(c - a).length()) * 0.5;
        uv_area += f64::from((uv[1] - uv[0]).perp_dot(uv[2] - uv[0]).abs()) * 0.5;
        for uv in uv {
            (min, max) = (min.min(uv), max.max(uv));
        }
    }
    let metres = (area / uv_area).sqrt() as f32;
    (area > 0.0 && uv_area > 0.0 && metres.is_finite() && min.is_finite() && max.is_finite())
        .then_some(Extent { min, max, metres })
}

fn region_size(extent: &Extent, texels_per_metre: f32) -> ([u32; 2], f32) {
    let size = extent.max - extent.min;
    let inner = (MAX_REGION - 2 * BORDER) as f32;
    let scale = (extent.metres * texels_per_metre).min(inner / size.max_element());
    let side = |x: f32| (x * scale).ceil().max(1.0) as u32 + 2 * BORDER;
    ([side(size.x), side(size.y)], scale)
}

/// Shelves of `sizes` (in their order, tallest first) across `width`: each
/// one's place, and the height they take.
pub(crate) fn shelves(sizes: &[[u32; 2]], width: u32) -> (Vec<[u32; 2]>, u32) {
    let (mut x, mut y, mut height) = (0, 0, 0);
    let places = sizes
        .iter()
        .map(|size| {
            if x + size[0] > width {
                (x, y) = (0, y + height);
                height = 0;
            }
            let at = [x, y];
            x += size[0];
            height = height.max(size[1]);
            at
        })
        .collect();
    (places, y + height)
}

/// A region's size and texels a unit of UV.
type Sized = ([u32; 2], f32);

/// A surface's index, where its block stands in the atlas, and the block.
type Placed = (usize, [u32; 2], Sized);

/// Every extent's region at `texels_per_metre` placed in the squarest atlas
/// of at most `max` a side, or `None` when it holds them not.
fn pack(
    extents: &[(usize, Extent)],
    texels_per_metre: f32,
    max: u32,
) -> Option<(Vec<Placed>, [u32; 2])> {
    let mut sized: Vec<(usize, Sized)> = extents
        .iter()
        .map(|(surface, extent)| (*surface, region_size(extent, texels_per_metre)))
        .collect();
    sized.sort_by_key(|(surface, (size, _))| (std::cmp::Reverse(size[1]), *surface));
    let sizes: Vec<_> = sized.iter().map(|(_, (size, _))| *size).collect();
    let area: u64 = sizes
        .iter()
        .map(|s| u64::from(s[0]) * u64::from(s[1]))
        .sum();
    let widest = sizes.iter().map(|size| size[0]).max()?;
    let square = ((area as f64).sqrt() as u32)
        .max(widest)
        .next_multiple_of(ALIGN);
    let mut width = square;
    while width <= max {
        let (places, height) = shelves(&sizes, width);
        let height = height.next_multiple_of(ALIGN);
        if height <= max {
            let placed = sized
                .iter()
                .zip(places)
                .map(|((surface, sized), at)| (*surface, at, *sized))
                .collect();
            return Some((placed, [width, height]));
        }
        width += ALIGN.max(width / 8).next_multiple_of(ALIGN);
    }
    None
}

/// The point of triangle `t` nearest `p`, as weights of its corners.
pub(crate) fn nearest(t: [Vec2; 3], p: Vec2) -> (Vec3, f32) {
    let area = (t[1] - t[0]).perp_dot(t[2] - t[0]);
    let inside = Vec3::new(
        (t[2] - t[1]).perp_dot(p - t[1]) / area,
        (t[0] - t[2]).perp_dot(p - t[2]) / area,
        (t[1] - t[0]).perp_dot(p - t[0]) / area,
    );
    if inside.min_element() >= 0.0 {
        return (inside, -inside.min_element());
    }
    (0..3)
        .map(|k| {
            let (a, b) = (t[k], t[(k + 1) % 3]);
            let along = ((p - a).dot(b - a) / (b - a).length_squared().max(1e-12)).clamp(0.0, 1.0);
            let mut weights = Vec3::ZERO;
            weights[k] = 1.0 - along;
            weights[(k + 1) % 3] = along;
            (weights, p.distance(a.lerp(b, along)))
        })
        .min_by(|a, b| a.1.total_cmp(&b.1))
        .expect("a triangle has edges")
}

/// A region's texels: each the point of `surface` nearest its centre, within
/// [`REACH`]; `None` when its UVs overlap.
fn texels(surface: &BakeSurface, region: &Region) -> Option<Vec<Option<Texel>>> {
    let [w, h] = region.size;
    let mut found: Vec<(f32, Option<Texel>)> = vec![(REACH, None); (w * h) as usize];
    let (mut covered, mut twice) = (0u32, 0u32);
    let mut own = vec![false; found.len()];
    for corners in surface.indices.as_chunks::<3>().0 {
        let t = corners.map(|i| {
            (Vec2::from(surface.uvs[i as usize]) - region.from) * region.scale + BORDER as f32
        });
        if (t[1] - t[0]).perp_dot(t[2] - t[0]).abs() < 1e-9 {
            continue;
        }
        let lo = (t[0].min(t[1]).min(t[2]) - REACH - 0.5).max(Vec2::ZERO);
        let hi = t[0].max(t[1]).max(t[2]) + REACH + 0.5;
        for y in lo.y as u32..(hi.y.max(0.0) as u32 + 1).min(h) {
            for x in lo.x as u32..(hi.x.max(0.0) as u32 + 1).min(w) {
                let centre = Vec2::new(x as f32, y as f32) + 0.5;
                let (mut weights, distance) = nearest(t, centre);
                let at = (y * w + x) as usize;
                // Well inside: a shared edge is no overlap.
                if distance < -1e-3 {
                    twice += u32::from(own[at]);
                    covered += u32::from(!own[at]);
                    own[at] = true;
                }
                if distance >= found[at].0 {
                    continue;
                }
                if distance > 0.0 {
                    let edge: Vec2 = (0..3).map(|k| t[k] * weights[k]).sum();
                    let inward = (edge - centre).normalize_or_zero();
                    weights = nearest(t, edge + inward * WITHIN).0;
                }
                let blend = |of: &[[f32; 3]]| {
                    (0..3)
                        .map(|k| Vec3::from(of[corners[k] as usize]) * weights[k])
                        .sum::<Vec3>()
                };
                found[at] = (
                    distance,
                    Some(Texel {
                        position: blend(&surface.positions),
                        normal: blend(&surface.normals).normalize_or(Vec3::Y),
                    }),
                );
            }
        }
    }
    let tiled = twice as f32 > MAX_OVERLAP * covered as f32 && twice > 4;
    (!tiled).then(|| found.into_iter().map(|(_, texel)| texel).collect())
}

/// Whether `surface`'s UVs are a lightmap layout: every point of it has its own.
pub fn is_laid_out(surface: &BakeSurface) -> bool {
    /// Texels a side it is looked at with.
    const LOOK: f32 = 64.0;
    let Some(extent) = extent(surface) else {
        return false;
    };
    let scale = LOOK / (extent.max - extent.min).max_element();
    let region = Region {
        key: surface.key,
        at: [0; 2],
        size: [LOOK as u32 + 2 * BORDER; 2],
        scale,
        from: extent.min,
        span: extent.metres / scale,
        map: Vec::new(),
    };
    texels(surface, &region).is_some()
}

impl Atlas {
    /// Lays `surfaces` out at `texels_per_metre`, or as near it as an atlas of
    /// `max` a side holds. Empty when none has lightmap UVs.
    pub fn lay_out(surfaces: &[BakeSurface], texels_per_metre: f32, max: u32) -> Self {
        let mut skipped = Vec::new();
        let mut extents = Vec::new();
        for (index, surface) in surfaces.iter().enumerate() {
            match extent(surface) {
                Some(extent) => extents.push((index, extent)),
                None => skipped.push(surface.key),
            }
        }
        let mut density = texels_per_metre;
        let mut packed = pack(&extents, density, max);
        while packed.is_none() && !extents.is_empty() && density > texels_per_metre * 1e-3 {
            density *= 0.93;
            packed = pack(&extents, density, max);
        }
        let Some((placed, size)) = packed else {
            skipped.extend(extents.iter().map(|(index, _)| surfaces[*index].key));
            return Self {
                skipped,
                ..Self::default()
            };
        };
        let extents: std::collections::HashMap<_, _> = extents.into_iter().collect();
        let regions: Vec<_> = placed
            .into_par_iter()
            .map(|(index, at, (size, scale))| {
                let extent = &extents[&index];
                let surface = &surfaces[index];
                let region = Region {
                    key: surface.key,
                    at,
                    size,
                    scale,
                    from: extent.min,
                    span: extent.metres / scale,
                    map: Vec::new(),
                };
                let texels = texels(surface, &region);
                (region, texels)
            })
            .collect();
        let mut atlas = Self {
            size,
            texels_per_metre: density,
            skipped,
            ..Self::default()
        };
        for (mut region, texels) in regions {
            let Some(texels) = texels else {
                atlas.skipped.push(region.key);
                continue;
            };
            region.map = texels
                .into_iter()
                .map(|texel| {
                    atlas.texels.push(texel?);
                    Some(atlas.texels.len() as u32 - 1)
                })
                .collect();
            atlas.regions.push(region);
        }
        atlas
    }

    /// Where each surface's lightmap UVs land.
    pub fn regions(&self) -> Vec<(SurfaceKey, LightmapRegion)> {
        let atlas = Vec2::new(self.size[0] as f32, self.size[1] as f32);
        self.regions
            .iter()
            .map(|region| {
                let at = Vec2::new(region.at[0] as f32, region.at[1] as f32);
                let size = Vec2::new(region.size[0] as f32, region.size[1] as f32);
                let offset = at + BORDER as f32 - region.from * region.scale;
                let placed = LightmapRegion {
                    offset: (offset / atlas).to_array(),
                    scale: (Vec2::splat(region.scale) / atlas).to_array(),
                    clamp_min: ((at + 0.5) / atlas).to_array(),
                    clamp_max: ((at + size - 0.5) / atlas).to_array(),
                };
                (region.key, placed)
            })
            .collect()
    }

    /// The atlas's image of `light` (one a texel; `None` where a texel lies
    /// within something solid, which takes its darker neighbours'): the noise
    /// filtered within each surface, and every region filled to its edges.
    pub fn image(&self, light: &[Option<Halves>]) -> Vec<Vec3> {
        let done: Vec<Vec<Vec3>> = self
            .regions
            .par_iter()
            .map(|region| {
                let pixels: Vec<Option<Pixel>> = region
                    .map
                    .iter()
                    .map(|texel| {
                        let texel = (*texel)? as usize;
                        Some(Pixel {
                            position: self.texels[texel].position,
                            normal: self.texels[texel].normal,
                            light: light[texel]?,
                        })
                    })
                    .collect();
                let mut light = denoise(&pixels, region.size, region.span);
                self.fill_buried(region, &mut light);
                fill(light, region.size)
            })
            .collect();
        let mut image = vec![Vec3::ZERO; (self.size[0] * self.size[1]) as usize];
        for (region, texels) in self.regions.iter().zip(done) {
            let width = region.size[0] as usize;
            for (row, texels) in texels.chunks_exact(width).enumerate() {
                let y = region.at[1] as usize + row;
                let at = y * self.size[0] as usize + region.at[0] as usize;
                image[at..at + width].copy_from_slice(texels);
            }
        }
        image
    }

    /// Gives `region`'s texels within something solid, ring by ring, the
    /// mean light of the darker ones beside them on the same surface. What a wall runs
    /// into parts its two sides, and one of them may be a room and the other
    /// the day: the texel between is read from both, and no light crosses.
    fn fill_buried(&self, region: &Region, light: &mut [Option<Vec3>]) {
        let place = |i: usize| region.map[i].map(|texel| self.texels[texel as usize].position);
        let mut buried: Vec<usize> = (0..light.len())
            .filter(|&i| light[i].is_none() && region.map[i].is_some())
            .collect();
        loop {
            let found: Vec<(usize, Vec3)> = buried
                .iter()
                .filter_map(|&i| {
                    let own = place(i)?;
                    // Another chart's texels beside it are elsewhere.
                    let near = |at: Vec3| at.distance(own) < region.span * 4.0;
                    let beside: Vec<Vec3> = beside(i, region.size)
                        .filter(|&j| place(j).is_some_and(near))
                        .filter_map(|j| light[j])
                        .collect();
                    let darkest = beside.iter().copied().map(luminance).reduce(f32::min)?;
                    let own = |light: &&Vec3| luminance(**light) <= darkest * ELSEWHERE;
                    let (sum, count) = beside
                        .iter()
                        .filter(own)
                        .fold((Vec3::ZERO, 0.0), |(sum, count), light| {
                            (sum + *light, count + 1.0)
                        });
                    Some((i, sum / count))
                })
                .collect();
            if found.is_empty() {
                return;
            }
            for (i, own) in found {
                light[i] = Some(own);
            }
            buried.retain(|&i| light[i].is_none());
        }
    }
}

/// The texels round texel `i` of a region.
fn beside(i: usize, [w, h]: [u32; 2]) -> impl Iterator<Item = usize> {
    let (w, h) = (i64::from(w), i64::from(h));
    let (x, y) = (i as i64 % w, i as i64 / w);
    (-1..=1)
        .flat_map(|dy| (-1..=1).map(move |dx| (dx, dy)))
        .filter(|at| *at != (0, 0))
        .map(move |(dx, dy)| (x + dx, y + dy))
        .filter(move |(x, y)| (0..w).contains(x) && (0..h).contains(y))
        .map(move |(x, y)| (y * w + x) as usize)
}

/// Grows what a region holds over what it does not, ring by ring, each new
/// texel the mean of its neighbours. A region that holds nothing stays dark.
fn fill(mut texels: Vec<Option<Vec3>>, size: [u32; 2]) -> Vec<Vec3> {
    let mut empty: Vec<usize> = (0..texels.len()).filter(|&i| texels[i].is_none()).collect();
    while !empty.is_empty() {
        let grown: Vec<(usize, Option<Vec3>)> = empty
            .iter()
            .map(|&i| {
                let (mut sum, mut count) = (Vec3::ZERO, 0.0);
                for light in beside(i, size).filter_map(|j| texels[j]) {
                    sum += light;
                    count += 1.0;
                }
                (i, (count > 0.0).then(|| sum / count))
            })
            .collect();
        let left = grown.iter().filter(|(_, light)| light.is_none()).count();
        if left == empty.len() {
            break;
        }
        empty.clear();
        for (i, light) in grown {
            texels[i] = light;
            if light.is_none() {
                empty.push(i);
            }
        }
    }
    texels.into_iter().map(Option::unwrap_or_default).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A floor of `side` metres at height `y`, its UVs times `tile`.
    fn floor(object: u128, side: f32, y: f32, tile: f32) -> BakeSurface {
        let corners = [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]];
        BakeSurface {
            key: SurfaceKey { object, section: 0 },
            positions: corners.map(|[u, v]| [u * side, y, v * side]).to_vec(),
            normals: vec![[0.0, 1.0, 0.0]; 4],
            uvs: corners.map(|[u, v]| [u * tile, v * tile]).to_vec(),
            indices: vec![0, 2, 1, 0, 3, 2],
        }
    }

    /// Reads `image` where `uv` of `region` lands, bilinearly, as the sampler.
    fn sample(atlas: &Atlas, image: &[Vec3], region: &LightmapRegion, uv: Vec2) -> Vec3 {
        let size = Vec2::new(atlas.size[0] as f32, atlas.size[1] as f32);
        let at = (Vec2::from(region.offset) + uv * Vec2::from(region.scale))
            .clamp(region.clamp_min.into(), region.clamp_max.into())
            * size
            - 0.5;
        let (lo, f) = (at.floor(), at - at.floor());
        let read = |dx: f32, dy: f32| {
            image[(lo.y + dy) as usize * atlas.size[0] as usize + (lo.x + dx) as usize]
        };
        read(0.0, 0.0)
            .lerp(read(1.0, 0.0), f.x)
            .lerp(read(0.0, 1.0).lerp(read(1.0, 1.0), f.x), f.y)
    }

    /// Light that varies along each floor lands where the floors' own UVs read
    /// it, up to their very edges, at the texels a metre asked for.
    #[test]
    fn each_surface_reads_its_own_light_back() {
        let surfaces = [floor(1, 4.0, 0.0, 1.0), floor(2, 9.0, 50.0, 0.5)];
        let atlas = Atlas::lay_out(&surfaces, 4.0, 1024);
        assert!((atlas.texels_per_metre, atlas.skipped.len()) == (4.0, 0));
        let light: Vec<_> = atlas
            .texels
            .iter()
            .map(|texel| Some(Halves::even(texel.position)))
            .collect();
        let image = atlas.image(&light);
        for (key, region) in atlas.regions() {
            let (side, y, tile) = [(4.0, 0.0, 1.0), (9.0, 50.0, 0.5)][key.object as usize - 1];
            for (u, v) in [(0.0, 0.0), (1.0, 1.0), (0.31, 0.77), (1.0, 0.4)] {
                let read = sample(&atlas, &image, &region, Vec2::new(u, v) * tile);
                let own = Vec3::new(u * side, y, v * side);
                assert!(read.abs_diff_eq(own, 0.2), "{key:?} {u} {v}: {read} {own}");
            }
        }
    }

    #[test]
    fn more_than_an_atlas_holds_lowers_the_density() {
        let surfaces: Vec<_> = (0..20).map(|i| floor(i, 10.0, 0.0, 1.0)).collect();
        let atlas = Atlas::lay_out(&surfaces, 10.0, 256);
        assert!(atlas.size[0] <= 256 && atlas.size[1] <= 256);
        assert!(atlas.texels_per_metre < 6.0 && atlas.texels_per_metre > 3.0);
        assert_eq!(atlas.regions().len(), 20);
    }

    #[test]
    fn tiled_and_missing_uvs_get_no_lightmap() {
        let mut tiled = floor(1, 4.0, 0.0, 1.0);
        let other = floor(1, 4.0, 1.0, 1.0);
        tiled.positions.extend(other.positions);
        tiled.normals.extend(other.normals);
        tiled.uvs.extend(other.uvs);
        tiled.indices.extend(other.indices.iter().map(|i| i + 4));
        let missing = floor(2, 4.0, 0.0, 0.0);
        let atlas = Atlas::lay_out(&[tiled, missing], 4.0, 1024);
        assert_eq!((atlas.skipped.len(), atlas.regions().len()), (2, 0));
    }

    /// A texel within something solid takes its neighbours' light.
    #[test]
    fn a_buried_texel_takes_its_neighbours_light() {
        let atlas = Atlas::lay_out(&[floor(1, 4.0, 0.0, 1.0)], 4.0, 1024);
        let light: Vec<_> = atlas
            .texels
            .iter()
            .map(|texel| (texel.position.x < 2.0).then(|| Halves::even(Vec3::ONE)))
            .collect();
        let image = atlas.image(&light);
        let (_, region) = atlas.regions()[0];
        let read = sample(&atlas, &image, &region, Vec2::new(0.95, 0.5));
        assert!(read.abs_diff_eq(Vec3::ONE, 1e-3), "{read}");
    }

    /// Two rooms a buried strip parts: the bright one's light stays its own.
    #[test]
    fn light_does_not_cross_a_buried_strip() {
        let atlas = Atlas::lay_out(&[floor(1, 4.0, 0.0, 1.0)], 4.0, 1024);
        let light: Vec<_> = atlas
            .texels
            .iter()
            .map(|texel| match texel.position.x {
                x if x < 2.0 => Some(Halves::even(Vec3::ZERO)),
                x if x < 2.25 => None,
                _ => Some(Halves::even(Vec3::ONE)),
            })
            .collect();
        let image = atlas.image(&light);
        let (_, region) = atlas.regions()[0];
        let read = |x: f32| sample(&atlas, &image, &region, Vec2::new(x / 4.0, 0.5));
        assert_eq!((read(1.99), read(2.5)), (Vec3::ZERO, Vec3::ONE));
    }

    /// No texel stands on the surface's very edge.
    #[test]
    fn texels_past_the_edge_stand_within_it() {
        let atlas = Atlas::lay_out(&[floor(1, 4.0, 0.0, 1.0)], 4.0, 1024);
        for texel in &atlas.texels {
            for at in [texel.position.x, texel.position.z] {
                assert!((0.01..=3.99).contains(&at), "{}", texel.position);
            }
        }
    }
}
