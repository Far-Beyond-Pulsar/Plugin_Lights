//! A reflection capture's cube: the directions its texels look in
//! ([`starts`]) and the cube prefiltered for every roughness
//! ([`prefiltered`]), as `ENVIRONMENT_CUBES` holds one: mip `m` is the light a
//! GGX lobe of roughness `m / 8` gathers.

use std::f32::consts::{PI, TAU};

use glam::{Vec2, Vec3};
use helio_pass_reference::PathStart;
use rayon::prelude::*;

use crate::filter::{denoise, Halves, Pixel};

/// Lobe samples a texel takes, each from the mip that covers what it stands
/// for.
const SAMPLES: u32 = 64;
/// Mips from a mirror to roughness 1 (deferred lighting's `ENV_MAX_LOD`).
const ROUGHEST_MIP: f32 = 8.0;

/// Mips of a cube with `face` texels a side, down to one texel.
pub(crate) fn mips(face: u32) -> u32 {
    face.ilog2() + 1
}

/// The direction at `uv` (0..1, down the image) of cube face `face`: the order
/// and turns of wgpu's cube views.
fn direction(face: u32, uv: Vec2) -> Vec3 {
    let (s, t) = (2.0 * uv.x - 1.0, 2.0 * uv.y - 1.0);
    let toward = match face {
        0 => Vec3::new(1.0, -t, -s),
        1 => Vec3::new(-1.0, -t, s),
        2 => Vec3::new(s, 1.0, t),
        3 => Vec3::new(s, -1.0, -t),
        4 => Vec3::new(s, -t, 1.0),
        _ => Vec3::new(-s, -t, -1.0),
    };
    toward.normalize()
}

/// The face and `uv` a direction falls on: [`direction`] back.
fn face_of(d: Vec3) -> (u32, Vec2) {
    let a = d.abs();
    let (face, s, t, major) = if a.x >= a.y && a.x >= a.z {
        if d.x > 0.0 {
            (0, -d.z, -d.y, a.x)
        } else {
            (1, d.z, -d.y, a.x)
        }
    } else if a.y >= a.z {
        if d.y > 0.0 {
            (2, d.x, d.z, a.y)
        } else {
            (3, d.x, -d.z, a.y)
        }
    } else if d.z > 0.0 {
        (4, d.x, -d.y, a.z)
    } else {
        (5, -d.x, -d.y, a.z)
    };
    (face, (Vec2::new(s, t) / major + 1.0) * 0.5)
}

fn texel_direction(index: u32, side: u32) -> Vec3 {
    let (face, at) = (index / (side * side), index % (side * side));
    let uv = (Vec2::new((at % side) as f32, (at / side) as f32) + 0.5) / side as f32;
    direction(face, uv)
}

/// A look a texel of a cube of `side` texels a face, each spread over its
/// texel.
pub(crate) fn starts(side: u32) -> Vec<PathStart> {
    (0..6 * side * side)
        .map(|i| {
            PathStart::look(
                [0.0; 3],
                texel_direction(i, side).to_array(),
                1.0 / side as f32,
            )
        })
        .collect()
}

/// The six faces of one mip, each in rows.
struct Level {
    side: u32,
    texels: Vec<Vec3>,
}

impl Level {
    fn halved(&self) -> Self {
        let side = self.side / 2;
        let own = |face: u32, x: u32, y: u32| {
            self.texels[((face * self.side + y) * self.side + x) as usize]
        };
        let texels = (0..6 * side * side)
            .map(|i| {
                let (face, at) = (i / (side * side), i % (side * side));
                let (x, y) = (2 * (at % side), 2 * (at / side));
                (own(face, x, y)
                    + own(face, x + 1, y)
                    + own(face, x, y + 1)
                    + own(face, x + 1, y + 1))
                    * 0.25
            })
            .collect();
        Self { side, texels }
    }

    /// The light toward `d`, bilinear within its face.
    fn sample(&self, d: Vec3) -> Vec3 {
        let (face, uv) = face_of(d);
        let last = (self.side - 1) as f32;
        let at = (uv * self.side as f32 - 0.5).clamp(Vec2::ZERO, Vec2::splat(last));
        let (lo, f) = (at.floor(), at - at.floor());
        let read = |x: f32, y: f32| {
            let (x, y) = (x.min(last) as u32, y.min(last) as u32);
            self.texels[((face * self.side + y) * self.side + x) as usize]
        };
        read(lo.x, lo.y).lerp(read(lo.x + 1.0, lo.y), f.x).lerp(
            read(lo.x, lo.y + 1.0).lerp(read(lo.x + 1.0, lo.y + 1.0), f.x),
            f.y,
        )
    }
}

/// The light a GGX lobe of `roughness` about `n` gathers, seen along it
/// (Karis 2013), each sample read from the mip as wide as the share it stands
/// for (Krivanek and Colbert 2008).
fn gathered(levels: &[Level], n: Vec3, roughness: f32) -> Vec3 {
    let alpha = roughness * roughness;
    let (t, b) = n.any_orthonormal_pair();
    let texel = 4.0 * PI / (6.0 * (levels[0].side * levels[0].side) as f32);
    let (mut sum, mut weight) = (Vec3::ZERO, 0.0);
    for i in 0..SAMPLES {
        let u = (i as f32 + 0.5) / SAMPLES as f32;
        let turn = TAU * (i.reverse_bits() as f32 / 4_294_967_296.0);
        let cos2 = (1.0 - u) / (1.0 + (alpha * alpha - 1.0) * u);
        let (cos, sin) = (cos2.sqrt(), (1.0 - cos2).max(0.0).sqrt());
        let h = (t * turn.cos() + b * turn.sin()) * sin + n * cos;
        let l = 2.0 * cos * h - n;
        let facing = n.dot(l);
        if facing <= 0.0 {
            continue;
        }
        let d = cos2 * (alpha * alpha - 1.0) + 1.0;
        let density = alpha * alpha / (PI * d * d) * 0.25;
        let lod = 0.5 * (1.0 / (SAMPLES as f32 * density) / texel).log2() + 1.0;
        let lod = lod.clamp(0.0, (levels.len() - 1) as f32);
        let level = lod as usize;
        let next = (level + 1).min(levels.len() - 1);
        let light = levels[level]
            .sample(l)
            .lerp(levels[next].sample(l), lod.fract());
        sum += light * facing;
        weight += facing;
    }
    sum / weight.max(1e-6)
}

/// The cube of `light` (a look a texel, as [`starts`]), noise filtered, as its
/// mips' faces in rows, mip after mip.
pub(crate) fn prefiltered(light: &[Halves], side: u32) -> Vec<Vec3> {
    let texels = light
        .par_chunks_exact((side * side) as usize)
        .flat_map_iter(|light| {
            let pixels: Vec<_> = light
                .iter()
                .zip(0..)
                .map(|(light, i)| {
                    // Every texel of a face lies in one plane.
                    Some(Pixel {
                        position: Vec3::new((i % side) as f32, 0.0, (i / side) as f32),
                        normal: Vec3::Y,
                        light: *light,
                    })
                })
                .collect();
            denoise(&pixels, [side; 2], 1.0)
                .into_iter()
                .map(Option::unwrap_or_default)
        })
        .collect();
    let mut levels = vec![Level { side, texels }];
    while levels[levels.len() - 1].side > 1 {
        levels.push(levels[levels.len() - 1].halved());
    }
    let mut cube = levels[0].texels.clone();
    for mip in 1..mips(side) {
        let side = side >> mip;
        let roughness = (mip as f32 / ROUGHEST_MIP).min(1.0);
        let texels: Vec<Vec3> = (0..6 * side * side)
            .into_par_iter()
            .map(|i| gathered(&levels, texel_direction(i, side), roughness))
            .collect();
        cube.extend(texels);
    }
    cube
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_direction_finds_its_texel_back() {
        let side = 8;
        for i in 0..6 * side * side {
            let (face, uv) = face_of(texel_direction(i, side));
            let at = (uv * side as f32).as_uvec2();
            assert_eq!((face * side + at.y) * side + at.x, i);
        }
    }

    /// An even cube stays as it is at every roughness; light from one side
    /// stays there, and spreads with roughness.
    #[test]
    fn mips_gather_wider_the_rougher() {
        let side = 32u32;
        let cube = |light: &dyn Fn(Vec3) -> f32| {
            let light: Vec<_> = (0..6 * side * side)
                .map(|i| Halves::even(Vec3::splat(light(texel_direction(i, side)))))
                .collect();
            prefiltered(&light, side)
        };
        assert!(cube(&|_| 2.0).iter().all(|t| (t.x - 2.0).abs() < 1e-3));

        let lit = cube(&|d| f32::from(d.x > 0.9));
        let mut at = 0;
        let mut toward = Vec::new();
        let mut away = Vec::new();
        for mip in 0..mips(side) {
            let side = side >> mip;
            // The middle of the lit face, and of the one beside it.
            let middle = ((side / 2) * side + side / 2) as usize;
            toward.push(lit[at + middle].x);
            away.push(lit[at + (2 * side * side) as usize + middle].x);
            at += (6 * side * side) as usize;
        }
        assert_eq!(at, lit.len());
        assert!((toward[0] - 1.0).abs() < 1e-3 && toward[3] < 0.95 && toward[3] > 0.3);
        assert!(away[0] == 0.0 && away[4] > away[1], "{away:?}");
    }
}
