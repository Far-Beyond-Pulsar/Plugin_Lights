//! Takes the noise out of traced light: an edge-avoiding wavelet filter
//! (Dammertz et al. 2010, guided by variance as Schied et al. 2017). How noisy
//! a pixel is comes from two halves of its paths, traced apart.
//!
//! A path in thousands that finds a small bright patch lights its pixel far
//! more than its neighbours, which know of no such noise and keep apart from
//! it. That light belongs to all of them: it is taken off the pixel first
//! ([`Rare`]) and spread over the surface.

use glam::Vec3;

/// The mean light of each half of a pixel's paths.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct Halves(pub [Vec3; 2]);

impl Halves {
    /// Light without noise.
    #[cfg(test)]
    pub fn even(light: Vec3) -> Self {
        Self([light; 2])
    }

    pub fn mean(&self) -> Vec3 {
        (self.0[0] + self.0[1]) * 0.5
    }

    /// The variance of the mean's luminance, from one pair: a rough one.
    fn variance(&self) -> f32 {
        let half = (luminance(self.0[0]) - luminance(self.0[1])) * 0.5;
        half * half
    }
}

pub(crate) fn luminance(light: Vec3) -> f32 {
    light.dot(Vec3::new(0.2126, 0.7152, 0.0722))
}

#[derive(Clone, Copy)]
pub(crate) struct Pixel {
    pub position: Vec3,
    pub normal: Vec3,
    pub light: Halves,
}

/// Filter passes, each reaching twice as far.
const PASSES: u32 = 4;
/// Those that spread what rare paths brought: few pixels hold it.
const RARE_PASSES: u32 = 5;
/// How many standard deviations of noise count as the same light.
const SIGMAS: f32 = 3.0;
/// How far over what both halves of the pixels round it agree on a pixel's
/// light may lie; what is over it is rare.
const COMMON: f32 = 3.0;
/// The share one pixel's rare light may add to the light it is spread over, and
/// the most pixels it is spread over. The rest is dropped: a path that finds
/// more has found what no number of paths here settles, and would colour them.
const KEPT: f32 = 0.1;
const SPREAD: usize = 1 << (2 * RARE_PASSES);
const KERNEL: [f32; 3] = [3.0 / 8.0, 1.0 / 4.0, 1.0 / 16.0];

/// A region's pixels in rows, `None` where there is nothing.
struct Grid<'a> {
    pixels: &'a [Option<Pixel>],
    size: [i64; 2],
    /// Metres a pixel spans.
    span: f32,
}

impl<'a> Grid<'a> {
    /// The pixels round `i`, `step` apart, with the kernel's weights.
    fn round(&self, i: usize, step: i64) -> impl Iterator<Item = (usize, &'a Pixel, f32)> {
        let ([w, h], pixels) = (self.size, self.pixels);
        let (x, y) = (i as i64 % w, i as i64 / w);
        (-2..=2)
            .flat_map(move |dy: i64| (-2..=2).map(move |dx: i64| (dx, dy)))
            .filter_map(move |(dx, dy)| {
                let (x, y) = (x + dx * step, y + dy * step);
                let within = x >= 0 && y >= 0 && x < w && y < h;
                let at = within.then_some((y * w + x) as usize)?;
                let kernel =
                    KERNEL[dx.unsigned_abs() as usize] * KERNEL[dy.unsigned_abs() as usize];
                Some((at, pixels[at].as_ref()?, kernel))
            })
    }

    /// How much two pixels `step` apart lie on one surface, that bends less
    /// the higher `flat`.
    fn same_surface(&self, a: &Pixel, b: &Pixel, step: i64, flat: i32) -> f32 {
        let apart = b.position - a.position;
        let reach = self.span * step as f32;
        // Two charts side by side in the atlas are apart in the world.
        if apart.length() > reach * 4.0 {
            return 0.0;
        }
        let off = a.normal.dot(apart).abs() / reach;
        a.normal.dot(b.normal).max(0.0).powi(flat) * (-off * 2.0).exp()
    }
}

/// What rare paths brought a pixel.
#[derive(Clone, Copy)]
struct Rare {
    light: Vec3,
    /// The luminance both halves of the pixels round it agree on.
    level: f32,
}

/// Parts each pixel's light into what is common round it and what is rare.
fn part(grid: &Grid) -> Vec<Option<(Halves, Rare)>> {
    let dimmer = |pixel: &Pixel| {
        let [a, b] = pixel.light.0.map(luminance);
        a.min(b)
    };
    (0..grid.pixels.len())
        .map(|i| {
            let own = grid.pixels[i].as_ref()?;
            // The middle one: at the edge of a light it is this side's.
            let mut round: Vec<f32> = grid
                .round(i, 1)
                .filter(|(_, other, _)| grid.same_surface(own, other, 1, 4) > 0.5)
                .map(|(_, other, _)| dimmer(other))
                .collect();
            let middle = round.len() / 2;
            let level = *round.select_nth_unstable_by(middle, f32::total_cmp).1;
            // Light both halves found is no chance.
            let limit = (COMMON * level).max(dimmer(own));
            let mut rare = Vec3::ZERO;
            let common = own.light.0.map(|light| {
                let kept = light * (limit / luminance(light).max(1e-30)).min(1.0);
                rare += (light - kept) * 0.5;
                kept
            });
            Some((Halves(common), Rare { light: rare, level }))
        })
        .collect()
}

/// Spreads the rare light over the surface, though not between places lit as
/// unlike as a room and the day outside.
fn spread(grid: &Grid, rare: &[Option<Rare>]) -> Vec<Option<Vec3>> {
    let levels = rare.iter().flatten().map(|rare| rare.level).sum::<f32>();
    let count = rare.iter().flatten().count();
    let level = levels / count.max(1) as f32;
    let kept = KEPT * count.min(SPREAD) as f32;
    let mut held: Vec<Option<Vec3>> = rare
        .iter()
        .map(|rare| {
            let Rare {
                light: own,
                level: beside,
            } = (*rare)?;
            let most = kept * beside.max(level);
            Some(own * (most / luminance(own).max(1e-30)).min(1.0))
        })
        .collect();
    if held.iter().flatten().all(|light| *light == Vec3::ZERO) {
        return held;
    }
    // What is darker than this is as dark as the rest.
    let lit = grid.pixels.iter().flatten();
    let faint =
        0.01 * lit.map(|p| luminance(p.light.mean())).sum::<f32>() / grid.pixels.len() as f32;
    for pass in 0..RARE_PASSES {
        let step = 1i64 << pass;
        held = (0..held.len())
            .map(|i| {
                let (own, level) = (grid.pixels[i].as_ref()?, rare[i]?.level + faint);
                let (mut sum, mut weight) = (Vec3::ZERO, 0.0);
                for (j, other, kernel) in grid.round(i, step) {
                    let (Some(light), Some(rare)) = (held[j], rare[j]) else {
                        continue;
                    };
                    let beside = rare.level + faint;
                    let alike = level.min(beside) / level.max(beside);
                    let kernel = kernel * grid.same_surface(own, other, step, 4) * alike * alike;
                    sum += light * kernel;
                    weight += kernel;
                }
                Some(sum / weight.max(1e-12))
            })
            .collect();
    }
    held
}

/// Filters `pixels` (rows of `size[0]`, `None` where there is nothing), each
/// spanning `span` metres: only over pixels on the same surface, and only over
/// differences the noise explains.
pub(crate) fn denoise(pixels: &[Option<Pixel>], size: [u32; 2], span: f32) -> Vec<Option<Vec3>> {
    let size = size.map(i64::from);
    let grid = Grid { pixels, size, span };
    let (common, rare): (Vec<_>, Vec<_>) = part(&grid)
        .into_iter()
        .map(|parted| parted.map_or((None, None), |(common, rare)| (Some(common), Some(rare))))
        .unzip();
    let mut held: Vec<Option<(Vec3, f32)>> = (0..pixels.len())
        .map(|i| {
            let own = pixels[i].as_ref()?;
            // One pair says little: its neighbourhood's pairs together do.
            let (mut sum, mut weight) = (0.0, 0.0);
            for (j, other, kernel) in grid.round(i, 1) {
                let kernel = kernel * grid.same_surface(own, other, 1, 32);
                sum += kernel * common[j].map_or(0.0, |light| light.variance());
                weight += kernel;
            }
            Some((common[i]?.mean(), sum / weight.max(1e-12)))
        })
        .collect();
    for pass in 0..PASSES {
        let step = 1i64 << pass;
        held = (0..pixels.len())
            .map(|i| {
                let own = pixels[i].as_ref()?;
                let (light, variance) = held[i]?;
                let scale = SIGMAS * variance.sqrt() + 1e-4 * luminance(light) + 1e-9;
                let (mut sum, mut spread, mut weight) = (Vec3::ZERO, 0.0, 0.0);
                for (j, other, kernel) in grid.round(i, step) {
                    let Some((beside, noise)) = held[j] else {
                        continue;
                    };
                    let differs = (luminance(light) - luminance(beside)).abs() / scale;
                    let kernel =
                        kernel * grid.same_surface(own, other, step, 32) * (-differs).exp();
                    sum += beside * kernel;
                    spread += noise * kernel * kernel;
                    weight += kernel;
                }
                Some((sum / weight, spread / (weight * weight)))
            })
            .collect();
    }
    held.into_iter()
        .zip(spread(&grid, &rare))
        .map(|(held, rare)| Some(held?.0 + rare?))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Noise goes, a light's edge the noise does not explain stays.
    #[test]
    fn noise_goes_and_edges_stay() {
        let mut state = 1u32;
        let mut noise = || {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (state >> 8) as f32 / (1 << 24) as f32 - 0.5
        };
        let size = [64u32, 32];
        let own = |x: u32| if x < 32 { 1.0 } else { 3.0 };
        let pixels: Vec<_> = (0..size[0] * size[1])
            .map(|i| {
                let (x, y) = (i % size[0], i / size[0]);
                Some(Pixel {
                    position: Vec3::new(x as f32, 0.0, y as f32),
                    normal: Vec3::Y,
                    light: Halves([(); 2].map(|()| Vec3::splat(own(x) + 0.6 * noise()))),
                })
            })
            .collect();
        let error = |of: &dyn Fn(usize) -> f32| {
            let sum: f32 = (0..pixels.len())
                .map(|i| (of(i) - own(i as u32 % size[0])).powi(2))
                .sum();
            (sum / pixels.len() as f32).sqrt()
        };
        let filtered = denoise(&pixels, size, 1.0);
        let before = error(&|i| pixels[i].unwrap().light.mean().x);
        let after = error(&|i| filtered[i].unwrap().x);
        assert!(after < before * 0.25, "{before} {after}");
        let across = filtered[16 * 64 + 32].unwrap().x - filtered[16 * 64 + 31].unwrap().x;
        assert!(across > 1.7, "{across}");
    }

    /// One path in thousands finds a light: its pixel does not stand out, and
    /// the light it brought is not lost, nor does it reach a darker place.
    #[test]
    fn a_rare_path_lights_the_surface_and_no_spot() {
        let size = [96u32, 48];
        let pixels: Vec<_> = (0..size[0] * size[1])
            .map(|i| {
                let (x, y) = (i % size[0], i / size[0]);
                let own = if x < 48 { 1.0 } else { 0.01 };
                let rare = if x < 48 && (x * 31 + y * 17) % 97 == 0 {
                    80.0
                } else {
                    0.0
                };
                Some(Pixel {
                    position: Vec3::new(x as f32, 0.0, y as f32),
                    normal: Vec3::Y,
                    light: Halves([Vec3::splat(own + rare), Vec3::splat(own)]),
                })
            })
            .collect();
        let filtered = denoise(&pixels, size, 1.0);
        let part = |from: u32, to: u32| {
            let all = (0..size[0] * size[1]).filter(move |i| (from..to).contains(&(i % size[0])));
            let all: Vec<f32> = all.map(|i| filtered[i as usize].unwrap().x).collect();
            let most = all.iter().copied().fold(0.0, f32::max);
            (all.iter().sum::<f32>() / all.len() as f32, most)
        };
        let (mean, most) = part(0, 48);
        let own = 1.0 + 40.0 / 97.0;
        assert!((mean / own - 1.0).abs() < 0.05, "{mean} {own}");
        assert!(most < mean * 1.25, "{most} {mean}");
        let (_, dark) = part(48, 96);
        assert!(dark < 0.03, "{dark}");
    }
}
