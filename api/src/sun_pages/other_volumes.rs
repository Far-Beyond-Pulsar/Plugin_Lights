//! The volumes an epoch's pages are not fixed to: where each level's pages
//! know them, and which pages show them where they are no more.
//!
//! A far body that never stands still (an asteroid seen from a planet that
//! spins) moves metres a frame, which is much to the finest pages and nothing
//! to those whose texels are kilometres wide. So each level keeps its own
//! account of where a volume is, and its pages are traced again once the
//! volume has moved [`STILL`] of that level's texel.

use super::{texel, Axes, PageKey, PagePose, Placed, LEVELS, PAGE};
use glam::DVec3;

/// How far a volume may move from where a level's pages know it before those
/// under it are traced again (texels of that level). A page may be traced
/// with the volume that far from there, either way, so what it holds is off
/// by twice this at most: half a texel, which a read's bias covers on any
/// slope.
const STILL: f64 = 0.25;

/// [`STILL`] of level `level`'s texel (m).
fn still(finest: f64, level: usize) -> f64 {
    STILL * texel(finest, level)
}

/// The volumes that are not an epoch's, placed from the epoch's.
pub(super) struct OtherVolumes(Vec<Known>);

struct Known {
    volume: u16,
    radius: Option<f64>,
    /// Where each level's pages know it.
    at: [PagePose; LEVELS],
}

impl OtherVolumes {
    /// `volumes`, seen from the epoch's own at `own`, by pages yet to be
    /// traced.
    pub fn new<'a>(own: &PagePose, volumes: impl Iterator<Item = &'a Placed>) -> Self {
        Self(volumes.map(|v| Known::new(own, v)).collect())
    }

    /// Follows them to `volumes`, seen from the epoch's own at `own`: what
    /// those that moved, came or went shade of its pages (axes `local`,
    /// finest texel `finest` m), where they were and where they are.
    pub fn follow<'a>(
        &mut self,
        own: &PagePose,
        volumes: impl Iterator<Item = &'a Placed> + Clone,
        local: &Axes,
        finest: f64,
    ) -> Shaded {
        let mut shaded = Shaded::default();
        self.0.retain(|known| {
            let here = volumes.clone().any(|v| v.volume == known.volume);
            if !here {
                shaded.add_known(known, local, finest);
            }
            here
        });
        for v in volumes {
            let Some(known) = self.0.iter_mut().find(|k| k.volume == v.volume) else {
                let known = Known::new(own, v);
                shaded.add_known(&known, local, finest);
                self.0.push(known);
                continue;
            };
            let now = relative(own, &v.transform);
            let was = std::mem::replace(&mut known.radius, v.radius);
            for (level, at) in known.at.iter_mut().enumerate() {
                // Small moves add up: the pages know it where it was.
                if was == v.radius && travel(at, &now, v.radius) <= still(finest, level) {
                    continue;
                }
                shaded.add(level, at, was, local, finest);
                shaded.add(level, &now, v.radius, local, finest);
                *at = now;
            }
        }
        shaded
    }
}

impl Known {
    fn new(own: &PagePose, v: &Placed) -> Self {
        Self {
            volume: v.volume,
            radius: v.radius,
            at: [relative(own, &v.transform); LEVELS],
        }
    }
}

/// The parts of an epoch's pages, by level, that show terrain which is not
/// there any more, or not the terrain which is there now.
#[derive(Default)]
pub(super) struct Shaded([Vec<Disc>; LEVELS]);

/// A disc across the sun: its centre (m from the anchor) and radius (none:
/// everywhere).
#[derive(Clone, Copy)]
struct Disc {
    centre: [f64; 2],
    radius: Option<f64>,
}

impl Shaded {
    /// Every page.
    pub fn everything() -> Self {
        let everywhere = Disc {
            centre: [0.0; 2],
            radius: None,
        };
        Self(std::array::from_fn(|_| vec![everywhere]))
    }

    pub fn is_empty(&self) -> bool {
        self.0.iter().all(Vec::is_empty)
    }

    /// Whether any of it lies in the page `key`, of pages whose finest texel
    /// is `finest` m.
    pub fn reaches(&self, key: &PageKey, finest: f64) -> bool {
        let level = usize::from(key.level);
        let side = texel(finest, level) * f64::from(PAGE);
        self.0[level]
            .iter()
            .any(|disc| disc.reaches(key.page, side))
    }

    /// What `known` shades, in each level where its pages know it.
    fn add_known(&mut self, known: &Known, local: &Axes, finest: f64) {
        for (level, at) in known.at.iter().enumerate() {
            self.add(level, at, known.radius, local, finest);
        }
    }

    /// What a ball of radius `radius` that level `level` knows at `at`
    /// shades. A page traced since the level took that place holds the ball
    /// up to [`still`] from there.
    fn add(&mut self, level: usize, at: &PagePose, radius: Option<f64>, local: &Axes, finest: f64) {
        let d: DVec3 = at.position - local.anchor;
        self.0[level].push(Disc {
            centre: [d.dot(local.axes[0]), d.dot(local.axes[1])],
            radius: radius.map(|r| r + still(finest, level)),
        });
    }
}

impl Disc {
    /// Whether it reaches the page `page` of pages `side` m wide.
    fn reaches(&self, page: [i32; 2], side: f64) -> bool {
        self.radius.is_none_or(|radius| {
            // The page's point nearest the centre lies in the disc.
            let d: [f64; 2] = std::array::from_fn(|i| {
                let lo = f64::from(page[i]) * side;
                self.centre[i] - self.centre[i].clamp(lo, lo + side)
            });
            d[0] * d[0] + d[1] * d[1] <= radius * radius
        })
    }
}

/// `t` as seen from `from`'s frame.
fn relative(from: &PagePose, t: &PagePose) -> PagePose {
    PagePose::new(
        from.to_local(t.position),
        from.rotation.inverse() * t.rotation,
    )
}

/// How far the move from `a` to `b` takes any point of a ball of radius
/// `radius` around the volume's centre, at most (m).
fn travel(a: &PagePose, b: &PagePose, radius: Option<f64>) -> f64 {
    let turn = 2.0 * (a.rotation.inverse() * b.rotation).xyz().length();
    let turned = if turn == 0.0 {
        0.0
    } else {
        turn * radius.unwrap_or(f64::INFINITY)
    };
    (b.position - a.position).length() + turned
}

#[cfg(test)]
mod tests {
    use super::super::tests::{ball, changed, settle};
    use super::super::{Asking, EpochGrid, SunLayer, SunPages, TURN};
    use super::*;
    use rustc_hash::{FxHashMap, FxHashSet};

    /// Whether the page `key` holds any of a ball of radius `radius` at `at`.
    fn holds(grid: &EpochGrid, key: &PageKey, at: DVec3, radius: f64, finest: f64) -> bool {
        let side = texel(finest, usize::from(key.level)) * f64::from(PAGE);
        let across = grid.across(at);
        let gap = |i: usize| {
            let lo = f64::from(key.page[i]) * side;
            across[i] - across[i].clamp(lo, lo + side)
        };
        gap(0).hypot(gap(1)) <= radius
    }

    /// Another volume that moves marks the pages under where it was and
    /// where it is, whatever its size, and no others; one that goes, where
    /// it was. A move too small for a level's texels marks none of its pages
    /// until such moves add up.
    #[test]
    fn a_volume_that_moves_marks_the_pages_it_shades() {
        let sun = DVec3::Y;
        let eye = DVec3::new(0.0, 1000.0, 0.0);
        let planet = ball(0, 1000.0, DVec3::ZERO, 0.0);
        let far = DVec3::new(5000.0, 3000.0, 0.0);
        for radius in [3.0, 400.0, 6.4e6] {
            let mut pages = SunPages::new(1.0);
            let over = eye + DVec3::Y * (radius + 500.0);
            pages.place(&[planet, ball(1, radius, far, 0.0)]);
            pages.begin(0, eye, sun, 0);
            settle(&mut pages, 0);
            // By where each level's pages know it.
            let shaded = |pages: &SunPages, at: &dyn Fn(usize) -> DVec3| {
                let e = pages.current().unwrap();
                let under: FxHashSet<PageKey> = e
                    .resident
                    .keys()
                    .filter(|k| {
                        let level = usize::from(k.level);
                        let reach = radius + still(pages.finest, level);
                        holds(&e.grid, k, at(level), reach, pages.finest)
                    })
                    .copied()
                    .collect();
                under
            };
            // Over the eye: every page around it, and those it left, of the
            // levels whose texels show the move.
            pages.place(&[planet, ball(1, radius, over, 0.0)]);
            let finest = pages.finest;
            let shows = |level: usize| (over - far).length() > still(finest, level);
            assert!(shows(0) && (radius > 1e6 || !shows(LEVELS - 1)));
            let mut expected: FxHashSet<PageKey> =
                &shaded(&pages, &|_| far) | &shaded(&pages, &|_| over);
            expected.retain(|k| shows(usize::from(k.level)));
            assert!(!expected.is_empty());
            assert_eq!(changed(&pages), expected, "radius {radius}");
            settle(&mut pages, 0);
            // Too little for the finest texel, then again and again.
            let step = DVec3::X * still(finest, 0) * 0.4;
            pages.place(&[planet, ball(1, radius, over + step, 0.0)]);
            pages.place(&[planet, ball(1, radius, over + step * 2.0, 0.0)]);
            assert!(changed(&pages).is_empty());
            pages.place(&[planet, ball(1, radius, over + step * 3.0, 0.0)]);
            assert!(!changed(&pages).is_empty());
            settle(&mut pages, 0);
            pages.place(&[planet]);
            let known = |level: usize| match level {
                0 => over + step * 3.0,
                l if shows(l) => over,
                _ => far,
            };
            assert_eq!(changed(&pages), shaded(&pages, &known));
        }
    }

    const EYE: DVec3 = DVec3::new(0.0, 20_010.0, 0.0);
    const ASTEROID: f64 = 1000.0;

    /// A planet of radius 20 km under [`EYE`], and an asteroid 200 km off
    /// that moves 10 m a frame.
    fn passing(frame: u64) -> [Placed; 2] {
        let asteroid = DVec3::new(200_000.0, 5000.0, 10.0 * frame as f64);
        [
            ball(0, 20_000.0, DVec3::ZERO, 0.0),
            ball(1, ASTEROID, asteroid, 0.0),
        ]
    }

    /// A far volume that never stands still marks a level's pages only once
    /// it has moved [`STILL`] of that level's texel: most frames trace
    /// nothing, and no page is ever further off than that.
    #[test]
    fn a_volume_that_keeps_moving_leaves_the_coarse_pages_alone_between_texels() {
        let mut pages = SunPages::new(0.25);
        pages.place(&passing(0));
        pages.begin(0, EYE, DVec3::Y, 0);
        settle(&mut pages, 0);
        let at = |frame: u64| passing(frame)[1].transform.position;
        // Where the asteroid was when each page was last traced.
        let mut traced: FxHashMap<PageKey, DVec3> = FxHashMap::default();
        let (mut quiet, mut again) = (0, 0);
        for frame in 1..=1000u64 {
            let now = at(frame);
            pages.place(&passing(frame));
            let marked = changed(&pages);
            quiet += usize::from(marked.is_empty());
            again += marked.len();
            traced.extend(marked.into_iter().map(|k| (k, now)));
            pages.begin(frame, EYE, DVec3::Y, 0);
            settle(&mut pages, frame);
            let e = pages.current().unwrap();
            for k in e.resident.keys() {
                let was = traced.get(k).copied().unwrap_or(at(0));
                let off = (now - was).length();
                let shows = |p: DVec3| holds(&e.grid, k, p, ASTEROID, pages.finest);
                assert!(
                    off <= still(pages.finest, usize::from(k.level)) || !(shows(was) || shows(now)),
                    "frame {frame}: {k:?} is {off} m off",
                );
            }
        }
        assert!(quiet > 900, "{quiet} of 1000 frames mark nothing");
        assert!((1..200).contains(&again), "{again} pages marked");
    }

    /// A new epoch takes over once its pages are traced, though a far volume
    /// never stands still: it need not run out of time.
    #[test]
    fn a_volume_that_keeps_moving_holds_no_epoch_back() {
        let mut pages = SunPages::new(0.25);
        let turned = DVec3::new(TURN * 1.5, 1.0, 0.0);
        let mut shared = 0;
        for frame in 0..60 {
            let sun = if frame < 10 { DVec3::Y } else { turned };
            pages.place(&passing(frame));
            pages.begin(frame, EYE, sun, 0);
            settle(&mut pages, frame);
            let asking = Asking {
                epoch: pages.current().unwrap().id,
                frame,
                eye_pages: pages.eye_pages(EYE),
            };
            pages.asked(&asking, &[]);
            shared += usize::from(pages.epochs.len() == 2);
        }
        assert_eq!(pages.current().unwrap().id, 1);
        assert!((1..5).contains(&shared), "two epochs for {shared} frames");
    }

    /// A page traced between two marks holds a volume where it was then, not
    /// where its level knows it: it goes with the volume all the same.
    #[test]
    fn a_volume_that_goes_leaves_no_edge_on_a_page_traced_since_its_mark() {
        let eye = DVec3::new(0.0, 1000.0, 0.0);
        let planet = ball(0, 1000.0, DVec3::ZERO, 0.0);
        let key = PageKey {
            level: 10,
            page: [0, 0],
        };
        let mut pages = SunPages::new(0.25);
        pages.place(&[planet]);
        pages.begin(0, eye, DVec3::Y, 0);
        let grid = pages.current().unwrap().grid;
        let still = still(pages.finest, 10);
        // Its edge `past` m over the page's.
        let at = |past: f64| {
            let centre = grid.point([past - 1000.0, 3000.0]) + DVec3::Y * 3000.0;
            [planet, ball(1, 1000.0, centre, 0.0)]
        };
        pages.place(&at(-0.5 * still));
        settle(&mut pages, 0);
        pages.place(&at(0.4 * still));
        assert!(!changed(&pages).contains(&key));
        // The terrain changes: the page is traced with the edge in it.
        pages.invalidate_all(SunLayer::Terrain);
        settle(&mut pages, 0);
        assert!(changed(&pages).is_empty());
        pages.place(&[planet]);
        assert!(changed(&pages).contains(&key));
    }
}
