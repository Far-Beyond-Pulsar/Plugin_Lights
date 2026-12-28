//! Which shadow casters each page of the sun's paged shadow map has to draw
//! (the clipmap of `helio_light_api::sun_occlusion`), on the CPU. A caster is
//! a sphere; a page is an unbounded column along the sun, so only the two axes
//! across it place a caster, as they place a receiver's request
//! (`SunOcclusionFrame::request_bits`). Nothing draws from these lists yet.
//!
//! The cost follows the casters and, for each, the smaller of the pages it
//! covers and the pages asked for at that level; never pages times casters.

use helio_light_api::sun_pages::PageKey;
use helio_light_api::{
    SunOcclusionFrame, SUN_OCCLUSION_LEVELS, SUN_OCCLUSION_PAGE, SUN_OCCLUSION_WINDOW,
};
use std::collections::HashMap;

/// A caster's bounding sphere, camera-relative (as `request_bits` takes points).
#[derive(Clone, Copy, Debug)]
pub struct PageCaster {
    pub centre: [f32; 3],
    pub radius: f32,
}

/// The casters of each requested page: page `i`'s are
/// `indices[offsets[i]..offsets[i + 1]]`, in caster order.
#[derive(Clone, Debug, Default)]
pub struct PageCasterLists {
    pub offsets: Vec<u32>,
    pub indices: Vec<u32>,
    /// Page and caster pairs left out because the lists were full.
    pub dropped: u32,
}

impl PageCasterLists {
    /// The casters of the `page`th requested page.
    pub fn casters(&self, page: usize) -> &[u32] {
        &self.indices[self.offsets[page] as usize..self.offsets[page + 1] as usize]
    }
}

/// The first and last page (inclusive, per axis) of `level` that `c` covers,
/// widened by the 2x2 filter's texel and clipped to the level's window.
fn covered(frame: &SunOcclusionFrame, level: usize, c: &PageCaster) -> Option<[[i32; 2]; 2]> {
    let epoch = &frame.epochs[0];
    let finest = frame.info[0];
    let levels = (frame.info[1] as usize).min(SUN_OCCLUSION_LEVELS);
    if epoch.right[3] == 0.0 || finest <= 0.0 || level >= levels {
        return None;
    }
    if !c.centre.iter().all(|v| v.is_finite()) || c.radius.is_nan() {
        return None;
    }
    let l = epoch.levels[level];
    let texel = finest * (level as f32).exp2();
    let radius = c.radius.max(0.0) / texel;
    let shift = SUN_OCCLUSION_PAGE.trailing_zeros();
    let half = i64::from(SUN_OCCLUSION_WINDOW / 2);
    let mut lo = [0i32; 2];
    let mut hi = [0i32; 2];
    for (k, axis) in [epoch.right, epoch.down].into_iter().enumerate() {
        let dot = axis[0] * c.centre[0] + axis[1] * c.centre[1] + axis[2] * c.centre[2];
        let at = dot / texel + l.frac[k];
        let page = |t: f32| i64::from(l.texel[k]).saturating_add(t.floor() as i64) >> shift;
        let eye = i64::from(l.texel[k] >> shift);
        let first = page(at - radius - 1.0).max(eye - half);
        let last = page(at + radius + 1.0).min(eye + half - 1);
        if first > last {
            return None;
        }
        lo[k] = first as i32;
        hi[k] = last as i32;
    }
    Some([lo, hi])
}

fn pages_in([lo, hi]: [[i32; 2]; 2]) -> impl Iterator<Item = [i32; 2]> {
    (lo[1]..=hi[1]).flat_map(move |y| (lo[0]..=hi[0]).map(move |x| [x, y]))
}

/// The pages of `level` in the current epoch's window that `c` can cast into;
/// none without an epoch.
pub fn pages_of(
    frame: &SunOcclusionFrame,
    level: usize,
    c: &PageCaster,
) -> impl Iterator<Item = [i32; 2]> {
    covered(frame, level, c).into_iter().flat_map(pages_in)
}

/// The casters of each of `pages`, at most `cap` entries in all: earlier
/// pages are filled first, and the rest counted in `dropped`. A page listed
/// twice gets its casters at its first entry.
pub fn cull_pages(
    frame: &SunOcclusionFrame,
    pages: &[PageKey],
    casters: &[PageCaster],
    cap: usize,
) -> PageCasterLists {
    let mut slots = HashMap::with_capacity(pages.len());
    let mut by_level: [Vec<usize>; SUN_OCCLUSION_LEVELS] = std::array::from_fn(|_| Vec::new());
    for (i, page) in pages.iter().enumerate() {
        let level = usize::from(page.level);
        if level < SUN_OCCLUSION_LEVELS && !slots.contains_key(page) {
            slots.insert(*page, i);
            by_level[level].push(i);
        }
    }
    let visit = |caster: &PageCaster, found: &mut dyn FnMut(usize)| {
        for (level, asked) in by_level.iter().enumerate() {
            if asked.is_empty() {
                continue;
            }
            let Some(rect @ [lo, hi]) = covered(frame, level, caster) else {
                continue;
            };
            let area = (hi[0] - lo[0] + 1) as usize * (hi[1] - lo[1] + 1) as usize;
            if area <= asked.len() {
                for page in pages_in(rect) {
                    if let Some(&i) = slots.get(&PageKey {
                        level: level as u8,
                        page,
                    }) {
                        found(i);
                    }
                }
            } else {
                for &i in asked {
                    let p = pages[i].page;
                    if (0..2).all(|k| (lo[k]..=hi[k]).contains(&p[k])) {
                        found(i);
                    }
                }
            }
        }
    };

    let mut counts = vec![0usize; pages.len()];
    for caster in casters {
        visit(caster, &mut |i| counts[i] += 1);
    }
    let cap = cap.min(u32::MAX as usize);
    let mut offsets = Vec::with_capacity(pages.len() + 1);
    let mut used = 0;
    offsets.push(0);
    for &count in &counts {
        used += count.min(cap - used);
        offsets.push(used as u32);
    }
    let mut indices = vec![0u32; used];
    let mut next = offsets.clone();
    for (index, caster) in casters.iter().enumerate() {
        visit(caster, &mut |i| {
            if next[i] < offsets[i + 1] {
                indices[next[i] as usize] = index as u32;
                next[i] += 1;
            }
        });
    }
    let dropped = counts.iter().sum::<usize>() - used;
    PageCasterLists {
        offsets,
        indices,
        dropped: u32::try_from(dropped).unwrap_or(u32::MAX),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const WINDOW: usize = SUN_OCCLUSION_WINDOW as usize;

    /// The eye at the anchor, right along x and down along y, 5 cm texels:
    /// a page of level 0 is 3.2 m.
    fn frame() -> SunOcclusionFrame {
        let mut frame = SunOcclusionFrame {
            info: [0.05, 8.0, 64.0, 128.0],
            ..Default::default()
        };
        let epoch = &mut frame.epochs[0];
        epoch.right = [1.0, 0.0, 0.0, 1.0];
        epoch.down = [0.0, 1.0, 0.0, 0.0];
        epoch.forward = [0.0, 0.0, -1.0, 0.0];
        frame
    }

    fn caster(centre: [f32; 3], radius: f32) -> PageCaster {
        PageCaster { centre, radius }
    }

    fn page(x: i32, y: i32) -> PageKey {
        PageKey {
            level: 0,
            page: [x, y],
        }
    }

    #[test]
    fn a_points_casters_cover_every_page_its_receivers_request() {
        let mut frame = frame();
        // A tilted sun and an eye away from the anchor, between texels.
        let (s, c) = 0.6f32.sin_cos();
        let epoch = &mut frame.epochs[0];
        epoch.right = [c, 0.0, s, 1.0];
        epoch.down = [0.0, 1.0, 0.0, 0.0];
        epoch.forward = [s, 0.0, -c, 0.0];
        for (level, l) in epoch.levels.iter_mut().enumerate() {
            l.texel = [100_003 >> level, -70_001 >> level];
            l.frac = [0.25, 0.75];
        }
        let mut requested = 0;
        for footprint in [0.01, 0.05, 0.11, 0.4, 1.7, 6.0, 50.0] {
            for x in -12..=12 {
                for y in -12..=12 {
                    let p = [x as f32 * 1.37, y as f32 * 3.2, (x + y) as f32 * 0.9];
                    for bit in frame.request_bits(p, footprint) {
                        let level = bit / (WINDOW * WINDOW);
                        let window = [bit % WINDOW, bit / WINDOW % WINDOW];
                        let eye = frame.epochs[0].levels[level]
                            .texel
                            .map(|t| t >> SUN_OCCLUSION_PAGE.trailing_zeros());
                        let at = [0, 1].map(|k| window[k] as i32 - WINDOW as i32 / 2 + eye[k]);
                        assert!(
                            pages_of(&frame, level, &caster(p, 0.0)).any(|page| page == at),
                            "{p:?} at {footprint}: level {level} page {at:?}"
                        );
                        requested += 1;
                    }
                }
            }
        }
        assert!(requested > 0);
    }

    #[test]
    fn casters_are_listed_in_the_pages_they_reach() {
        let pages = [page(0, 0), page(1, 0)];
        let casters = [
            caster([3.2, 1.6, 0.0], 0.5),
            caster([1.6, 1.6, -500.0], 0.5),
            caster([1.0e4, 1.6, 0.0], 0.5),
            caster([0.0, 0.0, 0.0], 1.0e4),
        ];
        let lists = cull_pages(&frame(), &pages, &casters, 100);
        // Across the edge: both. Far along the sun: still its column. Far
        // across it: neither. Larger than the window: both.
        assert_eq!(lists.casters(0), [0, 1, 3]);
        assert_eq!(lists.casters(1), [0, 3]);
        assert_eq!(lists.dropped, 0);
    }

    #[test]
    fn full_lists_count_what_they_drop() {
        let pages = [page(0, 0), page(1, 0)];
        let casters = [caster([3.2, 1.6, 0.0], 0.5); 2];
        let lists = cull_pages(&frame(), &pages, &casters, 3);
        assert_eq!(lists.casters(0), [0, 1]);
        assert_eq!(lists.casters(1), [0]);
        assert_eq!(lists.dropped, 1);
    }

    #[test]
    fn no_epoch_lists_nothing() {
        let mut frame = frame();
        frame.epochs[0].right[3] = 0.0;
        let c = caster([0.0; 3], 10.0);
        assert_eq!(pages_of(&frame, 0, &c).count(), 0);
        let lists = cull_pages(&frame, &[page(0, 0)], &[c], 8);
        assert!(lists.casters(0).is_empty());
        assert_eq!(lists.dropped, 0);
    }

    /// The pages the planner allocates and the pages a caster is listed in
    /// count from the same anchor, with the eye wherever it has gone since.
    #[test]
    fn casters_are_listed_in_the_pages_the_planner_allocates() {
        use glam::DVec3;
        use helio_light_api::sun_pages::{planned_pages, texel};

        let sun = DVec3::new(0.3, 0.8, 0.4).normalize();
        let anchor = DVec3::new(0.0, 2.0, 0.0);
        let eye = anchor + DVec3::new(37.3137, 0.0, -11.7071);
        // The eye at the anchor first, then moved on: its pages there.
        let (grid, frame, pages) = planned_pages(0.1, sun, anchor, eye, 47);
        assert!(pages.len() > SUN_OCCLUSION_LEVELS);

        let at = eye + DVec3::new(0.7719, -1.0, 0.4133);
        let radius = 0.6f64;
        let caster = caster((at - eye).as_vec3().to_array(), radius as f32);
        let lists = cull_pages(&frame, &pages, &[caster], usize::MAX);
        let across = grid.across(at);
        let mut listed = 0;
        for (i, key) in pages.iter().enumerate() {
            let texel = texel(f64::from(frame.info[0]), usize::from(key.level));
            let under = (0..2).all(|k| {
                let page = |t: f64| t.floor() as i64 >> SUN_OCCLUSION_PAGE.trailing_zeros();
                let first = page((across[k] - radius) / texel - 1.0);
                let last = page((across[k] + radius) / texel + 1.0);
                (first..=last).contains(&i64::from(key.page[k]))
            });
            // A page planned twice lists its casters at its first entry.
            if pages.iter().position(|p| p == key) == Some(i) {
                assert_eq!(!lists.casters(i).is_empty(), under, "{key:?}");
                listed += usize::from(under);
            }
        }
        assert!(listed > 0);
    }
}
