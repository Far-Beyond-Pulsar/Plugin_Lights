//! When a cached static face is redrawn for the material table's textures.
//!
//! A cached face holds the cut-out shadows of the mip levels that were resident
//! when it was drawn. Streaming moves levels in and out continuously while the
//! camera moves, and redrawing every cached face on each such change costs a
//! full static redraw of every cascade again and again. A face behind the table
//! is instead redrawn once the table has been quiet for [`SETTLE_FRAMES`] (and
//! the face is at least [`MIN_AGE_FRAMES`] old), or, while the table never
//! settles, once the face has been behind for [`MAX_AGE_FRAMES`].

/// Frames without a table change before faces behind it are redrawn.
pub(crate) const SETTLE_FRAMES: u64 = 30;
/// A face is not redrawn for textures sooner than this after its last draw.
pub(crate) const MIN_AGE_FRAMES: u64 = 240;
/// The longest a face stays behind a table that keeps changing.
pub(crate) const MAX_AGE_FRAMES: u64 = 600;

#[derive(Clone, Copy, Default)]
struct Face {
    drawn: u64,
    epoch: u64,
    behind: Option<u64>,
}

pub(crate) struct MaterialRefresh {
    epoch: u64,
    changed: u64,
    faces: Vec<Face>,
}

impl MaterialRefresh {
    pub fn new(faces: usize) -> Self {
        Self {
            epoch: 0,
            changed: 0,
            faces: vec![Face::default(); faces],
        }
    }

    pub fn textures_changed(&mut self, frame: u64) {
        self.epoch += 1;
        self.changed = frame;
    }

    pub fn epoch(&self) -> u64 {
        self.epoch
    }

    pub fn drawn(&mut self, face: usize, frame: u64, epoch: u64) {
        self.faces[face] = Face {
            drawn: frame,
            epoch,
            behind: None,
        };
    }

    pub fn due(&mut self, face: usize, frame: u64) -> bool {
        let held = &mut self.faces[face];
        if held.epoch == self.epoch {
            return false;
        }
        let behind = frame.saturating_sub(*held.behind.get_or_insert(self.changed));
        let age = frame.saturating_sub(held.drawn);
        let quiet = frame.saturating_sub(self.changed);
        behind >= MAX_AGE_FRAMES || (age >= MIN_AGE_FRAMES && quiet >= SETTLE_FRAMES)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_current_face_is_never_due() {
        let mut refresh = MaterialRefresh::new(1);
        refresh.drawn(0, 1, 0);
        assert!(!refresh.due(0, 10 * MAX_AGE_FRAMES));
    }

    #[test]
    fn a_change_waits_for_the_table_to_settle() {
        let mut refresh = MaterialRefresh::new(1);
        refresh.drawn(0, 1, 0);
        refresh.textures_changed(1000);
        assert!(!refresh.due(0, 1000));
        assert!(refresh.due(0, 1000 + SETTLE_FRAMES));
    }

    #[test]
    fn a_new_face_is_not_redrawn_at_once() {
        let mut refresh = MaterialRefresh::new(1);
        refresh.drawn(0, 100, 0);
        refresh.textures_changed(101);
        assert!(!refresh.due(0, 101 + SETTLE_FRAMES));
        assert!(refresh.due(0, 100 + MIN_AGE_FRAMES));
    }

    #[test]
    fn a_table_that_never_settles_still_refreshes() {
        let mut refresh = MaterialRefresh::new(1);
        refresh.drawn(0, 1, 0);
        for frame in 2..=2 + MAX_AGE_FRAMES {
            refresh.textures_changed(frame);
            assert_eq!(refresh.due(0, frame), frame - 2 >= MAX_AGE_FRAMES);
        }
    }
}
