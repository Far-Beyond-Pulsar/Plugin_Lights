//! What the sun's paged shadow map ([`crate::sun_pages`]) needs once more
//! than one filler shares its pages: terrain traced into them, and mesh
//! casters drawn into them. Each filler's texels are a layer of their own,
//! kept apart, so filling one layer of a page leaves the other as it was.

use crate::sun_pages::{ChangedBox, Window};
use glam::DVec3;
use std::sync::{Arc, Mutex, PoisonError};

/// Who fills a layer of a page.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum SunLayer {
    /// Terrain that is traced along the sun.
    Terrain,
    /// Mesh casters that are drawn.
    Meshes,
}

impl SunLayer {
    pub const ALL: [Self; 2] = [Self::Terrain, Self::Meshes];
}

/// A set of [`SunLayer`]s.
#[derive(Clone, Copy, Default, PartialEq, Eq, Hash, Debug)]
pub struct SunLayers(u8);

impl SunLayers {
    pub const NONE: Self = Self(0);

    pub const fn only(layer: SunLayer) -> Self {
        Self(1 << layer as u8)
    }

    pub fn contains(self, layer: SunLayer) -> bool {
        self.0 & Self::only(layer).0 != 0
    }

    pub fn is_empty(self) -> bool {
        self.0 == 0
    }

    pub fn with(self, other: Self) -> Self {
        Self(self.0 | other.0)
    }

    pub fn without(self, other: Self) -> Self {
        Self(self.0 & !other.0)
    }

    pub fn iter(self) -> impl Iterator<Item = SunLayer> {
        SunLayer::ALL.into_iter().filter(move |&l| self.contains(l))
    }
}

/// The finest texel (m) where no terrain sets one: about the width of a
/// thin rail or cable a few metres from the eye. Farther out readers ask for
/// coarser levels anyway, and a working set past the atlas raises the
/// minimum level.
pub const MESH_FINEST_TEXEL: f64 = 1.0 / 64.0;

/// How far the casters of one filler reach along the sun over a window, in
/// the epoch's depth ([`crate::sun_pages::EpochGrid::depth`], larger toward
/// the sun): from `near`, the highest of them, to `far`, the lowest.
#[derive(Clone, Copy, PartialEq, Debug)]
pub struct DepthRange {
    pub near: f64,
    pub far: f64,
}

impl DepthRange {
    /// The range that holds both.
    pub fn widest(self, other: Self) -> Self {
        Self {
            near: self.near.max(other.near),
            far: self.far.min(other.far),
        }
    }
}

/// Pages of a window that share a near plane, and how deep to draw them.
pub struct SunDraw {
    pub window: Window,
    /// The pages' near plane: what their texels' distances count from.
    pub near: f64,
    pub far: f64,
}

/// Changed boxes of one layer a plan takes one by one. A box costs the
/// planner a few hundred lookups, so past this many they are merged, one for
/// each body: more pages than changed are filled again, never fewer.
pub const MAX_CHANGED_BOXES: usize = 1024;

/// One layer's changes waiting for a plan.
#[derive(Default)]
pub(crate) struct LayerChanges {
    pub boxes: Vec<ChangedBox>,
    /// Whether `boxes` holds one box a body (there were too many).
    merged: bool,
    /// Whether every page of the layer is to be filled again.
    pub all: bool,
}

impl LayerChanges {
    fn push(&mut self, b: ChangedBox) {
        if self.all {
            return;
        }
        if !b.corners.iter().all(|c| c.is_finite()) {
            self.everything();
            return;
        }
        if !self.merged {
            if self.boxes.len() < MAX_CHANGED_BOXES {
                self.boxes.push(b);
                return;
            }
            self.merged = true;
            for b in std::mem::take(&mut self.boxes) {
                self.merge(b);
            }
        }
        self.merge(b);
    }

    /// Grows the box of `b`'s body to hold `b`.
    fn merge(&mut self, b: ChangedBox) {
        match self.boxes.iter().position(|m| m.volume == b.volume) {
            Some(i) => {
                let m = &mut self.boxes[i];
                let all = m.corners.iter().chain(&b.corners);
                let lo = all.clone().fold(DVec3::INFINITY, |a, &c| a.min(c));
                let hi = all.fold(DVec3::NEG_INFINITY, |a, &c| a.max(c));
                m.corners = std::array::from_fn(|c| {
                    DVec3::new(
                        if c & 1 == 0 { lo.x } else { hi.x },
                        if c & 2 == 0 { lo.y } else { hi.y },
                        if c & 4 == 0 { lo.z } else { hi.z },
                    )
                });
                m.off = m.off.max(b.off);
            }
            None if self.boxes.len() < MAX_CHANGED_BOXES => self.boxes.push(b),
            None => self.everything(),
        }
    }

    fn everything(&mut self) {
        self.all = true;
        self.boxes = Vec::new();
    }

    fn absorb(&mut self, from: Self) {
        if from.all {
            self.everything();
        }
        for b in from.boxes {
            self.push(b);
        }
    }
}

/// What was reported since the last plan took it.
#[derive(Default)]
pub(crate) struct Reported {
    /// Fillers that have come and hold nothing yet.
    pub joined: SunLayers,
    /// Layers whose last filler has gone. Taken before `joined`: a layer in
    /// both went and came back.
    pub left: SunLayers,
    /// By [`SunLayer`].
    pub layers: [LayerChanges; 2],
}

/// Where any host reports what changed under the sun's pages, from any
/// thread. A clone reports to the same place; the page manager takes what
/// gathered into each frame's planning job.
#[derive(Clone, Default)]
pub struct SunPageReports(Arc<Mutex<Reported>>);

impl SunPageReports {
    fn reported(&self) -> std::sync::MutexGuard<'_, Reported> {
        self.0.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// A filler of `layer` has come, holding nothing: every page is to be
    /// filled with its casters.
    pub fn add_filler(&self, layer: SunLayer) {
        let mut r = self.reported();
        r.joined = r.joined.with(SunLayers::only(layer));
    }

    /// The last filler of `layer` has gone: no page is to be filled with its
    /// casters.
    pub(crate) fn remove_filler(&self, layer: SunLayer) {
        let mut r = self.reported();
        r.left = r.left.with(SunLayers::only(layer));
        r.joined = r.joined.without(SunLayers::only(layer));
    }

    /// Drops what waits to be said of who fills `layer`.
    pub(crate) fn forget(&self, layer: SunLayer) {
        let mut r = self.reported();
        r.left = r.left.without(SunLayers::only(layer));
        r.joined = r.joined.without(SunLayers::only(layer));
    }

    /// Casters of `layer` changed: they were inside the box `old` and are
    /// inside `new` (none: they were not there, or are gone). The corners are
    /// in the frame of the body `volume`, or the world's where there is none.
    pub fn changed(
        &self,
        layer: SunLayer,
        volume: Option<u16>,
        old: Option<[DVec3; 8]>,
        new: Option<[DVec3; 8]>,
    ) {
        let mut r = self.reported();
        let changes = &mut r.layers[layer as usize];
        // Both boxes on their own: what lies between a jump did not change.
        for corners in [old, new.filter(|&n| Some(n) != old)].into_iter().flatten() {
            changes.push(ChangedBox {
                volume,
                corners,
                off: f64::INFINITY,
            });
        }
    }

    /// Moves what was reported into `into`, within the same bounds.
    pub(crate) fn take_into(&self, into: &mut Reported) {
        let taken = std::mem::take(&mut *self.reported());
        into.left = into.left.with(taken.left);
        into.joined = into.joined.without(taken.left).with(taken.joined);
        for (to, from) in into.layers.iter_mut().zip(taken.layers) {
            to.absorb(from);
        }
    }
}
