//! The pages of the sun's paged shadow map ([`crate::sun_occlusion`]): which
//! pages of the virtual clipmap are resident, which to draw next and where
//! each sits in the atlas, as another engine's virtual shadow maps keep a
//! directional light's pages, planned on the CPU from the pages the frame's
//! pixels asked for (read back a frame or two later; meanwhile a reader
//! takes the nearest coarser level resident). Kind-agnostic: the page
//! manager ([`crate::SunPageManager`]) runs this planner; a host that holds
//! the pages ([`crate::SunPages`]) gives it what changed and fills the pages of each [`Window`] it
//! plans, by tracing or by drawing casters into them.
//!
//! Where terrain and mesh casters share the pages, each fills a layer of its
//! own ([`crate::SunLayer`]): a page is stale a layer at a time, and a
//! [`Window`] says which layers of each page to fill.
//!
//! An epoch is the sun the pages were drawn for: their grid's axes (right
//! and down across the sun, forward from it) and anchor (texels counted from
//! it, so pages stay put as the eye moves and never re-snap). It is fixed in
//! the frame of the body ([`Placed`], a "volume") the eye was nearest when it
//! started ([`EpochGrid`]), else in the world: a planet that moves or spins
//! carries its pages along, and its spin is to them a turning sun. When the
//! sun has turned [`TURN`] from the current epoch's, or another body is
//! nearest, a new epoch starts and asks for its own pages; readers take the
//! last epoch's until the new one has every page asked for, then the last is
//! dropped. Under a steadily turning sun the new epoch is drawn for a sun
//! `LEAD` of that turn ahead, and so lasts until the sun is the turn past
//! it. A page's texels are kept until what is under them changes
//! ([`ChangedBox`]es; the other bodies that moved past the epoch's, where
//! they were and are; projected along the sun: drawn again at once), what
//! they were drawn from refines (drawn again in the background once the world
//! settles: a still view's breathing cut never churns), or nothing asks for
//! it and its physical page is needed.

use crate::sun_page_layers::Reported;
use crate::{
    sun_occlusion_entry, sun_occlusion_entry_physical, sun_occlusion_table_index,
    SunOcclusionEpoch, SunOcclusionFrame, SunOcclusionLevel, SUN_OCCLUSION_ATLAS_PAGES,
    SUN_OCCLUSION_CHANGED, SUN_OCCLUSION_LEVELS, SUN_OCCLUSION_PAGE, SUN_OCCLUSION_PHYSICAL,
    SUN_OCCLUSION_TABLE_WORDS, SUN_OCCLUSION_WINDOW,
};
use crate::{DepthRange, SunDraw, SunLayer, SunLayers, SunPageReports, MESH_FINEST_TEXEL};
use glam::{DQuat, DVec3};
use rustc_hash::{FxHashMap, FxHashSet};

/// Where a body that carries or casts into pages is: a rigid placement.
#[derive(Clone, Copy, PartialEq, Debug)]
pub struct PagePose {
    pub position: DVec3,
    pub rotation: DQuat,
}

impl PagePose {
    /// The world's frame itself.
    pub const IDENTITY: Self = Self {
        position: DVec3::ZERO,
        rotation: DQuat::IDENTITY,
    };

    pub fn new(position: DVec3, rotation: DQuat) -> Self {
        Self {
            position,
            rotation: rotation.normalize(),
        }
    }

    pub fn to_local(&self, world: DVec3) -> DVec3 {
        self.rotation.inverse() * (world - self.position)
    }

    pub fn to_world(&self, local: DVec3) -> DVec3 {
        self.position + self.rotation * local
    }

    pub fn dir_to_local(&self, world: DVec3) -> DVec3 {
        self.rotation.inverse() * world
    }

    pub fn dir_to_world(&self, local: DVec3) -> DVec3 {
        self.rotation * local
    }
}

pub const LEVELS: usize = SUN_OCCLUSION_LEVELS;
const PAGE: i32 = SUN_OCCLUSION_PAGE as i32;
const PAGE_SHIFT: u32 = SUN_OCCLUSION_PAGE.trailing_zeros();
const WINDOW: i32 = SUN_OCCLUSION_WINDOW as i32;
/// Pages traced a frame at most: 48 of 64^2 texels in one view, fewer rays
/// than the one 512^2 level a frame the clipmap cost before it was paged
/// (pixels whose pages are not there yet read a coarser level meanwhile).
pub const TRACE_PAGES: usize = 48;
/// A trace view's side in pages (views are blocks of these: `view_block`).
pub const VIEW_PAGES: i32 = 8;
const VIEW_SHIFT: u32 = VIEW_PAGES.trailing_zeros();
/// Trace views a frame at most (each culls the drawn chunks and seeds its
/// rays: the per-view cost), and of those, views of background work (pages
/// next to fresh requests, pages of a coarser cut). Multiple foreground
/// views let distinct clipmap levels stream concurrently within the fixed
/// [`TRACE_PAGES`] budget during planet descent.
pub const MAX_VIEWS: usize = 4;
const BACKGROUND_VIEWS: usize = 1;
/// Frames a page stays asked for after the last request naming it.
const ASKED_FRAMES: u64 = 30;
/// Frames since a page was last asked for before its physical page may go
/// to another.
const KEEP_FRAMES: u64 = 8;
/// The sun's turn (rad) that starts a new epoch once the last is done
/// (shadows that much off their direction, as a level of the old clipmap
/// was let lag), by default: the host's `sun_turn_mrad` sets it. Every
/// epoch traces its pages again, so a slowly turning sun costs about in
/// inverse proportion to it.
pub const TURN: f64 = 0.002;
/// The most the host may set it to: inside the Sun's disc (4.7 mrad), so an
/// epoch's pages still answer the sun's rays.
pub const MAX_TURN: f64 = 0.0045;
const JUMP: f64 = 0.05;
/// How far ahead of a steadily turning sun a new epoch is traced, as a part
/// of the turn that starts one: the sun comes up to the epoch's and passes
/// it, so an epoch lasts 1.9 turns rather than one for the same most error.
/// Under 1: the new epoch must not itself be past the turn.
const LEAD: f64 = 0.9;
/// Moves of the sun in one direction before an epoch leads it.
const STEADY_MOVES: u32 = 8;
/// The sun's move (rad) under which it is noise in its direction (moves
/// add up until they are past it: the slowest day still counts).
const LEAST_MOVE: f64 = 1e-6;
/// How far another volume may move past an epoch's before the pages under it
/// are traced again (finest texels): under one, no page shows it.
const STILL: f64 = 0.5;
/// Texels of a page the ground may lie off what the page was traced through
/// before rays walk rather than read it: a few are within a read's bias, and
/// a page traced through a forest's far canopy, or a cut several levels
/// coarser, holds the trees and slopes drawn since in its shade (dark patches
/// with a page's straight edges, in a flight, until the view rested).
const OFF_TEXELS: f64 = 8.0;
/// Pages the longer side of what changed spans where it is marked, at most
/// ([`SunPages::invalidate`]): the finer pages are found by those marks, up
/// to a page of that level past it.
const MARK_PAGES: f64 = 4.0;
/// Frames a new epoch may take to replace the last before it is dropped
/// anyway (pages the atlas cannot hold never complete it).
const HANDOVER_FRAMES: u64 = 120;
/// Dynamic VSM resolution LOD bias thresholds (fraction of the physical page
/// atlas): raise `lod_bias` only after [`BIAS_RAISE_HOLD_FRAMES`] consecutive
/// plans where recent demand (last [`RECENT_DEMAND_FRAMES`] heard frames, not
/// the 30-frame LRU retention window) exceeds [`ATLAS_HIGH_PAGES`] or hits
/// `out_of_pages`; relax one level after [`BIAS_HOLD_FRAMES`] calm plans below
/// [`ATLAS_LOW_PAGES`] so transient camera sweeps and orbit-to-ground descent
/// never ratchet `lod_bias` up or pin it high.
const ATLAS_HIGH_PAGES: usize = (SUN_OCCLUSION_PHYSICAL as usize * 3) / 4;
const ATLAS_LOW_PAGES: usize = (SUN_OCCLUSION_PHYSICAL as usize * 3) / 8;
const RECENT_DEMAND_FRAMES: u64 = 2;
const BIAS_RAISE_HOLD_FRAMES: u32 = 5;
const BIAS_HOLD_FRAMES: u32 = 16;

/// Why a resident page is traced again: the cut it was traced through has
/// refined since (in the background, once the world has settled), so far that
/// rays walk rather than read it ([`OFF_TEXELS`]: a view a frame, after
/// the pages missing), or the terrain under it changed (at once).
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Debug)]
enum Stale {
    No,
    Coarse,
    Off,
    Changed,
}

/// A page of a level: its coordinates in the level's pages from the
/// epoch's anchor.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct PageKey {
    pub level: u8,
    pub page: [i32; 2],
}

/// The trace view's block `page` lies in, its first page [`view_origin`]. A
/// block is centred on the anchor, where the eye is when an epoch starts: with
/// an edge through it, the pages round the eye of every level (kept whether
/// asked or not, and most of what the pixels ask) fell in four blocks, a new
/// epoch's in up to four views a level.
fn view_block(page: [i32; 2]) -> [i32; 2] {
    page.map(|p| (p + VIEW_PAGES / 2) >> VIEW_SHIFT)
}

fn view_origin(block: [i32; 2]) -> [i32; 2] {
    block.map(|b| (b << VIEW_SHIFT) - VIEW_PAGES / 2)
}

/// A volume as the planner sees it in a frame: its index, where it is, and
/// the radius of the ball it lies in (none: it has no end).
#[derive(Clone, Copy, PartialEq, Debug)]
pub struct Placed {
    pub volume: u16,
    pub transform: PagePose,
    pub radius: Option<f64>,
}

/// Something that changed, or is drawn finer: the corners of what holds it,
/// in its body's own frame, or in the world's where it has no body (a moving
/// mesh caster). (No box along its axes: a patch of a planet lies askew to
/// them, and its box would shade many times its area.)
#[derive(Clone, Copy, Debug)]
pub struct ChangedBox {
    pub volume: Option<u16>,
    pub corners: [DVec3; 8],
    /// How far what is drawn there now may lie from what was (m).
    pub off: f64,
}

/// The axes of an epoch's pages: the sun they were traced for (`sun`,
/// toward it), right, down and forward from it, and the anchor.
#[derive(Clone, Copy, Debug)]
struct Axes {
    sun: DVec3,
    axes: [DVec3; 3],
    anchor: DVec3,
}

/// An epoch's grid: the volume it is fixed to and its axes in that volume's
/// frame (`local`), those axes in the world where the volume is now
/// ([`Self::place`]: `sun`, `axes`, `anchor`), and its table slot. What the
/// render thread needs of an epoch to trace and read its pages (a copy
/// comes with each [`Planned`]).
#[derive(Clone, Copy, Debug)]
pub struct EpochGrid {
    pub id: u64,
    pub volume: u16,
    local: Axes,
    pub sun: DVec3,
    pub axes: [DVec3; 3],
    pub anchor: DVec3,
    /// The volume's centre in the world: depths along the sun count from it
    /// ([`Self::depth`]), so a page's near plane goes where its volume goes.
    centre: DVec3,
    pub slot: usize,
    /// Whether it began fixed to no body, and so stays in the world's frame
    /// whatever bodies come later.
    world: bool,
}

impl EpochGrid {
    /// The grid where its volume is placed by `t`.
    pub fn place(&mut self, t: &PagePose) {
        self.sun = t.dir_to_world(self.local.sun);
        self.axes = self.local.axes.map(|a| t.dir_to_world(a));
        self.anchor = t.to_world(self.local.anchor);
        self.centre = t.position;
    }

    /// World point `p`'s distance toward the sun from the volume's centre.
    pub fn depth(&self, p: DVec3) -> f64 {
        (p - self.centre).dot(self.sun)
    }

    /// World `p` along right and down from the anchor (m).
    pub fn across(&self, p: DVec3) -> [f64; 2] {
        let d = p - self.anchor;
        [d.dot(self.axes[0]), d.dot(self.axes[1])]
    }

    /// The point of the plane through the anchor across the sun at `at`
    /// (m along right and down).
    pub fn point(&self, at: [f64; 2]) -> DVec3 {
        self.anchor + self.axes[0] * at[0] + self.axes[1] * at[1]
    }

    /// `p`'s texel in a level of texels `texel` m wide: whole, fraction.
    fn texel_of(&self, p: DVec3, texel: f64) -> ([i64; 2], [f64; 2]) {
        let c = self.across(p).map(|c| c / texel);
        let whole = c.map(f64::floor);
        (
            [whole[0] as i64, whole[1] as i64],
            [c[0] - whole[0], c[1] - whole[1]],
        )
    }
}

/// How the sun has been moving as the pages see it (in the frame of their
/// volume: a planet's spin is to it a turning sun): where it was at its last
/// move, which way that went, and how many moves in a row went that way, each
/// small against the turn that starts an epoch. A sun set by hand, a jump, or
/// another volume's frame starts over.
#[derive(Clone, Copy, Default)]
struct SunMotion {
    sun: DVec3,
    heading: DVec3,
    steady: u32,
}

impl SunMotion {
    fn see(&mut self, sun: DVec3, turn: f64) {
        let step = sun - self.sun;
        let length = step.length();
        if length < LEAST_MOVE {
            return;
        }
        let heading = step / length;
        self.steady = if length <= turn * 0.25 && heading.dot(self.heading) > 0.9 {
            self.steady.saturating_add(1)
        } else {
            0
        };
        (self.sun, self.heading) = (sun, heading);
    }

    /// The sun to trace an epoch for, the pages' sun having turned from
    /// `from` past `turn` to `sun`: ahead by [`LEAD`] of the turn while it
    /// has moved steadily that way, else where it is.
    fn lead(&self, from: DVec3, sun: DVec3, turn: f64) -> DVec3 {
        let along = (self.heading - sun * self.heading.dot(sun)).normalize_or_zero();
        if self.steady < STEADY_MOVES || along.dot((sun - from).normalize_or_zero()) < 0.9 {
            return sun;
        }
        let (s, c) = (turn * LEAD).sin_cos();
        sun * c + along * s
    }
}

/// An epoch: its grid ([`EpochGrid`]), its resident pages and the pages
/// asked for (the last frame each was asked in).
struct Epoch {
    grid: EpochGrid,
    created: u64,
    resident: FxHashMap<PageKey, u16>,
    asked: FxHashMap<PageKey, u64>,
    /// Pages asked for that may want tracing (missing, or stale), kept as
    /// they change: a plan looks at these, not at every page asked.
    todo: FxHashSet<PageKey>,
    /// Pages asked for the first time since the last plan (their
    /// neighbours are prefetched: the view moving onto them).
    newly: Vec<PageKey>,
    /// The first and the latest frame whose requests were read for it.
    heard: Option<(u64, u64)>,
    /// The other volumes as the pages know them, placed from the epoch's
    /// ([`Self::place`]).
    others: Vec<Placed>,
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

impl Epoch {
    /// An epoch fixed to `volumes`' `volume` (the world where it has none
    /// such), for the sun toward `sun` (world), anchored at `anchor`
    /// (world).
    fn new(
        id: u64,
        volume: u16,
        volumes: &[Placed],
        sun: DVec3,
        anchor: DVec3,
        slot: usize,
        frame: u64,
    ) -> Self {
        let own = volumes.iter().find(|v| v.volume == volume);
        let world = own.is_none();
        let t = own.map_or(PagePose::IDENTITY, |v| v.transform);
        let (sun, anchor) = (t.dir_to_local(sun), t.to_local(anchor));
        let forward = -sun;
        let hint = if forward.y.abs() < 0.9 {
            DVec3::Y
        } else {
            DVec3::X
        };
        let right = forward.cross(hint).normalize();
        let up = right.cross(forward);
        let local = Axes {
            sun,
            axes: [right, -up, forward],
            anchor,
        };
        let mut grid = EpochGrid {
            id,
            volume,
            local,
            sun,
            axes: local.axes,
            anchor,
            centre: DVec3::ZERO,
            slot,
            world,
        };
        grid.place(&t);
        Self {
            grid,
            others: volumes
                .iter()
                .filter(|v| v.volume != volume)
                .map(|v| Placed {
                    transform: relative(&t, &v.transform),
                    ..*v
                })
                .collect(),
            created: frame,
            resident: FxHashMap::default(),
            asked: FxHashMap::default(),
            todo: FxHashSet::default(),
            newly: Vec::new(),
            heard: None,
        }
    }

    /// The epoch where its volume is now among `volumes`, and the discs
    /// across the sun (centre and radius, m from the anchor; no radius:
    /// everywhere) the other volumes cast on that moved past it by more
    /// than `still` m, came or went since: where they were and are. The
    /// pages under them show terrain that is not there.
    fn place(&mut self, volumes: &[Placed], still: f64) -> Vec<([f64; 2], Option<f64>)> {
        let mut discs = Vec::new();
        // Its own volume gone: it stays where it was until the next epoch
        // takes over.
        let id = self.grid.volume;
        let world = self.grid.world;
        let own = if world {
            Some(PagePose::IDENTITY)
        } else {
            volumes.iter().find(|v| v.volume == id).map(|v| v.transform)
        };
        let mut disc = |local: &Axes, v: &Placed| {
            let d = v.transform.position - local.anchor;
            discs.push(([d.dot(local.axes[0]), d.dot(local.axes[1])], v.radius));
        };
        let Some(own) = own else {
            disc(
                &self.grid.local,
                &Placed {
                    volume: self.grid.volume,
                    transform: PagePose::IDENTITY,
                    radius: None,
                },
            );
            return discs;
        };
        self.grid.place(&own);
        let local = self.grid.local;
        self.others.retain(|old| {
            let here = volumes.iter().any(|v| v.volume == old.volume);
            if !here {
                disc(&local, old);
            }
            here
        });
        for v in volumes.iter().filter(|v| world || v.volume != id) {
            let now = Placed {
                transform: relative(&own, &v.transform),
                ..*v
            };
            match self.others.iter_mut().find(|o| o.volume == v.volume) {
                // Small moves add up: the pages know it where it was.
                Some(old)
                    if old.radius == now.radius
                        && travel(&old.transform, &now.transform, now.radius) <= still => {}
                Some(old) => {
                    disc(&local, old);
                    disc(&local, &now);
                    *old = now;
                }
                None => {
                    disc(&local, &now);
                    self.others.push(now);
                }
            }
        }
        discs
    }

    /// Whether every page asked for is resident and its terrain unchanged.
    fn complete(&self, physical: &[Physical]) -> bool {
        self.heard.is_some()
            && self.todo.iter().all(|k| {
                !self.asked.contains_key(k)
                    || self
                        .resident
                        .get(k)
                        .is_some_and(|&p| physical[p as usize].stale != Stale::Changed)
            })
    }
}

impl std::ops::Deref for Epoch {
    type Target = EpochGrid;

    fn deref(&self) -> &EpochGrid {
        &self.grid
    }
}

/// A physical page: the epoch and page it holds, the last frame it was
/// asked for, and whether each layer of it is filled again ([`Stale`]).
/// (Its near plane is the render thread's: [`SunPlanner::draws`].)
#[derive(Clone, Copy)]
struct Physical {
    owner: Option<(u64, PageKey)>,
    used: u64,
    /// The terrain's layer.
    stale: Stale,
    /// The mesh casters' layer.
    meshes: Stale,
}

impl Physical {
    fn layer(&mut self, layer: SunLayer) -> &mut Stale {
        match layer {
            SunLayer::Terrain => &mut self.stale,
            SunLayer::Meshes => &mut self.meshes,
        }
    }

    /// The most any layer wants.
    fn worst(&self) -> Stale {
        self.stale.max(self.meshes)
    }

    /// The layers to fill when the page is traced again: those stale, but a
    /// cut that only refined waits for the world to settle even where
    /// another layer cannot (a moved mesh traces no terrain).
    fn due(&self, settled: bool) -> SunLayers {
        let layers = |above: Stale| {
            [
                (SunLayer::Terrain, self.stale),
                (SunLayer::Meshes, self.meshes),
            ]
            .into_iter()
            .filter(|&(_, s)| s > above)
            .fold(SunLayers::NONE, |all, (l, _)| all.with(SunLayers::only(l)))
        };
        let urgent = layers(Stale::Coarse);
        if settled || urgent.is_empty() {
            layers(Stale::No)
        } else {
            urgent
        }
    }
}

/// A trace view of the current epoch: a level, its top-left page (a block
/// of [`VIEW_PAGES`] pages, `view_block`), and the pages to trace in it
/// with the physical pages they go to and the layers of each to fill.
pub struct Window {
    pub level: u8,
    pub origin: [i32; 2],
    pub pages: Vec<(PageKey, u16)>,
    /// By page, as `pages`: a filler leaves a page without its layer as it
    /// is.
    pub fill: Vec<SunLayers>,
}

impl Window {
    /// The layers any page of it wants.
    pub fn layers(&self) -> SunLayers {
        self.fill
            .iter()
            .fold(SunLayers::NONE, |all, &l| all.with(l))
    }

    /// The pages whose `layer` is to be filled.
    pub fn pages_for(&self, layer: SunLayer) -> impl Iterator<Item = (PageKey, u16)> + '_ {
        self.pages
            .iter()
            .zip(&self.fill)
            .filter(move |(_, fill)| fill.contains(layer))
            .map(|(&page, _)| page)
    }
}

/// Pages asked for in a frame, as the shadow pass marked them: the epoch
/// and the eye's page in each level (the window's centre) that frame.
#[derive(Clone, Copy)]
pub struct Asking {
    pub epoch: u64,
    pub frame: u64,
    pub eye_pages: [[i32; 2]; LEVELS],
}

/// What the planner did this frame (diagnostics).
#[derive(Clone, Copy, Debug, Default)]
pub struct SunPageStats {
    pub resident: usize,
    pub asked: usize,
    /// Pages asked for and missing, whose terrain changed, traced through a
    /// coarser cut (counted once the world settled), next to fresh
    /// requests.
    pub missing: usize,
    pub stale: usize,
    pub coarse: usize,
    pub prefetch: usize,
    pub traced: usize,
    /// Pages asked for (missing, stale or coarse) that the plan leaves to
    /// later frames. What it traces is done in the frame that takes it,
    /// before that frame draws: a page that one of a still view's random sun
    /// rays asks for, once in many frames, leaves nothing to wait for.
    pub left: usize,
    pub views: usize,
    pub epochs: usize,
    pub out_of_pages: bool,
    /// Render-thread CPU time of the frame's sun occlusion (ms), and by
    /// part: the update's occluder boxes, the requests' readback, handing
    /// the inputs over and taking the plan (never waiting for it), the
    /// views' recording, uploads; and the planner's own time on its thread
    /// for the last plan taken (requests, invalidation, planning: off the
    /// frame).
    pub cpu_ms: f64,
    pub cpu_parts: [f64; 5],
    pub planner_ms: f64,
}

struct SunPages {
    /// The finest texel (m).
    pub finest: f64,
    /// The current epoch, then the last one (until replaced).
    pub epochs: Vec<Epoch>,
    physical: Vec<Physical>,
    /// The page tables as uploaded (`sun_occlusion_table_index`), and the
    /// rows changed since the last upload.
    pub table: Vec<u32>,
    pub dirty_rows: FxHashSet<usize>,
    next_epoch: u64,
    /// The sun's turn (rad) that starts a new epoch ([`TURN`]).
    turn: f64,
    /// The volumes as last placed ([`Self::place`]).
    volumes: Vec<Placed>,
    /// How the sun has been moving, for the next epoch to lead it.
    motion: SunMotion,
    /// The layers pages hold: who fills them.
    layers: SunLayers,
    /// Dynamic minimum clipmap level (VSM resolution LOD bias) keeping the
    /// active page working set strictly below [`SUN_OCCLUSION_PHYSICAL`].
    pub lod_bias: u8,
    bias_pressure_frames: u32,
    bias_calm_frames: u32,
    pub stats: SunPageStats,
}

impl SunPages {
    /// Pages for a world whose finest voxel is `voxel` m: the finest texel a
    /// power of two near half of it.
    pub fn new(voxel: f64) -> Self {
        Self {
            finest: (voxel * 0.5).log2().floor().exp2(),
            epochs: Vec::new(),
            physical: vec![
                Physical {
                    owner: None,
                    used: 0,
                    stale: Stale::No,
                    meshes: Stale::No,
                };
                SUN_OCCLUSION_PHYSICAL as usize
            ],
            table: vec![0; SUN_OCCLUSION_TABLE_WORDS as usize],
            dirty_rows: FxHashSet::default(),
            next_epoch: 0,
            turn: TURN,
            volumes: Vec::new(),
            motion: SunMotion::default(),
            layers: SunLayers::only(SunLayer::Terrain),
            lod_bias: 0,
            bias_pressure_frames: 0,
            bias_calm_frames: 0,
            stats: SunPageStats::default(),
        }
    }

    /// The current epoch.
    pub fn current(&self) -> Option<&Epoch> {
        self.epochs.first()
    }

    /// The eye's page in each level of the current epoch.
    #[cfg(test)]
    fn eye_pages(&self, eye: DVec3) -> [[i32; 2]; LEVELS] {
        eye_pages(self.finest, self.current().map(|e| &e.grid), eye)
    }

    /// The table's rows changed since the last call, as runs of rows: the
    /// first word of each and its words.
    pub fn take_rows(&mut self) -> Vec<(usize, Vec<u32>)> {
        let mut rows: Vec<usize> = self.dirty_rows.drain().collect();
        rows.sort_unstable();
        let row = SUN_OCCLUSION_WINDOW as usize;
        let mut runs = Vec::new();
        let mut i = 0;
        while i < rows.len() {
            let mut j = i + 1;
            while j < rows.len() && rows[j] == rows[j - 1] + 1 {
                j += 1;
            }
            let (from, to) = (rows[i] * row, (rows[j - 1] + 1) * row);
            runs.push((from, self.table[from..to].to_vec()));
            i = j;
        }
        runs
    }

    /// Takes over from a planner that stopped: epoch ids go on from
    /// `next_epoch` (requests still on their way back name the old ones), and
    /// the first upload is the whole table (the GPU's still holds the old
    /// entries, whose physical pages are given out again).
    fn take_over(&mut self, next_epoch: u64) {
        self.next_epoch = next_epoch;
        self.dirty_rows = (0..self.table.len() / SUN_OCCLUSION_WINDOW as usize).collect();
    }

    /// The volumes placed as in `volumes`: each epoch goes where its own is
    /// ([`Epoch::place`]), and the pages under a volume that moved past it
    /// are traced again.
    pub fn place(&mut self, volumes: &[Placed]) {
        self.volumes.clear();
        self.volumes.extend_from_slice(volumes);
        let still = self.finest * STILL;
        for e in &mut self.epochs {
            let discs = e.place(volumes, still);
            if discs.is_empty() {
                continue;
            }
            for (key, &p) in &e.resident {
                let m = self.finest * f64::from(key.level).exp2() * f64::from(PAGE);
                // The page's point nearest the disc's centre lies in it.
                let under = |(c, radius): &([f64; 2], Option<f64>)| {
                    radius.is_none_or(|radius| {
                        let d: [f64; 2] = std::array::from_fn(|i| {
                            let lo = f64::from(key.page[i]) * m;
                            c[i] - c[i].clamp(lo, lo + m)
                        });
                        d[0] * d[0] + d[1] * d[1] <= radius * radius
                    })
                };
                if discs.iter().any(under) {
                    for layer in self.layers.iter() {
                        *self.physical[p as usize].layer(layer) = Stale::Changed;
                    }
                    if e.asked.contains_key(key) {
                        e.todo.insert(*key);
                    }
                }
            }
        }
    }

    /// The frame's epochs for the sun toward `sun` and the eye at `eye`
    /// (world), nearest volume `primary`: a new one when the sun turned past
    /// [`TURN`] or another volume is nearest (and the last is done), when
    /// it turned past [`JUMP`], or the eye left the anchor's texel
    /// range (for the turn alone, ahead of a steady sun: `SunMotion::lead`);
    /// the last dropped once the current has every page asked for.
    /// Then the pages kept around the eye asked for.
    pub fn begin(&mut self, frame: u64, eye: DVec3, sun: DVec3, primary: u16) {
        let sun = sun.normalize();
        let primary_at = self
            .volumes
            .iter()
            .find(|v| v.volume == primary)
            .map_or(PagePose::IDENTITY, |v| v.transform);
        let local = primary_at.dir_to_local(sun);
        self.motion.see(local, self.turn);
        // The sun a new epoch is traced for.
        let mut traced_for = sun;
        let reach = self.finest * f64::from(1u32 << 30);
        let state = self.current().map(|c| {
            (
                c.sun.dot(sun).clamp(-1.0, 1.0).acos(),
                (eye - c.anchor).length() > reach,
            )
        });
        let start = match state {
            None => true,
            Some((turn, far)) => {
                if turn > JUMP || far {
                    self.drop_last();
                    true
                } else {
                    let c = &self.epochs[0];
                    if turn > self.turn && c.volume == primary {
                        // Both in the frame the sun's moves are seen in (an
                        // epoch of no body keeps the world's).
                        let from = primary_at.dir_to_local(c.sun);
                        let led = self.motion.lead(from, local, self.turn);
                        traced_for = primary_at.dir_to_world(led);
                    }
                    (turn > self.turn || c.volume != primary) && self.epochs.len() == 1
                }
            }
        };
        if self.epochs.len() == 2
            && (self.epochs[0].complete(&self.physical)
                || frame > self.epochs[0].created + HANDOVER_FRAMES)
        {
            self.drop_last();
        }
        if start {
            let slot = self.epochs.first().map_or(0, |c| 1 - c.slot);
            let id = self.next_epoch;
            self.next_epoch += 1;
            let epoch = Epoch::new(id, primary, &self.volumes, traced_for, eye, slot, frame);
            self.epochs.insert(0, epoch);
        }
        // Every level keeps the 2x2 pages nearest the eye resident whether
        // asked or not (80 pages): what readers without requests (GI hits,
        // fog) find around the eye at their own footprint.
        let finest = self.finest;
        let min_level = usize::from(self.lod_bias);
        let e = &mut self.epochs[0];
        for level in min_level..LEVELS {
            let texel = finest * (level as f64).exp2();
            let (t, _) = e.texel_of(eye, texel);
            let page = t.map(|t| (t >> PAGE_SHIFT) as i32);
            // Toward the eye's side of its page (kept inside a view block,
            // the pages a reader near the eye needs went missing at block
            // edges: GI and fog found no level there).
            let side = t.map(|t| {
                if (t & (PAGE as i64 - 1)) < PAGE as i64 / 2 {
                    -1
                } else {
                    1
                }
            });
            for (dx, dy) in [(0, 0), (side[0], 0), (0, side[1]), (side[0], side[1])] {
                let key = PageKey {
                    level: level as u8,
                    page: [page[0] + dx, page[1] + dy],
                };
                if e.asked.insert(key, frame).is_none() {
                    e.todo.insert(key);
                }
                if let Some(&p) = e.resident.get(&key) {
                    self.physical[p as usize].used = frame;
                }
            }
        }
    }

    /// Drops the last epoch: its pages freed, their table entries cleared.
    fn drop_last(&mut self) {
        if self.epochs.len() < 2 {
            return;
        }
        let last = self.epochs.pop().unwrap();
        for (key, &p) in &last.resident {
            self.clear_entry(last.slot, *key, p);
            self.physical[p as usize].owner = None;
        }
    }

    fn clear_entry(&mut self, slot: usize, key: PageKey, physical: u16) {
        let i = sun_occlusion_table_index(slot, key.level as usize, key.page);
        if sun_occlusion_entry_physical(self.table[i], key.page) == Some(u32::from(physical)) {
            self.table[i] = 0;
            self.dirty_rows.insert(i / SUN_OCCLUSION_WINDOW as usize);
        }
    }

    /// The pages a frame's shadow pass asked for (`asking`; `words`, its
    /// bits: a level's window after another, rows of the window).
    pub fn asked(&mut self, asking: &Asking, words: &[u32]) {
        let Some(e) = self.epochs.iter_mut().find(|e| e.id == asking.epoch) else {
            return;
        };
        let per_level = (WINDOW * WINDOW) as usize;
        let f = asking.frame;
        e.heard = Some(e.heard.map_or((f, f), |(a, b)| (a.min(f), b.max(f))));
        for (w, &word) in words.iter().enumerate() {
            let mut bits = word;
            while bits != 0 {
                let b = bits.trailing_zeros() as usize;
                bits &= bits - 1;
                let index = w * 32 + b;
                let level = index / per_level;
                if level < usize::from(self.lod_bias) || level >= LEVELS {
                    continue;
                }
                let at = index % per_level;
                let eye = asking.eye_pages[level];
                let key = PageKey {
                    level: level as u8,
                    page: [
                        eye[0] + (at as i32 % WINDOW) - WINDOW / 2,
                        eye[1] + (at as i32 / WINDOW) - WINDOW / 2,
                    ],
                };
                match e.asked.entry(key) {
                    std::collections::hash_map::Entry::Occupied(mut f) => {
                        let f = f.get_mut();
                        *f = (*f).max(asking.frame);
                    }
                    std::collections::hash_map::Entry::Vacant(v) => {
                        v.insert(asking.frame);
                        e.newly.push(key);
                        e.todo.insert(key);
                    }
                }
                if let Some(&p) = e.resident.get(&key) {
                    let used = &mut self.physical[p as usize].used;
                    *used = (*used).max(asking.frame);
                }
            }
        }
    }

    /// Pages whose rays cross any of `boxes` traced again: before
    /// others where the terrain changed in them, in the background where
    /// the cut refined (`why`). Each box marks the pages over it
    /// in the levels where it is at most [`MARK_PAGES`] long and every coarser
    /// one; a finer page is stale when one of its ancestors is marked (the
    /// region marked is at most a page larger than the box at that level).
    /// Hash lookups only: a settle's thousands of boxes a frame against
    /// thousands of pages stay well under a millisecond. Those whose ground
    /// lies more than [`OFF_TEXELS`] off what they hold say so in the table
    /// until they are ([`SUN_OCCLUSION_CHANGED`]), for rays to walk there
    /// meanwhile.
    pub fn invalidate(&mut self, boxes: &[ChangedBox], why: Stale) {
        self.invalidate_layer(SunLayer::Terrain, boxes, why);
    }

    /// [`Self::invalidate`] of the pages' `layer` alone. Only the terrain's
    /// layer says so in the table: rays walk the terrain, not meshes.
    fn invalidate_layer(&mut self, layer: SunLayer, boxes: &[ChangedBox], why: Stale) {
        if boxes.is_empty() || !self.layers.contains(layer) {
            return;
        }
        let widest = MARK_PAGES * texel(self.finest, LEVELS - 1) * f64::from(PAGE);
        // Boxes that cannot be marked: a mesh's in a body not placed (the
        // terrain's went with its pages), or past the coarsest marks.
        let lost = |b: &ChangedBox| {
            let unplaced = b
                .volume
                .is_some_and(|id| !self.volumes.iter().any(|v| v.volume == id));
            unplaced
                || b.corners
                    .iter()
                    .any(|&c| (c - b.corners[0]).length() > widest)
        };
        if layer == SunLayer::Meshes && boxes.iter().any(lost) {
            self.invalidate_all(layer);
            return;
        }
        let finest = self.finest;
        let page_m = |level: usize| finest * (level as f64).exp2() * f64::from(PAGE);
        for e in &mut self.epochs {
            if e.resident.is_empty() {
                continue;
            }
            // Only levels holding pages are marked.
            let mut held = [false; LEVELS];
            for k in e.resident.keys() {
                held[usize::from(k.level)] = true;
            }
            // How far off the ground is there, at most.
            let mut marked: FxHashMap<PageKey, f64> = FxHashMap::default();
            // The levels some box's marks start at.
            let mut starts = 0u32;
            for b in boxes {
                let pose = match b.volume {
                    None => PagePose::IDENTITY,
                    // A volume gone since took its pages with it (`place`).
                    Some(id) => match self.volumes.iter().find(|v| v.volume == id) {
                        Some(v) => v.transform,
                        None => continue,
                    },
                };
                // The box's extent across the sun (m from the anchor).
                let mut r = [
                    f64::INFINITY,
                    f64::INFINITY,
                    f64::NEG_INFINITY,
                    f64::NEG_INFINITY,
                ];
                for c in b.corners {
                    let a = e.across(pose.to_world(c));
                    r = [
                        r[0].min(a[0]),
                        r[1].min(a[1]),
                        r[2].max(a[0]),
                        r[3].max(a[1]),
                    ];
                }
                let span = (r[2] - r[0]).max(r[3] - r[1]).max(0.0);
                let first = (0..LEVELS)
                    .find(|&l| span <= MARK_PAGES * page_m(l))
                    .unwrap_or(LEVELS - 1);
                let Some(start) = (first..LEVELS).find(|&l| held[l]) else {
                    continue;
                };
                starts |= 1 << start;
                for level in (start..LEVELS).filter(|&l| held[l]) {
                    let m = page_m(level);
                    let (x0, y0) = ((r[0] / m).floor() as i32, (r[1] / m).floor() as i32);
                    let (x1, y1) = ((r[2] / m).floor() as i32, (r[3] / m).floor() as i32);
                    for y in y0..=y1.min(y0 + MARK_PAGES as i32) {
                        for x in x0..=x1.min(x0 + MARK_PAGES as i32) {
                            let key = PageKey {
                                level: level as u8,
                                page: [x, y],
                            };
                            let off = marked.entry(key).or_insert(b.off);
                            *off = off.max(b.off);
                        }
                    }
                }
            }
            if marked.is_empty() {
                continue;
            }
            // A box marks its first level and every coarser one: a page is
            // under it where the page itself is marked, or its ancestor at
            // a coarser level some box starts at.
            for (key, &p) in &e.resident {
                let k = usize::from(key.level);
                let off = std::iter::once(k)
                    .chain((k + 1..LEVELS).filter(|&l| starts >> l & 1 == 1))
                    .filter_map(|l| {
                        let up = (l - k) as u32;
                        marked.get(&PageKey {
                            level: l as u8,
                            page: key.page.map(|c| c >> up),
                        })
                    })
                    .copied()
                    .reduce(f64::max);
                if let Some(off) = off {
                    let stale = self.physical[p as usize].layer(layer);
                    let off = layer == SunLayer::Terrain && off > OFF_TEXELS * texel(finest, k);
                    let why = if off { why.max(Stale::Off) } else { why };
                    *stale = why.max(*stale);
                    if off {
                        let i = sun_occlusion_table_index(e.slot, k, key.page);
                        let held = sun_occlusion_entry_physical(self.table[i], key.page);
                        if held == Some(u32::from(p)) {
                            self.table[i] |= SUN_OCCLUSION_CHANGED;
                            self.dirty_rows.insert(i / SUN_OCCLUSION_WINDOW as usize);
                        }
                    }
                    if e.asked.contains_key(key) {
                        e.todo.insert(*key);
                    }
                }
            }
        }
    }

    /// Every resident page's `layer` filled again.
    fn invalidate_all(&mut self, layer: SunLayer) {
        for e in &mut self.epochs {
            for (key, &p) in &e.resident {
                *self.physical[p as usize].layer(layer) = Stale::Changed;
                if e.asked.contains_key(key) {
                    e.todo.insert(*key);
                }
            }
        }
    }

    /// Takes what hosts reported ([`SunPageReports`]), the volumes placed.
    fn take_reports(&mut self, reported: &Reported) {
        // A layer gone wants nothing filled: left stale, its pages would be
        // asked for again and again with no one to fill them.
        for layer in reported.left.iter() {
            self.layers = self.layers.without(SunLayers::only(layer));
            for p in &mut self.physical {
                *p.layer(layer) = Stale::No;
            }
        }
        for layer in reported.joined.iter() {
            self.layers = self.layers.with(SunLayers::only(layer));
            self.invalidate_all(layer);
        }
        for layer in SunLayer::ALL {
            let changes = &reported.layers[layer as usize];
            if changes.all && self.layers.contains(layer) {
                self.invalidate_all(layer);
            }
            self.invalidate_layer(layer, &changes.boxes, Stale::Changed);
        }
    }

    /// The pages to trace this frame, in views, with their physical pages
    /// (allocated, their table entries set): pages asked for and missing
    /// (coarse first: they back the finer ones' readers), pages whose
    /// terrain changed; then in the background ([`BACKGROUND_VIEWS`]) pages
    /// next to fresh requests (the view moving onto them) and, once the
    /// world has `settled`, pages of a coarser cut; at most
    /// [`TRACE_PAGES`] in [`MAX_VIEWS`] views. Physical pages come free, or
    /// from pages not asked for in [`KEEP_FRAMES`] (the last epoch's first,
    /// then the longest unused).
    pub fn plan(&mut self, frame: u64, settled: bool) -> Vec<Window> {
        let mut stats = SunPageStats {
            epochs: self.epochs.len(),
            ..Default::default()
        };
        let prev_out_of_pages = self.stats.out_of_pages;
        let Some(e) = self.epochs.first_mut() else {
            self.stats = stats;
            return Vec::new();
        };
        e.asked
            .retain(|k, f| *f + ASKED_FRAMES >= frame && k.level >= self.lod_bias);
        // Dynamic VSM resolution LOD bias driven strictly by recent demand
        // (anchored to `e.heard`, independent of GPU readback latency) rather
        // than the 30-frame LRU retention window `e.asked`.
        let ref_frame = e.heard.map_or(frame, |h| h.1);
        let mut recent_by_level = [0usize; LEVELS];
        let mut recent_total = 0usize;
        for (k, &f) in &e.asked {
            if f + RECENT_DEMAND_FRAMES >= ref_frame {
                recent_by_level[usize::from(k.level)] += 1;
                recent_total += 1;
            }
        }
        let pressured = recent_total > ATLAS_HIGH_PAGES || prev_out_of_pages;
        if pressured && usize::from(self.lod_bias) + 1 < LEVELS {
            self.bias_calm_frames = 0;
            self.bias_pressure_frames += 1;
            if self.bias_pressure_frames >= BIAS_RAISE_HOLD_FRAMES {
                let mut target = self.lod_bias;
                let mut remaining = recent_total;
                while usize::from(target) + 1 < LEVELS && remaining > ATLAS_HIGH_PAGES {
                    remaining = remaining.saturating_sub(recent_by_level[usize::from(target)]);
                    target += 1;
                }
                if prev_out_of_pages && target == self.lod_bias {
                    target += 1;
                }
                self.lod_bias = target;
                self.bias_pressure_frames = 0;
                let min_level = self.lod_bias;
                e.asked.retain(|k, _| k.level >= min_level);
                e.newly.retain(|k| k.level >= min_level);
            }
        } else if self.lod_bias > 0 && recent_total < ATLAS_LOW_PAGES && !prev_out_of_pages {
            self.bias_pressure_frames = 0;
            self.bias_calm_frames += 1;
            if self.bias_calm_frames >= BIAS_HOLD_FRAMES {
                self.lod_bias -= 1;
                self.bias_calm_frames = 0;
            }
        } else {
            self.bias_pressure_frames = 0;
            self.bias_calm_frames = 0;
        }
        let lod_bias = self.lod_bias;
        let physical = &self.physical;
        // (class, coarser first, key): 0 missing, 1 changed, 2 of a cut so
        // coarse that rays do not read it, 3 next to a fresh request, 4 of a
        // coarser cut.
        let mut wanted: Vec<(u8, std::cmp::Reverse<u8>, PageKey)> = Vec::new();
        let mut near: FxHashSet<PageKey> = FxHashSet::default();
        for &key in &std::mem::take(&mut e.newly) {
            for (dx, dy) in [(-1, 0), (1, 0), (0, -1), (0, 1)] {
                let n = PageKey {
                    level: key.level,
                    page: [key.page[0] + dx, key.page[1] + dy],
                };
                if !e.asked.contains_key(&n) && !e.resident.contains_key(&n) {
                    near.insert(n);
                }
            }
        }
        let (asked, resident) = (&e.asked, &e.resident);
        let mut coarse_keys: Vec<PageKey> = Vec::new();
        e.todo.retain(|&key| {
            if !asked.contains_key(&key) {
                return false;
            }
            match resident.get(&key).map(|&p| physical[p as usize].worst()) {
                None => {
                    stats.missing += 1;
                    wanted.push((0, std::cmp::Reverse(key.level), key));
                }
                Some(Stale::Changed) => {
                    stats.stale += 1;
                    wanted.push((1, std::cmp::Reverse(key.level), key));
                }
                Some(Stale::Off) => {
                    stats.stale += 1;
                    wanted.push((2, std::cmp::Reverse(key.level), key));
                }
                Some(Stale::Coarse) => {
                    stats.coarse += 1;
                    coarse_keys.push(key);
                }
                Some(Stale::No) => return false,
            }
            true
        });
        // Refresh coarse-cut pages only when foreground missing/changed work
        // is empty (or residency has settled), so refinement refreshes never
        // starve active camera-descent requests; ortho traces use a
        // fade-free deterministic cut (`r = -1` in `chunk_draw.wgsl`).
        if settled || (stats.missing == 0 && stats.stale == 0) {
            for key in coarse_keys {
                wanted.push((4, std::cmp::Reverse(key.level), key));
            }
        }
        stats.prefetch = near.len();
        wanted.extend(near.into_iter().map(|k| (3, std::cmp::Reverse(k.level), k)));
        // By the block with the most of a class (missing pages: of a level,
        // coarser ones first): a view, of which a frame has few, then
        // carries as many pages as it can.
        let block = |class: u8, k: &PageKey| (class >= 2, k.level, view_block(k.page));
        let mut in_block: FxHashMap<(bool, u8, [i32; 2]), usize> = FxHashMap::default();
        for (class, _, k) in &wanted {
            *in_block.entry(block(*class, k)).or_insert(0) += 1;
        }
        // (Keys made once: a hash lookup a comparison was most of a plan.)
        let mut keyed: Vec<_> = wanted
            .iter()
            .map(|&(class, coarse, k)| {
                let crowd = std::cmp::Reverse(in_block[&block(class, &k)]);
                let first = if class >= 2 {
                    std::cmp::Reverse(0)
                } else {
                    coarse
                };
                (
                    (class, first, crowd, coarse, k.page[1], k.page[0]),
                    (class, coarse, k),
                )
            })
            .collect();
        stats.asked = e.asked.len();
        // Views: the block of the best page left a view, its pages in
        // order (a selection: sorting every page wanted was most of a plan
        // with thousands missing).
        let mut views: Vec<Window> = Vec::new();
        let (mut taken, mut background) = (0, 0);
        while views.len() < MAX_VIEWS && taken < TRACE_PAGES {
            let Some(&(_, (class, _, key))) = keyed
                .iter()
                .filter(|w| w.1 .0 < 2 || background < BACKGROUND_VIEWS)
                .min_by_key(|w| w.0)
            else {
                break;
            };
            let of = view_block(key.page);
            let origin = view_origin(of);
            let inside = |k: &PageKey| k.level == key.level && view_block(k.page) == of;
            let mut pages: Vec<_> = keyed
                .iter()
                .filter(|w| inside(&w.1 .2))
                .map(|w| (w.0, w.1 .2))
                .collect();
            pages.sort_unstable_by_key(|p| p.0);
            pages.truncate(TRACE_PAGES - taken);
            keyed.retain(|w| !inside(&w.1 .2));
            background += usize::from(class >= 2);
            taken += pages.len();
            views.push(Window {
                level: key.level,
                origin,
                pages: pages.into_iter().map(|p| (p.1, u16::MAX)).collect(),
                fill: Vec::new(),
            });
        }
        // Physical pages: those the pages hold, then free ones, then the
        // last epoch's, then the longest unused of the current's.
        let current = e.id;
        // Only as many as the pages need, by a partial selection (a sort of
        // the whole atlas a frame was a third of a plan).
        let needs = views
            .iter()
            .flat_map(|v| &v.pages)
            .filter(|(k, _)| !e.resident.contains_key(k))
            .count();
        let rank = |p: u16| {
            let ph = &physical[p as usize];
            let rank = match ph.owner {
                Some((id, key)) if id == current && key.level < lod_bias => 3,
                None => 2,
                Some((id, _)) if id != current => 1,
                _ => 0,
            };
            (rank, std::cmp::Reverse(ph.used))
        };
        let mut spare: Vec<u16> = if needs == 0 {
            Vec::new()
        } else {
            (0..SUN_OCCLUSION_PHYSICAL as u16)
                .filter(|&p| {
                    let ph = &physical[p as usize];
                    ph.owner
                        .is_none_or(|(id, key)| id != current || key.level < lod_bias)
                        || ph.used + KEEP_FRAMES < frame
                })
                .collect()
        };
        // Popped from the back: the best last (pages traced again in place
        // may take some of them: room for those too).
        let room = (needs + TRACE_PAGES).min(spare.len());
        if room < spare.len() {
            let cut = spare.len() - room;
            spare.select_nth_unstable_by_key(cut, |&p| rank(p));
            spare.drain(..cut);
        }
        spare.sort_unstable_by_key(|&p| rank(p));
        let last_slot = self.epochs.get(1).map(|l| (l.id, l.slot));
        let mut evicted: Vec<(Option<usize>, PageKey, u16)> = Vec::new();
        let e = &mut self.epochs[0];
        // Pages traced again in place keep theirs.
        let held: FxHashSet<u16> = views
            .iter()
            .flat_map(|v| &v.pages)
            .filter_map(|(key, _)| e.resident.get(key).copied())
            .collect();
        for v in &mut views {
            v.pages.retain_mut(|(key, p)| {
                if let Some(&own) = e.resident.get(key) {
                    *p = own;
                    return true;
                }
                while let Some(s) = spare.pop() {
                    if held.contains(&s) {
                        continue;
                    }
                    *p = s;
                    return true;
                }
                stats.out_of_pages = true;
                false
            });
        }
        views.retain(|v| !v.pages.is_empty());
        // Take the physical pages from their owners.
        for v in &views {
            for &(key, p) in &v.pages {
                if let Some((id, old)) = self.physical[p as usize].owner {
                    if (id, old) == (current, key) {
                        continue;
                    }
                    let slot = if id == current {
                        e.resident.remove(&old);
                        if e.asked.contains_key(&old) {
                            e.todo.insert(old);
                        }
                        Some(e.slot)
                    } else {
                        last_slot.filter(|(l, _)| *l == id).map(|(_, s)| s)
                    };
                    evicted.push((slot, old, p));
                }
            }
        }
        for (slot, old, p) in evicted {
            if let Some(slot) = slot {
                self.clear_entry(slot, old, p);
            }
            if let Some(last) = self.epochs.get_mut(1) {
                if self.physical[p as usize]
                    .owner
                    .is_some_and(|(id, _)| id == last.id)
                {
                    last.resident.remove(&old);
                }
            }
            self.physical[p as usize].owner = None;
        }
        // The views' pages resident, their table entries set: the plan is
        // made ahead of the frame that traces them (`SunPlanner`), whose
        // upload of these rows goes with the trace. (A cut that refines
        // under them later marks them [`Stale::Coarse`]: `invalidate`.)
        let (id, slot) = (self.epochs[0].id, self.epochs[0].slot);
        for v in &mut views {
            for &(key, p) in &v.pages {
                let e = &mut self.epochs[0];
                e.resident.insert(key, p);
                let mut ph = self.physical[p as usize];
                // A page newly here holds nothing yet: every layer of it.
                let fill = if ph.owner == Some((id, key)) {
                    ph.due(settled)
                } else {
                    ph.stale = Stale::No;
                    ph.meshes = Stale::No;
                    self.layers
                };
                for layer in fill.iter() {
                    *ph.layer(layer) = Stale::No;
                }
                v.fill.push(fill);
                if ph.worst() == Stale::No {
                    e.todo.remove(&key);
                }
                // Pages traced ahead of a request are kept as if asked now.
                let used = e.asked.get(&key).copied().unwrap_or(0).max(frame);
                self.physical[p as usize] = Physical {
                    owner: Some((id, key)),
                    used,
                    ..ph
                };
                let i = sun_occlusion_table_index(slot, key.level as usize, key.page);
                self.table[i] = sun_occlusion_entry(key.page, u32::from(p));
                self.dirty_rows.insert(i / SUN_OCCLUSION_WINDOW as usize);
            }
        }
        stats.traced = views.iter().map(|v| v.pages.len()).sum();
        stats.left = self.epochs[0].todo.len();
        stats.views = views.len();
        stats.resident = self.epochs.iter().map(|e| e.resident.len()).sum();
        self.stats = stats;
        views
    }
}

/// Level `level`'s texel (m) of pages whose finest is `finest`.
pub fn texel(finest: f64, level: usize) -> f64 {
    finest * (level as f64).exp2()
}

/// The eye's page in each level of epoch `e` (none: all zero).
#[cfg(test)]
pub fn eye_pages(finest: f64, e: Option<&EpochGrid>, eye: DVec3) -> [[i32; 2]; LEVELS] {
    let mut out = [[0; 2]; LEVELS];
    if let Some(e) = e {
        for (level, o) in out.iter_mut().enumerate() {
            let (t, _) = e.texel_of(eye, texel(finest, level));
            *o = t.map(|t| (t >> PAGE_SHIFT) as i32);
        }
    }
    out
}

/// The frame for the eye at `eye` (world): the epochs, the eye in
/// each level; and each physical page's near plane relative to the eye
/// (`nears`: the epoch it was traced for and its depth there,
/// [`EpochGrid::depth`]; a point `p` lies `dot(p, forward) - near` past
/// it). A page of an epoch gone reads 0: no table entry points at it.
pub fn frame(
    finest: f64,
    epochs: &[EpochGrid],
    nears: &[(u64, f64)],
    lod_bias: u8,
    eye: DVec3,
) -> (SunOcclusionFrame, Vec<f32>) {
    let current_id = epochs.first().map_or(u64::MAX, |e| e.id);
    let mut frame = SunOcclusionFrame {
        info: [
            finest as f32,
            LEVELS as f32,
            SUN_OCCLUSION_PAGE as f32,
            SUN_OCCLUSION_WINDOW as f32,
        ],
        atlas: [
            SUN_OCCLUSION_ATLAS_PAGES,
            SUN_OCCLUSION_TABLE_WORDS,
            current_id as u32,
            (current_id >> 32) as u32,
        ],
        ..Default::default()
    };
    for (ei, (out, e)) in frame.epochs.iter_mut().zip(epochs).enumerate() {
        let [right, down, forward] = e.axes.map(|a| a.as_vec3());
        // `epochs[0].down.w` carries the planner's dynamic minimum clipmap
        // level (unused by other plugins; read by `chunk_draw.wgsl`).
        let bias = if ei == 0 { f32::from(lod_bias) } else { 0.0 };
        *out = SunOcclusionEpoch {
            right: right.extend((e.slot + 1) as f32).to_array(),
            down: down.extend(bias).to_array(),
            forward: forward.extend(0.0).to_array(),
            levels: std::array::from_fn(|level| {
                let (t, f) = e.texel_of(eye, texel(finest, level));
                SunOcclusionLevel {
                    texel: t.map(|t| t as i32),
                    frac: f.map(|f| f as f32),
                }
            }),
        };
    }
    // Each epoch's sun once, not a search a page.
    let along: Vec<(u64, f64)> = epochs.iter().map(|e| (e.id, e.depth(eye))).collect();
    let near = nears
        .iter()
        .map(|&(id, near)| {
            along
                .iter()
                .find(|a| a.0 == id)
                .map_or(0.0, |a| (a.1 - near) as f32)
        })
        .collect();
    (frame, near)
}

/// What the render thread hands the planner after a frame, for the next:
/// the frame planned for, the eye and the sun toward which, the volumes
/// where they are and the one nearest the eye, whether the
/// residency has settled, the requests read back (what each was asked
/// against, its words), the boxes whose terrain changed and those drawn
/// finer since.
pub struct PlanJob {
    pub frame: u64,
    pub eye: DVec3,
    pub sun: DVec3,
    /// The sun's turn (rad) that starts a new epoch.
    pub turn: f64,
    pub volumes: Vec<Placed>,
    pub primary: u16,
    pub settled: bool,
    pub asked: Vec<(Asking, Vec<u32>)>,
    pub changes: Vec<ChangedBox>,
    pub refined: Vec<ChangedBox>,
}

/// A frame's plan from the planner's thread: the views to trace (their
/// pages resident and in the table already), the epochs, the table's
/// changed rows (runs: first word, words), the planner's stats and its time
/// (ms) by part (requests, invalidation, planning), and the request words'
/// buffers back for reuse.
pub struct Planned {
    pub windows: Vec<Window>,
    pub epochs: Vec<EpochGrid>,
    pub rows: Vec<(usize, Vec<u32>)>,
    pub lod_bias: u8,
    pub stats: SunPageStats,
    /// Whether its inputs' residency was settled (`PlanJob::settled`): only
    /// such a plan has queued the pages a settled cut traces again.
    pub settled: bool,
    /// The first and the latest frame whose requests for the current epoch's
    /// pages the plan knew.
    pub heard: Option<(u64, u64)>,
    pub parts: [f64; 3],
    pub spent: Vec<Vec<u32>>,
}

/// The sun pages' planner on its own thread, a frame ahead: after frame N
/// records, the frame's requests and changed boxes go to it
/// ([`Self::queue`]) and frame N+1 takes the plan they made when it is done
/// ([`Self::try_take`]; the plan takes ~1 ms, the rest of a frame ~10). The
/// frame never waits for it: a plan not done yet is taken by a later frame,
/// and the inputs of the frames in between go to the next plan together
/// (a woken thread on a busy machine can wait a scheduling quantum for a
/// core). A plan is the same function of its inputs as on the render
/// thread, its table rows uploaded with the traces that fill them whichever
/// frame takes it; it sees each frame's requests a frame (or more) later,
/// which the requests' own latency (read back a frame or two late) already
/// covers. The render thread keeps what only it knows: each physical page's
/// near plane, set where it asks for the draws ([`Self::draws`]).
const MAX_SUN_PLANNER_RESTARTS: u32 = 3;

/// A plan's inputs: the host's job and what was reported since the last.
struct Work {
    job: PlanJob,
    reported: Reported,
}

pub(crate) struct SunPlanner {
    pub finest: f64,
    /// Who the thread works for, and the finest detail it was made for
    /// ([`SunPages::new`]): a restart takes the same.
    owner: &'static str,
    voxel: f64,
    /// Whether `voxel` is terrain's (else the mesh casters' default).
    terrain: bool,
    jobs: std::sync::mpsc::Sender<Work>,
    plans: std::sync::Mutex<std::sync::mpsc::Receiver<Planned>>,
    /// Whether a job is on the thread (its plan not taken yet), and the
    /// inputs gathered for the next one while it is.
    in_flight: bool,
    restarts: u32,
    stopped: bool,
    next: Option<Work>,
    /// Where hosts report changes between jobs.
    pub reports: SunPageReports,
    /// Who fills pages, as far as the jobs sent say.
    layers: SunLayers,
    /// The layers holding texels measured from each physical page's near
    /// plane.
    holds: Vec<SunLayers>,
    /// The id past every epoch of the plans taken: where a restarted
    /// planner's ids go on from.
    next_epoch: u64,
    /// The epochs of the plan taken last (current first).
    pub epochs: Vec<EpochGrid>,
    /// Each physical page's epoch and near plane, as last traced.
    nears: Vec<(u64, f64)>,
    pub lod_bias: u8,
    pub stats: SunPageStats,
    /// Whether the plan taken last was made for a settled residency
    /// ([`Planned::settled`]): its stats then count the pages a settled cut
    /// traces again; an earlier plan's do not yet.
    pub planned_settled: bool,
    /// [`Planned::heard`] of the plan taken last.
    heard: Option<(u64, u64)>,
    /// Request word buffers to reuse.
    pub spare: Vec<Vec<u32>>,
}

impl SunPlanner {
    /// A planner's thread; `after`: the id to go on from where it takes
    /// over from a stopped one.
    fn spawn_worker(
        owner: &'static str,
        voxel: f64,
        after: Option<u64>,
        layers: SunLayers,
    ) -> (
        f64,
        std::sync::mpsc::Sender<Work>,
        std::sync::mpsc::Receiver<Planned>,
    ) {
        let (jobs, inbox) = std::sync::mpsc::channel::<Work>();
        let (outbox, plans) = std::sync::mpsc::channel();
        let mut pages = SunPages::new(voxel);
        pages.layers = layers;
        if let Some(next_epoch) = after {
            pages.take_over(next_epoch);
        }
        let finest = pages.finest;
        // Ends when the world drops its job sender.
        helio_tasks::spawn_service(
            helio_tasks::ServiceSpec::new("Sun pages planner", "sun pages planner").owner(owner),
            move |ctx| {
                let mut pages = pages;
                while let Ok(Work { mut job, reported }) = ctx.wait(|| inbox.recv()) {
                    let clock = std::time::Instant::now();
                    for (asking, words) in &job.asked {
                        pages.asked(asking, words);
                    }
                    let t0 = clock.elapsed().as_secs_f64() * 1e3;
                    pages.place(&job.volumes);
                    pages.invalidate(&job.changes, Stale::Changed);
                    pages.invalidate(&job.refined, Stale::Coarse);
                    pages.take_reports(&reported);
                    let t1 = clock.elapsed().as_secs_f64() * 1e3;
                    pages.turn = job.turn.clamp(0.0, MAX_TURN);
                    pages.begin(job.frame, job.eye, job.sun, job.primary);
                    let windows = pages.plan(job.frame, job.settled);
                    let planned = Planned {
                        windows,
                        epochs: pages.epochs.iter().map(|e| e.grid).collect(),
                        rows: pages.take_rows(),
                        lod_bias: pages.lod_bias,
                        stats: pages.stats,
                        settled: job.settled,
                        heard: pages.epochs.first().and_then(|e| e.heard),
                        parts: [t0, t1 - t0, clock.elapsed().as_secs_f64() * 1e3 - t1],
                        spent: job.asked.drain(..).map(|(_, words)| words).collect(),
                    };
                    if outbox.send(planned).is_err() {
                        break;
                    }
                }
            },
        )
        .expect("the sun pages planner thread starts");
        (finest, jobs, plans)
    }

    /// A planner for `owner`'s pages of a world whose finest detail is
    /// `voxel` m (the finest texel a power of two near half of it), its
    /// thread started.
    pub fn spawn(owner: &'static str, voxel: f64) -> Self {
        Self::spawn_filled(owner, voxel, SunLayers::only(SunLayer::Terrain))
    }

    /// A planner for a level without terrain: mesh casters alone fill its
    /// pages, the finest texel [`MESH_FINEST_TEXEL`].
    pub fn spawn_without_terrain(owner: &'static str) -> Self {
        Self::spawn_filled(
            owner,
            MESH_FINEST_TEXEL * 2.0,
            SunLayers::only(SunLayer::Meshes),
        )
    }

    fn spawn_filled(owner: &'static str, voxel: f64, layers: SunLayers) -> Self {
        let (finest, jobs, plans) = Self::spawn_worker(owner, voxel, None, layers);
        Self {
            finest,
            owner,
            voxel,
            terrain: layers.contains(SunLayer::Terrain),
            jobs,
            plans: std::sync::Mutex::new(plans),
            in_flight: false,
            restarts: 0,
            stopped: false,
            next: None,
            reports: SunPageReports::default(),
            layers,
            holds: vec![SunLayers::NONE; SUN_OCCLUSION_PHYSICAL as usize],
            next_epoch: 0,
            epochs: Vec::new(),
            nears: vec![(u64::MAX, 0.0); SUN_OCCLUSION_PHYSICAL as usize],
            lod_bias: 0,
            stats: SunPageStats::default(),
            planned_settled: false,
            heard: None,
            spare: Vec::new(),
        }
    }

    fn handle_disconnect(&mut self, pending: Option<Work>) {
        self.in_flight = false;
        if self.restarts < MAX_SUN_PLANNER_RESTARTS {
            self.restarts += 1;
            log::error!(
                "{} error: the sun pages planner stopped; restarting ({}/{})",
                self.owner,
                self.restarts,
                MAX_SUN_PLANNER_RESTARTS
            );
            self.start_over();
            if let Some(work) = pending.or_else(|| self.next.take()) {
                if self.jobs.send(work).is_ok() {
                    self.in_flight = true;
                } else {
                    self.stopped = true;
                    log::error!(
                        "{} error: the sun pages planner stopped permanently",
                        self.owner
                    );
                }
            }
        } else if !self.stopped {
            self.stopped = true;
            self.next = None;
            log::error!(
                "{} error: the sun pages planner stopped permanently",
                self.owner
            );
        }
    }

    /// A new thread planning from nothing, its ids going on from the plans
    /// taken. Until its first plan, no reader is given an epoch (and so none
    /// reads the old table), and that plan's rows are the whole table.
    fn start_over(&mut self) {
        let (finest, jobs, plans) =
            Self::spawn_worker(self.owner, self.voxel, Some(self.next_epoch), self.layers);
        self.finest = finest;
        self.jobs = jobs;
        self.plans = std::sync::Mutex::new(plans);
        self.in_flight = false;
        self.nears.fill((u64::MAX, 0.0));
        self.holds.fill(SunLayers::NONE);
        self.epochs.clear();
        self.lod_bias = 0;
        self.stats = SunPageStats::default();
        self.planned_settled = false;
        self.heard = None;
    }

    /// Terrain whose finest detail is `voxel` m comes to pages made without
    /// terrain: they are planned again from nothing at its texels, what
    /// hosts reported and what waits for a plan kept. Returns false, having
    /// done nothing, where terrain made them.
    pub fn take_terrain(&mut self, voxel: f64) -> bool {
        if self.terrain {
            return false;
        }
        self.terrain = true;
        self.voxel = voxel;
        self.layers = self.layers.with(SunLayers::only(SunLayer::Terrain));
        self.start_over();
        if let Some(next) = self.next.take() {
            self.send_or_keep(next);
        }
        true
    }

    /// The last filler of `layer` has gone.
    ///
    /// Without terrain the pages are planned again from nothing, as they are
    /// when it comes ([`Self::take_terrain`]): their epochs are fixed to its
    /// bodies, which nobody places any more (each plan would find them gone
    /// and fill every page again), and their texels are sized for its voxels.
    /// What waits for a plan is dropped with them: it names those bodies.
    pub fn remove_filler(&mut self, layer: SunLayer) {
        self.layers = self.layers.without(SunLayers::only(layer));
        if layer == SunLayer::Terrain && self.terrain {
            // The new planner starts without it. Nothing said of it before
            // may reach that planner, nor one terrain comes back to.
            self.reports.forget(layer);
            self.terrain = false;
            self.voxel = MESH_FINEST_TEXEL * 2.0;
            self.next = None;
            self.start_over();
        } else {
            self.reports.remove_filler(layer);
            for held in &mut self.holds {
                *held = held.without(SunLayers::only(layer));
            }
        }
    }

    /// A frame's inputs for the next plan: on the planner's thread at once
    /// when it is free, else with the frames' after it when it is (their
    /// requests and boxes together, the latest frame's eye, sun, volumes and
    /// settling).
    pub fn queue(&mut self, job: PlanJob) {
        if self.stopped {
            return;
        }
        let (job, mut reported) = match self.next.take() {
            Some(Work {
                job: mut next,
                reported,
            }) => {
                next.asked.extend(job.asked);
                next.changes.extend(job.changes);
                next.refined.extend(job.refined);
                let job = PlanJob {
                    asked: next.asked,
                    changes: next.changes,
                    refined: next.refined,
                    ..job
                };
                (job, reported)
            }
            None => (job, Reported::default()),
        };
        self.reports.take_into(&mut reported);
        self.layers = self.layers.without(reported.left).with(reported.joined);
        self.send_or_keep(Work { job, reported });
    }

    fn send_or_keep(&mut self, work: Work) {
        if self.in_flight {
            self.next = Some(work);
        } else if let Err(err) = self.jobs.send(work) {
            self.handle_disconnect(Some(err.0));
        } else {
            self.in_flight = true;
        }
    }

    /// Whether the stats are the latest the planner will give for its
    /// inputs so far: the plan taken last was made for a settled residency,
    /// or no plan is on its way or queued.
    pub fn stats_current(&self) -> bool {
        self.planned_settled || (!self.in_flight && self.next.is_none())
    }

    /// Whether the plan taken last knew the current epoch's requests of
    /// `frames` frames from `since` on: requests come back a few frames late,
    /// so the first plans of a view that just came to rest know only some of
    /// its pages. (The latest frame heard stands for those before it: marks
    /// no copy took come with the next, see [`crate::SunPageManager::heard`].
    /// A planner that stopped for good hears no more: nothing to wait for.)
    pub fn heard(&self, since: u64, frames: u64) -> bool {
        self.stopped
            || self
                .heard
                .is_some_and(|(first, last)| last + 1 >= first.max(since) + frames)
    }

    /// The plan on its way, if it is done (never waits): its epochs and
    /// stats kept; the inputs gathered since go to the planner.
    pub fn try_take(&mut self) -> Option<Planned> {
        if !self.in_flight {
            return None;
        }
        let mut planned = match self
            .plans
            .get_mut()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .try_recv()
        {
            Ok(planned) => planned,
            Err(std::sync::mpsc::TryRecvError::Empty) => return None,
            Err(std::sync::mpsc::TryRecvError::Disconnected) => {
                self.handle_disconnect(None);
                return None;
            }
        };
        self.in_flight = false;
        self.epochs.clone_from(&planned.epochs);
        for e in &planned.epochs {
            self.next_epoch = self.next_epoch.max(e.id + 1);
        }
        self.lod_bias = planned.lod_bias;
        self.stats = planned.stats;
        self.planned_settled = planned.settled;
        self.heard = planned.heard;
        self.spare.append(&mut planned.spent);
        if let Some(next) = self.next.take() {
            let restarts = self.restarts;
            self.send_or_keep(next);
            // The thread had stopped after sending this plan: its pages are
            // the old planner's, which the new one knows nothing of.
            if self.restarts != restarts {
                return None;
            }
        }
        Some(planned)
    }

    /// The current epoch of the plan taken last.
    pub fn current(&self) -> Option<&EpochGrid> {
        self.epochs.first()
    }

    /// Level `level`'s texel (m).
    pub fn texel(&self, level: usize) -> f64 {
        texel(self.finest, level)
    }

    /// The eye's page in each level of the current epoch.
    #[cfg(test)]
    pub fn eye_pages(&self, eye: DVec3) -> [[i32; 2]; LEVELS] {
        eye_pages(self.finest, self.current(), eye)
    }

    /// The epochs where their volumes are this frame: `at` gives a volume's
    /// place (none: it is gone, its epoch stays where it was).
    pub fn place(&mut self, at: impl Fn(u16) -> Option<PagePose>) {
        for e in &mut self.epochs {
            if let Some(t) = (!e.world).then(|| at(e.volume)).flatten() {
                e.place(&t);
            }
        }
    }

    /// `window`'s pages traced this frame through a near plane `near`
    /// deep in the current epoch ([`EpochGrid::depth`]).
    #[cfg(test)]
    pub fn traced(&mut self, window: &Window, near: f64) {
        let id = self.current().map_or(u64::MAX, |e| e.id);
        for (&(_, p), &fill) in window.pages.iter().zip(&window.fill) {
            let p = p as usize;
            let before = if self.nears[p].0 == id {
                self.holds[p]
            } else {
                SunLayers::NONE
            };
            self.holds[p] = before.with(fill);
            self.nears[p] = (id, near);
        }
    }

    /// Records `window`'s pages as filled this frame: `range` says how far
    /// each filler's casters reach over `window` (none: it has none
    /// there), and the window comes back as the draws to make, each with the
    /// near plane its pages are recorded with. A new plane is the widest of
    /// every filler's. A page filled a layer alone keeps the plane its other
    /// layers were drawn from, so long as no caster reaches past it; past
    /// it, all its layers are filled again.
    pub fn draws(
        &mut self,
        window: &Window,
        mut range: impl FnMut(SunLayer) -> Option<DepthRange>,
    ) -> Vec<SunDraw> {
        let id = self.current().map_or(u64::MAX, |e| e.id);
        let layers = self.layers.with(window.layers());
        let ranges = SunLayer::ALL.map(|l| layers.contains(l).then(|| range(l)).flatten());
        let widest = ranges.into_iter().flatten().reduce(DepthRange::widest);
        let fresh = widest.map_or(0.0, |w| w.near);
        let mut draws: Vec<SunDraw> = Vec::new();
        for (&(key, p), &wanted) in window.pages.iter().zip(&window.fill) {
            let at = p as usize;
            let (epoch, held) = self.nears[at];
            let kept = if epoch == id {
                self.holds[at].without(wanted)
            } else {
                SunLayers::NONE
            };
            let (near, fill) = if kept.is_empty() {
                (fresh, wanted)
            } else if widest.is_none_or(|w| w.near <= held) {
                (held, wanted)
            } else {
                (fresh, wanted.with(kept))
            };
            // An empty layer's zeros stand whatever the plane.
            let mut holds = kept;
            for layer in fill.iter().filter(|&l| ranges[l as usize].is_some()) {
                holds = holds.with(SunLayers::only(layer));
            }
            self.holds[at] = holds;
            self.nears[at] = (id, near);
            let draw = match draws
                .iter()
                .position(|d| d.near.to_bits() == near.to_bits())
            {
                Some(i) => &mut draws[i],
                None => {
                    draws.push(SunDraw {
                        window: Window {
                            level: window.level,
                            origin: window.origin,
                            pages: Vec::new(),
                            fill: Vec::new(),
                        },
                        near,
                        far: widest.map_or(near, |w| w.far.min(near)),
                    });
                    draws.last_mut().expect("just pushed")
                }
            };
            draw.window.pages.push((key, p));
            draw.window.fill.push(fill);
        }
        draws
    }

    /// The frame for the eye at `eye` ([`frame`]).
    pub fn frame(&self, eye: DVec3) -> (SunOcclusionFrame, Vec<f32>) {
        frame(self.finest, &self.epochs, &self.nears, self.lod_bias, eye)
    }
}

/// The pages a planner for `voxel` m plans with the eye at `anchor` and then,
/// for `frames` more, at `eye`, under a sun toward `sun` and no bodies: the
/// epoch's grid, the frame a reader is given, and the pages. For tests of what
/// must agree with the planner (the caster lists); it holds no map and starts
/// no thread.
#[doc(hidden)]
pub fn planned_pages(
    voxel: f64,
    sun: DVec3,
    anchor: DVec3,
    eye: DVec3,
    frames: u64,
) -> (EpochGrid, SunOcclusionFrame, Vec<PageKey>) {
    let mut pages = SunPages::new(voxel);
    let mut planned = Vec::new();
    for at in 0..=frames {
        pages.begin(at, if at == 0 { anchor } else { eye }, sun, 0);
        for window in pages.plan(at, true) {
            planned.extend(window.pages.iter().map(|p| p.0));
        }
    }
    let epochs: Vec<EpochGrid> = pages.epochs.iter().map(|e| e.grid).collect();
    let nears = vec![(u64::MAX, 0.0); SUN_OCCLUSION_PHYSICAL as usize];
    let (frame, _) = frame(pages.finest, &epochs, &nears, pages.lod_bias, eye);
    (epochs[0], frame, planned)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::MAX_CHANGED_BOXES;
    use glam::DQuat;

    /// Volume `volume`, a ball of radius `radius` at `position`, turned
    /// `turn` rad about its axis.
    fn ball(volume: u16, radius: f64, position: DVec3, turn: f64) -> Placed {
        Placed {
            volume,
            transform: PagePose::new(position, DQuat::from_rotation_z(turn)),
            radius: Some(radius),
        }
    }

    /// Pages placed with a planet of radius 1 km at the origin.
    fn on_a_planet(voxel: f64) -> SunPages {
        let mut pages = SunPages::new(voxel);
        pages.place(&[ball(0, 1000.0, DVec3::ZERO, 0.0)]);
        pages
    }

    /// The corners of the box from `lo` to `hi`.
    fn corners(lo: DVec3, hi: DVec3) -> [DVec3; 8] {
        std::array::from_fn(|c| {
            let of = |axis: usize| {
                if c >> axis & 1 == 0 {
                    lo[axis]
                } else {
                    hi[axis]
                }
            };
            DVec3::new(of(0), of(1), of(2))
        })
    }

    /// Plans until nothing is left to trace.
    fn settle(pages: &mut SunPages, frame: u64) {
        while !pages.plan(frame, true).is_empty() {}
    }

    /// The current epoch's resident pages traced again at once.
    fn changed(pages: &SunPages) -> FxHashSet<PageKey> {
        let e = pages.current().unwrap();
        e.resident
            .iter()
            .filter(|(_, &p)| pages.physical[p as usize].stale == Stale::Changed)
            .map(|(k, _)| *k)
            .collect()
    }

    #[test]
    fn pages_asked_are_traced_coarse_first_and_kept() {
        let mut pages = on_a_planet(0.1);
        let eye = DVec3::new(0.0, 1000.0, 0.0);
        let sun = DVec3::new(0.3, 0.8, 0.4).normalize();
        pages.begin(0, eye, sun, 0);
        // The pages around the eye only: coarse first, four a level.
        let views = pages.plan(0, true);
        let traced: usize = views.iter().map(|v| v.pages.len()).sum();
        assert!(traced > 0 && traced <= TRACE_PAGES);
        assert_eq!(usize::from(views[0].level), LEVELS - 1);
        // Planned pages are resident at once (traced by the frame the plan
        // is for), their table entries set.
        let e = pages.current().unwrap();
        for &(key, p) in &views[0].pages {
            assert_eq!(e.resident.get(&key), Some(&p));
            let i = sun_occlusion_table_index(e.slot, usize::from(key.level), key.page);
            assert_eq!(
                sun_occlusion_entry_physical(pages.table[i], key.page),
                Some(u32::from(p))
            );
        }
        assert!(!pages.take_rows().is_empty() && pages.take_rows().is_empty());
        // Everything asked traced within a few frames, then nothing.
        let mut frame = 1;
        loop {
            pages.begin(frame, eye, sun, 0);
            let views = pages.plan(frame, true);
            if views.is_empty() {
                break;
            }
            frame += 1;
            assert!(frame < 160, "the pages around the eye took {frame} frames");
        }
        let asking = Asking {
            epoch: pages.current().unwrap().id,
            frame,
            eye_pages: pages.eye_pages(eye),
        };
        // A request: level 3, ten pages right of the eye's.
        let mut words = vec![0u32; LEVELS * (WINDOW * WINDOW) as usize / 32];
        let bit = 3 * (WINDOW * WINDOW) as usize + (WINDOW / 2 * WINDOW + WINDOW / 2 + 10) as usize;
        words[bit / 32] |= 1 << (bit % 32);
        pages.asked(&asking, &words);
        let views = pages.plan(frame, true);
        assert_eq!(views[0].level, 3);
        let eye_page = asking.eye_pages[3];
        assert_eq!(views[0].pages[0].0.page, [eye_page[0] + 10, eye_page[1]]);
        // The frame that takes the plan traces the page: none is left.
        assert_eq!((pages.stats.missing, pages.stats.left), (1, 0));
        // More pages than a frame traces: left until the last are.
        frame += 1;
        let row = 3 * (WINDOW * WINDOW) as usize / 32;
        words[row..row + 8].fill(u32::MAX);
        pages.asked(&Asking { frame, ..asking }, &words);
        let mut waited = 0;
        loop {
            pages.begin(frame, eye, sun, 0);
            pages.plan(frame, true);
            let stats = pages.stats;
            assert!(stats.missing <= stats.left + stats.traced, "{stats:?}");
            if stats.left == 0 {
                break;
            }
            waited += 1;
            frame += 1;
            assert!(waited < 30, "{stats:?}");
        }
        assert!(waited > 1, "{waited} frames for 256 pages");
    }

    #[test]
    fn a_round_of_requests_is_heard_once_every_frame_of_it_is() {
        const ROUND: u64 = 16;
        let mut thread = SunPlanner::spawn("test", 0.1);
        let eye = DVec3::new(0.0, 1000.0, 0.0);
        let sun = DVec3::new(0.3, 0.8, 0.4).normalize();
        let words = LEVELS * (WINDOW * WINDOW) as usize / 32;
        // A plan for `frame` that knows the requests `asked` holds.
        let plan = |thread: &mut SunPlanner, frame, sun, asked: Vec<(Asking, Vec<u32>)>| {
            thread.queue(PlanJob {
                frame,
                eye,
                sun,
                turn: TURN,
                volumes: vec![ball(0, 1000.0, DVec3::ZERO, 0.0)],
                primary: 0,
                settled: true,
                asked,
                changes: Vec::new(),
                refined: Vec::new(),
            });
            while thread.try_take().is_none() {
                std::thread::yield_now();
            }
        };
        let ask = |thread: &SunPlanner, frame| Asking {
            epoch: thread.current().unwrap().id,
            frame,
            eye_pages: thread.eye_pages(eye),
        };
        assert!(!thread.heard(0, ROUND), "no plan yet");
        plan(&mut thread, 0, sun, Vec::new());
        assert!(!thread.heard(0, ROUND), "no requests yet");
        // The view comes to rest in frame 10.
        for drawn in 0..10 + ROUND {
            assert!(!thread.heard(10, ROUND), "before frame {drawn}'s requests");
            let asking = ask(&thread, drawn);
            plan(&mut thread, drawn + 1, sun, vec![(asking, vec![0; words])]);
        }
        assert!(thread.heard(10, ROUND));
        // A stray ray's page, asked for and traced later on, changes nothing.
        let frame = 10 + ROUND;
        let mut stray = vec![0; words];
        stray[3 * (WINDOW * WINDOW) as usize / 32] = 1;
        let asking = ask(&thread, frame);
        plan(&mut thread, frame + 1, sun, vec![(asking, stray)]);
        assert_eq!((thread.stats.missing, thread.stats.left), (1, 0));
        assert!(thread.heard(10, ROUND));
        // The view moves and rests again; then the sun jumps to a new epoch,
        // whose own pages are asked for anew.
        assert!(!thread.heard(frame, ROUND));
        let sun = glam::DQuat::from_rotation_y(4.0 * JUMP).mul_vec3(sun);
        // (Its first plan is taken a few frames after the one it was made for.)
        plan(&mut thread, frame + 2, sun, Vec::new());
        let begun = frame + 5;
        for drawn in begun..begun + ROUND {
            assert!(!thread.heard(10, ROUND), "before frame {drawn}'s requests");
            let asking = ask(&thread, drawn);
            plan(&mut thread, drawn + 1, sun, vec![(asking, vec![0; words])]);
        }
        assert!(thread.heard(10, ROUND));
        // A planner that stopped for good hears no more.
        thread.stopped = true;
        assert!(thread.heard(u64::MAX - ROUND, ROUND));
    }

    #[test]
    fn changed_boxes_stale_the_pages_over_them() {
        let mut pages = on_a_planet(0.1);
        let eye = DVec3::new(0.0, 1000.0, 0.0);
        let sun = DVec3::Y;
        pages.begin(0, eye, sun, 0);
        while !pages.plan(0, true).is_empty() {}
        let e = pages.current().unwrap();
        // A 1 m box at the eye's column: the coarse pages over it, nothing
        // far away.
        let near: Vec<PageKey> = e.resident.keys().copied().collect();
        pages.invalidate(
            &[ChangedBox {
                volume: Some(0),
                corners: corners(eye - DVec3::splat(0.5), eye + DVec3::splat(0.5)),
                off: f64::INFINITY,
            }],
            Stale::Changed,
        );
        let e = pages.current().unwrap();
        let stale = |k: &PageKey| pages.physical[e.resident[k] as usize].stale == Stale::Changed;
        let over: Vec<&PageKey> = near
            .iter()
            .filter(|k| {
                let m = texel(pages.finest, usize::from(k.level)) * f64::from(PAGE);
                let a = e.across(eye);
                (0..2).all(|i| (a[i] / m).floor() as i32 == k.page[i])
            })
            .collect();
        assert!(!over.is_empty() && over.iter().all(|k| stale(k)));
        assert!(near.iter().filter(|k| stale(k)).count() <= over.len() * 4);
        // The table says which until they are traced again.
        let told = |pages: &SunPages, k: &PageKey| {
            let slot = pages.current().unwrap().slot;
            let entry = pages.table[sun_occlusion_table_index(slot, usize::from(k.level), k.page)];
            assert!(
                sun_occlusion_entry_physical(entry, k.page).is_some(),
                "{k:?}"
            );
            entry & SUN_OCCLUSION_CHANGED != 0
        };
        assert!(near.iter().all(|k| told(&pages, k) == stale(k)));
        settle(&mut pages, 0);
        assert!(changed(&pages).is_empty() && !near.iter().any(|k| told(&pages, k)));
        // Drawn finer, only the pages whose texels are much finer than the
        // ground moved (a forest's canopy become its trees) say so.
        let canopy = 12.0;
        pages.invalidate(
            &[ChangedBox {
                volume: Some(0),
                corners: corners(eye - DVec3::splat(0.5), eye + DVec3::splat(0.5)),
                off: canopy,
            }],
            Stale::Coarse,
        );
        let finest = pages.finest;
        let wide = |k: &PageKey| texel(finest, usize::from(k.level)) * OFF_TEXELS >= canopy;
        assert!(over.iter().any(|k| wide(k)) && !over.iter().all(|k| wide(k)));
        assert!(over.iter().all(|k| told(&pages, k) != wide(k)));
        assert!(changed(&pages).is_empty());
        settle(&mut pages, 0);
        assert!(!near.iter().any(|k| told(&pages, k)));
    }

    /// What a still camera over flat ground 2 m below the eye reads: a
    /// 1280x720 view's pixels, one in 4x4, as (point, level) at the
    /// footprint's level (at least the finest).
    fn seen(finest: f64, eye: DVec3) -> Vec<(DVec3, usize)> {
        let angle = 1.0 / 620.0;
        let mut out = Vec::new();
        for y in (0..720).step_by(4) {
            for x in (0..1280).step_by(4) {
                let dir = DVec3::new(
                    (f64::from(x) - 640.0) * angle,
                    (f64::from(y) - 360.0) * angle - 0.35,
                    -1.0,
                )
                .normalize();
                if dir.y > -0.01 {
                    continue;
                }
                let t = 2.0 / -dir.y;
                let level = (0.5 * t * angle / finest).log2().floor().max(0.0) as usize;
                out.push((eye + dir * t, level.min(LEVELS - 1)));
            }
        }
        out
    }

    /// `seen`'s requests in frame `frame`: one point in four, its page of
    /// the current epoch.
    fn requests(pages: &SunPages, seen: &[(DVec3, usize)], eye: DVec3, frame: u64) -> Vec<u32> {
        let e = pages.current().unwrap();
        let eye_pages = pages.eye_pages(eye);
        let mut words = vec![0u32; LEVELS * (WINDOW * WINDOW) as usize / 32];
        for &(p, level) in seen.iter().skip(frame as usize % 4).step_by(4) {
            let (t, _) = e.texel_of(p, texel(pages.finest, level));
            let at: [i32; 2] = std::array::from_fn(|i| {
                (t[i] >> PAGE_SHIFT) as i32 - eye_pages[level][i] + WINDOW / 2
            });
            if at.iter().all(|&a| (0..WINDOW).contains(&a)) {
                let bit = level * (WINDOW * WINDOW) as usize + (at[1] * WINDOW + at[0]) as usize;
                words[bit / 32] |= 1 << (bit % 32);
            }
        }
        words
    }

    /// A minute of a still view, after ten seconds, under a sun turning 0.1
    /// degrees a second at 60 frames a second, after its first epochs:
    /// (epochs started, pages traced, views, prefetched pages traced at
    /// most, the sun's most distance from the current epoch's).
    fn turning(lead: bool) -> (u64, usize, usize, usize, f64) {
        let mut pages = on_a_planet(1.0);
        let eye = DVec3::new(0.0, 1002.0, 0.0);
        let seen = seen(pages.finest, eye);
        let start = DVec3::new(0.3, 0.8, 0.4).normalize();
        let axis = start.cross(DVec3::Y).normalize();
        let step = 0.1f64.to_radians() / 60.0;
        // Frames the request takes to come back.
        let mut back = std::collections::VecDeque::new();
        let (mut first, mut traced, mut views, mut prefetch) = (0, 0, 0, 0);
        let mut most: f64 = 0.0;
        for frame in 0..600u64 + 3600 {
            let sun = DQuat::from_axis_angle(axis, step * frame as f64).mul_vec3(start);
            if !lead {
                pages.motion = SunMotion::default();
            }
            pages.begin(frame, eye, sun, 0);
            let planned = pages.plan(frame, true);
            back.push_back((
                Asking {
                    epoch: pages.current().unwrap().id,
                    frame,
                    eye_pages: pages.eye_pages(eye),
                },
                requests(&pages, &seen, eye, frame),
            ));
            if back.len() > 2 {
                let (asking, words) = back.pop_front().unwrap();
                pages.asked(&asking, &words);
            }
            assert!(!pages.stats.out_of_pages);
            if frame == 600 {
                first = pages.next_epoch;
            }
            if frame >= 600 {
                traced += planned.iter().map(|v| v.pages.len()).sum::<usize>();
                views += planned.len();
                prefetch += pages.stats.prefetch;
                most = most.max(pages.current().unwrap().sun.angle_between(sun));
            }
        }
        (pages.next_epoch - first, traced, views, prefetch, most)
    }

    /// A steadily turning sun: epochs traced ahead of it last nearly twice
    /// as long, for no more error.
    #[test]
    fn a_steadily_turning_sun_is_led() {
        let (before, after) = (turning(false), turning(true));
        eprintln!("(epochs, pages, views, prefetch, most rad) a minute: {before:?} -> {after:?}");
        // 3600 frames turn 105 mrad: an epoch every 2 mrad, then 3.8.
        assert!((50..=53).contains(&before.0), "{before:?}");
        assert!((27..=29).contains(&after.0), "{after:?}");
        assert!(after.1 * 100 <= before.1 * 60, "{after:?} {before:?}");
        // The most the pages are off stays the turn and a frame's move.
        let step = 0.1f64.to_radians() / 60.0;
        assert!(before.4 <= TURN + step && after.4 <= TURN + step);
    }

    /// A sun that has not moved steadily is traced for where it is: set by
    /// hand, or turned back.
    #[test]
    fn a_sun_set_by_hand_is_not_led() {
        let mut pages = on_a_planet(1.0);
        let eye = DVec3::new(0.0, 1002.0, 0.0);
        let start = DVec3::new(0.3, 0.8, 0.4).normalize();
        let axis = start.cross(DVec3::Y).normalize();
        let turned = |a: f64| DQuat::from_axis_angle(axis, a).mul_vec3(start);
        let mut frame = 0;
        for a in [0.0, 0.003, 0.006, 0.003] {
            // A few frames at each, so the last epoch is done and dropped.
            for _ in 0..3 {
                pages.begin(frame, eye, turned(a), 0);
                settle(&mut pages, frame);
                let asking = Asking {
                    epoch: pages.current().unwrap().id,
                    frame,
                    eye_pages: pages.eye_pages(eye),
                };
                pages.asked(&asking, &[]);
                frame += 1;
            }
            assert!(pages.current().unwrap().sun.angle_between(turned(a)) < 1e-7);
        }
    }

    /// The pages round the eye, which a new epoch traces whatever is in view,
    /// take a view a level, and a view holds its pages whole.
    #[test]
    fn a_levels_pages_round_the_eye_take_one_view() {
        let mut pages = on_a_planet(1.0);
        let eye = DVec3::new(0.0, 1002.0, 0.0);
        pages.begin(0, eye, DVec3::new(0.3, 0.8, 0.4).normalize(), 0);
        let mut views = Vec::new();
        for _ in 0..LEVELS {
            views.extend(pages.plan(0, true));
        }
        assert_eq!(views.len(), LEVELS);
        for v in &views {
            assert_eq!(v.pages.len(), 4);
            for &(key, _) in &v.pages {
                let at: [i32; 2] = std::array::from_fn(|i| key.page[i] - v.origin[i]);
                assert!(at.iter().all(|a| (0..VIEW_PAGES).contains(a)));
            }
        }
    }

    #[test]
    fn a_turning_sun_hands_over_epochs() {
        let mut pages = on_a_planet(0.1);
        let eye = DVec3::new(0.0, 1000.0, 0.0);
        let mut sun = DVec3::new(0.3, 0.8, 0.4).normalize();
        for frame in 0..400 {
            pages.begin(frame, eye, sun, 0);
            pages.plan(frame, true);
            let asking = Asking {
                epoch: pages.current().unwrap().id,
                frame,
                eye_pages: pages.eye_pages(eye),
            };
            pages.asked(&asking, &[]);
            // voxel_craft's day: a turn of the sun in 600 s, 60 frames a
            // second.
            sun = glam::DQuat::from_rotation_y(std::f64::consts::TAU / 36_000.0).mul_vec3(sun);
            assert!(pages.epochs.len() <= 2);
        }
        // The sun turned 0.07 rad: epochs followed it within a few turns.
        let c = pages.current().unwrap();
        assert!(
            c.sun.dot(sun).acos() < 4.0 * TURN,
            "{}",
            c.sun.dot(sun).acos()
        );
    }

    /// The planner's thread plans exactly what the planner does on the
    /// caller's: the same views, epochs and table rows for the same jobs
    /// (a flight with requests, changed and refined boxes and a turning
    /// sun), and its frame reads the near planes traced.
    #[test]
    fn the_planner_thread_plans_what_the_planner_does() {
        let mut thread = SunPlanner::spawn("test", 0.1);
        let mut local = on_a_planet(0.1);
        let mut sun = DVec3::new(0.3, 0.8, 0.4).normalize();
        let job = |frame: u64, eye: DVec3, sun: DVec3, asking: Option<Asking>| {
            let mut words = vec![0u32; LEVELS * (WINDOW * WINDOW) as usize / 32];
            for level in [2usize, 5, 9] {
                for d in -3i32..=3 {
                    let bit = level * (WINDOW * WINDOW) as usize
                        + ((WINDOW / 2 + d) * WINDOW + WINDOW / 2 + (frame as i32 % 5) - 2)
                            as usize;
                    words[bit / 32] |= 1 << (bit % 32);
                }
            }
            let c = eye - DVec3::Y * 1000.0;
            PlanJob {
                frame,
                eye,
                sun,
                turn: TURN,
                volumes: vec![
                    ball(0, 1000.0, DVec3::ZERO, frame as f64 * 0.0001),
                    ball(1, 50.0, DVec3::new(frame as f64, 1100.0, 0.0), 0.0),
                ],
                primary: 0,
                settled: frame > 30,
                asked: asking.into_iter().map(|a| (a, words.clone())).collect(),
                changes: if frame % 7 == 0 {
                    vec![ChangedBox {
                        volume: Some(0),
                        corners: corners(c, c + DVec3::splat(3.0)),
                        off: f64::INFINITY,
                    }]
                } else {
                    Vec::new()
                },
                refined: vec![ChangedBox {
                    volume: Some(0),
                    corners: corners(c - DVec3::splat(20.0), c + DVec3::splat(6.4)),
                    off: 0.2,
                }],
            }
        };
        let mut asking = None;
        for frame in 0..120u64 {
            let eye = DVec3::new(frame as f64 * 3.0, 1000.0, frame as f64 * 1.5);
            let j = job(frame, eye, sun, asking);
            for (a, words) in &j.asked {
                local.asked(a, words);
            }
            local.place(&j.volumes);
            local.invalidate(&j.changes, Stale::Changed);
            local.invalidate(&j.refined, Stale::Coarse);
            local.begin(j.frame, j.eye, j.sun, j.primary);
            let windows = local.plan(j.frame, j.settled);
            let rows = local.take_rows();
            thread.queue(j);
            let planned = loop {
                if let Some(planned) = thread.try_take() {
                    break planned;
                }
                std::thread::yield_now();
            };
            assert_eq!(planned.windows.len(), windows.len(), "frame {frame}");
            for (a, b) in planned.windows.iter().zip(&windows) {
                assert_eq!((a.level, a.origin, &a.pages), (b.level, b.origin, &b.pages));
            }
            assert_eq!(planned.rows, rows, "frame {frame}");
            assert_eq!(
                planned
                    .epochs
                    .iter()
                    .map(|e| (e.id, e.slot))
                    .collect::<Vec<_>>(),
                local
                    .epochs
                    .iter()
                    .map(|e| (e.id, e.slot))
                    .collect::<Vec<_>>()
            );
            for (n, w) in planned.windows.iter().enumerate() {
                thread.traced(w, 500.0 + n as f64);
            }
            asking = Some(Asking {
                epoch: thread.current().unwrap().id,
                frame,
                eye_pages: thread.eye_pages(eye),
            });
            assert_eq!(asking.unwrap().eye_pages, local.eye_pages(eye));
            sun = glam::DQuat::from_rotation_y(0.0005).mul_vec3(sun);
        }
        // A page traced last frame reads its near plane from the eye.
        let eye = DVec3::new(0.0, 1000.0, 0.0);
        let (_, nears) = thread.frame(eye);
        let e = *thread.current().unwrap();
        let resident = local
            .current()
            .unwrap()
            .resident
            .values()
            .copied()
            .collect::<Vec<_>>();
        assert!(resident
            .iter()
            .filter(|&&p| thread.nears[p as usize].0 == e.id)
            .all(|&p| nears[p as usize] == (e.depth(eye) - thread.nears[p as usize].1) as f32));
    }

    /// The planner's CPU in a cruise-like flight (run with --release
    /// --ignored --nocapture): ~3000 pages asked, the atlas full, refined
    /// boxes every frame.
    #[test]
    #[ignore]
    fn planner_cpu_in_a_flight() {
        use std::time::Instant;
        let mut pages = on_a_planet(0.1);
        let sun = DVec3::new(0.3, 0.8, 0.4).normalize();
        let mut parts = [0.0f64; 4];
        let nears = vec![(0u64, 0.0f64); SUN_OCCLUSION_PHYSICAL as usize];
        let frames = 2000;
        for frame in 0..frames {
            let eye = DVec3::new(frame as f64 * 3.0, 1000.0, frame as f64 * 1.5);
            let t = Instant::now();
            pages.begin(frame, eye, sun, 0);
            let asking = Asking {
                epoch: pages.current().unwrap().id,
                frame,
                eye_pages: pages.eye_pages(eye),
            };
            let mut words = vec![0u32; LEVELS * (WINDOW * WINDOW) as usize / 32];
            for level in 0..LEVELS {
                for dy in -7i32..=7 {
                    for dx in -7i32..=7 {
                        if dx * dx + dy * dy <= 49 {
                            let bit = level * (WINDOW * WINDOW) as usize
                                + ((WINDOW / 2 + dy) * WINDOW + WINDOW / 2 + dx) as usize;
                            words[bit / 32] |= 1 << (bit % 32);
                        }
                    }
                }
            }
            let t1 = Instant::now();
            pages.asked(&asking, &words);
            let t2 = Instant::now();
            let boxes: Vec<ChangedBox> = (0..200)
                .map(|i| {
                    let c = eye
                        + DVec3::new(
                            (i % 20) as f64 * 7.0 - 70.0,
                            -1000.0,
                            (i / 20) as f64 * 7.0 - 35.0,
                        );
                    ChangedBox {
                        volume: Some(0),
                        corners: corners(c, c + DVec3::splat(6.4)),
                        off: 0.2,
                    }
                })
                .collect();
            pages.invalidate(&boxes, Stale::Coarse);
            let t3 = Instant::now();
            pages.plan(frame, true);
            let _ = pages.take_rows();
            let t4 = Instant::now();
            let grids: Vec<EpochGrid> = pages.epochs.iter().map(|e| e.grid).collect();
            let _ = super::frame(pages.finest, &grids, &nears, pages.lod_bias, eye);
            let t5 = Instant::now();
            if frame >= frames / 2 {
                for (p, d) in parts
                    .iter_mut()
                    .zip([t2 - t1, t3 - t2, t4 - t3, t5 - t4 + (t1 - t)])
                {
                    *p += d.as_secs_f64() * 1e3 / (frames / 2) as f64;
                }
            }
        }
        let s = pages.stats;
        eprintln!(
            "planner ms a frame: asked {:.3} invalidate {:.3} plan {:.3} frame+begin {:.3}; resident {} asked {} missing {} coarse {}",
            parts[0], parts[1], parts[2], parts[3], s.resident, s.asked, s.missing, s.coarse
        );
    }

    #[test]
    fn lod_bias_caps_working_set_under_atlas_pressure() {
        let mut pages = on_a_planet(0.1);
        let eye = DVec3::new(0.0, 1000.0, 0.0);
        let sun = DVec3::new(0.3, 0.8, 0.4).normalize();
        pages.begin(0, eye, sun, 0);
        let eye_pages = pages.eye_pages(eye);
        let epoch = pages.current().unwrap().id;
        // Ask for 60x60 = 3600 level-0 pages (> ATLAS_HIGH_PAGES = 3072).
        let mut words = vec![0u32; LEVELS * (WINDOW * WINDOW) as usize / 32];
        for dy in -30i32..30 {
            for dx in -30i32..30 {
                let bit = ((WINDOW / 2 + dy) * WINDOW + WINDOW / 2 + dx) as usize;
                words[bit / 32] |= 1 << (bit % 32);
            }
        }
        // Sustained pressure strictly below BIAS_RAISE_HOLD_FRAMES must not raise.
        for frame in 0..u64::from(BIAS_RAISE_HOLD_FRAMES - 1) {
            pages.begin(frame, eye, sun, 0);
            pages.asked(
                &Asking {
                    epoch,
                    frame,
                    eye_pages,
                },
                &words,
            );
            pages.plan(frame, false);
            assert_eq!(
                pages.lod_bias, 0,
                "transient pressure must not overshoot lod_bias"
            );
        }
        // On the BIAS_RAISE_HOLD_FRAMES-th consecutive pressured plan, raise to 1.
        let raise_frame = u64::from(BIAS_RAISE_HOLD_FRAMES - 1);
        pages.begin(raise_frame, eye, sun, 0);
        pages.asked(
            &Asking {
                epoch,
                frame: raise_frame,
                eye_pages,
            },
            &words,
        );
        pages.plan(raise_frame, false);
        assert_eq!(pages.lod_bias, 1, "sustained pressure raises lod_bias");
        assert!(
            pages.stats.asked <= ATLAS_HIGH_PAGES,
            "level-0 requests dropped after raising lod_bias: {}",
            pages.stats.asked
        );
        // Relax promptly back to 0 once recent demand drops below ATLAS_LOW_PAGES
        // (even while older frames' asked entries remain in the 30-frame window).
        let start = u64::from(BIAS_RAISE_HOLD_FRAMES);
        let calm_words = vec![0u32; LEVELS * (WINDOW * WINDOW) as usize / 32];
        for frame in start..=(start + RECENT_DEMAND_FRAMES + u64::from(BIAS_HOLD_FRAMES) + 2) {
            pages.begin(frame, eye, sun, 0);
            pages.asked(
                &Asking {
                    epoch,
                    frame,
                    eye_pages,
                },
                &calm_words,
            );
            pages.plan(frame, false);
        }
        assert_eq!(
            pages.lod_bias, 0,
            "calm frames relax lod_bias promptly back to 0"
        );
    }

    #[test]
    fn lod_bias_ignores_stale_30_frame_union_when_recent_demand_is_low() {
        let mut pages = on_a_planet(0.1);
        let eye = DVec3::new(0.0, 1000.0, 0.0);
        let sun = DVec3::new(0.3, 0.8, 0.4).normalize();
        pages.begin(0, eye, sun, 0);
        let eye_pages = pages.eye_pages(eye);
        let epoch = pages.current().unwrap().id;
        // Frame 0 sweeps across 3600 level-0 pages (kept for ASKED_FRAMES = 30).
        let mut big = vec![0u32; LEVELS * (WINDOW * WINDOW) as usize / 32];
        for dy in -30i32..30 {
            for dx in -30i32..30 {
                let bit = ((WINDOW / 2 + dy) * WINDOW + WINDOW / 2 + dx) as usize;
                big[bit / 32] |= 1 << (bit % 32);
            }
        }
        pages.asked(
            &Asking {
                epoch,
                frame: 0,
                eye_pages,
            },
            &big,
        );
        pages.plan(0, false);
        // Subsequent frames ask for only 100 pages (stale 30-frame union stays
        // > ATLAS_HIGH_PAGES, yet recent demand is well below ATLAS_LOW_PAGES).
        let mut small = vec![0u32; LEVELS * (WINDOW * WINDOW) as usize / 32];
        for dy in -5i32..5 {
            for dx in -5i32..5 {
                let bit = ((WINDOW / 2 + dy) * WINDOW + WINDOW / 2 + dx) as usize;
                small[bit / 32] |= 1 << (bit % 32);
            }
        }
        for frame in 1..=12u64 {
            pages.begin(frame, eye, sun, 0);
            pages.asked(
                &Asking {
                    epoch,
                    frame,
                    eye_pages,
                },
                &small,
            );
            pages.plan(frame, false);
            assert!(!pages.stats.out_of_pages);
            assert_eq!(
                pages.lod_bias, 0,
                "stale LRU entries must not trigger lod_bias on frame {frame}"
            );
        }
    }

    /// A planet that moves and turns takes its pages along: a point of its
    /// ground keeps its texel and its depth under each page's near plane,
    /// and nothing is traced again.
    #[test]
    fn a_planet_carries_its_pages() {
        let mut pages = SunPages::new(1.0);
        let radius = 20_000.0;
        pages.place(&[ball(0, radius, DVec3::ZERO, 0.0)]);
        let ground = DVec3::new(300.0, 19_990.0, -200.0);
        let sun = DVec3::new(0.3, 0.8, 0.4).normalize();
        pages.begin(0, DVec3::new(0.0, 20_500.0, 0.0), sun, 0);
        settle(&mut pages, 0);
        let before = pages.current().unwrap().grid;
        let at = PagePose::new(DVec3::new(5e6, -3e5, 1e4), DQuat::from_rotation_z(1.2));
        pages.place(&[Placed {
            volume: 0,
            transform: at,
            radius: Some(radius),
        }]);
        assert!(changed(&pages).is_empty());
        let after = pages.current().unwrap().grid;
        let moved = at.to_world(ground);
        let (a, b) = (before.across(ground), after.across(moved));
        assert!(
            (a[0] - b[0]).abs() < 1e-6 && (a[1] - b[1]).abs() < 1e-6,
            "{a:?} {b:?}"
        );
        assert!((before.depth(ground) - after.depth(moved)).abs() < 1e-6);
        assert!((after.sun - at.dir_to_world(sun)).length() < 1e-12);
    }

    /// A spin is a turning sun to a planet's pages: they never go stale and
    /// epochs follow it.
    #[test]
    fn a_spinning_planet_hands_over_epochs() {
        let mut pages = SunPages::new(1.0);
        let eye = DVec3::new(0.0, 20_500.0, 0.0);
        let sun = DVec3::new(0.3, 0.8, 0.4).normalize();
        // 0.1 degrees a second, 60 frames a second.
        let step = 0.1f64.to_radians() / 60.0;
        for frame in 0..600 {
            pages.place(&[ball(0, 20_000.0, DVec3::ZERO, frame as f64 * step)]);
            pages.begin(frame, eye, sun, 0);
            assert!(changed(&pages).is_empty(), "frame {frame}");
            pages.plan(frame, true);
            let asking = Asking {
                epoch: pages.current().unwrap().id,
                frame,
                eye_pages: pages.eye_pages(eye),
            };
            pages.asked(&asking, &[]);
            let turned = pages
                .current()
                .unwrap()
                .sun
                .dot(sun)
                .clamp(-1.0, 1.0)
                .acos();
            assert!(
                turned < 4.0 * TURN,
                "frame {frame}: {turned} {:?}",
                pages.stats
            );
        }
        assert!(pages.current().unwrap().id > 2);
    }

    /// Another volume that moves marks the pages under where it was and
    /// where it is, whatever its size, and no others; one that goes, where
    /// it was. A move under a texel marks none until such moves add up.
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
            let shaded = |pages: &SunPages, at: DVec3| {
                let e = pages.current().unwrap();
                let c = e.across(at);
                let under: FxHashSet<PageKey> = e
                    .resident
                    .keys()
                    .filter(|k| {
                        let m = texel(pages.finest, usize::from(k.level)) * f64::from(PAGE);
                        let gap = |i: usize| {
                            let lo = f64::from(k.page[i]) * m;
                            c[i] - c[i].clamp(lo, lo + m)
                        };
                        gap(0).hypot(gap(1)) <= radius
                    })
                    .copied()
                    .collect();
                under
            };
            // Over the eye: every page around it, and those it left.
            pages.place(&[planet, ball(1, radius, over, 0.0)]);
            let expected: FxHashSet<PageKey> = &shaded(&pages, far) | &shaded(&pages, over);
            assert!(!expected.is_empty());
            assert_eq!(changed(&pages), expected, "radius {radius}");
            settle(&mut pages, 0);
            // Less than a texel, then again and again.
            let still = pages.finest * STILL;
            let step = DVec3::X * still * 0.4;
            pages.place(&[planet, ball(1, radius, over + step, 0.0)]);
            pages.place(&[planet, ball(1, radius, over + step * 2.0, 0.0)]);
            assert!(changed(&pages).is_empty());
            pages.place(&[planet, ball(1, radius, over + step * 3.0, 0.0)]);
            assert!(!changed(&pages).is_empty());
            settle(&mut pages, 0);
            pages.place(&[planet]);
            assert_eq!(changed(&pages), shaded(&pages, over + step * 3.0));
        }
    }

    /// The eye nearer another volume: pages fixed to it take over once they
    /// are traced, and the volume left behind may then move freely.
    #[test]
    fn the_nearest_volume_takes_over_the_pages() {
        let sun = DVec3::new(0.3, 0.8, 0.4).normalize();
        let mut pages = SunPages::new(1.0);
        let moon = DVec3::new(9000.0, 0.0, 0.0);
        let volumes = [ball(0, 1000.0, DVec3::ZERO, 0.0), ball(1, 300.0, moon, 0.5)];
        let eye = DVec3::new(0.0, 1000.0, 0.0);
        pages.place(&volumes);
        pages.begin(0, eye, sun, 0);
        settle(&mut pages, 0);
        let eye = moon + DVec3::Y * 310.0;
        for frame in 1..=200 {
            pages.place(&volumes);
            pages.begin(frame, eye, sun, 1);
            pages.plan(frame, true);
        }
        assert_eq!(pages.epochs.len(), 1);
        let e = pages.current().unwrap();
        assert_eq!(e.volume, 1);
        assert!((e.sun - sun).length() < 1e-12);
    }

    /// A box in the world's frame (a mesh caster: no volume) stales the
    /// pages over it, with no volume placed at all.
    #[test]
    fn a_world_box_stales_the_pages_over_it() {
        let mut pages = SunPages::new(0.1);
        let eye = DVec3::new(0.0, 2.0, 0.0);
        pages.begin(0, eye, DVec3::Y, 0);
        settle(&mut pages, 0);
        // Placing no bodies leaves a world-fixed epoch's pages as they are.
        pages.place(&[]);
        assert!(changed(&pages).is_empty());
        pages.invalidate(
            &[ChangedBox {
                volume: None,
                corners: corners(eye - DVec3::splat(0.5), eye + DVec3::splat(0.5)),
                off: f64::INFINITY,
            }],
            Stale::Changed,
        );
        let stale = changed(&pages);
        assert!(!stale.is_empty());
        let e = pages.current().unwrap();
        let a = e.across(eye);
        assert!(stale.iter().any(|k| {
            let m = texel(pages.finest, usize::from(k.level)) * f64::from(PAGE);
            (0..2).all(|i| (a[i] / m).floor() as i32 == k.page[i])
        }));
    }

    /// [`a_terrain_is_planned_as_recorded`]'s digest.
    const TERRAIN_FLIGHT: u64 = 0x1f05_5680_cd67_9967;

    /// The next plan of `thread`, waited for.
    fn planned_by(thread: &mut SunPlanner) -> Planned {
        loop {
            if let Some(planned) = thread.try_take() {
                return planned;
            }
            std::thread::yield_now();
        }
    }

    /// Frame `frame` of a flight over a planet with chunks dug and refined
    /// under it and the sun turning, `asking` the pages the frame before
    /// asked for. (No sines: the same numbers on every machine.)
    fn flight(frame: u64, asking: Option<Asking>) -> PlanJob {
        let eye = flight_eye(frame);
        let mut words = vec![0u32; LEVELS * (WINDOW * WINDOW) as usize / 32];
        for level in [0usize, 2, 5, 9] {
            for d in -6i32..=6 {
                let bit = level * (WINDOW * WINDOW) as usize
                    + ((WINDOW / 2 + d) * WINDOW + WINDOW / 2 + d / 2) as usize;
                words[bit / 32] |= 1 << (bit % 32);
            }
        }
        let under = eye - DVec3::Y * 2.0;
        let changed = |half: f64, off: f64| ChangedBox {
            volume: Some(0),
            corners: corners(under - DVec3::splat(half), under + DVec3::splat(half)),
            off,
        };
        PlanJob {
            frame,
            eye,
            sun: DVec3::new(0.3 + frame as f64 * 5e-5, 0.8, 0.4).normalize(),
            turn: TURN,
            volumes: vec![ball(0, 1000.0, DVec3::ZERO, 0.0)],
            primary: 0,
            settled: frame % 100 > 60,
            asked: asking.into_iter().map(|a| (a, words.clone())).collect(),
            changes: if frame % 7 == 0 {
                vec![changed(1.5, f64::INFINITY)]
            } else {
                Vec::new()
            },
            refined: if frame % 3 == 0 {
                vec![changed(10.0, 0.2)]
            } else {
                Vec::new()
            },
        }
    }

    fn flight_eye(frame: u64) -> DVec3 {
        DVec3::new(frame as f64 * 0.7, 1002.0, frame as f64 * 0.3)
    }

    /// A terrain alone gets the pages recorded for this flight: the same
    /// views, pages, physical pages, table rows and epochs, frame for frame.
    /// (The digest was Plugin_Voxel 7ee24e0's planner's until epochs led a
    /// steadily turning sun and view blocks were centred on the anchor,
    /// which the flight's turning sun and pages both show.)
    #[test]
    fn a_terrain_is_planned_as_recorded() {
        let mut thread = SunPlanner::spawn("test", 0.1);
        let mut digest = 0xcbf2_9ce4_8422_2325u64;
        let mut mix = |v: u64| {
            for b in v.to_le_bytes() {
                digest = (digest ^ u64::from(b)).wrapping_mul(0x100_0000_01b3);
            }
        };
        let (mut asking, mut traced, mut last_epoch) = (None, 0, 0);
        for frame in 0..600u64 {
            thread.queue(flight(frame, asking));
            let planned = planned_by(&mut thread);
            mix(planned.windows.len() as u64);
            for w in &planned.windows {
                mix(u64::from(w.level));
                mix(w.origin[0] as u64);
                mix(w.origin[1] as u64);
                for (key, physical) in &w.pages {
                    mix(u64::from(key.level));
                    mix(key.page[0] as u64);
                    mix(key.page[1] as u64);
                    mix(u64::from(*physical));
                }
                traced += w.pages.len();
                thread.traced(w, 500.0);
            }
            for (from, words) in &planned.rows {
                mix(*from as u64);
                words.iter().for_each(|&w| mix(u64::from(w)));
            }
            for e in &planned.epochs {
                mix(e.id);
                mix(e.slot as u64);
                last_epoch = last_epoch.max(e.id);
            }
            mix(u64::from(planned.lod_bias));
            asking = Some(Asking {
                epoch: thread.current().unwrap().id,
                frame,
                eye_pages: thread.eye_pages(flight_eye(frame)),
            });
        }
        // The flight does what it is for: pages drawn, the sun handed on.
        assert!(traced > 1000 && last_epoch > 5, "{traced} {last_epoch}");
        assert_eq!(digest, TERRAIN_FLIGHT, "{digest:#x}");
    }

    /// The table a GPU would hold after uploading `rows` over `gpu`.
    fn upload(gpu: &mut [u32], rows: &[(usize, Vec<u32>)]) {
        for (from, words) in rows {
            gpu[*from..from + words.len()].copy_from_slice(words);
        }
    }

    /// A planner started again owns none of the old one's pages: until its
    /// first plan readers get no epoch, that plan writes the whole table (the
    /// GPU's old entries name physical pages now given out again), and its
    /// epochs' ids come after the old ones (requests on their way back name
    /// those).
    #[test]
    fn a_restarted_planner_replaces_the_whole_table() {
        let mut thread = SunPlanner::spawn("test", 0.1);
        let mut gpu = vec![0u32; SUN_OCCLUSION_TABLE_WORDS as usize];
        let (mut asking, mut old_id) = (None, 0);
        for frame in 0..200u64 {
            thread.queue(flight(frame, asking));
            let planned = planned_by(&mut thread);
            upload(&mut gpu, &planned.rows);
            old_id = planned.epochs.iter().map(|e| e.id).fold(old_id, u64::max);
            asking = Some(Asking {
                epoch: thread.current().unwrap().id,
                frame,
                eye_pages: thread.eye_pages(flight_eye(frame)),
            });
        }
        assert!(old_id > 0 && gpu.iter().any(|&w| w != 0));

        thread.handle_disconnect(None);
        let (none, _) = thread.frame(flight_eye(200));
        assert!(none.epochs.iter().all(|e| e.right[3] == 0.0));

        thread.queue(flight(200, asking));
        let planned = planned_by(&mut thread);
        upload(&mut gpu, &planned.rows);
        let mut new = SunPages::new(0.1);
        let job = flight(200, None);
        new.place(&job.volumes);
        new.begin(job.frame, job.eye, job.sun, job.primary);
        new.plan(job.frame, job.settled);
        assert!(gpu == new.table, "old entries are left in the table");
        assert!(planned.epochs.iter().all(|e| e.id > old_id));
    }

    /// The thread stops after sending a plan, found out while handing it the
    /// next job: that plan is the old planner's, and is not taken.
    #[test]
    fn the_last_plan_of_a_stopped_planner_is_dropped() {
        let mut thread = SunPlanner::spawn("test", 0.1);
        thread.queue(flight(0, None));
        thread.queue(flight(1, None));
        // The thread ends once it has sent the plan of the job it has.
        thread.jobs = std::sync::mpsc::channel().0;
        while thread.restarts == 0 {
            assert!(thread.try_take().is_none());
            std::thread::yield_now();
        }
        assert!(thread.current().is_none());
        // The next is the new planner's: one epoch, past the dropped plan's.
        let ids: Vec<u64> = planned_by(&mut thread)
            .epochs
            .iter()
            .map(|e| e.id)
            .collect();
        assert_eq!(ids, [1]);
    }

    /// Terrain coming to pages made for mesh casters plans them again from
    /// nothing at its own texels, with the job that was waiting; terrain's
    /// pages keep theirs.
    #[test]
    fn terrain_takes_over_a_planner_made_for_meshes() {
        let mut thread = SunPlanner::spawn_without_terrain("test");
        let mut gpu = vec![0u32; SUN_OCCLUSION_TABLE_WORDS as usize];
        let mut old_id = 0;
        for frame in 0..200u64 {
            thread.queue(flight(frame, None));
            let planned = planned_by(&mut thread);
            upload(&mut gpu, &planned.rows);
            old_id = planned.epochs.iter().map(|e| e.id).fold(old_id, u64::max);
        }
        assert!(gpu.iter().any(|&w| w != 0));

        // One job on the thread, one waiting.
        thread.queue(flight(200, None));
        thread.queue(flight(201, None));
        assert!(thread.take_terrain(0.1));
        assert!(thread.current().is_none(), "the meshes' epochs are gone");
        assert_eq!(thread.finest, SunPages::new(0.1).finest);

        let planned = planned_by(&mut thread);
        upload(&mut gpu, &planned.rows);
        let mut new = SunPages::new(0.1);
        new.layers = TERRAIN.with(MESHES);
        let job = flight(201, None);
        new.place(&job.volumes);
        new.begin(job.frame, job.eye, job.sun, job.primary);
        new.plan(job.frame, job.settled);
        assert!(gpu == new.table, "old entries are left in the table");
        assert!(planned.epochs.iter().all(|e| e.id > old_id));
        assert!(!planned.windows.is_empty());
        assert!(planned
            .windows
            .iter()
            .all(|w| w.layers() == TERRAIN.with(MESHES)));

        assert!(!thread.take_terrain(1.0));
        assert_eq!(thread.finest, SunPages::new(0.1).finest);
    }

    /// A planner whose thread is started again plans at the same texel size.
    #[test]
    fn a_restarted_planner_keeps_its_texels() {
        let mut thread = SunPlanner::spawn("test", 0.1);
        thread.handle_disconnect(None);
        let mut local = SunPages::new(0.1);
        // (The first upload after a restart is the whole table.)
        let mut gpu = vec![0u32; SUN_OCCLUSION_TABLE_WORDS as usize];
        // The eye away from the anchor the second frame: which pages surround
        // it then depends on the texel size.
        // (Enough frames that the fine levels are planned: 100 m from the
        // anchor is the same page of a coarse level at either texel size, and
        // two plans reach only the two coarsest.)
        for frame in 0..48u64 {
            let eye = DVec3::new(if frame == 0 { 0.0 } else { 100.0 }, 2.0, 0.0);
            thread.queue(PlanJob {
                frame,
                eye,
                sun: DVec3::Y,
                turn: TURN,
                volumes: Vec::new(),
                primary: 0,
                settled: true,
                asked: Vec::new(),
                changes: Vec::new(),
                refined: Vec::new(),
            });
            let planned = loop {
                if let Some(planned) = thread.try_take() {
                    break planned;
                }
                std::thread::yield_now();
            };
            local.begin(frame, eye, DVec3::Y, 0);
            local.plan(frame, true);
            upload(&mut gpu, &planned.rows);
            assert!(gpu == local.table, "frame {frame}");
        }
    }

    /// The corners' extent across the sun (m from the anchor, along right
    /// and down), as [`SunPages::invalidate`] takes a box.
    fn extent(e: &EpochGrid, b: &ChangedBox) -> [[f64; 2]; 2] {
        let across = b.corners.map(|c| e.across(c));
        let along =
            |i: usize, f: fn(f64, f64) -> f64| across.iter().map(|a| a[i]).reduce(f).unwrap();
        [
            [along(0, f64::min), along(1, f64::min)],
            [along(0, f64::max), along(1, f64::max)],
        ]
    }

    /// A moved mesh caster is two boxes of the world's frame, where it was
    /// and where it is: the pages under either are drawn again, in their
    /// physical pages, and no others.
    #[test]
    fn a_caster_that_moves_redraws_the_pages_where_it_was_and_is() {
        let mut pages = SunPages::new(0.1);
        let eye = DVec3::new(0.0, 2.0, 0.0);
        pages.begin(0, eye, DVec3::Y, 0);
        let (right, asking) = {
            let e = pages.current().unwrap();
            let asking = Asking {
                epoch: e.id,
                frame: 0,
                eye_pages: pages.eye_pages(eye),
            };
            (e.axes[0], asking)
        };
        // Level 0 pages (2 m here) 30 m to each side of the eye.
        let mut words = vec![0u32; LEVELS * (WINDOW * WINDOW) as usize / 32];
        for dx in [-15i32, 15] {
            let bit = (WINDOW / 2 * WINDOW + WINDOW / 2 + dx) as usize;
            words[bit / 32] |= 1 << (bit % 32);
        }
        pages.asked(&asking, &words);
        settle(&mut pages, 0);

        let caster = |at: DVec3| ChangedBox {
            volume: None,
            corners: corners(at - DVec3::splat(0.5), at + DVec3::splat(0.5)),
            off: f64::INFINITY,
        };
        let moved = [caster(eye), caster(eye + right * 30.0)];
        let e = pages.current().unwrap();
        let under = |k: &PageKey| {
            let m = texel(pages.finest, usize::from(k.level)) * f64::from(PAGE);
            moved.iter().any(|b| {
                let [lo, hi] = extent(e, b);
                (0..2).all(|i| {
                    ((lo[i] / m).floor() as i32..=(hi[i] / m).floor() as i32).contains(&k.page[i])
                })
            })
        };
        let expected: FxHashSet<PageKey> = e.resident.keys().copied().filter(under).collect();
        let held = e.resident.clone();
        let there = PageKey {
            level: 0,
            page: [15, 0],
        };
        let elsewhere = PageKey {
            level: 0,
            page: [-15, 0],
        };
        assert!(expected.contains(&there) && !expected.contains(&elsewhere));
        assert!(held.contains_key(&elsewhere));

        pages.invalidate(&moved, Stale::Changed);
        assert_eq!(changed(&pages), expected);
        // Readers are told which, until they are drawn.
        let told = |pages: &SunPages, k: &PageKey| {
            let slot = pages.current().unwrap().slot;
            let entry = pages.table[sun_occlusion_table_index(slot, usize::from(k.level), k.page)];
            entry & SUN_OCCLUSION_CHANGED != 0
        };
        assert!(held.keys().all(|k| told(&pages, k) == expected.contains(k)));

        let mut drawn = FxHashMap::default();
        loop {
            let windows = pages.plan(0, true);
            if windows.is_empty() {
                break;
            }
            drawn.extend(windows.into_iter().flat_map(|w| w.pages));
        }
        assert!(drawn.contains_key(&there) && !drawn.contains_key(&elsewhere));
        assert!(drawn
            .iter()
            .all(|(k, p)| expected.contains(k) && held.get(k) == Some(p)));
        assert!(!drawn.keys().any(|k| told(&pages, k)));
    }

    /// Plans until nothing is left to trace, returning what was filled.
    fn drain(pages: &mut SunPages, frame: u64, settled: bool) -> Vec<(PageKey, SunLayers)> {
        let mut filled = Vec::new();
        loop {
            let views = pages.plan(frame, settled);
            if views.is_empty() {
                return filled;
            }
            for v in &views {
                assert_eq!(v.pages.len(), v.fill.len());
                filled.extend(v.pages.iter().map(|p| p.0).zip(v.fill.iter().copied()));
            }
        }
    }

    const TERRAIN: SunLayers = SunLayers::only(SunLayer::Terrain);
    const MESHES: SunLayers = SunLayers::only(SunLayer::Meshes);

    /// Settled pages on the planet around `EYE`, terrain and meshes in them.
    fn shared_pages() -> SunPages {
        let mut pages = on_a_planet(0.1);
        take(&mut pages, |r| r.add_filler(SunLayer::Meshes));
        pages.begin(0, EYE, DVec3::new(0.3, 0.8, 0.4).normalize(), 0);
        let filled = drain(&mut pages, 0, true);
        assert!(!filled.is_empty());
        assert!(filled.iter().all(|f| f.1 == TERRAIN.with(MESHES)));
        pages
    }

    const EYE: DVec3 = DVec3::new(0.0, 1000.0, 0.0);

    fn take(pages: &mut SunPages, report: impl FnOnce(&SunPageReports)) {
        let reports = SunPageReports::default();
        report(&reports);
        let mut reported = Reported::default();
        reports.take_into(&mut reported);
        pages.take_reports(&reported);
    }

    fn cube(at: DVec3) -> [DVec3; 8] {
        corners(at - DVec3::splat(0.5), at + DVec3::splat(0.5))
    }

    #[test]
    fn a_filler_that_comes_fills_only_its_own_layer() {
        let mut pages = on_a_planet(0.1);
        pages.begin(0, EYE, DVec3::new(0.3, 0.8, 0.4).normalize(), 0);
        let terrain = drain(&mut pages, 0, true);
        assert!(terrain.iter().all(|f| f.1 == TERRAIN));
        take(&mut pages, |r| r.add_filler(SunLayer::Meshes));
        let meshes = drain(&mut pages, 0, false);
        assert_eq!(meshes.len(), terrain.len());
        assert!(meshes.iter().all(|f| f.1 == MESHES));
    }

    #[test]
    fn a_moved_mesh_does_not_trace_terrain_again() {
        let mut pages = shared_pages();
        let under = EYE - DVec3::Y * 2.0;
        take(&mut pages, |r| {
            r.changed(SunLayer::Meshes, Some(0), Some(cube(under)), None)
        });
        let filled = drain(&mut pages, 0, true);
        assert!(!filled.is_empty());
        assert!(filled.iter().all(|f| f.1 == MESHES));
        take(&mut pages, |r| {
            r.changed(SunLayer::Terrain, Some(0), Some(cube(under)), None)
        });
        let filled = drain(&mut pages, 0, true);
        assert!(!filled.is_empty());
        assert!(filled.iter().all(|f| f.1 == TERRAIN));
    }

    #[test]
    fn a_refined_cut_waits_while_a_mesh_moves() {
        let mut pages = shared_pages();
        let under = EYE - DVec3::Y * 2.0;
        let refined = ChangedBox {
            volume: Some(0),
            corners: cube(under),
            off: 0.0,
        };
        pages.invalidate(&[refined], Stale::Coarse);
        take(&mut pages, |r| {
            r.changed(SunLayer::Meshes, Some(0), None, Some(cube(under)))
        });
        let moving = pages.plan(0, false);
        assert!(!moving.is_empty() && moving.iter().all(|v| v.layers() == MESHES));
        // The terrain's refresh is still owed to the pages the mesh took.
        let settled = drain(&mut pages, 0, true);
        for &(key, _) in moving.iter().flat_map(|v| &v.pages) {
            let terrain = |f: &(PageKey, SunLayers)| f.0 == key && f.1.contains(SunLayer::Terrain);
            assert!(settled.iter().any(terrain), "{key:?}");
        }
    }

    #[test]
    fn both_boxes_of_a_move_are_reported_and_not_what_lies_between() {
        let reports = SunPageReports::default();
        let (a, b) = (cube(DVec3::ZERO), cube(DVec3::X * 100.0));
        reports.changed(SunLayer::Meshes, None, Some(a), Some(b));
        reports
            .clone()
            .changed(SunLayer::Meshes, None, Some(a), Some(a));
        let mut reported = Reported::default();
        reports.take_into(&mut reported);
        let boxes = &reported.layers[SunLayer::Meshes as usize].boxes;
        let got: Vec<_> = boxes.iter().map(|b| b.corners).collect();
        assert_eq!(got, [a, b, a]);
        assert!(reported.layers[SunLayer::Terrain as usize].boxes.is_empty());
    }

    #[test]
    fn too_many_boxes_merge_into_one_a_body_across_frames() {
        let reports = SunPageReports::default();
        let mut reported = Reported::default();
        // Three frames' reports, gathered while the planner is busy.
        for frame in 0..3 {
            for i in 0..MAX_CHANGED_BOXES / 2 {
                let at = DVec3::new((frame * 1000 + i) as f64, 0.0, 0.0);
                reports.changed(SunLayer::Meshes, Some((i % 2) as u16), None, Some(cube(at)));
            }
            reports.take_into(&mut reported);
        }
        let meshes = &reported.layers[SunLayer::Meshes as usize];
        assert!(!meshes.all);
        assert_eq!(meshes.boxes.len(), 2);
        let hi = meshes.boxes.iter().flat_map(|b| b.corners).map(|c| c.x);
        let last = (2000 + MAX_CHANGED_BOXES / 2 - 1) as f64 + 0.5;
        assert_eq!(hi.fold(f64::NEG_INFINITY, f64::max), last);
        // More bodies than that: every page of the layer.
        for body in 0..=MAX_CHANGED_BOXES {
            reports.changed(SunLayer::Meshes, Some(body as u16), None, Some(cube(EYE)));
        }
        reports.take_into(&mut reported);
        let meshes = &reported.layers[SunLayer::Meshes as usize];
        assert!(meshes.all && meshes.boxes.is_empty());
    }

    #[test]
    fn a_box_that_cannot_be_placed_fills_the_whole_layer_again() {
        let mut nowhere = cube(EYE);
        nowhere[3].y = f64::NAN;
        for (body, corners) in [(Some(9), cube(EYE)), (Some(0), nowhere)] {
            let mut pages = shared_pages();
            let resident = pages.current().unwrap().resident.len();
            take(&mut pages, |r| {
                r.changed(SunLayer::Meshes, body, None, Some(corners))
            });
            let filled = drain(&mut pages, 0, true);
            assert_eq!(filled.len(), resident);
            assert!(filled.iter().all(|f| f.1 == MESHES));
        }
    }

    /// A planner with `layers`, to record draws with.
    fn recorder(layers: SunLayers) -> SunPlanner {
        let mut planner = SunPlanner::spawn("test", 0.1);
        planner.layers = layers;
        planner
    }

    fn view(pages: &[(u16, SunLayers)]) -> Window {
        Window {
            level: 0,
            origin: [0, 0],
            pages: pages
                .iter()
                .map(|&(p, _)| {
                    let page = [i32::from(p), 0];
                    (PageKey { level: 0, page }, p)
                })
                .collect(),
            fill: pages.iter().map(|p| p.1).collect(),
        }
    }

    fn reaching(terrain: f64, meshes: f64) -> impl Fn(SunLayer) -> Option<DepthRange> {
        move |layer| {
            let near = match layer {
                SunLayer::Terrain => terrain,
                SunLayer::Meshes => meshes,
            };
            Some(DepthRange {
                near,
                far: -near / 10.0,
            })
        }
    }

    #[test]
    fn the_near_plane_is_the_widest_of_every_filler() {
        let both = TERRAIN.with(MESHES);
        let mut planner = recorder(both);
        let draws = planner.draws(&view(&[(0, both), (1, both)]), reaching(10.0, 80.0));
        assert_eq!(draws.len(), 1);
        assert_eq!((draws[0].near, draws[0].far), (80.0, -8.0));
        assert_eq!(planner.nears[0].1, 80.0);
    }

    #[test]
    fn a_layer_filled_alone_keeps_the_plane_until_a_caster_reaches_past_it() {
        let both = TERRAIN.with(MESHES);
        let mut planner = recorder(both);
        planner.draws(&view(&[(0, both)]), reaching(50.0, 20.0));
        planner.draws(&view(&[(1, both)]), reaching(30.0, 20.0));
        // Lower casters: each page's terrain keeps its own plane.
        let draws = planner.draws(&view(&[(0, MESHES), (1, MESHES)]), reaching(10.0, 25.0));
        assert_eq!(
            draws.iter().map(|d| d.near).collect::<Vec<_>>(),
            [50.0, 30.0]
        );
        assert!(draws.iter().all(|d| d.window.fill == [MESHES]));
        // A tall mesh: the plane rises, and the terrain is traced from it.
        let draws = planner.draws(&view(&[(0, MESHES), (1, MESHES)]), reaching(10.0, 90.0));
        assert_eq!(draws.len(), 1);
        assert_eq!(draws[0].near, 90.0);
        assert_eq!(draws[0].window.fill, [both, both]);
    }

    #[test]
    fn a_layer_with_nothing_over_the_page_holds_no_plane_down() {
        let both = TERRAIN.with(MESHES);
        let mut planner = recorder(both);
        let meshes_only = |l: SunLayer| (l == SunLayer::Meshes).then(|| reaching(0.0, 5.0)(l))?;
        planner.draws(&view(&[(0, both)]), meshes_only);
        // The terrain's layer is empty there, so a taller mesh redraws the
        // meshes alone.
        let draws = planner.draws(&view(&[(0, MESHES)]), |l| {
            (l == SunLayer::Meshes).then(|| reaching(0.0, 90.0)(l))?
        });
        assert_eq!(draws[0].near, 90.0);
        assert_eq!(draws[0].window.fill, [MESHES]);
    }

    #[test]
    fn a_level_without_terrain_is_planned_for_meshes() {
        let mut planner = SunPlanner::spawn_without_terrain("test");
        assert_eq!(planner.finest, MESH_FINEST_TEXEL);
        let job = |frame, asked| PlanJob {
            frame,
            eye: DVec3::ZERO,
            sun: DVec3::Y,
            turn: TURN,
            volumes: Vec::new(),
            primary: 0,
            settled: true,
            asked,
            changes: Vec::new(),
            refined: Vec::new(),
        };
        planner.queue(job(0, Vec::new()));
        let mut planned = planned_by(&mut planner);
        let mut frame = 1;
        while !planned.windows.is_empty() {
            assert!(planned.windows.iter().all(|w| w.layers() == MESHES));
            planner.queue(job(frame, Vec::new()));
            planned = planned_by(&mut planner);
            frame += 1;
        }
        // What a host reports reaches the next plan.
        let under = cube(DVec3::ZERO);
        planner
            .reports
            .changed(SunLayer::Meshes, None, Some(under), None);
        planner.queue(job(frame, Vec::new()));
        let planned = planned_by(&mut planner);
        assert!(!planned.windows.is_empty());
        assert!(planned.windows.iter().all(|w| w.layers() == MESHES));
    }
}
