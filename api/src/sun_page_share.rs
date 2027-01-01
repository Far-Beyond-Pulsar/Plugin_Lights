//! The sun's pages of one view's graph, held by everyone who fills them: one
//! atlas, one page table and one planner, however many fillers there are.
//!
//! A filler that lets its hold go takes what it drew with it: with the last
//! hold of its layer, the pages stop being filled for it.
//!
//! A graph keeps one [`SunPagesSlot`] among what its build shares
//! (`BuildEnv::shared`), and each filler takes the slot's pages from it
//! ([`SunPagesSlot::for_terrain`], [`SunPagesSlot::for_meshes`]). The first
//! makes them, the last to drop them frees them. It needs no other node to
//! have built first, nor the lights' feature to be on: a level without the
//! lights plugin has the pages its terrain asks for. Each view's graph has its
//! own slot, so viewports never share pages.

use crate::sun_page_manager::{SunFrame, SunPageManager, SunPageResources, SunReach};
use crate::sun_pages::{EpochGrid, PagePose, PlanJob};
use crate::{DepthRange, SunLayer};
use glam::DVec3;
use std::sync::{Arc, Mutex, MutexGuard, PoisonError, Weak};

struct Shared {
    device: wgpu::Device,
    resources: SunPageResources,
    manager: Mutex<SunPageManager>,
}

/// One filler's hold, until the last clone of its [`SunPages`] is dropped.
struct Hold {
    shared: Arc<Shared>,
    layer: SunLayer,
}

impl Drop for Hold {
    fn drop(&mut self) {
        lock(&self.shared).leave(self.layer);
    }
}

fn lock(shared: &Shared) -> MutexGuard<'_, SunPageManager> {
    shared
        .manager
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
}

/// A filler's hold on the pages. Its resources are read without locking. A
/// clone is the same filler; drop none while holding [`Self::lock`].
#[derive(Clone)]
pub struct SunPages(Arc<Hold>);

impl SunPages {
    fn new(shared: Arc<Shared>, layer: SunLayer) -> Self {
        lock(&shared).join(&shared.device, layer);
        Self(Arc::new(Hold { shared, layer }))
    }

    /// The manager, for what is not a frame's step; not to be held while
    /// another filler runs.
    pub fn lock(&self) -> MutexGuard<'_, SunPageManager> {
        lock(&self.0.shared)
    }

    /// Whether `other` holds the same pages.
    pub fn same(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.0.shared, &other.0.shared)
    }

    /// Frame `frame`'s draws for this filler, the frame's steps run if it is
    /// this one's to run them (see [`crate::SunPageManager`]'s module). None:
    /// nothing for it to fill. `job`, `place` (a volume's place now) and
    /// `reach` (how far its own casters reach) are used where it runs them;
    /// `reach` must not lock the pages.
    pub fn begin_frame(
        &self,
        frame: u64,
        encoder: &mut helio_core::CommandRecorder<'_>,
        job: PlanJob,
        place: impl Fn(u16) -> Option<PagePose>,
        reach: impl FnMut(&EpochGrid, [f64; 2], [f64; 2]) -> Option<DepthRange>,
    ) -> Option<Arc<SunFrame>> {
        self.lock()
            .begin_frame(self.0.layer, frame, encoder, job, place, reach)
    }

    /// Records frame `frame`'s upload for the eye at `eye` (world), if this
    /// filler ran the frame. The caller flushes `uploads`.
    pub fn end_frame(
        &self,
        encoder: &mut helio_core::CommandRecorder<'_>,
        uploads: &helio_core::upload::FrameUploads,
        eye: DVec3,
        frame: u64,
    ) {
        self.lock()
            .end_frame(self.0.layer, encoder, uploads, eye, frame);
    }

    /// The last frame recorded has been submitted.
    pub fn submitted(&self) {
        self.lock().submitted(self.0.layer);
    }

    /// How far this filler's casters reach, for the frames another runs:
    /// say it before the runner records, and again when the casters change.
    pub fn set_reach(&self, reach: SunReach) {
        self.lock().set_reach(self.0.layer, reach);
    }
}

impl std::ops::Deref for SunPages {
    type Target = SunPageResources;

    fn deref(&self) -> &SunPageResources {
        &self.0.shared.resources
    }
}

/// Where one graph's fillers find its pages. It does not keep them alive.
///
/// Fillers take the pages in a frame (`prepare` or `execute`), not while the
/// graph builds: a rebuilt graph's slot is handed the running pages
/// ([`Self::adopt`]) before its first frame.
#[derive(Clone, Default)]
pub struct SunPagesSlot(Arc<Mutex<Weak<Shared>>>);

impl SunPagesSlot {
    fn held(&self) -> MutexGuard<'_, Weak<Shared>> {
        self.0.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// The pages for terrain whose finest detail is `voxel` m.
    ///
    /// Pages made for meshes alone are planned again from nothing at the
    /// terrain's texels. Pages terrain already made keep theirs, and are
    /// traced again: the new terrain holds nothing in them yet.
    pub fn for_terrain(&self, device: &wgpu::Device, voxel: f64) -> SunPages {
        self.take(
            device,
            SunLayer::Terrain,
            || SunPageManager::new(device, "lights", voxel),
            |manager| manager.take_terrain(voxel),
        )
    }

    /// The pages for mesh casters. Take them once and keep them: each call
    /// is a filler that holds nothing yet.
    pub fn for_meshes(&self, device: &wgpu::Device) -> SunPages {
        self.take(
            device,
            SunLayer::Meshes,
            || SunPageManager::new_without_terrain(device, "lights"),
            |manager| manager.reports().add_filler(SunLayer::Meshes),
        )
    }

    fn take(
        &self,
        device: &wgpu::Device,
        layer: SunLayer,
        make: impl FnOnce() -> SunPageManager,
        join: impl FnOnce(&mut SunPageManager),
    ) -> SunPages {
        let mut held = self.held();
        // Pages of a lost device are no use on the next one.
        if let Some(shared) = held.upgrade().filter(|s| s.device == *device) {
            join(&mut lock(&shared));
            return SunPages::new(shared, layer);
        }
        let manager = make();
        let shared = Arc::new(Shared {
            device: device.clone(),
            resources: manager.resources().clone(),
            manager: Mutex::new(manager),
        });
        *held = Arc::downgrade(&shared);
        SunPages::new(shared, layer)
    }

    /// The pages' resources for a reader, without holding them; none while no
    /// filler does.
    pub fn resources(&self) -> Option<SunPageResources> {
        self.held().upgrade().map(|shared| shared.resources.clone())
    }

    /// Puts pages a filler kept through a graph rebuild into the new graph's
    /// slot, so its other fillers find them.
    pub fn adopt(&self, pages: &SunPages) {
        *self.held() = Arc::downgrade(&pages.0.shared);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn device() -> wgpu::Device {
        wgpu::Device::noop(&Default::default()).0
    }

    /// The finest texel (m) the pages are planned at.
    fn finest(pages: &SunPages) -> f64 {
        pages.lock().texel(0)
    }

    #[test]
    fn every_filler_of_a_graph_holds_the_same_pages() {
        let device = device();
        let slot = SunPagesSlot::default();
        let terrain = slot.for_terrain(&device, 0.1);
        let meshes = slot.clone().for_meshes(&device);
        assert!(terrain.same(&meshes));
        assert_eq!(terrain.atlas(), meshes.atlas());
        assert_eq!(terrain.pages_buffer(), meshes.pages_buffer());
        assert_eq!(finest(&meshes), 0.03125);
    }

    #[test]
    fn the_mesh_layer_comes_with_the_first_mesh_filler() {
        let device = device();
        let slot = SunPagesSlot::default();
        let terrain = slot.for_terrain(&device, 0.1);
        assert!(terrain.mesh_atlas().is_none());
        let meshes = slot.for_meshes(&device);
        let (atlas, _) = meshes.mesh_atlas().expect("a layer to fill");
        assert_eq!(atlas.size(), terrain.atlas().size());
        // Terrain's hold, handed out before, sees it too.
        assert_eq!(terrain.mesh_atlas().map(|m| m.0), Some(atlas));
        assert!(slot.resources().is_some_and(|r| r.mesh_atlas().is_some()));
        drop(meshes);
        assert!(terrain.mesh_atlas().is_none());
    }

    #[test]
    fn graphs_do_not_share_pages() {
        let device = device();
        let one = SunPagesSlot::default().for_terrain(&device, 0.1);
        let other = SunPagesSlot::default().for_terrain(&device, 0.1);
        assert!(!one.same(&other));
        assert_ne!(one.atlas(), other.atlas());
    }

    #[test]
    fn terrain_after_meshes_sets_the_finest_texel() {
        let device = device();
        let slot = SunPagesSlot::default();
        let meshes = slot.for_meshes(&device);
        assert_eq!(finest(&meshes), crate::MESH_FINEST_TEXEL);
        let terrain = slot.for_terrain(&device, 1.0);
        assert!(terrain.same(&meshes));
        assert_eq!(finest(&meshes), 0.5);
    }

    #[test]
    fn the_last_filler_frees_the_pages() {
        let device = device();
        let slot = SunPagesSlot::default();
        let first = slot.for_terrain(&device, 1.0);
        let second = slot.for_meshes(&device);
        drop(first);
        assert!(slot.held().upgrade().is_some());
        drop(second);
        assert!(slot.held().upgrade().is_none());
        assert_eq!(finest(&slot.for_terrain(&device, 0.1)), 0.03125);
    }

    #[test]
    fn a_new_device_gets_new_pages() {
        let (old, new) = (device(), device());
        let slot = SunPagesSlot::default();
        let before = slot.for_terrain(&old, 0.1);
        let after = slot.for_terrain(&new, 0.1);
        assert!(!before.same(&after));
    }

    #[test]
    fn a_rebuilt_graph_finds_the_running_pages() {
        let device = device();
        let running = SunPagesSlot::default().for_terrain(&device, 0.1);
        let rebuilt = SunPagesSlot::default();
        rebuilt.adopt(&running);
        assert!(rebuilt.for_meshes(&device).same(&running));
    }

    use crate::sun_pages::{PageKey, Placed, TURN};
    use crate::{DepthRange, SunDraw, SunLayer, SunPages, MESH_FINEST_TEXEL};
    use std::collections::HashSet;

    /// Frames of one graph on the no-op device: every filler records into one
    /// encoder a frame, and only the steps are observed (nothing is drawn).
    struct Graph {
        device: wgpu::Device,
        queue: wgpu::Queue,
        uploads: helio_core::upload::FrameUploads,
        slot: SunPagesSlot,
        frame: u64,
    }

    const EYE: DVec3 = DVec3::new(0.0, 1000.0, 0.0);
    const TERRAIN_NEAR: f64 = 10.0;
    const MESH_NEAR: f64 = 500.0;

    fn reach(near: f64) -> Option<DepthRange> {
        Some(DepthRange { near, far: -10.0 })
    }

    /// A frame's inputs: terrain's name its body, the mesh casters' none.
    fn job(frame: u64, eye: DVec3, layer: SunLayer) -> PlanJob {
        let volumes = match layer {
            SunLayer::Terrain => vec![Placed {
                volume: 0,
                transform: PagePose::IDENTITY,
                radius: Some(1000.0),
            }],
            SunLayer::Meshes => Vec::new(),
        };
        PlanJob {
            frame: frame + 1,
            eye,
            sun: DVec3::new(0.3, 0.8, 0.4).normalize(),
            turn: TURN,
            volumes,
            primary: 0,
            settled: true,
            asked: Vec::new(),
            changes: Vec::new(),
            refined: Vec::new(),
        }
    }

    impl Graph {
        fn new() -> Self {
            let (device, queue) = wgpu::Device::noop(&Default::default());
            Self {
                uploads: helio_core::upload::FrameUploads::new(&device, &queue, "sun pages test"),
                device,
                queue,
                slot: SunPagesSlot::default(),
                frame: 0,
            }
        }

        fn terrain(&self) -> SunPages {
            self.slot.for_terrain(&self.device, 0.1)
        }

        fn meshes(&self) -> SunPages {
            let meshes = self.slot.for_meshes(&self.device);
            meshes.set_reach(Box::new(|_: &EpochGrid, _, _| reach(MESH_NEAR)));
            meshes
        }

        /// One frame: `fillers` record in their order, each as its pass
        /// does, then the submit. What each was given to fill.
        fn run(
            &mut self,
            eye: DVec3,
            fillers: &[(&SunPages, SunLayer)],
        ) -> Vec<Option<Arc<SunFrame>>> {
            let mut encoder = self.device.create_command_encoder(&Default::default());
            let mut recorder = helio_core::CommandRecorder::from_encoder(&mut encoder);
            let mut given = Vec::new();
            for &(pages, layer) in fillers {
                // As a pass's prepare: the frame before is submitted.
                pages.submitted();
                given.push(pages.begin_frame(
                    self.frame,
                    &mut recorder,
                    job(self.frame, eye, layer),
                    |_| Some(PagePose::IDENTITY),
                    |_, _, _| reach(TERRAIN_NEAR),
                ));
                pages.end_frame(&mut recorder, &self.uploads, eye, self.frame);
            }
            drop(recorder);
            self.uploads.flush();
            self.queue.submit([encoder.finish()]);
            self.uploads.end_frame();
            self.device
                .poll(wgpu::PollType::wait_indefinitely())
                .unwrap();
            self.frame += 1;
            // The planner's thread.
            std::thread::sleep(std::time::Duration::from_millis(1));
            given
        }

        /// Frames until the first filler is given draws.
        fn until_drawn(&mut self, eye: DVec3, fillers: &[(&SunPages, SunLayer)]) -> Arc<SunFrame> {
            for _ in 0..5000 {
                if let Some(plan) = self.run(eye, fillers).swap_remove(0) {
                    if !plan.draws.is_empty() {
                        return plan;
                    }
                }
            }
            panic!("no pages were planned");
        }
    }

    /// The physical pages `draws` hand the filler of `layer`.
    fn pages_of(draws: &[SunDraw], layer: SunLayer) -> Vec<(PageKey, u16)> {
        draws
            .iter()
            .flat_map(|d| d.window.pages_for(layer))
            .collect()
    }

    #[test]
    fn a_frames_steps_run_once_however_many_fill() {
        let mut graph = Graph::new();
        let (terrain, meshes) = (graph.terrain(), graph.meshes());
        let both = [(&terrain, SunLayer::Terrain), (&meshes, SunLayer::Meshes)];
        // The planner is a thread, and nothing is stamped or copied back
        // before its first plan: count from there, however long it takes.
        graph.until_drawn(EYE, &both);
        let before = terrain.lock().steps;
        for frame in 0..40 {
            let given = graph.run(EYE, &both);
            let [Some(a), Some(b)] = &given[..] else {
                panic!("frame {frame}: a filler was given nothing");
            };
            assert!(Arc::ptr_eq(a, b), "frame {frame}");
        }
        let steps = terrain.lock().steps;
        let ran = (
            steps.read - before.read,
            steps.planned - before.planned,
            steps.uploaded - before.uploaded,
        );
        assert_eq!(ran, (40, 40, 40));
        // Another filler's `submitted` between the runner's frame and its
        // submit maps nothing: the copy is not submitted yet.
        terrain.submitted();
        let mut encoder = graph.device.create_command_encoder(&Default::default());
        let mut recorder = helio_core::CommandRecorder::from_encoder(&mut encoder);
        terrain.begin_frame(
            graph.frame,
            &mut recorder,
            job(graph.frame, EYE, SunLayer::Terrain),
            |_| Some(PagePose::IDENTITY),
            |_, _, _| reach(TERRAIN_NEAR),
        );
        terrain.end_frame(&mut recorder, &graph.uploads, EYE, graph.frame);
        let mapped = terrain.lock().steps.mapped;
        meshes.submitted();
        assert_eq!(terrain.lock().steps.mapped, mapped);
        drop(recorder);
        graph.uploads.flush();
        graph.queue.submit([encoder.finish()]);
        terrain.submitted();
        assert_eq!(terrain.lock().steps.mapped, mapped + 1);
    }

    #[test]
    fn meshes_alone_run_the_frame() {
        let mut graph = Graph::new();
        let meshes = graph.meshes();
        let plan = graph.until_drawn(EYE, &[(&meshes, SunLayer::Meshes)]);
        assert!(!pages_of(&plan.draws, SunLayer::Meshes).is_empty());
        assert!(pages_of(&plan.draws, SunLayer::Terrain).is_empty());
        let steps = meshes.lock().steps;
        assert_eq!(steps.planned, steps.uploaded);
        assert_eq!(steps.emptied, 0);
    }

    #[test]
    fn each_filler_fills_its_own_layer_from_a_plane_above_both() {
        let mut graph = Graph::new();
        let (terrain, meshes) = (graph.terrain(), graph.meshes());
        let both = [(&terrain, SunLayer::Terrain), (&meshes, SunLayer::Meshes)];
        let plan = graph.until_drawn(EYE, &both);
        let traced = pages_of(&plan.draws, SunLayer::Terrain);
        assert!(!traced.is_empty());
        assert_eq!(traced, pages_of(&plan.draws, SunLayer::Meshes));
        assert!(plan.draws.iter().all(|d| d.near == MESH_NEAR));
        // The mesh casters leave: new pages hold terrain alone, from its
        // own plane.
        drop(meshes);
        let moved = EYE + DVec3::X * 500.0;
        let alone = [(&terrain, SunLayer::Terrain)];
        // A plan made before they left may still come, in any frame: the
        // planner is a thread.
        graph.run(moved, &alone);
        graph.run(moved, &alone);
        let further = moved + DVec3::X * 500.0;
        let plan = (0..5000)
            .map(|_| graph.until_drawn(further, &alone))
            .find(|plan| pages_of(&plan.draws, SunLayer::Meshes).is_empty())
            .expect("the mesh casters are still planned for");
        assert!(!pages_of(&plan.draws, SunLayer::Terrain).is_empty());
        assert!(plan.draws.iter().all(|d| d.near == TERRAIN_NEAR));
    }

    #[test]
    fn mesh_casters_that_sat_out_are_given_what_they_missed() {
        let mut graph = Graph::new();
        let (terrain, meshes) = (graph.terrain(), graph.meshes());
        let both = [(&terrain, SunLayer::Terrain), (&meshes, SunLayer::Meshes)];
        graph.until_drawn(EYE, &both);
        for _ in 0..200 {
            graph.run(EYE, &both);
        }
        // Still held, but recording nothing while the eye moves on.
        let alone = [(&terrain, SunLayer::Terrain)];
        let moved = EYE + DVec3::X * 500.0;
        let keys = |plan: &SunFrame| {
            pages_of(&plan.draws, SunLayer::Meshes)
                .into_iter()
                .map(|p| p.0)
                .collect::<Vec<PageKey>>()
        };
        let mut missed: HashSet<PageKey> = keys(&graph.until_drawn(moved, &alone))
            .into_iter()
            .collect();
        for _ in 0..200 {
            if let Some(plan) = &graph.run(moved, &alone)[0] {
                missed.extend(keys(plan));
            }
        }
        assert!(!missed.is_empty());
        // Back, under a still view: handed those pages all the same.
        let mut given = HashSet::new();
        for _ in 0..5000 {
            if let Some(plan) = &graph.run(moved, &both)[1] {
                given.extend(keys(plan));
            }
            if missed.is_subset(&given) {
                break;
            }
        }
        assert!(missed.is_subset(&given));
    }

    #[test]
    fn a_terrain_that_leaves_takes_its_shadows() {
        let mut graph = Graph::new();
        let (terrain, meshes) = (graph.terrain(), graph.meshes());
        let both = [(&terrain, SunLayer::Terrain), (&meshes, SunLayer::Meshes)];
        // Waited for, not counted in frames: the planner is a thread.
        let first = graph.until_drawn(EYE, &both);
        let mut held: HashSet<u16> = pages_of(&first.draws, SunLayer::Terrain)
            .iter()
            .map(|p| p.1)
            .collect();
        for _ in 0..200 {
            if let Some(plan) = &graph.run(EYE, &both)[0] {
                held.extend(pages_of(&plan.draws, SunLayer::Terrain).iter().map(|p| p.1));
            }
        }
        assert!(!held.is_empty());
        drop(terrain);
        assert_eq!(meshes.lock().texel(0), MESH_FINEST_TEXEL);
        let alone = [(&meshes, SunLayer::Meshes)];
        let plan = graph.until_drawn(EYE, &alone);
        assert_eq!(meshes.lock().steps.emptied, held.len() as u32);
        assert!(pages_of(&plan.draws, SunLayer::Terrain).is_empty());
        assert!(!pages_of(&plan.draws, SunLayer::Meshes).is_empty());
        // Nothing still waits for terrain's bodies: a still view comes to
        // rest instead of filling every page again each frame.
        let resting = (0..400)
            .map(|_| graph.run(EYE, &alone))
            .skip(200)
            .all(|given| given[0].as_ref().is_some_and(|p| p.draws.is_empty()));
        assert!(resting);
    }

    #[test]
    fn meshes_wait_for_a_terrain_and_run_while_it_has_nothing_to_draw() {
        let mut graph = Graph::new();
        let (terrain, meshes) = (graph.terrain(), graph.meshes());
        graph.until_drawn(EYE, &[(&terrain, SunLayer::Terrain)]);
        // Recording before terrain does, they are given nothing and plan
        // nothing.
        let early = [(&meshes, SunLayer::Meshes), (&terrain, SunLayer::Terrain)];
        let given = graph.run(EYE, &early);
        assert!(given[0].is_none() && given[1].is_some());
        // Terrain records nothing: after a frame's grace the frame is theirs,
        // and pages new to it hold no terrain, not their last owners'.
        let alone = [(&meshes, SunLayer::Meshes)];
        assert!(graph.run(EYE, &alone)[0].is_none());
        let emptied = meshes.lock().steps.emptied;
        let moved = EYE + DVec3::X * 500.0;
        let plan = graph.until_drawn(moved, &alone);
        let new = pages_of(&plan.draws, SunLayer::Terrain).len() as u32;
        assert!(new > 0);
        assert!(meshes.lock().steps.emptied >= emptied + new);
        // Terrain back: it traces what it missed.
        let plan = graph.until_drawn(moved, &[(&terrain, SunLayer::Terrain)]);
        assert!(!pages_of(&plan.draws, SunLayer::Terrain).is_empty());
    }
}
