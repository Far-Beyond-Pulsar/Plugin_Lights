//! The one owner of the sun's paged shadow map ([`crate::sun_occlusion`]):
//! the planner's thread ([`crate::sun_pages`]), the atlas of physical pages,
//! the page table and near planes with their upload, the epochs' frame, and
//! the pages readers asked for on their way back. A filler takes it from its
//! graph's slot ([`crate::SunPagesSlot`]), so there is one however many fill
//! it, and fills the pages it is given; it plans none.
//!
//! A frame's steps (the requests' readback, the plan, the draws' near planes,
//! the upload, the maps after the submit) run once, whoever fills:
//!
//! 1. each filler calls [`crate::SunPages::begin_frame`] where it records. The
//!    first runs the frame's steps and is its runner; the others get the same
//!    draws.
//! 2. each fills its own layer of each draw
//!    ([`crate::Window::pages_for`]), from the draw's near plane, into its
//!    layer's atlas, and says nothing back.
//! 3. [`crate::SunPages::end_frame`] records the table, near planes, frame and
//!    request header, and [`crate::SunPages::submitted`], after the submit or
//!    before the next frame records, maps the requests. Every filler may call
//!    both; only the runner's do anything.
//!
//! Draws are given once. Pages planned while the mesh casters were held but
//! did not call (their pipelines still compile, say) are recorded as theirs
//! all the same, so their layer is filled again when they next take draws.
//!
//! Terrain comes first: it alone knows the volumes and what changed in them,
//! only as it records. So a filler of another layer records after terrain's
//! in the graph, and runs a frame only when terrain did not run it or the one
//! before (there is none, or it has nothing to draw). How far a filler that
//! does not run the frame reaches along the sun, it says beforehand
//! ([`crate::SunPages::set_reach`]).
//!
//! Each layer has an atlas of its own, the same physical page at the same
//! place in both: terrain's ([`SunPageResources::atlas`]), and the mesh
//! casters' ([`SunPageResources::mesh_atlas`]), made when the first filler
//! that draws into it comes.
//!
//! Any host, not only the pages' holders, reports casters that changed
//! through [`SunPageManager::reports`].

use crate::sun_pages::{
    Asking, ChangedBox, EpochGrid, PagePose, Placed, PlanJob, SunPageStats, SunPlanner, Window,
    VIEW_PAGES,
};
use crate::{
    DepthRange, SunDraw, SunLayer, SunOcclusionRequestHeader, SunPageReports,
    SUN_OCCLUSION_ATLAS_PAGES, SUN_OCCLUSION_ATLAS_SIDE, SUN_OCCLUSION_FORMAT,
    SUN_OCCLUSION_FRAME_BYTES, SUN_OCCLUSION_PAGE, SUN_OCCLUSION_PAGES_BYTES,
    SUN_OCCLUSION_PHYSICAL, SUN_OCCLUSION_REQUEST_BYTES, SUN_OCCLUSION_REQUEST_HEADER_BYTES,
    SUN_OCCLUSION_TABLE_WORDS,
};
use glam::DVec3;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, OnceLock};

/// Copies of the request buffer on their way back at once.
const READBACKS: usize = 3;

/// A frame's self-describing page request buffer on its way back.
struct Readback {
    buffer: wgpu::Buffer,
    state: ReadbackState,
}

enum ReadbackState {
    Free,
    /// Copied in a frame not yet submitted.
    Copied,
    Mapping(Arc<AtomicBool>),
}

/// What a frame plans: the pages to fill, and the table rows that go with
/// them.
#[derive(Default)]
struct SunFill {
    windows: Vec<Window>,
    /// The table's changed rows (runs: first word, words).
    rows: Vec<(usize, Vec<u32>)>,
    planner_parts: Option<[f64; 3]>,
}

/// A frame's draws, the same for every filler of it.
#[derive(Default)]
pub struct SunFrame {
    /// The epoch they are drawn in (none only where there are no draws).
    pub epoch: Option<EpochGrid>,
    /// The views to fill: each filler fills its own
    /// [`Window::pages_for`] of each, from the draw's near plane.
    pub draws: Vec<SunDraw>,
    /// The planner's time on its thread (ms) by part, where a plan was
    /// taken this frame.
    pub planner_parts: Option<[f64; 3]>,
    /// The runner's time reading the requests back (ms).
    pub readback_ms: f64,
}

/// How far a filler's casters reach along the sun over the rectangle from
/// `lo` to `hi` (m along the epoch's right and down from its anchor); none:
/// it has no caster there. Called inside another filler's frame, so it must
/// not lock the pages.
pub type SunReach = Box<dyn FnMut(&EpochGrid, [f64; 2], [f64; 2]) -> Option<DepthRange> + Send>;

/// Who has the pages, and what of the running frame is done.
#[derive(Default)]
struct Frames {
    /// Fillers held, by [`SunLayer`].
    fillers: [u32; 2],
    /// What the fillers that may not run a frame said beforehand, by
    /// [`SunLayer`].
    reach: [Option<SunReach>; 2],
    /// The last frame terrain came to.
    terrain_came: Option<u64>,
    /// Terrain's volumes and the one nearest the eye when it last ran a
    /// frame: a frame another runs while it sits out is planned with them
    /// (without them the epochs fixed to them would fill every page again,
    /// every frame).
    volumes: (Vec<Placed>, u16),
    /// The last frame run, and its draws.
    ran: Option<(u64, Arc<SunFrame>)>,
    /// Who ran it, while it holds the pages.
    runner: Option<SunLayer>,
    /// Its table rows, until they are uploaded.
    rows: Option<Vec<(usize, Vec<u32>)>>,
    /// What changed, given to a call that did not run its frame: the next
    /// run's.
    changes: Vec<ChangedBox>,
    refined: Vec<ChangedBox>,
    /// Frames were planned that terrain did not fill: what it holds is not
    /// what the planner thinks.
    terrain_missed: bool,
    /// The last run has pages for the mesh casters, who are held and have not
    /// taken its draws.
    meshes_untaken: bool,
    /// A run's draws went untaken by the mesh casters: what their pages hold
    /// is not what the planner thinks.
    meshes_missed: bool,
}

/// The terrain's layer of the atlas, page by page: which hold texels, so
/// that they can be emptied when nobody will trace them again.
struct TerrainTexels {
    held: Vec<bool>,
    /// A page of zeros: no occluder.
    zeros: wgpu::Buffer,
}

impl TerrainTexels {
    fn empty(
        &mut self,
        encoder: &mut helio_core::CommandRecorder<'_>,
        atlas: &wgpu::Texture,
        page: u16,
    ) {
        let page_at = u32::from(page);
        encoder.copy_buffer_to_texture(
            wgpu::TexelCopyBufferInfo {
                buffer: &self.zeros,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(SUN_OCCLUSION_PAGE * 4),
                    rows_per_image: None,
                },
            },
            wgpu::TexelCopyTextureInfo {
                texture: atlas,
                mip_level: 0,
                origin: wgpu::Origin3d {
                    x: page_at % SUN_OCCLUSION_ATLAS_PAGES * SUN_OCCLUSION_PAGE,
                    y: page_at / SUN_OCCLUSION_ATLAS_PAGES * SUN_OCCLUSION_PAGE,
                    z: 0,
                },
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::Extent3d {
                width: SUN_OCCLUSION_PAGE,
                height: SUN_OCCLUSION_PAGE,
                depth_or_array_layers: 1,
            },
        );
        self.held[usize::from(page)] = false;
    }
}

/// Times each of a frame's steps ran (tests).
#[cfg(test)]
#[derive(Clone, Copy, Default, PartialEq, Eq, Debug)]
pub(crate) struct Steps {
    pub read: u32,
    pub planned: u32,
    pub uploaded: u32,
    pub mapped: u32,
    pub emptied: u32,
}

/// The pages' GPU resources, the same ones for the manager's life.
#[derive(Clone)]
pub struct SunPageResources {
    atlas: wgpu::Texture,
    atlas_view: wgpu::TextureView,
    /// Shared by every clone: it comes after the first of them is handed out.
    mesh: Arc<OnceLock<(wgpu::Texture, wgpu::TextureView)>>,
    /// Whether a filler of the mesh layer holds the pages.
    mesh_filled: Arc<AtomicBool>,
    pages: wgpu::Buffer,
    frame: wgpu::Buffer,
    requests: wgpu::Buffer,
}

impl SunPageResources {
    /// The atlas of physical pages ([`crate::SUN_OCCLUSION_MAPS`]): the
    /// terrain's layer of them. No other filler writes it.
    pub fn atlas(&self) -> &wgpu::Texture {
        &self.atlas
    }

    pub fn atlas_view(&self) -> &wgpu::TextureView {
        &self.atlas_view
    }

    /// The mesh casters' layer of the physical pages and its view, which
    /// [`crate::SunPageResolve`] writes; none while no filler of theirs holds
    /// the pages (what it held is then stale).
    pub fn mesh_atlas(&self) -> Option<(&wgpu::Texture, &wgpu::TextureView)> {
        if !self.mesh_filled.load(Ordering::Acquire) {
            return None;
        }
        self.mesh.get().map(|(texture, view)| (texture, view))
    }

    /// The page tables, then the near planes
    /// ([`crate::SUN_OCCLUSION_PAGES`]).
    pub fn pages_buffer(&self) -> &wgpu::Buffer {
        &self.pages
    }

    /// The epochs' frame ([`crate::SUN_OCCLUSION_FRAME`]).
    pub fn frame_buffer(&self) -> &wgpu::Buffer {
        &self.frame
    }

    /// The pages readers ask for (`sun_occlusion_requests.wgsl`).
    pub fn requests_buffer(&self) -> &wgpu::Buffer {
        &self.requests
    }
}

pub struct SunPageManager {
    planner: SunPlanner,
    resources: SunPageResources,
    readbacks: Vec<Readback>,
    /// `requests`'s header as last stamped (invalid: no live epoch).
    stamped: SunOcclusionRequestHeader,
    /// The first frame since which no reader's marks were lost: those of a
    /// frame that no readback slot was free for wait in the buffer for the
    /// next copy, where they can.
    unbroken: u64,
    frames: Frames,
    texels: TerrainTexels,
    /// Whether terrain left: its texels are emptied before the next fill.
    empty_terrain: bool,
    #[cfg(test)]
    pub(crate) steps: Steps,
}

impl SunPageManager {
    /// The pages of `owner`'s world whose finest detail is `voxel` m (the
    /// finest texel a power of two near half of it): their GPU resources
    /// made and the planner's thread started.
    pub(crate) fn new(device: &wgpu::Device, owner: &'static str, voxel: f64) -> Self {
        Self::with_planner(device, SunPlanner::spawn(owner, voxel))
    }

    /// The pages of a level without terrain: mesh casters alone fill them
    /// ([`crate::MESH_FINEST_TEXEL`]).
    pub(crate) fn new_without_terrain(device: &wgpu::Device, owner: &'static str) -> Self {
        Self::with_planner(device, SunPlanner::spawn_without_terrain(owner))
    }

    fn with_planner(device: &wgpu::Device, planner: SunPlanner) -> Self {
        let buffer = |label: &str, size: u64, usage: wgpu::BufferUsages| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size,
                usage,
                mapped_at_creation: false,
            })
        };
        let s = wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST;
        let atlas = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("chunk sun occlusion atlas"),
            size: wgpu::Extent3d {
                width: SUN_OCCLUSION_ATLAS_SIDE,
                height: SUN_OCCLUSION_ATLAS_SIDE,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: SUN_OCCLUSION_FORMAT,
            usage: wgpu::TextureUsages::TEXTURE_BINDING
                | wgpu::TextureUsages::COPY_DST
                | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
            texture_binding_view_dimension: None,
        });
        let resources = SunPageResources {
            atlas_view: atlas.create_view(&Default::default()),
            atlas,
            mesh: Arc::default(),
            mesh_filled: Arc::default(),
            pages: buffer(
                "chunk sun occlusion pages",
                SUN_OCCLUSION_PAGES_BYTES,
                wgpu::BufferUsages::STORAGE
                    | wgpu::BufferUsages::COPY_DST
                    | wgpu::BufferUsages::COPY_SRC,
            ),
            frame: buffer(
                "chunk sun occlusion frame",
                SUN_OCCLUSION_FRAME_BYTES,
                wgpu::BufferUsages::UNIFORM
                    | wgpu::BufferUsages::COPY_DST
                    | wgpu::BufferUsages::COPY_SRC,
            ),
            requests: {
                use wgpu::util::DeviceExt;
                let mut init = vec![0u8; SUN_OCCLUSION_REQUEST_BYTES as usize];
                let header = SunOcclusionRequestHeader::empty();
                let hdr_len = SUN_OCCLUSION_REQUEST_HEADER_BYTES as usize;
                init[..hdr_len].copy_from_slice(bytemuck::bytes_of(&header));
                device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("chunk sun occlusion requests"),
                    contents: &init,
                    usage: s | wgpu::BufferUsages::COPY_SRC,
                })
            },
        };
        Self {
            resources,
            readbacks: (0..READBACKS)
                .map(|_| Readback {
                    buffer: buffer(
                        "chunk sun occlusion requests read",
                        SUN_OCCLUSION_REQUEST_BYTES,
                        wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                    ),
                    state: ReadbackState::Free,
                })
                .collect(),
            stamped: SunOcclusionRequestHeader::empty(),
            unbroken: 0,
            planner,
            frames: Frames::default(),
            texels: TerrainTexels {
                held: vec![false; SUN_OCCLUSION_PHYSICAL as usize],
                zeros: buffer(
                    "chunk sun occlusion empty page",
                    u64::from(SUN_OCCLUSION_PAGE * SUN_OCCLUSION_PAGE * 4),
                    wgpu::BufferUsages::COPY_SRC,
                ),
            },
            empty_terrain: false,
            #[cfg(test)]
            steps: Steps::default(),
        }
    }

    pub(crate) fn resources(&self) -> &SunPageResources {
        &self.resources
    }

    /// Terrain whose finest detail is `voxel` m has come to these pages.
    pub(crate) fn take_terrain(&mut self, voxel: f64) {
        if self.planner.take_terrain(voxel) {
            // The requests stamped were for the plan that is gone.
            self.stamped = SunOcclusionRequestHeader::empty();
        } else {
            self.planner.reports.add_filler(SunLayer::Terrain);
        }
    }

    /// A filler of `layer` holds the pages of `device`.
    pub(crate) fn join(&mut self, device: &wgpu::Device, layer: SunLayer) {
        if layer == SunLayer::Meshes {
            self.resources.mesh.get_or_init(|| {
                let texture = device.create_texture(&wgpu::TextureDescriptor {
                    label: Some("sun pages mesh atlas"),
                    size: wgpu::Extent3d {
                        width: SUN_OCCLUSION_ATLAS_SIDE,
                        height: SUN_OCCLUSION_ATLAS_SIDE,
                        depth_or_array_layers: 1,
                    },
                    mip_level_count: 1,
                    sample_count: 1,
                    dimension: wgpu::TextureDimension::D2,
                    format: SUN_OCCLUSION_FORMAT,
                    usage: wgpu::TextureUsages::TEXTURE_BINDING
                        | wgpu::TextureUsages::STORAGE_BINDING
                        | wgpu::TextureUsages::COPY_SRC,
                    view_formats: &[],
                    texture_binding_view_dimension: None,
                });
                let view = texture.create_view(&Default::default());
                (texture, view)
            });
            self.resources.mesh_filled.store(true, Ordering::Release);
        }
        self.frames.fillers[layer as usize] += 1;
    }

    /// A filler of `layer` let them go. With the last of its layer, what it
    /// drew goes too; with the last of all, the pages are about to be freed.
    pub(crate) fn leave(&mut self, layer: SunLayer) {
        let held = &mut self.frames.fillers[layer as usize];
        *held = held.saturating_sub(1);
        if *held > 0 {
            return;
        }
        self.frames.reach[layer as usize] = None;
        if layer == SunLayer::Meshes {
            self.resources.mesh_filled.store(false, Ordering::Release);
            self.frames.meshes_untaken = false;
            self.frames.meshes_missed = false;
        }
        if self.frames.fillers == [0; 2] {
            return;
        }
        if self.frames.runner == Some(layer) {
            self.frames.runner = None;
        }
        self.planner.remove_filler(layer);
        if layer == SunLayer::Terrain {
            self.frames.terrain_came = None;
            self.frames.terrain_missed = false;
            // They name its bodies, and the plan that is gone.
            self.frames.volumes = Default::default();
            self.frames.changes.clear();
            self.frames.refined.clear();
            self.frames.rows = None;
            self.stamped = SunOcclusionRequestHeader::empty();
            self.empty_terrain = true;
        }
    }

    pub(crate) fn set_reach(&mut self, layer: SunLayer, reach: SunReach) {
        self.frames.reach[layer as usize] = Some(reach);
    }

    /// Frame `frame` for a filler of `layer`: run if nobody has yet and this
    /// one may, else what the runner planned. None: nothing for it to fill
    /// this frame (terrain has not recorded yet, or recorded too late: see
    /// the module docs). `job`, `place` and `reach` are the runner's inputs;
    /// `job.changes` and `job.refined` are kept for the next run when this
    /// call does not run the frame.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn begin_frame(
        &mut self,
        layer: SunLayer,
        frame: u64,
        encoder: &mut helio_core::CommandRecorder<'_>,
        mut job: PlanJob,
        place: impl Fn(u16) -> Option<PagePose>,
        mut reach: impl FnMut(&EpochGrid, [f64; 2], [f64; 2]) -> Option<DepthRange>,
    ) -> Option<Arc<SunFrame>> {
        let terrain = layer == SunLayer::Terrain;
        if terrain {
            self.frames.terrain_came = Some(frame);
        }
        let run = self.frames.ran.as_ref().filter(|r| r.0 == frame);
        let waits = !terrain && self.frames.terrain_came.is_some_and(|f| f + 1 >= frame);
        if run.is_some() || waits {
            self.frames.changes.append(&mut job.changes);
            self.frames.refined.append(&mut job.refined);
            // Draws another layer planned have no near plane terrain's
            // rays fit: it fills none of them.
            let given = run
                .filter(|_| !terrain || self.frames.runner == Some(layer))
                .map(|r| r.1.clone());
            if !terrain && given.is_some() {
                self.frames.meshes_untaken = false;
                self.refill_missed_meshes();
            }
            return given;
        }
        self.frames.meshes_missed |= std::mem::take(&mut self.frames.meshes_untaken);
        if !terrain {
            self.refill_missed_meshes();
        }
        if terrain && std::mem::take(&mut self.frames.terrain_missed) {
            self.planner.reports.add_filler(SunLayer::Terrain);
        }
        if terrain {
            self.frames.volumes.0.clone_from(&job.volumes);
            self.frames.volumes.1 = job.primary;
        } else if self.frames.fillers[SunLayer::Terrain as usize] > 0 {
            job.volumes.clone_from(&self.frames.volumes.0);
            job.primary = self.frames.volumes.1;
        }
        // Before anything is filled: a rejoined terrain traces over zeros.
        if std::mem::take(&mut self.empty_terrain) {
            self.empty_held(encoder);
        }
        let clock = std::time::Instant::now();
        self.read_requests(&mut job.asked);
        let readback_ms = clock.elapsed().as_secs_f64() * 1e3;
        let mut changes = std::mem::take(&mut self.frames.changes);
        changes.append(&mut job.changes);
        job.changes = changes;
        let mut refined = std::mem::take(&mut self.frames.refined);
        refined.append(&mut job.refined);
        job.refined = refined;
        let fill = self.plan(job);
        self.planner.place(place);
        let epoch = self.planner.current().copied();
        let mut draws = Vec::new();
        if let Some(epoch) = epoch {
            for window in &fill.windows {
                let texel = self.planner.texel(usize::from(window.level));
                let page_m = f64::from(SUN_OCCLUSION_PAGE) * texel;
                let side = f64::from(VIEW_PAGES as u32 * SUN_OCCLUSION_PAGE) * texel;
                let lo = window.origin.map(|p| f64::from(p) * page_m);
                let hi = [lo[0] + side, lo[1] + side];
                let mut traced = false;
                let others = &mut self.frames.reach;
                let made = self.planner.draws(window, |of| {
                    let range = if of == layer {
                        reach(&epoch, lo, hi)
                    } else {
                        others[of as usize].as_mut().and_then(|r| r(&epoch, lo, hi))
                    };
                    traced |= of == SunLayer::Terrain && terrain && range.is_some();
                    range
                });
                for draw in &made {
                    for (_, page) in draw.window.pages_for(SunLayer::Terrain) {
                        if terrain {
                            // Over nothing, terrain writes zeros itself.
                            self.texels.held[usize::from(page)] = traced;
                        } else {
                            // Nobody traces it: not the last owner's shadows.
                            self.empty_page(encoder, page);
                            self.frames.terrain_missed = true;
                        }
                    }
                }
                draws.extend(made);
            }
        }
        self.frames.meshes_untaken = terrain
            && self.frames.fillers[SunLayer::Meshes as usize] > 0
            && draws
                .iter()
                .any(|d| d.window.pages_for(SunLayer::Meshes).next().is_some());
        let planned = Arc::new(SunFrame {
            epoch,
            draws,
            planner_parts: fill.planner_parts,
            readback_ms,
        });
        self.frames.ran = Some((frame, planned.clone()));
        self.frames.runner = Some(layer);
        self.frames.rows = Some(fill.rows);
        Some(planned)
    }

    /// The mesh casters are recording again: if draws went by without them,
    /// the next plan has their layer filled again. Said only once they take
    /// draws, so fillers that are away cost no refills.
    fn refill_missed_meshes(&mut self) {
        if std::mem::take(&mut self.frames.meshes_missed) {
            self.planner.reports.add_filler(SunLayer::Meshes);
        }
    }

    fn empty_page(&mut self, encoder: &mut helio_core::CommandRecorder<'_>, page: u16) {
        self.texels.empty(encoder, &self.resources.atlas, page);
        #[cfg(test)]
        {
            self.steps.emptied += 1;
        }
    }

    fn empty_held(&mut self, encoder: &mut helio_core::CommandRecorder<'_>) {
        for page in 0..SUN_OCCLUSION_PHYSICAL as u16 {
            if self.texels.held[usize::from(page)] {
                self.empty_page(encoder, page);
            }
        }
    }

    /// The pages asked for that are back (never waits), into `asked`.
    fn read_requests(&mut self, asked: &mut Vec<(Asking, Vec<u32>)>) {
        #[cfg(test)]
        {
            self.steps.read += 1;
        }
        let hdr_bytes = SUN_OCCLUSION_REQUEST_HEADER_BYTES as usize;
        for r in &mut self.readbacks {
            if let ReadbackState::Mapping(ready) = &r.state {
                if ready.load(Ordering::Acquire) {
                    {
                        let data = r.buffer.slice(..).get_mapped_range().unwrap();
                        let header: &SunOcclusionRequestHeader =
                            bytemuck::from_bytes(&data[..hdr_bytes]);
                        if header.is_valid() {
                            let asking = Asking {
                                epoch: header.epoch_id(),
                                frame: header.frame_num(),
                                eye_pages: header.eye_pages,
                            };
                            let mut words = self.planner.spare.pop().unwrap_or_default();
                            words.clear();
                            words.extend_from_slice(bytemuck::cast_slice(&data[hdr_bytes..]));
                            asked.push((asking, words));
                        }
                    }
                    r.buffer.unmap();
                    r.state = ReadbackState::Free;
                }
            }
        }
    }

    /// Queues this frame's inputs for the planner's next plan and takes the
    /// one it made from earlier frames' if it is done (never waits).
    fn plan(&mut self, job: PlanJob) -> SunFill {
        #[cfg(test)]
        {
            self.steps.planned += 1;
        }
        self.planner.queue(job);
        self.planner
            .try_take()
            .map_or_else(SunFill::default, |p| SunFill {
                windows: p.windows,
                rows: p.rows,
                planner_parts: Some(p.parts),
            })
    }

    /// The current epoch of the plan taken last.
    pub fn current(&self) -> Option<&EpochGrid> {
        self.planner.current()
    }

    /// Level `level`'s texel (m).
    pub fn texel(&self, level: usize) -> f64 {
        self.planner.texel(level)
    }

    /// Where hosts report changed casters and new fillers; each job takes
    /// what gathered.
    pub fn reports(&self) -> SunPageReports {
        self.planner.reports.clone()
    }

    /// Ends frame `frame`, if `layer` ran it and has not yet: records into
    /// `encoder` the tables' changed rows, the near planes, the frame for the
    /// eye at `eye` (world), and the self-describing request buffer: the
    /// previous frame's marks copied to a readback slot, the bitset cleared
    /// (with every slot on its way the marks stay for the next copy, while
    /// they are for the same epoch and eye pages), and frame `frame`'s header
    /// stamped so GPU writers validate against the
    /// exact epoch and eye pages. The caller flushes `uploads`.
    pub(crate) fn end_frame(
        &mut self,
        layer: SunLayer,
        encoder: &mut helio_core::CommandRecorder<'_>,
        uploads: &helio_core::upload::FrameUploads,
        eye: DVec3,
        frame: u64,
    ) {
        let run = self.frames.ran.as_ref().is_some_and(|r| r.0 == frame);
        if !run || self.frames.runner != Some(layer) {
            return;
        }
        let Some(rows) = self.frames.rows.take() else {
            return;
        };
        #[cfg(test)]
        {
            self.steps.uploaded += 1;
        }
        for (from, words) in &rows {
            uploads.write(
                encoder,
                &self.resources.pages,
                *from as u64 * 4,
                bytemuck::cast_slice(words),
            );
        }
        let (gpu, near) = self.planner.frame(eye);
        uploads.write(
            encoder,
            &self.resources.pages,
            u64::from(SUN_OCCLUSION_TABLE_WORDS) * 4,
            bytemuck::cast_slice(&near),
        );
        uploads.write(encoder, &self.resources.frame, 0, bytemuck::bytes_of(&gpu));
        let mut waiting = self.stamped.is_valid();
        if waiting {
            if let Some(r) = self
                .readbacks
                .iter_mut()
                .find(|r| matches!(r.state, ReadbackState::Free))
            {
                encoder.copy_buffer_to_buffer(
                    &self.resources.requests,
                    0,
                    &r.buffer,
                    0,
                    SUN_OCCLUSION_REQUEST_BYTES,
                );
                r.state = ReadbackState::Copied;
                waiting = false;
            }
        }
        let header = SunOcclusionRequestHeader::for_frame(&gpu, frame);
        let same = (self.stamped.epoch, self.stamped.eye_pages) == (header.epoch, header.eye_pages);
        if !(waiting && same) {
            encoder.clear_buffer(
                &self.resources.requests,
                SUN_OCCLUSION_REQUEST_HEADER_BYTES,
                None,
            );
            if waiting {
                self.unbroken = frame;
            }
        }
        uploads.write(
            encoder,
            &self.resources.requests,
            0,
            bytemuck::bytes_of(&header),
        );
        self.stamped = header;
    }

    /// Maps the request copies just submitted. Only the runner's call counts:
    /// another filler's may come between the runner's frame and its submit.
    pub(crate) fn submitted(&mut self, layer: SunLayer) {
        if self.frames.runner.is_some_and(|r| r != layer) {
            return;
        }
        for r in &mut self.readbacks {
            if matches!(r.state, ReadbackState::Copied) {
                #[cfg(test)]
                {
                    self.steps.mapped += 1;
                }
                let ready = Arc::new(AtomicBool::new(false));
                let flag = ready.clone();
                r.buffer
                    .slice(..)
                    .map_async(wgpu::MapMode::Read, move |result| {
                        if result.is_ok() {
                            flag.store(true, Ordering::Release);
                        }
                    });
                r.state = ReadbackState::Mapping(ready);
            }
        }
    }

    /// What the planner did last; the host adds its own times.
    pub fn stats(&self) -> SunPageStats {
        self.planner.stats
    }

    pub fn stats_mut(&mut self) -> &mut SunPageStats {
        &mut self.planner.stats
    }

    /// Whether the stats are the latest the planner will give for its
    /// inputs so far.
    pub fn stats_current(&self) -> bool {
        self.planner.stats_current()
    }

    /// Whether the plan taken last knew every page that readers asked for
    /// in `frames` frames from `since` on. A host that stops drawing a still
    /// view waits for as many frames as its readers take to ask for all they
    /// read.
    pub fn heard(&self, since: u64, frames: u64) -> bool {
        self.planner.heard(since.max(self.unbroken), frames)
    }

    /// The minimum level kept resident ([`SunPageStats`]' log).
    pub fn lod_bias(&self) -> u8 {
        self.planner.lod_bias
    }
}
