//! The one owner of the sun's paged shadow map ([`crate::sun_occlusion`]):
//! the planner's thread ([`crate::sun_pages`]), the atlas of physical pages,
//! the page table and near planes with their upload, the epochs' frame, and
//! the pages readers asked for on their way back. A filler takes it from its
//! graph's slot ([`crate::SunPagesSlot`]), so there is one however many fill
//! it, and fills the pages it is given; it plans none. Each frame, in this
//! order:
//!
//! 1. [`SunPageManager::read_requests`] into a [`PlanJob`] with what changed;
//! 2. [`SunPageManager::plan`] queues it and takes the plan made so far;
//! 3. [`SunPageManager::place`], then the host draws each [`Window`] of the
//!    [`SunFill`] into its physical pages of [`SunPageManager::atlas`] and
//!    says how deep ([`SunPageManager::traced`]); where terrain and mesh
//!    casters share the pages, [`SunPageManager::draws`] instead;
//! 4. [`SunPageManager::upload`] records the table, near planes, frame and
//!    this frame's request header;
//! 5. after the submit, [`SunPageManager::submitted`].
//!
//! Any host, not only the pages' holders, reports casters that changed
//! through [`SunPageManager::reports`].

use crate::sun_pages::{Asking, EpochGrid, PagePose, PlanJob, SunPageStats, SunPlanner, Window};
use crate::{
    DepthRange, SunDraw, SunLayer, SunOcclusionRequestHeader, SunPageReports,
    SUN_OCCLUSION_ATLAS_SIDE, SUN_OCCLUSION_FORMAT, SUN_OCCLUSION_FRAME_BYTES,
    SUN_OCCLUSION_PAGES_BYTES, SUN_OCCLUSION_REQUEST_BYTES, SUN_OCCLUSION_REQUEST_HEADER_BYTES,
    SUN_OCCLUSION_TABLE_WORDS,
};
use glam::DVec3;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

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

/// The pages a frame fills, and the table rows that go with them.
#[derive(Default)]
pub struct SunFill {
    /// The views to draw, in the current epoch ([`SunPageManager::current`]).
    pub windows: Vec<Window>,
    /// The table's changed rows (runs: first word, words).
    rows: Vec<(usize, Vec<u32>)>,
    /// The planner's time on its thread (ms) by part, where a plan was
    /// taken this frame.
    pub planner_parts: Option<[f64; 3]>,
}

/// The pages' GPU resources, the same ones for the manager's life.
#[derive(Clone)]
pub struct SunPageResources {
    atlas: wgpu::Texture,
    atlas_view: wgpu::TextureView,
    pages: wgpu::Buffer,
    frame: wgpu::Buffer,
    requests: wgpu::Buffer,
}

impl SunPageResources {
    /// The atlas of physical pages ([`crate::SUN_OCCLUSION_MAPS`]): what a
    /// filler fills.
    pub fn atlas(&self) -> &wgpu::Texture {
        &self.atlas
    }

    pub fn atlas_view(&self) -> &wgpu::TextureView {
        &self.atlas_view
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
    /// Whether `requests`'s header currently carries a live epoch/window.
    stamped: bool,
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
            stamped: false,
            planner,
        }
    }

    pub(crate) fn resources(&self) -> &SunPageResources {
        &self.resources
    }

    /// Terrain whose finest detail is `voxel` m has come to these pages.
    pub(crate) fn take_terrain(&mut self, voxel: f64) {
        if self.planner.take_terrain(voxel) {
            // The requests stamped were for the plan that is gone.
            self.stamped = false;
        } else {
            self.planner.reports.add_filler(SunLayer::Terrain);
        }
    }

    /// The pages asked for that are back (never waits), into `asked`.
    pub fn read_requests(&mut self, asked: &mut Vec<(Asking, Vec<u32>)>) {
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
    pub fn plan(&mut self, job: PlanJob) -> SunFill {
        self.planner.queue(job);
        self.planner
            .try_take()
            .map_or_else(SunFill::default, |p| SunFill {
                windows: p.windows,
                rows: p.rows,
                planner_parts: Some(p.parts),
            })
    }

    /// The epochs where their volumes are this frame: `at` gives a volume's
    /// place (none: it is gone, its epoch stays where it was).
    pub fn place(&mut self, at: impl Fn(u16) -> Option<PagePose>) {
        self.planner.place(at);
    }

    /// The current epoch of the plan taken last.
    pub fn current(&self) -> Option<&EpochGrid> {
        self.planner.current()
    }

    /// Level `level`'s texel (m).
    pub fn texel(&self, level: usize) -> f64 {
        self.planner.texel(level)
    }

    /// `window`'s pages filled this frame through a near plane `near` deep
    /// in the current epoch ([`EpochGrid::depth`]).
    pub fn traced(&mut self, window: &Window, near: f64) {
        self.planner.traced(window, near);
    }

    /// Where hosts report changed casters and new fillers; each job takes
    /// what gathered.
    pub fn reports(&self) -> SunPageReports {
        self.planner.reports.clone()
    }

    /// [`Self::traced`] for pages several fillers share: the draws `window`
    /// takes, given how far each filler's casters reach over it
    /// ([`DepthRange`]). Each filler then fills its
    /// [`Window::pages_for`] of each draw, from the draw's near plane.
    pub fn draws(
        &mut self,
        window: &Window,
        range: impl FnMut(SunLayer) -> Option<DepthRange>,
    ) -> Vec<SunDraw> {
        self.planner.draws(window, range)
    }

    /// Records into `encoder` the tables' rows of `fill`, the near planes,
    /// the frame for the eye at `eye` (world), and the self-describing
    /// request buffer: the previous frame's marks copied to a readback slot,
    /// the bitset cleared, and frame `frame`'s header stamped so GPU writers
    /// validate against the exact epoch and eye pages. The caller flushes
    /// `uploads`.
    pub fn upload(
        &mut self,
        encoder: &mut helio_core::CommandRecorder<'_>,
        uploads: &helio_core::upload::FrameUploads,
        fill: &SunFill,
        eye: DVec3,
        frame: u64,
    ) {
        for (from, words) in &fill.rows {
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
        if self.stamped {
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
            }
        }
        encoder.clear_buffer(
            &self.resources.requests,
            SUN_OCCLUSION_REQUEST_HEADER_BYTES,
            None,
        );
        let header = SunOcclusionRequestHeader::for_frame(&gpu, frame);
        uploads.write(
            encoder,
            &self.resources.requests,
            0,
            bytemuck::bytes_of(&header),
        );
        self.stamped = header.is_valid();
    }

    /// Maps the request copies just submitted.
    pub fn submitted(&mut self) {
        for r in &mut self.readbacks {
            if matches!(r.state, ReadbackState::Copied) {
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

    /// The minimum level kept resident ([`SunPageStats`]' log).
    pub fn lod_bias(&self) -> u8 {
        self.planner.lod_bias
    }
}
