//! Which faces `ShadowAtlasPass` visits in a frame, and what they keep: faces
//! at rest, more faces than one frame visits, more static rebuilds than its budget holds, and
//! cascade splits that change while no cascade does. The atlas and its retire
//! pass run in a render graph on the GPU; the lights and the dirty bits that
//! other passes write are the test's.
//! They return without checking when there is no GPU with an indirect draw count.

use std::collections::BTreeSet;
use std::sync::Arc;

use bytemuck::Zeroable;
use helio_core::graph::ports::{Io, Port, PortDecl, Ports, Value};
use helio_core::{
    GpuCameraUniforms, PassContext, PassIo, RenderGraph, RenderPass, SceneBufferProjection,
    SceneInput,
};
use helio_light_api::{
    ResidencyTable, ShadowAtlasControl, ShadowBudget, ShadowDirtyBuffers, ShadowFaceMode,
    ShadowFaceService, ShadowMatricesFrameData, ShadowResident, ShadowTile, MAX_SHADOW_CASTERS,
    MAX_SHADOW_FACES, SHADOW_ATLAS_TARGET, SHADOW_VIEWS,
};
use helio_pass_shadow_matrix::ShadowAtlasPass;

const ATLAS: u32 = 1024;
const TILE: u32 = 64;
const MATRIX_BYTES: u64 = 96;
/// The most faces a frame visits outside the budget.
const FREE_VISITS: usize = 192;
/// More faces than that: this many point lights of six.
const LAMPS: usize = 40;
const FACES: usize = LAMPS * 6;
/// Frames from a dirty bit to the visit the CPU plans for it: the readback is
/// copied, mapped and read, and one copy may be in flight already.
const READBACK_FRAMES: usize = 5;

#[derive(Clone, Copy)]
struct ViewsPorts {
    views: Port<Value<ShadowMatricesFrameData>>,
}

impl Ports for ViewsPorts {
    fn declare(io: &mut Io) -> Self {
        Self {
            views: io.publish("shadow_views", SHADOW_VIEWS),
        }
    }
}

/// Publishes the test's shadow views.
struct Views {
    decls: Vec<PortDecl>,
    io: ViewsPorts,
    data: ShadowMatricesFrameData,
}

impl RenderPass for Views {
    fn name(&self) -> &'static str {
        "Views"
    }
    fn ports(&self) -> &[PortDecl] {
        &self.decls
    }
    fn publish(&self, ports: &mut PassIo<'_>) {
        ports.publish(self.io.views, self.data.clone());
    }
    fn execute(&mut self, _ctx: &mut PassContext) -> helio_core::Result<()> {
        Ok(())
    }
}

/// A camera that rests.
struct Still {
    device: Arc<wgpu::Device>,
    queue: Arc<wgpu::Queue>,
    camera_buffer: wgpu::Buffer,
    camera: GpuCameraUniforms,
    buffers: SceneBufferProjection,
    frame: u64,
}

impl SceneInput for Still {
    fn device(&self) -> &Arc<wgpu::Device> {
        &self.device
    }
    fn queue(&self) -> &Arc<wgpu::Queue> {
        &self.queue
    }
    fn frame_count(&self) -> u64 {
        self.frame
    }
    fn camera(&self) -> &wgpu::Buffer {
        &self.camera_buffer
    }
    fn camera_data(&self) -> &GpuCameraUniforms {
        &self.camera
    }
    fn camera_generation(&self) -> u64 {
        1
    }
    fn scene_buffers(&self) -> &SceneBufferProjection {
        &self.buffers
    }
    fn world_origin(&self) -> glam::DVec3 {
        glam::DVec3::ZERO
    }
}

struct Atlas {
    graph: RenderGraph,
    scene: Still,
    color: wgpu::TextureView,
    depth: wgpu::TextureView,
    control: ShadowAtlasControl,
    dirty: ShadowDirtyBuffers,
    desired: wgpu::Buffer,
    published: wgpu::Buffer,
}

/// A light with `faces` tiles, the first of them the atlas's tile `first`.
fn light(light_type: u32, faces: usize, first: usize) -> ShadowResident {
    let mut resident = ShadowResident {
        owner: 1 + first as u32,
        light_type,
        score: 1.0,
        strength: 1.0,
        resolution: TILE,
        ..Default::default()
    };
    let columns = (ATLAS / TILE) as usize;
    for (f, tile) in resident.tiles.iter_mut().take(faces).enumerate() {
        let at = first + f;
        assert!(at < columns * columns, "the atlas is full");
        *tile = ShadowTile {
            x: (at % columns) as u32 * TILE,
            y: (at / columns) as u32 * TILE,
            size: TILE,
            valid: 1,
        };
    }
    resident
}

impl Atlas {
    /// `None`, with the reason printed, where the test cannot run.
    fn new(lights: &[ShadowResident]) -> Option<Self> {
        let instance = wgpu::Instance::new(helio_core::wgpu_instance_descriptor());
        let Ok(adapter) = pollster::block_on(instance.request_adapter(&Default::default())) else {
            eprintln!("skipping: no GPU adapter available");
            return None;
        };
        let counted = wgpu::Features::MULTI_DRAW_INDIRECT_COUNT;
        if !adapter.features().contains(counted) {
            eprintln!("skipping: the GPU has no indirect draw count");
            return None;
        }
        let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            required_features: counted,
            required_limits: adapter.limits(),
            ..Default::default()
        }))
        .expect("device");
        let (device, queue) = (Arc::new(device), Arc::new(queue));

        let target = |format| {
            device
                .create_texture(&wgpu::TextureDescriptor {
                    label: Some("atlas schedule"),
                    size: wgpu::Extent3d {
                        width: 16,
                        height: 16,
                        depth_or_array_layers: 1,
                    },
                    mip_level_count: 1,
                    sample_count: 1,
                    dimension: wgpu::TextureDimension::D2,
                    format,
                    usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
                    view_formats: &[],
                    texture_binding_view_dimension: None,
                })
                .create_view(&Default::default())
        };
        let color = target(wgpu::TextureFormat::Rgba8Unorm);
        let depth = target(wgpu::TextureFormat::Depth32Float);
        let matrices = |label| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size: MAX_SHADOW_FACES as u64 * MATRIX_BYTES,
                usage: wgpu::BufferUsages::STORAGE
                    | wgpu::BufferUsages::COPY_SRC
                    | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            })
        };
        let (desired, published) = (matrices("desired"), matrices("published"));
        let mut residency = ResidencyTable::default();
        residency.residents[..lights.len()].copy_from_slice(lights);

        let control = ShadowAtlasControl::default();
        let dirty = ShadowDirtyBuffers::new(&device);
        let (decls, io) = ViewsPorts::declared(Vec::new());
        let views = Views {
            decls,
            io,
            data: ShadowMatricesFrameData {
                shadow_matrices: published.clone(),
                desired_matrices: Some(desired.clone()),
                residency: Some(Arc::new(residency)),
                budget: ShadowBudget::default(),
                shadow_count: MAX_SHADOW_FACES as u32,
                per_caster_dirty_gen: [0; MAX_SHADOW_CASTERS],
                movable_objects_generation: 0,
                caster_layout: None,
            },
        };
        let (atlas, retire) =
            ShadowAtlasPass::new_pair(&device, ATLAS, dirty.clone(), control.clone(), false);
        let mut graph = RenderGraph::new(&device, &queue);
        graph.add_pass(Box::new(views));
        graph.add_pass(Box::new(atlas));
        graph.add_pass(Box::new(retire));
        graph.lock(16, 16);

        let scene = Still {
            camera_buffer: device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("atlas schedule camera"),
                size: 2 * std::mem::size_of::<GpuCameraUniforms>() as u64,
                usage: wgpu::BufferUsages::STORAGE
                    | wgpu::BufferUsages::UNIFORM
                    | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }),
            camera: GpuCameraUniforms::zeroed(),
            buffers: SceneBufferProjection::default(),
            frame: 0,
            device,
            queue,
        };
        Some(Self {
            graph,
            scene,
            color,
            depth,
            control,
            dirty,
            desired,
            published,
        })
    }

    fn lamps() -> Option<Self> {
        let lamps: Vec<_> = (0..LAMPS).map(|lamp| light(1, 6, lamp * 6)).collect();
        Self::new(&lamps)
    }

    /// Runs a frame and returns the faces it visited.
    fn frame(&mut self) -> Vec<ShadowFaceService> {
        self.graph
            .execute(&self.scene, &self.color, &self.depth)
            .expect("frame");
        self.scene
            .device
            .poll(wgpu::PollType::wait_indefinitely())
            .expect("poll");
        self.scene.frame += 1;
        let target = self.graph.offered(SHADOW_ATLAS_TARGET);
        target.expect("the shadow atlas").selected.to_vec()
    }

    /// Draws every face once and lets the atlas come to rest: no static layer
    /// is opened any more.
    fn settle(&mut self) {
        for _ in 0..200 {
            if self.frame().iter().all(|v| v.mode == ShadowFaceMode::Held) {
                return;
            }
        }
        panic!("the atlas never rests");
    }

    /// What caster invalidation does when casters change: it dirties the
    /// dynamic layer of `faces`, all their pages. The CPU is not told.
    fn dirty_casters(&self, faces: std::ops::Range<usize>) {
        let queue = &self.scene.queue;
        let words = |count: usize, word: u32| -> Vec<u8> {
            bytemuck::cast_slice(&vec![word; count]).to_vec()
        };
        let (first, count) = (faces.start as u64, faces.len());
        queue.write_buffer(&self.dirty.face_dirty, first * 4, &words(count, 1));
        queue.write_buffer(
            &self.dirty.face_pages,
            first * 8,
            &words(count * 2, u32::MAX),
        );
    }

    fn read(&self, buffer: &wgpu::Buffer, offset: u64, words: u64) -> Vec<u32> {
        let device = &self.scene.device;
        let staging = device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: words * 4,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut encoder = device.create_command_encoder(&Default::default());
        encoder.copy_buffer_to_buffer(buffer, offset, &staging, 0, words * 4);
        self.scene.queue.submit([encoder.finish()]);
        staging
            .slice(..)
            .map_async(wgpu::MapMode::Read, |r| r.expect("map"));
        device
            .poll(wgpu::PollType::wait_indefinitely())
            .expect("poll");
        let bytes = staging.slice(..).get_mapped_range().expect("mapped");
        let words = bytes.as_chunks::<4>().0;
        words.iter().map(|&word| u32::from_le_bytes(word)).collect()
    }
}

/// A caster that moves into a face while the others rest is drawn in the same
/// frame: a face with nothing the CPU knows of is visited all the same, and its
/// dirty words pick what is drawn.
#[test]
fn a_face_at_rest_draws_a_caster_in_the_frame_it_is_dirtied() {
    let Some(mut atlas) = Atlas::new(&[light(1, 6, 0), light(1, 6, 6)]) else {
        return;
    };
    atlas.settle();
    atlas.dirty_casters(8..9);
    let visits = atlas.frame();
    assert_eq!(visits.len(), 12);
    assert!(visits
        .iter()
        .all(|v| v.mode == ShadowFaceMode::Held && !v.static_dirty));
    assert_eq!(atlas.read(&atlas.dirty.face_dirty, 8 * 4, 1), [0]);
}

/// One frame visits no more faces than it may; the rest are visited once their
/// bits are read back, ahead of those already drawn.
#[test]
fn faces_beyond_a_frames_visits_wait_for_their_dirty_bits() {
    let Some(mut atlas) = Atlas::lamps() else {
        return;
    };
    atlas.settle();
    atlas.dirty_casters(0..FACES);
    let visits = atlas.frame();
    assert_eq!(visits.len(), FREE_VISITS);
    assert!(visits.iter().all(|v| v.mode == ShadowFaceMode::Held));
    let first: BTreeSet<usize> = visits.iter().map(|v| v.face).collect();
    let mut waiting: BTreeSet<usize> = (0..FACES).filter(|f| !first.contains(f)).collect();
    assert_eq!(waiting.len(), FACES - FREE_VISITS);
    for _ in 0..READBACK_FRAMES {
        for visit in atlas.frame() {
            waiting.remove(&visit.face);
        }
    }
    assert!(waiting.is_empty(), "never visited: {waiting:?}");
    let dirty = atlas.read(&atlas.dirty.face_dirty, 0, FACES as u64);
    assert!(dirty.iter().all(|&bits| bits == 0), "a face stayed dirty");
}

/// A face whose static rebuild finds no room in the budget draws its movable
/// casters over the static layer it has, and still gets its turn: here the static
/// casters change every frame, so more faces wait than a frame can rebuild.
#[test]
fn a_face_waiting_for_its_static_rebuild_draws_its_movable_casters() {
    let Some(mut atlas) = Atlas::lamps() else {
        return;
    };
    // Nothing is drawn over a static layer that was never drawn.
    atlas.dirty_casters(0..FACES);
    let visits = atlas.frame();
    assert!(visits.iter().all(|v| v.mode == ShadowFaceMode::InPlace));
    atlas.settle();

    atlas.control.set_static_generation(1);
    let per_frame = atlas
        .frame()
        .iter()
        .filter(|v| v.mode == ShadowFaceMode::InPlace)
        .count();
    assert!(per_frame > 0 && per_frame < FACES);
    atlas.settle();

    let mut turns = BTreeSet::new();
    let frames = FACES.div_ceil(per_frame);
    for frame in 0..frames {
        atlas.control.set_static_generation(2 + frame as u64);
        atlas.dirty_casters(0..FACES);
        let visits = atlas.frame();
        let (rebuilt, held): (Vec<&ShadowFaceService>, Vec<&ShadowFaceService>) = visits
            .iter()
            .partition(|v| v.mode == ShadowFaceMode::InPlace);
        assert_eq!(rebuilt.len(), per_frame, "frame {frame}");
        assert!(rebuilt.iter().all(|v| v.static_dirty));
        assert_eq!(held.len(), FREE_VISITS, "frame {frame}");
        assert!(held
            .iter()
            .all(|v| v.mode == ShadowFaceMode::Held && !v.static_dirty));
        turns.extend(rebuilt.iter().map(|v| v.face));
    }
    assert_eq!(turns.len(), FACES, "a waiting face was never rebuilt");
}

/// Farther geometry moves the cascade splits while the cascades stay where they
/// are: their row is published although nothing else is dirty, and the atlas
/// rests again.
#[test]
fn cascade_splits_that_change_alone_are_published() {
    // A sun of four cascades; its fifth row holds the splits.
    let Some(mut atlas) = Atlas::new(&[light(0, 4, 0)]) else {
        return;
    };
    atlas.settle();
    let splits = [5.0f32, 20.0, 80.0, 300.0].map(f32::to_bits);
    let row = 4 * MATRIX_BYTES;
    assert_ne!(atlas.read(&atlas.published, row, 4), splits);
    let queue = &atlas.scene.queue;
    queue.write_buffer(&atlas.desired, row, bytemuck::cast_slice(&splits));
    // As caster invalidation marks a row that changed: both layers.
    queue.write_buffer(&atlas.dirty.face_dirty, 4 * 4, &3u32.to_le_bytes());
    let mut visits = Vec::new();
    for _ in 0..READBACK_FRAMES {
        visits.extend(atlas.frame());
    }
    assert_eq!(atlas.read(&atlas.published, row, 4), splits);
    assert!(
        visits.iter().all(|v| v.mode == ShadowFaceMode::Held),
        "{visits:?}"
    );
    assert_eq!(atlas.read(&atlas.dirty.face_dirty, 4 * 4, 1), [0]);
    atlas.settle();
}
