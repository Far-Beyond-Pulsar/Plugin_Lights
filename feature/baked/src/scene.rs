//! What a bake lights: the surfaces that get a lightmap and the reflection
//! captures ([`BakeScene`]), and at what quality ([`BakeQuality`]). What the
//! rays meet, and what shines, is not here: the renderer traces its own scene.

use glam::DVec3;
use helio_pass_reference::ReferenceSettings;
use serde::{Deserialize, Serialize};

/// One section of an object with a lightmap, by what names it for good: the
/// object's own id and its section. A standalone host's object is its
/// `static_objects` row.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub struct SurfaceKey {
    pub object: u128,
    pub section: u32,
}

/// A surface to bake: its triangles where they are, and the lightmap UVs
/// (UV1) its drawer reads.
#[derive(Clone, Debug)]
pub struct BakeSurface {
    pub key: SurfaceKey,
    /// Metres from [`BakeScene::origin`].
    pub positions: Vec<[f32; 3]>,
    /// Unit normals.
    pub normals: Vec<[f32; 3]>,
    pub uvs: Vec<[f32; 2]>,
    /// Triangles into the three above.
    pub indices: Vec<u32>,
}

/// A reflection capture to bake.
#[derive(Clone, Copy, Debug)]
pub struct BakeCapture {
    pub id: u128,
    pub position: DVec3,
}

#[derive(Clone, Debug, Default)]
pub struct BakeScene {
    /// The world point the surfaces' positions are measured from.
    pub origin: DVec3,
    pub surfaces: Vec<BakeSurface>,
    pub captures: Vec<BakeCapture>,
}

/// What a bake spends.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BakeQuality {
    /// Lightmap texels a metre of surface; fewer where the atlas would not
    /// hold them ([`crate::Bake::texels_per_metre`]).
    pub texels_per_metre: f32,
    /// The lightmap atlas's largest side.
    pub max_atlas: u32,
    pub paths_per_texel: u32,
    /// A capture's cube face in texels, a power of two.
    pub cube_face: u32,
    pub paths_per_look: u32,
    /// Surfaces a path meets at most.
    pub bounces: u32,
    /// Paths traced a frame: more finish sooner, fewer leave the GPU to
    /// whatever else draws.
    pub paths_per_frame: u32,
}

impl BakeQuality {
    /// To see where the light goes: seconds.
    pub const PREVIEW: Self = Self {
        texels_per_metre: 2.0,
        max_atlas: 2048,
        paths_per_texel: 64,
        cube_face: 64,
        paths_per_look: 64,
        bounces: 8,
        paths_per_frame: 1 << 19,
    };
    /// To work with.
    pub const MEDIUM: Self = Self {
        texels_per_metre: 5.0,
        max_atlas: 4096,
        paths_per_texel: 256,
        cube_face: 128,
        paths_per_look: 256,
        ..Self::PREVIEW
    };
    /// To ship.
    pub const HIGH: Self = Self {
        texels_per_metre: 10.0,
        paths_per_texel: 1024,
        paths_per_look: 1024,
        cube_face: 256,
        bounces: 12,
        ..Self::MEDIUM
    };

    /// The path tracer's settings a renderer bakes with, installed as its
    /// feature setting.
    pub fn reference(&self) -> ReferenceSettings {
        ReferenceSettings {
            max_depth: self.bounces.clamp(1, helio_pass_reference::MAX_DEPTH),
            paths_per_frame: self.paths_per_frame,
            starts: true,
            ..Default::default()
        }
    }
}
