//! Reflection capture component: places a parallax-corrected reflection probe's
//! influence volume in the scene.
//!
//! A capture's cube is traced when the level's lighting is baked
//! (`pulsar.bake`), which gives each baked capture its layer of the frame's
//! reflection cube array ([`ReflectionCaptureComponent::layer`]). A capture
//! without one contributes nothing: glossy surfaces keep what the layers above
//! and the sky give them.
//!
//! Its rows: each write derives a [`ReflectionCaptureSourceRow`], which the
//! plugin's row join (`helio_pass_deferred_light::scene_rows`) places by the
//! owner into the rows deferred lighting reads.

use engine_class_derive::{engine_class, world_component};
use pulsar_reflection::Reflectable;
use serde::{Deserialize, Serialize};

pub const REFLECTION_CAPTURE_CLASS_NAME: &str = "ReflectionCaptureComponent";

/// Influence-volume shape. Mirrors `helio_pass_deferred_light::ReflectionCaptureShape`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize, Reflectable)]
pub enum ReflectionCaptureShape {
    /// Radial influence, faded over the outer 10% of `influence_radius`.
    #[default]
    Sphere,
    /// Oriented box influence (takes its rotation from the owning object),
    /// faded over `transition_distance` from each face.
    Box,
}

/// Places a reflection probe influence volume in the scene. Where volumes
/// overlap, the smaller one covers the larger.
#[engine_class(category = "Rendering", clone, debug, serialize, deserialize)]
pub struct ReflectionCaptureComponent {
    #[property]
    pub enabled: bool,
    #[property]
    pub shape: ReflectionCaptureShape,
    /// Sphere influence radius, in world units, times the owner's largest
    /// scale. Ignored for `Box` shape.
    #[property(min = 0.1, max = 10000.0, step = 0.5)]
    pub influence_radius: f32,
    /// Box half-extents along the owner's axes, times its scale. Ignored for
    /// `Sphere` shape.
    #[property]
    pub extents: [f32; 3],
    /// Distance over which a box capture fades out at its faces. Sphere
    /// captures always fade over the outer 10% of `influence_radius`
    /// instead, regardless of this value.
    #[property(min = 0.0, max = 100.0, step = 0.1)]
    pub transition_distance: f32,
    /// Linear multiplier on the sampled radiance.
    #[property(min = 0.0, max = 10.0, step = 0.05)]
    pub brightness: f32,
    /// Its layer of the loaded bake's reflection cubes; 0 while it has none
    /// (layer 0 is the sky's). Set by whoever loads the bake, never saved.
    #[serde(skip)]
    pub layer: u32,
}

impl Default for ReflectionCaptureComponent {
    fn default() -> Self {
        Self {
            enabled: true,
            shape: ReflectionCaptureShape::Sphere,
            influence_radius: 10.0,
            extents: [5.0; 3],
            transition_distance: 1.0,
            brightness: 1.0,
            layer: 0,
        }
    }
}

// The plugin's root crate registers the class.
#[world_component]
impl ReflectionCaptureComponent {}

#[cfg(feature = "gpu")]
pub use rows::*;

#[cfg(feature = "gpu")]
mod rows {
    use super::*;
    use helio_pass_deferred_light::scene_rows as pass;
    use pulsar_scenedb::gpu::{GpuMirrorHandle, SceneGpuStore};
    use pulsar_scenedb_derive::SceneStore;

    /// Where the captures' source rows live.
    pub const REFLECTION_CAPTURE_SOURCES_BUFFER: &str = "reflection_capture_sources";

    /// A capture before its owner places it
    /// (`helio_pass_deferred_light::scene_rows`). All zero, which the join
    /// skips, while it is disabled or has no baked cube.
    #[derive(SceneStore, bytemuck::Pod, bytemuck::Zeroable, Clone, Copy, Debug, PartialEq)]
    #[repr(C)]
    #[gpu(layout = packed, buffer = "reflection_capture_sources")]
    pub struct ReflectionCaptureSourceRow {
        /// Local half-extents, then the transition distance.
        #[gpu]
        pub extents_transition: [f32; 4],
        #[gpu]
        pub radius: f32,
        #[gpu]
        pub brightness: f32,
        /// The baked cube's layer; the row's gate.
        #[gpu]
        pub layer: u32,
        #[gpu]
        pub shape: u32,
    }

    impl ReflectionCaptureSourceRow {
        pub fn of(capture: &ReflectionCaptureComponent) -> Self {
            if !capture.enabled || capture.layer == 0 {
                return bytemuck::Zeroable::zeroed();
            }
            let [x, y, z] = capture.extents;
            Self {
                extents_transition: [x, y, z, capture.transition_distance],
                radius: capture.influence_radius,
                brightness: capture.brightness,
                layer: capture.layer,
                shape: match capture.shape {
                    ReflectionCaptureShape::Sphere => {
                        helio_pass_deferred_light::ReflectionCaptureShape::Sphere as u32
                    }
                    ReflectionCaptureShape::Box => {
                        helio_pass_deferred_light::ReflectionCaptureShape::Box as u32
                    }
                },
            }
        }
    }

    // The join reads rows of this size.
    const _: () = assert!(
        size_of::<ReflectionCaptureSourceRow>() as u64 == pass::REFLECTION_CAPTURE_SOURCE_ROW_BYTES
    );

    fn capture_dispatch(mirror: &GpuMirrorHandle, row: u32, data: *const (), is_new_insert: bool) {
        // SAFETY: SceneDB reaches this only through `ReflectionCaptureComponent`'s
        // own `ComponentId`, with a pointer to a live value.
        let capture = unsafe { &*(data as *const ReflectionCaptureComponent) };
        pulsar_scenedb::gpu::write_derived_row(
            mirror,
            row,
            &ReflectionCaptureSourceRow::of(capture),
            is_new_insert,
        );
    }

    fn capture_clear(mirror: &GpuMirrorHandle, row: u32) {
        pulsar_scenedb::gpu::clear_derived_row::<ReflectionCaptureSourceRow>(mirror, row);
    }

    pulsar_scenedb::pulsar_reflection::inventory::submit! {
        pulsar_scenedb::gpu::GpuMirrorRegistration {
            component_id: pulsar_scenedb::component_id::<ReflectionCaptureComponent>,
            dispatch: capture_dispatch,
        }
    }

    pulsar_scenedb::pulsar_reflection::inventory::submit! {
        pulsar_scenedb::gpu::GpuClearRegistration {
            component_id: pulsar_scenedb::component_id::<ReflectionCaptureComponent>,
            clear: capture_clear,
        }
    }

    /// Registers the captures' source rows.
    pub fn register_capture_columns(
        store: &mut SceneGpuStore,
        device: &std::sync::Arc<wgpu::Device>,
    ) {
        ReflectionCaptureSourceRow::register_gpu_columns_growable(store, 8, device);
    }

    /// The captures' row join: places each by its owner, into the rows deferred
    /// lighting reads.
    pub fn capture_derivation(
        device: &wgpu::Device,
        keys: helio_scene_join::RowJoinKeys,
    ) -> Box<dyn helio_scene_join::SceneDerivation> {
        Box::new(pass::scene_rows(
            device,
            keys,
            helio_scene_join::BufferKey::of(REFLECTION_CAPTURE_SOURCES_BUFFER),
        ))
    }
}
