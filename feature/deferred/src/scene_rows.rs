//! The reflection captures' scene rows (a row join, see
//! `helio_scene_join::RowJoin`): the placed captures with a baked cube, packed
//! into [`MAX_REFLECTION_CAPTURES`] rows of [`REFLECTION_CAPTURES`]. Position,
//! box axes and size follow the owner's transform; positions are in the
//! frame's space.

use helio_scene_join::{placement::*, BufferKey, Placement, RowJoin, RowJoinKeys, RowTable};

use crate::{ReflectionCaptureRow, MAX_REFLECTION_CAPTURES, REFLECTION_CAPTURES};

/// A source row: local half-extents and transition distance, radius,
/// brightness, the cube's layer (0: none, not placed) and the shape.
pub const REFLECTION_CAPTURE_SOURCE_ROW_BYTES: u64 = 32;
/// The source word that places a row: its cube's layer.
const LAYER_WORD: u32 = 6;

const CAPTURE_PLACEMENT: Placement = Placement::new(
    REFLECTION_CAPTURES.name(),
    include_str!("../shaders/rows_captures.wgsl"),
)
.from_owner();

/// The captures' row join, from their source rows at `sources`.
pub fn scene_rows(device: &wgpu::Device, keys: RowJoinKeys, sources: BufferKey) -> RowJoin {
    RowJoin::new(
        device,
        "ReflectionCaptureRows",
        keys,
        vec![RowTable::new(
            "Reflection Capture Rows",
            REFLECTION_CAPTURES.key(),
            sources,
            REFLECTION_CAPTURE_SOURCE_ROW_BYTES,
            (size_of::<ReflectionCaptureRow>() / 4) as u32,
            GATE_HIDDEN,
        )
        .placed_by(CAPTURE_PLACEMENT)
        .gated_on(LAYER_WORD)
        .packed(MAX_REFLECTION_CAPTURES)],
    )
}
