//! Z-binned light list + screen-tile bitmasks (`LIGHT_ZBINS`): what the light
//! culling pass publishes for every closed-form lighting consumer (analytic
//! deferred lighting, captures, forward-lit meshes, transparent meshes, water)
//! and diagnostics (the frame's per-tile light counts, `TILE_COUNTS`).
//!
//! Layout of [`LIGHT_ZBIN_DATA`] (`array<u32>`):
//! - words `0..16`: header (`num_tiles_x`, `num_tiles_y`, `tile_shift`,
//!   `words_per_tile`, `dir_count`, `local_count`, `remapped_count`,
//!   `z_bin_count`, `z_near_bits`, `z_inv_log_span_bits`, `sorted_offset`,
//!   `masks_offset`, `remapped_offset`, reserved[3]).
//! - words `16..48`: up to 32 live directional light row indices.
//! - words `48..176`: 64 z-bins, each `(min_sorted_idx, max_sorted_idx)`.
//! - `sorted_offset..`: `local_count` frustum-visible local light row indices
//!   sorted by minimum z-bin.
//! - `masks_offset..`: `words_per_tile` bitmask words for each of the
//!   `num_tiles_x` tile columns, then for each of the `num_tiles_y` tile rows
//!   (bit `s` set iff sorted local light `s`'s screen rectangle spans that
//!   column or row). A tile's lights are its column's word AND its row's.
//! - `remapped_offset..`: `remapped_count` live local light row indices for
//!   portal-remapped pixels whose world position lies in another space.

use helio_core::graph::ports::{Buffer, Contract, Layout, Value};

/// Screen-tile side in pixels.
pub const TILE_SIZE: u32 = 16;
/// Number of logarithmic depth bins along camera view Z.
pub const LIGHT_ZBINS_COUNT: u32 = 64;
/// Header words at the start of [`LIGHT_ZBIN_DATA`].
pub const LIGHT_ZBIN_HEADER_WORDS: u32 = 16;
/// Word offset of the directional light index table inside [`LIGHT_ZBIN_DATA`].
pub const LIGHT_ZBIN_DIR_OFFSET: u32 = 16;
/// Maximum directional lights stored in the z-bin header table.
pub const LIGHT_ZBIN_DIR_CAPACITY: u32 = 32;
/// The most local lights a frame's lists hold: the culler sizes them for no
/// more, and no reader's loop over them runs past it.
pub const LIGHT_ZBIN_MAX_LOCAL: u32 = 65_536;
/// Word offset of the 64 `(min, max)` z-bin pairs inside [`LIGHT_ZBIN_DATA`].
pub const LIGHT_ZBIN_BINS_OFFSET: u32 = LIGHT_ZBIN_DIR_OFFSET + LIGHT_ZBIN_DIR_CAPACITY;
/// Total fixed prefix words before the dynamic sorted/mask/remapped sections.
pub const LIGHT_ZBIN_PREFIX_WORDS: u32 = LIGHT_ZBIN_BINS_OFFSET + LIGHT_ZBINS_COUNT * 2;

/// The z-binned light grid frame data ([`LightZBinGrid`]).
pub const LIGHT_ZBINS: Contract<Value<LightZBinGrid>> =
    Contract::value("light_zbins", "helio.light_zbins");
/// The packed z-bin + tile bitmask storage buffer (`array<u32>`). Per-tile
/// light counts are the frame's `diagnostics::TILE_COUNTS`.
pub const LIGHT_ZBIN_DATA: Contract<Buffer> = Contract::buffer(
    "light_zbin_data",
    Layout {
        id: "helio.u32",
        stride: 4,
    },
);

/// Frame data published under [`LIGHT_ZBINS`].
#[derive(Clone)]
pub struct LightZBinGrid {
    /// Packed `array<u32>` storage buffer matching `//!use light_zbins`.
    pub data: wgpu::Buffer,
    /// Per-16px-tile light counts (`array<u32>`), for perf overlay & cost view.
    pub tile_light_counts: wgpu::Buffer,
    pub num_tiles_x: u32,
    pub num_tiles_y: u32,
}

/// Stand-in empty [`LIGHT_ZBIN_DATA`] buffer bound when no light culling pass
/// is present in the graph (zero directional, local, and remapped lights).
pub fn zbin_stand_in(device: &wgpu::Device) -> wgpu::Buffer {
    device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("LightZBin Stand-In"),
        size: u64::from(LIGHT_ZBIN_PREFIX_WORDS) * 4,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The readers' loops are bounded by the header: every count they walk is
    /// clamped to the constants the culler sizes its lists by.
    #[test]
    fn the_readers_bounds_are_the_culler_s() {
        let source = include_str!("shaders/light_zbins.wgsl");
        for (name, value) in [
            ("LIGHT_ZBIN_DIR_CAPACITY", LIGHT_ZBIN_DIR_CAPACITY),
            ("LIGHT_ZBIN_MAX_LOCAL", LIGHT_ZBIN_MAX_LOCAL),
        ] {
            assert!(
                source.contains(&format!("const {name}: u32 = {value}u;")),
                "{name}"
            );
        }
        for clamp in [
            "min(light_zbin_data[3u], LIGHT_ZBIN_MAX_LOCAL / 32u)",
            "min(light_zbin_data[4u], LIGHT_ZBIN_DIR_CAPACITY)",
            "min(light_zbin_data[5u], LIGHT_ZBIN_MAX_LOCAL)",
            "min(light_zbin_data[6u], LIGHT_ZBIN_MAX_LOCAL)",
        ] {
            assert!(source.contains(clamp), "{clamp}");
        }
    }
}
