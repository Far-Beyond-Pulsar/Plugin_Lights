//! The coarse sun map: how much of the sun the casters that are not in the
//! sun's shadow maps stop, over a square window of the plane across the sun,
//! for readers that sample the sun in mid-air (a participating medium). One
//! owner publishes it (the casters' tracer); any reader looks it up with
//! `//!use coarse_sun_visibility` and traces nothing itself.
//!
//! Each texel is a sun line: the height towards the sun of the highest caster
//! that stops it and the share of the line it stops. A receiver below that
//! height loses that share. It is coarse by design: a fog sample reads four
//! texels and a receiver above a crown's centre reads lit.

use helio_core::graph::ports::{Buffer, Contract, Layout};

/// The map's frame as the reader and the producer lay it out
/// (`CoarseSunFrame` of `coarse_sun.wgsl`).
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub struct CoarseSunFrame {
    /// xyz towards the sun; w above 0.5 while the map holds it.
    pub toward: [f32; 4],
    /// xyz the map's first axis; w a texel's side (m).
    pub u: [f32; 4],
    /// xyz its second axis.
    pub v: [f32; 4],
    /// xy the window's lower corner in that plane, z texels along a side, w the
    /// distance from the eye within which the shadow maps still hold the
    /// casters (m).
    pub window: [f32; 4],
    /// x the `shadow_index` of the sun the map is of.
    pub sun: [u32; 4],
}

/// Bytes of one texel of the map (`vec2<f32>`: height, share).
pub const COARSE_SUN_TEXEL_BYTES: u64 = 8;

/// The frame row. A blank (no producer) reads as no map. A reader asks for the
/// map each frame it samples it by demanding this.
pub const COARSE_SUN_FRAME: Contract<Buffer> = Contract::buffer(
    "coarse_sun_frame",
    Layout {
        id: "helio.lights.coarse_sun_frame",
        stride: std::mem::size_of::<CoarseSunFrame>() as u64,
    },
);

/// The map: `side * side` texels, row by row along the second axis.
pub const COARSE_SUN_MAP: Contract<Buffer> = Contract::buffer(
    "coarse_sun_map",
    Layout {
        id: "helio.lights.coarse_sun_map",
        stride: COARSE_SUN_TEXEL_BYTES,
    },
);

/// Put in a graph build's shared values by the producer's preparer: the graph
/// publishes the map, so a reader may build its lookup in. Without it a reader
/// builds as if there were no coarse sun map.
#[derive(Clone, Copy, Debug, Default)]
pub struct CoarseSunPublished;

/// The frame row in WGSL (`//!use coarse_sun_frame_row`): `CoarseSunFrame`.
pub const COARSE_SUN_FRAME_SNIPPET: helio_core::shader::ShaderSnippet = helio_core::wgsl_snippet!(
    "//!use coarse_sun_frame_row",
    "shaders/coarse_sun_frame.wgsl"
);

/// The lookup (`//!use coarse_sun_visibility`, with
/// [`COARSE_SUN_FRAME_SNIPPET`]; a shader names both). The reader declares
/// `coarse_sun_frame: CoarseSunFrame` and `coarse_sun_map: array<vec2<f32>>`
/// as read-only storage, and calls `coarse_sun_visibility(shadow_index, p,
/// eye)`.
pub const COARSE_SUN_SNIPPET: helio_core::shader::ShaderSnippet =
    helio_core::wgsl_snippet!("//!use coarse_sun_visibility", "shaders/coarse_sun.wgsl");

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_wgsl_frame_is_the_rust_frame() {
        let source = format!(
            "{}\n@group(0) @binding(0) var<storage, read> coarse_sun_frame: CoarseSunFrame;\n\
             @group(0) @binding(1) var<storage, read> coarse_sun_map: array<vec2<f32>>;\n\
             @compute @workgroup_size(1) fn main() {{ _ = coarse_sun_visibility(0u, vec3<f32>(0.0), vec3<f32>(0.0)); }}",
            "//!use coarse_sun_frame_row\n//!use coarse_sun_visibility"
        );
        let source = helio_core::shader::resolve_with(
            &source,
            &[COARSE_SUN_FRAME_SNIPPET, COARSE_SUN_SNIPPET],
        );
        let module = naga::front::wgsl::parse_str(&source)
            .unwrap_or_else(|error| panic!("{}", error.emit_to_string(&source)));
        naga::valid::Validator::new(
            naga::valid::ValidationFlags::all(),
            naga::valid::Capabilities::all(),
        )
        .validate(&module)
        .unwrap_or_else(|error| panic!("{error:?}"));
        let span = module
            .types
            .iter()
            .find_map(|(_, ty)| match ty.inner {
                naga::TypeInner::Struct { span, .. }
                    if ty.name.as_deref() == Some("CoarseSunFrame") =>
                {
                    Some(span)
                }
                _ => None,
            })
            .expect("CoarseSunFrame");
        assert_eq!(
            u64::from(span),
            std::mem::size_of::<CoarseSunFrame>() as u64
        );
    }
}
