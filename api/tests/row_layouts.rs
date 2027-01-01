//! The sun occlusion and shadow filter rows have the layout their WGSL twins declare.
//!
//! naga lays out each struct as the shader declares it, and every member and
//! the size are compared with the Rust row's.

use std::mem::{offset_of, size_of};

use helio_light_api::*;

/// Check struct `name` of `source` against a Rust row: its members in order with
/// their offsets, and its size. Only the structs named in `with` and `name` are
/// parsed, so a shader's bindings and functions are not needed.
fn check(source: &str, with: &[&str], name: &str, size: usize, rust: &[(&str, usize)]) {
    let code: String = source
        .lines()
        .map(|line| line.split("//").next().unwrap_or_default())
        .collect::<Vec<_>>()
        .join("\n");
    let declaration = |name: &str| {
        let start = code
            .match_indices(&format!("struct {name}"))
            .find(|(at, found)| {
                let next = code[at + found.len()..].chars().next();
                next.is_some_and(|c| c == '{' || c.is_whitespace())
            })
            .unwrap_or_else(|| panic!("no struct {name}"))
            .0;
        let end = start + code[start..].find('}').expect("the struct closes");
        format!("{}}}\n", &code[start..end])
    };
    let structs: String = with.iter().chain([&name]).map(|n| declaration(n)).collect();
    let module = naga::front::wgsl::parse_str(&structs)
        .unwrap_or_else(|error| panic!("{}", error.emit_to_string(&structs)));
    let (members, span) = module
        .types
        .iter()
        .find_map(|(_, ty)| match &ty.inner {
            naga::TypeInner::Struct { members, span } if ty.name.as_deref() == Some(name) => {
                Some((members, *span))
            }
            _ => None,
        })
        .unwrap_or_else(|| panic!("no struct {name}"));
    let wgsl: Vec<(&str, usize)> = members
        .iter()
        .map(|m| (m.name.as_deref().unwrap_or_default(), m.offset as usize))
        .collect();
    assert_eq!(wgsl, rust, "{name}: member offsets");
    assert_eq!(span as usize, size, "{name}: size");
}

const OCCLUSION_WGSL: &str = include_str!("../src/sun_occlusion.wgsl");
const FILTER_WGSL: &str = include_str!("../src/shaders/shadow_filter.wgsl");

#[test]
fn the_occlusion_level_row() {
    check(
        OCCLUSION_WGSL,
        &[],
        "SunOcclusionLevel",
        size_of::<SunOcclusionLevel>(),
        &[
            ("texel", offset_of!(SunOcclusionLevel, texel)),
            ("frac", offset_of!(SunOcclusionLevel, frac)),
        ],
    );
}

#[test]
fn the_occlusion_epoch_row() {
    check(
        OCCLUSION_WGSL,
        &["SunOcclusionLevel"],
        "SunOcclusionEpoch",
        size_of::<SunOcclusionEpoch>(),
        &[
            ("right", offset_of!(SunOcclusionEpoch, right)),
            ("down", offset_of!(SunOcclusionEpoch, down)),
            ("forward", offset_of!(SunOcclusionEpoch, forward)),
            ("levels", offset_of!(SunOcclusionEpoch, levels)),
        ],
    );
}

#[test]
fn the_occlusion_frame_row() {
    check(
        OCCLUSION_WGSL,
        &["SunOcclusionLevel", "SunOcclusionEpoch"],
        "SunOcclusionFrame",
        size_of::<SunOcclusionFrame>(),
        &[
            ("info", offset_of!(SunOcclusionFrame, info)),
            ("atlas", offset_of!(SunOcclusionFrame, atlas)),
            ("epochs", offset_of!(SunOcclusionFrame, epochs)),
        ],
    );
}

#[test]
fn the_shadow_config_row() {
    check(
        FILTER_WGSL,
        &[],
        "ShadowConfig",
        size_of::<ShadowConfig>(),
        &[
            (
                "pcss_blocker_samples",
                offset_of!(ShadowConfig, pcss_blocker_samples),
            ),
            (
                "pcss_filter_samples",
                offset_of!(ShadowConfig, pcss_filter_samples),
            ),
            (
                "pcf_sample_count",
                offset_of!(ShadowConfig, pcf_sample_count),
            ),
            ("sun_edge_texels", offset_of!(ShadowConfig, sun_edge_texels)),
        ],
    );
}
