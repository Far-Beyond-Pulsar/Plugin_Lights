//! The lights' public contract (`pulsar.lights`): what another kind reads
//! of the lights, and the only place it reads it from.
//!
//! - the light list ([`LIGHT_LIST`], [`GpuLight`]) and the directional
//!   lights published with it ([`DIRECTIONAL_LIGHTS`]);
//! - the z-binned light list and tile bitmasks ([`binning`]: [`LightZBinGrid`], [`LIGHT_ZBINS`]);
//! - the shadow views ([`shadows`]): their per-face matrices, atlas budget,
//!   settings ([`ShadowSettings`], host group [`SHADOWS`]) and the
//!   per-caster dirty flags what casts into them reads;
//! - the sun's occlusion by terrain that does not draw into the shadow maps
//!   ([`sun_occlusion`]), which such a terrain publishes and media read, and
//!   the pages behind it: one manager a view's graph ([`SunPageManager`],
//!   planning them as [`sun_pages`]), which everyone who fills pages takes
//!   from the graph's [`SunPagesSlot`] and runs once a frame between them
//!   ([`SunPages::begin_frame`]);
//! - the coarse sun map of casters left out of the shadow maps
//!   ([`COARSE_SUN_FRAME`], [`COARSE_SUN_MAP`]), which media read;
//! - the light another plugin's object gives ([`LiveLight`]), such as a fire;
//! - the IES profiles and light functions ([`IesProfiles`], the stand-in
//!   [`ies_stand_in`]);
//! - the closed form's table ([`ltc_table`]: linearly transformed cosines
//!   fitted to the frame's specular lobe);
//! - in WGSL: [`LIGHT_LIST_SNIPPET`] (`//!use light_list`, with the one
//!   falloff `light_arrival`), [`LIGHT_INCIDENCE_SNIPPET`]
//!   (`//!use light_incidence`, a light's full incidence at a point),
//!   [`LIGHT_SHAPES_SNIPPET`] (`//!use light_shapes`, a shaped light
//!   sampled: `light_sample_evaluate`, `light_shape_pdf`),
//!   [`LIGHT_LTC_SNIPPET`] (`//!use light_ltc`, its closed form),
//!   [`LIGHT_FORWARD_SNIPPET`] (`//!use light_forward`, the forward light
//!   function; an opaque forward drawer takes all its light from
//!   [`ForwardLighting`], `forward_light`), [`LIGHT_RAY_SNIPPET`] (`//!use light_rays`, the shadow ray
//!   toward a light), [`SHADOW_ATLAS_SNIPPET`] (`//!use shadow_atlas`),
//!   [`SHADOW_LOOKUP_SNIPPET`] (`//!use shadow_lookup`),
//!   [`CONTACT_SHADOW_SNIPPET`] (`//!use contact_shadow`) and
//!   [`SUN_OCCLUSION_SNIPPET`] (`//!use sun_occlusion`).
//!
//! No passes: a kind that reads lights depends on this crate, never on the
//! lights' feature crates. How others draw the line: Bevy's `bevy_pbr`
//! exports its light and cluster structs and `#import`able WGSL to any
//! crate shading against them; another engine's light data is one renderer-owned
//! definition (`LightData.ush`) every shader includes. Here the owner is
//! the lights plugin and the import is its snippet, so a change to a row
//! lands in one file and every reader compiles against it. With
//! `host-rows`, the light list's row as a SceneDB component for standalone
//! hosts ([`host_rows`]).

// The render and planner threads must never wait on whoever reads the process's
// output: diagnostics go to the host's logger (`log`), not to stderr.
#![cfg_attr(not(test), deny(clippy::print_stderr))]

mod kind;
pub use kind::*;
mod live;
pub use live::LiveLight;

#[cfg(feature = "gpu")]
pub mod binning;
#[cfg(feature = "gpu")]
mod coarse_sun;
#[cfg(feature = "gpu")]
mod direct;
#[cfg(feature = "gpu")]
mod ies;
#[cfg(feature = "gpu")]
mod light;
#[cfg(feature = "gpu")]
mod ltc;
#[cfg(feature = "gpu")]
mod settings;
#[cfg(feature = "gpu")]
pub mod shadows;
#[cfg(feature = "gpu")]
mod signals;
#[cfg(feature = "gpu")]
pub mod sun_occlusion;
#[cfg(feature = "gpu")]
mod sun_occlusion_tier;
#[cfg(feature = "gpu")]
mod sun_page_draw;
#[cfg(feature = "gpu")]
mod sun_page_layers;
#[cfg(feature = "gpu")]
mod sun_page_manager;
#[cfg(feature = "gpu")]
mod sun_page_share;
#[cfg(feature = "gpu")]
pub mod sun_pages;

#[cfg(feature = "gpu")]
pub use binning::*;
#[cfg(feature = "gpu")]
pub use coarse_sun::*;
#[cfg(feature = "gpu")]
pub use direct::{DirectBuilt, DirectQuality, DirectSettings, DIRECT};

#[cfg(feature = "gpu")]
pub use ies::{
    ies_sampler, ies_stand_in, parse_ies, IesParseError, IesProfileData, IesProfiles,
    DEFAULT_IES_TEXTURE_SIZE,
};
#[cfg(feature = "gpu")]
pub use light::*;
#[cfg(feature = "gpu")]
pub use ltc::{ltc_table, ltc_table_layout_entry, LTC_SIZE, LTC_TABLE};
#[cfg(feature = "gpu")]
pub use settings::SHADOWS;
#[cfg(feature = "gpu")]
pub use shadows::*;
#[cfg(feature = "gpu")]
pub use signals::{diffuse_signal, specular_signal};
#[cfg(feature = "gpu")]
pub use sun_occlusion::*;
#[cfg(feature = "gpu")]
pub use sun_occlusion_tier::sun_reads_shadow_maps;
#[cfg(feature = "gpu")]
pub use sun_page_draw::{SunDrawPage, SunPageDraw, SunPageResolve, SUN_DRAW_SIDE};
#[cfg(feature = "gpu")]
pub use sun_page_layers::{
    DepthRange, SunDraw, SunLayer, SunLayers, SunPageReports, MAX_CHANGED_BOXES, MESH_FINEST_TEXEL,
};
#[cfg(feature = "gpu")]
pub use sun_page_manager::{SunFrame, SunPageManager, SunPageResources, SunReach};
#[cfg(feature = "gpu")]
pub use sun_page_share::{SunPages, SunPagesSlot};

#[cfg(feature = "host-rows")]
pub mod host_rows;

#[cfg(feature = "gpu")]
mod forward_lamps;
#[cfg(feature = "gpu")]
pub use forward_lamps::{BoundLamps, ForwardLampModel, ForwardLampPorts, ForwardLamps};
#[cfg(feature = "gpu")]
mod forward_lighting;
#[cfg(feature = "gpu")]
pub use forward_lighting::{
    ForwardLightParts, ForwardLightPorts, ForwardLighting, FragmentRoom, FORWARD_LIGHT_GROUP,
};
#[cfg(feature = "gpu")]
mod forward_shadows;
#[cfg(feature = "gpu")]
pub use forward_shadows::*;

#[cfg(feature = "gpu")]
mod snippets;
#[cfg(feature = "gpu")]
pub use snippets::*;
