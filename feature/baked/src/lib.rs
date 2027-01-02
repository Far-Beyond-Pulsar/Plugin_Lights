//! # Baked light (`pulsar.lights`)
//!
//! Light traced once, at rest, and rendered through the frame's contracts.
//!
//! | Bake | What it holds | How the frame reads it |
//! |---|---|---|
//! | Lightmap | The indirect light on each surface, in an atlas | The surfaces' atlas UV as the G-buffer surface payload; [`BakedIrradiancePass`] writes it into the frame's indirect diffuse, over the GI probes' |
//! | Reflection captures | A pre-filtered cube array | The frame's environment cubes |
//!
//! Lights stay dynamic: the lightmap holds indirect light only, so nothing is
//! counted twice.
//!
//! A [`Bake`] comes from one of two producers:
//!
//! - [`BakeJob`]: the renderer's own path tracer (`helio_pass_reference`), with
//!   the scene's own materials, lights, sky and media. The editor bakes with
//!   it. A host with a renderer built with [`BakeQuality::reference`] draws the
//!   job's frames.
//! - The Nebula builders ([`builders`], [`run_bake_blocking`]): a scene's
//!   triangles and lights as bytes in, the result out, so they run on a
//!   cluster too.

mod bake;
mod config;
mod cubes;
mod data;
mod feature;
mod filter;
mod inject;
mod irradiance;
mod job;
mod lightmap;
mod scene;
mod store;
mod unwrap;

pub use bake::{builders, run_bake_blocking};
pub use config::{LightBakeConfig, ProbeSpec};
pub use data::BakedData;
pub use feature::{BakedLighting, BakedLightingFeature};
pub use inject::{BakeInjectPass, InjectPorts};
pub use irradiance::{BakedIrradiancePass, IrradiancePorts};
pub use job::BakeJob;
pub use lightmap::is_laid_out;
pub use scene::{BakeCapture, BakeQuality, BakeScene, BakeSurface, SurfaceKey};
pub use store::Bake;
pub use unwrap::Layout;

// The settings of the bakers, which a builder bake's config holds.
pub use pulsar_nebula::bakers::light::LightmapConfig;
pub use pulsar_nebula::bakers::probe::ProbeConfig;
