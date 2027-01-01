//! # Baked light (`pulsar.lights`)
//!
//! What lights leave behind is computed once, through Nebula, and rendered
//! through the frame's contracts.
//!
//! | Bake | What it produces | How the frame reads it |
//! |---|---|---|
//! | Lightmap | Each object's indirect (bounced) irradiance in an atlas | The objects' atlas UV as the G-buffer surface payload; [`BakedIrradiancePass`] writes it into the frame's indirect diffuse, over the GI probes' |
//! | Reflection probes | A pre-filtered cube array | The frame's environment cubes |
//!
//! Lights stay dynamic: the lightmap holds indirect light only (stationary
//! lights in another engine's terms), so a moved light's direct light and
//! shadows stay right and nothing is counted twice.
//!
//! Each bake is a Nebula builder ([`builders`]), which the plugin's root
//! registers: scene and settings in, result out. On a cluster with several
//! graphics cards a bake runs as pieces (bands of the atlas, runs of probes)
//! and a job that merges them, with the same result.
//! A standalone host runs them on its renderer's device with
//! `helio_light_host::bake_lighting`, which installs the result.

mod bake;
mod config;
mod data;
mod feature;
mod inject;
mod irradiance;

pub use bake::{builders, run_bake_blocking};
pub use config::{LightBakeConfig, ProbeSpec};
pub use data::BakedData;
pub use feature::{BakedLighting, BakedLightingFeature};
pub use inject::{BakeInjectPass, InjectPorts};
pub use irradiance::{BakedIrradiancePass, IrradiancePorts};

// The settings of the bakers, which a bake's config holds.
pub use pulsar_nebula::bakers::light::LightmapConfig;
pub use pulsar_nebula::bakers::probe::ProbeConfig;
