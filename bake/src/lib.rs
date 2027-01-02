//! A level's baked lighting (`pulsar.bake`): the component that holds it
//! ([`BakedLightingComponent`]), and, for what draws, its file ([`file`]),
//! what keeps it with the loaded level ([`loaded`]), what a renderer shows of
//! it ([`host_part`]), what a bake lights ([`extract`]) and the bake itself
//! ([`bake`]).
//!
//! The plugin's root crate registers all of it.

mod component;

#[cfg(feature = "gpu")]
pub mod bake;
#[cfg(feature = "gpu")]
pub mod extract;
#[cfg(feature = "gpu")]
pub mod file;
#[cfg(feature = "gpu")]
pub mod host_part;
#[cfg(feature = "gpu")]
pub mod loaded;
#[cfg(feature = "gpu")]
pub mod remote;

pub use component::*;
