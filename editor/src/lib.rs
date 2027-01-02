//! Lights (`pulsar.lights`): the editor crate -- the level editor's light
//! icon, Create menu entries, environment mixer entries and starter setups
//! ([`level_editor`]), and the lights of imported models ([`model_lights`]), and the Lighting mode that bakes a level's light ([`bake`]). It registers nothing itself: the plugin's root crate
//! (`lights_plugin`, with its `editor` feature) submits these through the
//! level editor's extension points.

// The level editor UI's text (`locales/`).
rust_i18n::i18n!("locales", fallback = "en");

/// The names the level editor shows for this plugin's entries.
pub mod bake;
pub mod labels;
pub mod level_editor;
pub mod model_lights;
pub mod selection_guides;
