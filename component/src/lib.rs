//! Lights (`pulsar.lights`): the component crate of the plugin that owns
//! lights.
//!
//! - The components: [`LightComponent`] (a directional, point, spot or area
//!   light; its derived source row, [`LightSourceRow`]) and
//!   [`ReflectionCaptureComponent`] (a parallax reflection probe's volume).
//! - Its scene derivation: the lights' join ([`light_join`] over
//!   `helio_pass_light_cull::scene_rows`: the light list, its directional
//!   light and the editor's light icons) and the columns it reads
//!   ([`register_columns`]).
//! - Directional lights are not a level singleton: a level may hold several
//!   (the sky draws each as an emitter; [`directional_lights`] in level order).
//! - The plugin's Helio features ([`render_features`]: the shadow views, the
//!   light binning, the lighting models, the billboards), their settings
//!   ([`configure_renderer`] from [`helio_light_api::SHADOWS`]) and a light
//!   object's editor icon ([`light_icon`]).
//! - The lights other plugins' objects give ([`live`]).
//! - Which light is the level's sun, for what follows the hour
//!   ([`toward_the_sun`]).
//! - The level's time of day, which stands that sun
//!   ([`TimeOfDayComponent`]).
//!
//! This crate registers nothing itself: the plugin's root crate
//! (`lights_plugin`) submits the component classes, the join, the features,
//! the settings group, the view icon and the movability, in one place.

#[cfg(feature = "gpu")]
mod rendering;
#[cfg(feature = "gpu")]
pub use rendering::*;

mod light;
pub mod live;
mod reflection_capture;
mod sun;
mod time_of_day;
#[cfg(feature = "editor")]
mod time_of_day_editor;

pub use light::*;
pub use reflection_capture::*;
pub use sun::{sun, toward_the_sun};
pub use time_of_day::{
    DayHour, TIME_OF_DAY_CLASS, TimeOfDayComponent, step as step_time_of_day, sun_direction,
};

use pulsar_scene_model::attachments;
use pulsar_scenedb::{Entity, World};

/// The light component's class name.
pub const LIGHT_CLASS: &str = "LightComponent";

/// Whether `light`, on an enabled instance, is a directional light that
/// casts.
pub fn is_directional(light: &LightComponent) -> bool {
    light.general.enabled && light.general.light_type == LightType::Directional
}

/// Every casting directional light: the enabled `LightComponent` instances
/// whose light is enabled and directional, in level order (the first is the
/// primary sun of whatever reads one).
pub fn directional_lights(world: &World) -> Vec<Entity> {
    engine_backend::scene::level_rules::attached_in_level_order(
        world,
        world
            .query::<&LightComponent>()
            .filter(|(instance, light)| {
                is_directional(light) && attachments::is_enabled(world, *instance)
            })
            .map(|(instance, _)| instance),
    )
}
