//! The time of day of a level: an hour that stands the sun where it belongs.
//!
//! [`TimeOfDayComponent`] turns the level's sun ([`crate::sun`]) to its place at
//! `hour`, by the light's own direction (`advanced.rotation_offset`), which a
//! sun that never moves its object may change. The sky, the light it gives,
//! shadows and the weather follow the sun, so nothing else is told.
//!
//! The sun goes round one circle: up at 6, `noon_height` above the horizon at
//! 12, down at 18. Below the horizon the air takes its light, so a level needs
//! a sky (an atmosphere) for its night to be dark.
//!
//! Where a plugin keeps the level's clock (`pulsar_air::clock`), the component
//! and that clock show the same hour: a write of either reaches the other.

use engine_class_derive::{engine_class, world_component};
use glam::{DQuat, DVec3, EulerRot, Vec3};
use pulsar_reflection::{ReflectError, ReflectResult};
use pulsar_scene_model::attachments;
use pulsar_scene_model::hierarchy_transform::world_matrix_of;
use pulsar_scenedb::{Entity, World};
use pulsar_world_registry::SystemContext;
use serde::{Deserialize, Serialize};

use crate::LightComponent;

/// The class name of [`TimeOfDayComponent`].
pub const TIME_OF_DAY_CLASS: &str = "TimeOfDayComponent";

/// The sun is turned again once it is this far from its place, in degrees:
/// less shows in no shadow, and each turn has the shadows traced again.
const TURN_DEGREES: f32 = 0.05;

/// An hour of the day, 0 to 24. The editor shows it as a slider.
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(transparent)]
pub struct DayHour(pub f32);

fn hour_to_json(hour: &DayHour) -> ReflectResult<serde_json::Value> {
    Ok(serde_json::json!(hour.0))
}

fn hour_from_json(value: serde_json::Value) -> ReflectResult<DayHour> {
    f32::deserialize(value)
        .map(DayHour)
        .map_err(|error| ReflectError::DeserializationFailed(error.to_string()))
}

#[cfg_attr(
    feature = "editor",
    pulsar_reflection::pulsar_type(
        serialize_json_with = hour_to_json,
        deserialize_json_with = hour_from_json,
        editor = crate::time_of_day_editor::day_hour_editor
    )
)]
#[cfg_attr(
    not(feature = "editor"),
    pulsar_reflection::pulsar_type(
        serialize_json_with = hour_to_json,
        deserialize_json_with = hour_from_json
    )
)]
#[allow(dead_code)]
type RegisteredDayHour = DayHour;

/// The hour of the level. It stands the level's sun.
#[engine_class(category = "Rendering", clone, debug, serialize, deserialize)]
#[serde(default)]
pub struct TimeOfDayComponent {
    #[property]
    pub enabled: bool,
    /// The hour now, 0 to 24.
    #[property(replicated)]
    pub hour: DayHour,
    /// Minutes of play that a whole day takes. 0 stands still. Unused where
    /// the level has a clock of its own, which then moves the hour.
    #[property(min = 0.0, max = 1440.0, step = 1.0)]
    pub minutes_per_day: f32,
    /// How high the sun stands at 12, in degrees above the horizon.
    #[property(min = 0.0, max = 90.0, step = 1.0)]
    pub noon_height: f32,
    /// Turns the sun's whole path round the up axis, in degrees. At 0 it rises
    /// towards +X.
    #[property(min = 0.0, max = 360.0, step = 1.0)]
    pub heading: f32,
    /// The hour as the level's clock and this component last agreed on it.
    /// `None`: there is no clock.
    #[serde(skip)]
    agreed: Option<f32>,
    /// The time while this component moves it, more exactly than `hour` holds
    /// it: short frames add less than an `f32` can.
    #[serde(skip)]
    exact: Option<f64>,
}

impl Default for TimeOfDayComponent {
    fn default() -> Self {
        Self {
            enabled: true,
            hour: DayHour(10.0),
            minutes_per_day: 0.0,
            noon_height: 60.0,
            heading: 0.0,
            agreed: None,
            exact: None,
        }
    }
}

#[world_component]
impl TimeOfDayComponent {}

#[pulsar_scenedb::component_methods]
impl TimeOfDayComponent {
    /// Make it this hour of the day.
    #[world_method(category = "Time of Day")]
    fn set_time(world: &mut World, entity: Entity, hour: f64) -> Result<(), String> {
        if !hour.is_finite() {
            return Err("the hour is no number".into());
        }
        let mut time = world
            .get_mut::<TimeOfDayComponent>(entity)
            .ok_or("it is not a time of day")?;
        time.hour = DayHour(hour.rem_euclid(24.0) as f32);
        Ok(())
    }

    /// The hour of the day, 0 to 24.
    #[world_method(category = "Time of Day")]
    fn get_time(world: &World, entity: Entity) -> Result<f64, String> {
        let time = world
            .get::<TimeOfDayComponent>(entity)
            .ok_or("it is not a time of day")?;
        Ok(f64::from(time.hour.0))
    }
}

/// Where the sun stands at `hour`, as a direction towards it.
pub fn sun_direction(hour: f32, noon_height: f32, heading: f32) -> Vec3 {
    let turn = ((hour - 6.0) / 24.0 * std::f32::consts::TAU).sin_cos();
    let (height_sin, height_cos) = noon_height.to_radians().sin_cos();
    let (heading_sin, heading_cos) = heading.to_radians().sin_cos();
    let rises = Vec3::new(heading_cos, 0.0, -heading_sin);
    let side = Vec3::new(heading_sin, 0.0, heading_cos);
    let noon = Vec3::Y * height_sin + side * height_cos;
    (rises * turn.1 + noon * turn.0).normalize()
}

/// One frame of the level's time of day: the hour goes on or is taken from the
/// level's clock, and the sun stands where the hour says.
pub fn step(ctx: &mut SystemContext<'_>) {
    let plays = ctx.runtime.scope_mut().kind().is_playing();
    let seconds = if plays { ctx.delta_seconds } else { 0.0 };
    go_on(ctx.world, seconds);
}

fn go_on(world: &mut World, seconds: f32) {
    // The first in level order that is on: a second one would fight it.
    let on = attachments::enabled_components::<TimeOfDayComponent>(world)
        .filter(|(_, _, time)| time.enabled)
        .map(|(instance, ..)| instance);
    let Some(&instance) =
        engine_backend::scene::level_rules::attached_in_level_order(world, on).first()
    else {
        return;
    };
    profiling::profile_scope!("TimeOfDay::Frame");
    let authority = pulsar_class::replication::has_authority(world);
    let clock = pulsar_air::clock::hour(world);
    let Some(mut time) = world.get::<TimeOfDayComponent>(instance).cloned() else {
        return;
    };
    let before = (time.hour, time.agreed, time.exact);
    let mut tell_clock = None;
    match clock {
        // A client takes the server's hour, which reaches this component.
        Some(clock) if authority => {
            // The clock is new, or someone set this hour since they agreed.
            if time.agreed != Some(time.hour.0) {
                tell_clock = Some(time.hour.0);
                time.agreed = Some(time.hour.0);
            } else {
                time.hour = DayHour(clock);
                time.agreed = Some(clock);
            }
            time.exact = None;
        }
        Some(_) => {}
        None => {
            time.agreed = None;
            if authority && seconds > 0.0 && time.minutes_per_day > 0.0 {
                let exact = time
                    .exact
                    .filter(|exact| *exact as f32 == time.hour.0)
                    .unwrap_or_else(|| f64::from(time.hour.0));
                let passed = f64::from(seconds) * 24.0 / (f64::from(time.minutes_per_day) * 60.0);
                let exact = (exact + passed).rem_euclid(24.0);
                time.hour = DayHour(exact as f32);
                time.exact = Some(exact);
            }
        }
    }
    if before != (time.hour, time.agreed, time.exact) {
        if let Some(mut held) = world.get_mut::<TimeOfDayComponent>(instance) {
            (held.hour, held.agreed, held.exact) = (time.hour, time.agreed, time.exact);
        }
    }
    if let Some(hour) = tell_clock {
        pulsar_air::clock::set_hour(world, hour);
    }
    stand_sun(
        world,
        sun_direction(time.hour.0, time.noon_height, time.heading),
    );
}

/// Turn the level's sun light so that it comes from `toward`.
fn stand_sun(world: &mut World, toward: Vec3) {
    let Some(sun) = crate::sun(world) else {
        return;
    };
    if crate::toward_the_sun(world)
        .is_some_and(|now| now.angle_between(toward).to_degrees() < TURN_DEGREES)
    {
        return;
    }
    let Some(object) =
        attachments::owner_of(world, sun).and_then(|owner| world_matrix_of(world, owner))
    else {
        return;
    };
    // The light's own turn takes up to the sun, seen from its object.
    let local: DVec3 = object
        .inverse()
        .transform_vector3(toward.as_dvec3())
        .normalize_or_zero();
    if local == DVec3::ZERO || !local.is_finite() {
        return;
    }
    let (x, y, z) = DQuat::from_rotation_arc(DVec3::Y, local).to_euler(EulerRot::XYZ);
    if let Some(mut light) = world.get_mut::<LightComponent>(sun) {
        light.advanced.rotation_offset = [x, y, z].map(|angle| angle.to_degrees() as f32);
    }
}

#[cfg(test)]
mod tests {
    use pulsar_scene_model::Transform;

    use super::*;
    use crate::LightType;

    fn level(turned: f32) -> (World, Entity) {
        let mut world = World::default();
        let mut light = LightComponent::default();
        light.general.light_type = LightType::Directional;
        let object = world.spawn();
        let mut at = Transform::default().load();
        at.rotation = [turned, 0.0, 0.0];
        world.insert(object, Transform::new(at));
        let sun = world.spawn();
        world.insert(sun, attachments::ComponentOwner::new(object, true));
        world.insert(sun, light);
        let time = world.spawn();
        world.insert(time, attachments::ComponentOwner::new(object, true));
        world.insert(time, TimeOfDayComponent::default());
        (world, time)
    }

    #[test]
    fn the_sun_rises_stands_at_noon_and_sets() {
        let close = |a: Vec3, b: Vec3| a.distance(b) < 1.0e-5;
        assert!(close(sun_direction(6.0, 60.0, 0.0), Vec3::X));
        let noon = sun_direction(12.0, 60.0, 0.0);
        assert!(
            (noon.y - 60.0f32.to_radians().sin()).abs() < 1.0e-5,
            "{noon}"
        );
        assert!(close(sun_direction(18.0, 60.0, 0.0), Vec3::NEG_X));
        assert!(close(sun_direction(0.0, 60.0, 0.0), -noon));
        assert!(close(sun_direction(6.0, 60.0, 90.0), Vec3::NEG_Z));
    }

    #[test]
    fn the_hour_stands_the_sun_whatever_way_its_object_is_turned() {
        let (mut world, time) = level(35.0);
        TimeOfDayComponent::set_time(&mut world, time, 12.0 + 24.0).unwrap();
        go_on(&mut world, 0.0);
        let toward = crate::toward_the_sun(&world).unwrap();
        assert!(
            toward.distance(sun_direction(12.0, 60.0, 0.0)) < 1.0e-3,
            "{toward}"
        );
    }

    #[test]
    fn a_day_passes_in_its_minutes() {
        let (mut world, time) = level(0.0);
        world
            .get_mut::<TimeOfDayComponent>(time)
            .unwrap()
            .minutes_per_day = 24.0;
        // A minute of a 24 minute day is an hour of it.
        for _ in 0..3600 {
            go_on(&mut world, 1.0 / 60.0);
        }
        let hour = TimeOfDayComponent::get_time(&world, time).unwrap();
        assert!((hour - 11.0).abs() < 0.001, "{hour}");
    }
}
