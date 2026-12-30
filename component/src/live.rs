//! Lights the scene with what other plugins' objects give
//! ([`helio_light_api::LiveLight`]): a light of its own on the object.

use std::any::Any;

use helio_component::components::ObjectMovability;
use helio_light_api::LiveLight;
use pulsar_scene_model::attachments::instances;
use pulsar_scenedb::phase::SimulateB;
use pulsar_scenedb::{Entity, Subsystem, World};

use crate::{AreaShape, IntensityUnits, LightComponent, LightType};

/// Lux at which a light ends: a five hundredth of a dim room's.
const LEAST: f32 = 0.05;

/// How far a lamp of `candela` reaches: to where it gives [`LEAST`] lux.
pub fn reach(candela: f32) -> f32 {
    (candela.max(0.0) / LEAST).sqrt()
}

/// Makes `light` shine as `live` does. False when it does already.
fn set(light: &mut LightComponent, live: &LiveLight) -> bool {
    let light_type = if live.is_surface {
        LightType::Area
    } else {
        LightType::Point
    };
    let intensity = live.intensity.into_iter().fold(0.0, f32::max);
    let [r, g, b] = live
        .intensity
        .map(|part| part / intensity.max(f32::MIN_POSITIVE));
    let before = (
        light.general.light_type,
        light.intensity.intensity,
        light.color.color,
        light.attenuation.range,
        light.attenuation.source_radius,
    );
    let now = (
        light_type,
        intensity,
        [r, g, b, 1.0],
        reach(intensity),
        live.radius,
    );
    (
        light.general.light_type,
        light.intensity.intensity,
        light.color.color,
        light.attenuation.range,
        light.attenuation.source_radius,
    ) = now;
    before != now
}

fn new(live: &LiveLight) -> LightComponent {
    let mut light = LightComponent::default();
    light.general.movability = ObjectMovability::Movable;
    light.general.editor_icon = false;
    light.intensity.intensity_units = IntensityUnits::Candelas;
    // Of a surface: a light shines down by itself.
    light.attenuation.area_shape = AreaShape::Disk;
    light.advanced.rotation_offset = [180.0, 0.0, 0.0];
    set(&mut light, live);
    light
}

/// Keeps a light on every object that gives one, once a frame a renderer draws,
/// after the scene subsystems that publish them (in `simulate_a`).
#[derive(Default)]
pub struct LiveLights;

impl LiveLights {
    pub const NAME: &'static str = "pulsar.lights.live";

    pub fn show(&mut self, world: &mut World) {
        let lights: Vec<(Entity, LiveLight)> = world
            .query::<&LiveLight>()
            .map(|(entity, live)| (entity, *live))
            .collect();
        if lights.is_empty() {
            return;
        }
        profiling::profile_scope!("Lights::Live");
        for (entity, live) in lights {
            let own = instances(world, entity)
                .into_iter()
                .find(|instance| world.get::<LightComponent>(*instance).is_some());
            let Some(own) = own else {
                if let Err(error) = pulsar_world_registry::attach_value(world, entity, new(&live)) {
                    tracing::warn!("a simulated light is not shown: {error:?}");
                }
                continue;
            };
            let is_other = world
                .get::<LightComponent>(own)
                .is_some_and(|light| set(&mut light.clone(), &live));
            if is_other && let Some(mut light) = world.get_mut::<LightComponent>(own) {
                set(&mut light, &live);
            }
        }
    }
}

impl Subsystem for LiveLights {
    fn name(&self) -> &'static str {
        Self::NAME
    }

    fn simulate_b(&mut self, world: &mut World, _witness: &SimulateB) {
        self.show(world);
    }

    fn as_any(&self) -> &dyn Any {
        self
    }

    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
}
