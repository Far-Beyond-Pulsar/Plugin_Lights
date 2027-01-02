//! What the lights plugin registers for a game (and the editor): every
//! runtime contribution, grouped by the engine seam it plugs into.

use engine_backend::scene::level_rules::{LevelSingletonRegistration, attached_in_level_order};
use engine_backend::scene::level_streaming::StreamingRole;
use engine_backend::scene::{ClassSpec, ComponentsBuilder};
use helio_component::components::MovabilityRegistration;
use lights_bake::{BAKED_LIGHTING_CLASS_NAME, BakedLightingComponent};
use lights_component::{LightComponent, ReflectionCaptureComponent, TimeOfDayComponent};
use pulsar_scenedb::{Entity, World};
use pulsar_world_registry::{System, systems::COMPONENTS};

/// Passes the time of day and stands the sun, in the editor too.
const TIME_OF_DAY: System = System::new(
    "pulsar.lights.time_of_day",
    lights_component::step_time_of_day,
)
.after(&[COMPONENTS])
.while_editing(|_| false);

/// Every bake the level holds, enabled or not, in level order.
fn bakes(world: &World) -> Vec<Entity> {
    let held = world.query::<&BakedLightingComponent>();
    attached_in_level_order(world, held.map(|(instance, _)| instance))
}

/// Everything the plugin registers for a game (and the editor).
pub(crate) fn build(p: &mut pulsar_plugins::PluginBuilder) {
    // ── Component classes ───────────────────────────────────────────────────

    p.components()
        .class::<LightComponent>(ClassSpec {
            streams: Some(LightComponent::streaming_reach),
            scenery: true,
            ..ClassSpec::default()
        })
        .class::<ReflectionCaptureComponent>(ClassSpec::default())
        .class::<TimeOfDayComponent>(ClassSpec {
            systems: &[TIME_OF_DAY],
            ..ClassSpec::default()
        })
        .class::<BakedLightingComponent>(ClassSpec {
            role: Some(StreamingRole::Resident),
            ..ClassSpec::default()
        });

    // A level has one bake, all of its light at once.
    p.add(LevelSingletonRegistration {
        origin: p.origin(),
        class_name: BAKED_LIGHTING_CLASS_NAME,
        refusal: lights_bake::ONE_BAKE,
        instances: bakes,
        is: |value| value.is::<BakedLightingComponent>(),
        held: |world, instance| world.get::<BakedLightingComponent>(instance).is_some(),
        default_is: true,
        enabled_only: false,
        edits_checked: false,
    });

    // ── Scene ───────────────────────────────────────────────────────────────

    // What an object's light instances author fixes the object.
    p.add(MovabilityRegistration {
        origin: p.origin(),
        name: "lights",
        of: |world, instance| {
            world
                .get::<LightComponent>(instance)
                .map(|light| light.general.movability)
        },
    });

    p.add(pulsar_air::sun::SunRegistration {
        origin: p.origin(),
        name: "lights.sun",
        toward: lights_component::toward_the_sun,
    });

    #[cfg(feature = "gpu")]
    crate::rendering::build(p);
}

#[cfg(test)]
mod tests {
    #[cfg(feature = "gpu")]
    use engine_backend::subsystems::render::helio_renderer::render_features;

    #[cfg(feature = "gpu")]
    #[test]
    fn registers_its_features() {
        let ids = render_features::plugin_features().ids();
        for id in [
            "helio.lights.shadow_views",
            "helio.lights.binning",
            "helio.lights.deferred",
            "helio.lights.direct",
            "helio.lights.baked",
        ] {
            assert!(ids.contains(&id), "{id} missing from {ids:?}");
        }
    }

    /// Nebula finds the light's bakes, as this plugin's.
    #[cfg(feature = "gpu")]
    #[test]
    fn registers_its_builders() {
        let installed = pulsar_nebula::installed();
        for id in ["bake.lightmap", "bake.probes", "bake.level.light"] {
            let builder = installed.builders.iter().find(|b| b.builder.id == id);
            assert_eq!(
                builder.map(|b| b.plugin.as_str()),
                Some("pulsar.lights"),
                "{id}"
            );
        }
    }

    #[test]
    fn registers_no_directional_light_rule_and_its_join() {
        // Directional lights are not a level singleton (several suns).
        assert!(
            !pulsar_plugins::registered::<
                engine_backend::scene::level_rules::LevelSingletonRegistration,
            >()
            .any(|rule| rule.class_name == lights_component::LIGHT_CLASS)
        );
        assert!(pulsar_plugins::registered::<
            engine_backend::scene::helio_bridge::ObjectJoinRegistration,
        >()
        .any(|join| join.name == "lights"));
    }

    #[test]
    fn registers_the_reflection_capture_under_its_class_name() {
        assert_eq!(
            pulsar_world_registry::component_id_for_class(
                lights_component::REFLECTION_CAPTURE_CLASS_NAME
            ),
            Some(pulsar_scenedb::component_id::<
                lights_component::ReflectionCaptureComponent,
            >())
        );
    }

    /// Every registration of the plugin names this root, so it resolves to
    /// the plugin's id.
    #[test]
    fn every_registration_resolves_to_the_plugin() {
        let ours: Vec<_> = pulsar_plugins::contributions()
            .into_iter()
            .filter(|summary| summary.origin == pulsar_plugins::origin!())
            .collect();
        assert!(
            ours.iter()
                .any(|summary| summary.category == "component.class")
        );
        for summary in &ours {
            assert_eq!(
                pulsar_plugins::plugin_of(summary.origin).map(|plugin| plugin.id.as_str()),
                Some("pulsar.lights"),
                "{summary:?}"
            );
        }
    }
}
