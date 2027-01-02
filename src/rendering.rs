//! What the lights plugin registers for a game that draws (and the editor). A
//! dedicated server is built without it.

use engine_backend::scene::{ObjectJoinRegistration, SceneRowsRegistration};
use engine_backend::subsystems::render::RenderFeatureRegistration;
use engine_backend::subsystems::render::helio_renderer::RenderHostPartRegistration;
use engine_backend::subsystems::render::helio_renderer::{
    ViewIconImageRegistration, ViewIconRegistration,
};
use lights_bake::host_part::BakedLightPart;
use lights_bake::loaded::{self, BakedLightLoader};
use lights_component::live::LiveLights;
use pulsar_settings::project::rendering::SettingsGroupRegistration;
use pulsar_world_registry::{ScenePayloadRegistration, SceneSubsystemRegistration};

pub(crate) fn build(p: &mut pulsar_plugins::PluginBuilder) {
    // The shadow views, the light binning, the light sampler, deferred
    // lighting and the billboards, configured from the project's shadow settings.
    p.add(RenderFeatureRegistration {
        origin: p.origin(),
        features: lights_component::render_features,
        configure: lights_component::configure_renderer,
    });

    // Lights the scene with what other plugins' objects give.
    p.add(SceneSubsystemRegistration {
        origin: p.origin(),
        name: LiveLights::NAME,
        install: |scene| scene.register_subsystem(LiveLights),
    });

    // The light's bakes, as Nebula runs them.
    for builder in helio_pass_baked_light::builders(p.origin()) {
        p.add(builder);
    }

    // The level's bake, from its file.
    p.add(SceneSubsystemRegistration {
        origin: p.origin(),
        name: BakedLightLoader::NAME,
        install: |scene| scene.register_subsystem(BakedLightLoader::default()),
    });

    // Nothing is handed to the renderer: this keeps a host that draws on
    // demand stepping the scene while the file is read and laid out.
    p.add(ScenePayloadRegistration {
        origin: p.origin(),
        key: BakedLightLoader::NAME,
        publish: |_, _| None,
        settling: loaded::is_settling,
    });

    p.add(RenderHostPartRegistration {
        origin: p.origin(),
        name: "lights.baked",
        new: || Box::new(BakedLightPart::default()),
    });

    // The editor's bake of a level, as Nebula runs it, on an agent too.
    p.add(lights_bake::remote::builder(p.origin()));

    // The project's `shadows` settings group.
    p.add(SettingsGroupRegistration {
        origin: p.origin(),
        group: &helio_light_api::SHADOWS,
    });

    // The project's `direct` settings group (the direct pass).
    p.add(SettingsGroupRegistration {
        origin: p.origin(),
        group: &helio_light_api::DIRECT,
    });

    // The lights' join: the light list, its directional light and the editor's
    // light icons, after the meshes' join (a light reads no mesh row, but the
    // meshes' join is the group's first by convention).
    p.add(ObjectJoinRegistration {
        origin: p.origin(),
        name: "lights",
        order: 100,
        owner_bounds: None,
        register_columns: lights_component::register_columns,
        derivation: lights_component::light_join,
    });

    // The reflection captures' source rows and the row join that places them.
    p.add(SceneRowsRegistration {
        origin: p.origin(),
        name: "lights.reflection_captures",
        register_columns: lights_component::register_capture_columns,
        derivation: Some(lights_component::capture_derivation),
    });

    // The light icons' image, drawn over the rows the lights' join publishes.
    p.add(ViewIconImageRegistration {
        origin: p.origin(),
        name: "lights.icon",
        rows: lights_component::LIGHT_ICON_ROWS,
        png: lights_component::LIGHT_ICON_PNG,
    });

    // A light object's billboard, which picking tests instead of a box.
    p.add(ViewIconRegistration {
        origin: p.origin(),
        name: "lights.icons",
        icon: lights_component::light_icon,
    });
}

#[cfg(test)]
mod tests {
    use super::*;
    use helio_light_api::LiveLight;
    use lights_component::LightComponent;
    use pulsar_scene_model::attachments::enabled_components_of;
    use pulsar_scenedb::{Entity, World};

    #[test]
    fn a_live_light_has_one_lamp_that_changes_with_it() {
        let mut world = World::new();
        let live = LiveLight {
            intensity: [40.0, 10.0, 0.0],
            radius: 0.5,
            is_surface: false,
        };
        let fire = world.spawn_bundle((pulsar_scene_model::Transform::default(), live));
        let mut lights = LiveLights;
        let lamp = |world: &World, fire: Entity| {
            let lamps = enabled_components_of::<LightComponent>(world, fire);
            assert_eq!(lamps.len(), 1);
            let row = {
                use pulsar_world_registry::GpuMirrored as _;
                lamps[0].1.to_gpu_mirror().to_helio_gpu_light()
            };
            (row.color_intensity, row.position_range[3], row.shape[1])
        };
        lights.show(&mut world);
        assert_eq!(
            lamp(&world, fire),
            ([1.0, 0.25, 0.0, 40.0], 800.0_f32.sqrt(), 0.5)
        );
        world.insert(
            fire,
            LiveLight {
                intensity: [0.0, 0.0, 5.0],
                ..live
            },
        );
        lights.show(&mut world);
        assert_eq!(lamp(&world, fire), ([0.0, 0.0, 1.0, 5.0], 10.0, 0.5));
    }

    #[test]
    fn a_live_surface_shines_up_as_a_disc() {
        let mut world = World::new();
        let live = LiveLight {
            intensity: [40.0, 10.0, 0.0],
            radius: 2.0,
            is_surface: true,
        };
        let lava = world.spawn_bundle((pulsar_scene_model::Transform::default(), live));
        LiveLights.show(&mut world);
        let lamps = enabled_components_of::<LightComponent>(&world, lava);
        let row = lights_component::LightSourceRow::of(lamps[0].1);
        assert_eq!(
            row.shape[..2],
            [helio_light_api::LightShape::Disk as u32 as f32, 2.0]
        );
        assert_eq!(row.color_intensity[3], 40.0);
        assert!(row.direction_outer[1] > 0.999, "{:?}", row.direction_outer);
    }
}
