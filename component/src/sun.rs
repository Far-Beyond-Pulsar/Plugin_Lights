//! Which of a level's lights is its sun, and where that stands
//! (`pulsar_air::sun`).

use glam::{EulerRot, Quat, Vec3};
use pulsar_scene_model::attachments;
use pulsar_scene_model::hierarchy_transform::world_matrix_of;
use pulsar_scenedb::{Entity, World};

use crate::{EmitterDiskTexture, LightComponent, LightType, is_directional};

/// Whether `light` stands in the sky and is no moon.
fn is_a_sun(light: &LightComponent) -> bool {
    let disk = &light.emitter_disk;
    let moon = disk.disk_enabled && disk.texture == EmitterDiskTexture::MoonSolarSystemScopeCCBY40;
    light.general.light_type == LightType::Directional && !moon
}

/// The level's sun: its first directional light that is no moon, of those that
/// shine. A game may put it out for the night, and it still tells the hour then,
/// so if none shines it is the first of the others.
pub fn sun(world: &World) -> Option<Entity> {
    let suns = || {
        world
            .query::<&LightComponent>()
            .filter(|(_, light)| is_a_sun(light))
    };
    let shines = |instance: Entity, light: &LightComponent| {
        is_directional(light) && attachments::is_enabled(world, instance)
    };
    let any = suns().any(|(instance, light)| shines(instance, light));
    let found = suns()
        .filter(|(instance, light)| !any || shines(*instance, light))
        .map(|(instance, _)| instance);
    engine_backend::scene::level_rules::attached_in_level_order(world, found)
        .first()
        .copied()
}

/// The direction to the level's sun, in the world's axes.
pub fn toward_the_sun(world: &World) -> Option<Vec3> {
    let instance = sun(world)?;
    let turned = world.get::<LightComponent>(instance)?;
    let [x, y, z] = turned.advanced.rotation_offset.map(f32::to_radians);
    // A light shines down its object.
    let up = Quat::from_euler(EulerRot::XYZ, x, y, z) * Vec3::Y;
    let object = world_matrix_of(world, attachments::owner_of(world, instance)?)?;
    let toward = object.transform_vector3(up.as_dvec3()).as_vec3();
    toward.try_normalize()
}

#[cfg(test)]
mod tests {
    use pulsar_scene_model::Transform;

    use super::*;

    /// An object that is turned by `degrees` about the world's x, with a light.
    fn light(world: &mut World, degrees: f32, of: impl FnOnce(&mut LightComponent)) -> Entity {
        let mut light = LightComponent::default();
        light.general.light_type = LightType::Directional;
        of(&mut light);
        let object = world.spawn();
        let mut at = Transform::default().load();
        at.rotation = [degrees, 0.0, 0.0];
        world.insert(object, Transform::new(at));
        let instance = world.spawn();
        world.insert(instance, attachments::ComponentOwner::new(object, true));
        world.insert(instance, light);
        instance
    }

    #[test]
    fn the_sun_is_where_its_light_comes_from() {
        let mut world = World::default();
        assert_eq!(toward_the_sun(&world), None);
        light(&mut world, 0.0, |light| {
            light.general.light_type = LightType::Point;
        });
        light(&mut world, 10.0, |light| {
            light.emitter_disk.disk_enabled = true;
            light.emitter_disk.texture = EmitterDiskTexture::MoonSolarSystemScopeCCBY40;
        });
        assert_eq!(sun(&world), None, "a lamp and a moon");
        let sun_of_it = light(&mut world, 60.0, |_| {});
        let other = light(&mut world, 0.0, |_| {});
        assert_eq!(sun(&world), Some(sun_of_it));
        let toward = toward_the_sun(&world).unwrap();
        let (sine, cosine) = 60.0f32.to_radians().sin_cos();
        assert!(
            toward.distance(Vec3::new(0.0, cosine, sine)) < 1.0e-5,
            "{toward}"
        );

        // The one that shines is before one that does not.
        let put_out = |world: &mut World, instance| {
            world
                .get_mut::<LightComponent>(instance)
                .unwrap()
                .general
                .enabled = false;
        };
        put_out(&mut world, sun_of_it);
        assert_eq!(sun(&world), Some(other));
        // With all put out it is night, and the sun is where it was.
        put_out(&mut world, other);
        assert_eq!(sun(&world), Some(sun_of_it));
    }
}
