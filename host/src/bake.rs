//! The lights' bakes for a standalone host: what they read of a world, and
//! baking it on the renderer.

use helio_light_api::LightType;
use helio_pass_baked_light::{BakedLighting, LightBakeConfig};
use pulsar_nebula::bakers::core::{LightSource, LightSourceKind, SceneGeometry};
use pulsar_nebula::baking::BakeError;

use crate::LightComponent;

/// Add every live light of `world` (`LightRow`) to the scene a bake reads.
pub fn add_bake_lights(world: &pulsar_scenedb::World, scene: &mut SceneGeometry) {
    for (_, light) in world.query::<&LightComponent>() {
        let light = helio_light_api::LightRow::from(*light);
        if light.color_intensity[3] <= 0.0 {
            continue;
        }
        let [x, y, z, range] = light.position_range;
        let direction = [
            light.direction_outer[0],
            light.direction_outer[1],
            light.direction_outer[2],
        ];
        let kind = match light.light_type {
            t if t == LightType::Directional as u32 => LightSourceKind::Directional { direction },
            // GpuLight stores cosines; Nebula takes radians.
            t if t == LightType::Spot as u32 => LightSourceKind::Spot {
                position: [x, y, z],
                direction,
                range,
                inner_angle: light.inner_angle.clamp(-1.0, 1.0).acos(),
                outer_angle: light.direction_outer[3].clamp(-1.0, 1.0).acos(),
            },
            _ => LightSourceKind::Point {
                position: [x, y, z],
                range,
            },
        };
        scene.add_light(LightSource {
            kind,
            color: [
                light.color_intensity[0],
                light.color_intensity[1],
                light.color_intensity[2],
            ],
            intensity: light.color_intensity[3],
            bake_enabled: true,
            casts_shadows: light.shadow_index != u32::MAX,
        });
    }
}

/// Bake `scene`'s light now (blocking) and render it from the next frame:
/// installs the result as the renderer's [`BakedLighting`], which rebuilds
/// the graph with the bake's nodes (the graph's features must include
/// [`crate::features`]).
pub fn bake_lighting(
    renderer: &mut helio::Renderer,
    scene: &SceneGeometry,
    config: &LightBakeConfig,
) -> Result<(), BakeError> {
    let started = std::time::Instant::now();
    let (objects, lights) = (scene.meshes.len(), scene.lights.len());
    let baked = helio_pass_baked_light::run_bake_blocking(
        renderer.device(),
        renderer.queue(),
        scene,
        config,
    )?;
    log::info!(
        "[baked-light] bake of '{}' done in {:.2}s: {objects} objects, {lights} lights",
        config.scene_name,
        started.elapsed().as_secs_f32(),
    );
    renderer.set_feature(BakedLighting::new(std::sync::Arc::new(baked)));
    Ok(())
}
