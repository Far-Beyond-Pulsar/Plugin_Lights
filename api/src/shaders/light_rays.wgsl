// The ray from a point toward a light, for a reader that asks what stands
// between them inline (`helio_light_api::LIGHT_RAY_SNIPPET`, `//!use
// light_rays`, with `//!use light_list` and `//!use frame_ray_stream`).

// Past every caster of a directional light (m).
const LIGHT_RAY_FAR: f32 = 1e6;

// The ray from frame point `origin` to `light` at `arrival` (`light_arrival`
// there): in the light's coordinate space, a footprint `width` across, and
// stopping `gap` short of the light, so that nothing at the light's own
// centre shadows it. A sphere or tube ends at its surface, which is where a
// ray toward it ends too: what models the lamp round it lies outside.
fn light_shadow_ray(light: GpuLight, arrival: LightIncidence, origin: vec3<f32>, width: f32, gap: f32) -> SceneRay {
    let kind = light_shape(light);
    let inside = select(0.0, light.shape.y, kind == LIGHT_SHAPE_SPHERE || kind == LIGHT_SHAPE_TUBE);
    let reach = select(max(arrival.distance - inside - gap, 0.0), LIGHT_RAY_FAR, light.light_type == LIGHT_DIRECTIONAL);
    let cone = scene_cone_in_space(scene_ray_cone(width, 0.0, RAY_MASK_SURFACES), scene_space_of_slot(light_space(light)));
    return SceneRay(origin, reach, arrival.L, cone);
}
