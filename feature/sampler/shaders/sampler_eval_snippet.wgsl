//!use light_list
//!use light_incidence
//!use light_shapes
//!use frame_sky
//!use sun_transmittance
// The lights' inline evaluation (`//!use frame_light_evaluate`):
// evaluates every analytical and distant light (point, spot, rect, disk,
// sphere, tube, directional) directly inside consumer compute kernels.

fn lights_air(light: GpuLight, p: vec3<f32>) -> f32 {
    if light.light_type != LIGHT_DIRECTIONAL { return 1.0; }
    return sun_transmittance_towards(normalize(-light.direction_outer.xyz), p - light_evaluate_eye());
}

// What query `q` takes of `light`: a point that passes its light on takes the
// light's indirect intensity.
fn lights_share(q: LightQuery, light: GpuLight) -> f32 {
    return select(1.0, light.indirect_intensity, light_query_is_bounced(q));
}

fn lights_draw(q: LightQuery, light_id_val: u32) -> LightDraw {
    let row = light_id_local(light_id_val);
    if row >= arrayLength(&lights) { return light_draw_none(); }
    let light = lights[row];
    if !light_query_takes(q, light_is_movable(light)) { return light_draw_none(); }
    let p = q.position;
    let air = lights_air(light, p) * lights_share(q, light);
    let drawn = light_sample_evaluate(light, p, q.random, light_evaluate_eye());
    let distance = select(drawn.distance, LIGHT_SAMPLE_FAR, light.light_type == LIGHT_DIRECTIONAL);
    return LightDraw(drawn.radiance * air, distance, drawn.L, drawn.pdf, drawn.point, !light_traces_shadows(light));
}

fn lights_at(q: LightQuery, light_id_val: u32, point: u32) -> LightDraw {
    let row = light_id_local(light_id_val);
    if row >= arrayLength(&lights) { return light_draw_none(); }
    let light = lights[row];
    if !light_query_takes(q, light_is_movable(light)) { return light_draw_none(); }
    let p = q.position;
    let air = lights_air(light, p) * lights_share(q, light);
    let at = light_shape_at(light, p, point, light_evaluate_eye());
    let distance = select(at.distance, LIGHT_SAMPLE_FAR, light.light_type == LIGHT_DIRECTIONAL);
    return LightDraw(at.seen * at.measure * air, distance, at.L, 0.0, point, !light_traces_shadows(light));
}

fn lights_density(q: LightQuery, light_id_val: u32, point: u32) -> f32 {
    let row = light_id_local(light_id_val);
    if row >= arrayLength(&lights) { return 0.0; }
    let light = lights[row];
    let at = light_shape_at(light, q.position, point, light_evaluate_eye());
    if !any(at.seen > vec3<f32>(0.0)) || !(at.measure > 0.0) { return 0.0; }
    return at.pdf;
}
