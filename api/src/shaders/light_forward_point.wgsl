// One light on a forward drawn surface as a point at its centre
// (`helio_light_api`, `//!use light_forward_lamp`), for a device whose
// per-stage limits leave a drawer no room for the profiles, the closed form's
// table and the clouds' map that `light_forward_lamp.wgsl` reads: the light's
// falloff alone (`light_arrival`).
fn light_forward_lamp(light: GpuLight, world_pos: vec3<f32>, surface: ForwardSurface) -> ForwardLight {
    return light_forward_incident(surface, light_arrival(light, world_pos));
}
