// The light the surfaces round a point bounce, on a device with no room for
// GI's probes: unknown everywhere (`forward_bounced_probes.wgsl`).
fn forward_bounced(from_camera: vec3<f32>, n: vec3<f32>, face: vec3<f32>) -> vec4<f32> {
    return vec4<f32>(0.0);
}
