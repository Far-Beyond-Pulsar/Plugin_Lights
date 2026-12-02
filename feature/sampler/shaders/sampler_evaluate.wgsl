//!use light_list
//!use light_incidence
//!use light_shapes
//!use frame_sky
//!use frame_ray_stream
//!use frame_hash
//!use frame_light_samples
//!use sun_transmittance
// The lights' evaluation of the frame's choice
// (`helio_pass_light_sampler::LightEvaluatePass`): for every row of a light
// batch whose chosen light is one of the lights' (its light id names this
// sampler; its stable id is the light-list row), a point on that light drawn
// with the query's position numbers by the lights' one evaluation of a light
// (`light_sample_evaluate`: a delta light's `light_incidence`, a shape's
// near field), over the tree's probability of the choice; for an "at" query,
// the light at the point it names, in the light's own measure
// (`light_shape_at`).

// `eye`: the frame's eye (frame space). `info.x`: this sampler's number.
struct Params {
    eye: vec4<f32>,
    info: vec4<u32>,
}

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> lights: array<GpuLight>;
@group(0) @binding(2) var<storage, read> batch_header: RayStreamHeader;
@group(0) @binding(3) var<storage, read> queries: array<LightQuery>;
@group(0) @binding(4) var<storage, read_write> samples: array<LightSample>;
@group(0) @binding(5) var<uniform> sky_frame: SkyFrame;
@group(0) @binding(6) var ies_textures: texture_2d_array<f32>;
@group(0) @binding(7) var ies_sampler: sampler;
@group(0) @binding(8) var sun_transmittance_map: texture_2d<f32>;
@group(0) @binding(9) var<uniform> sun_transmittance_frame: SunTransmittanceFrame;

@compute @workgroup_size(64)
fn light_evaluate(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = ray_stream_row(id);
    if i >= batch_header.count { return; }
    let chosen = samples[i];
    if light_id_sampler(chosen.light) != params.info.x { return; }
    let q = queries[i];
    let row = light_id_local(chosen.light);
    if row >= arrayLength(&lights) {
        samples[i] = LightSample(vec3<f32>(0.0), 0.0, 0u, 0.0, 0u, 0u);
        return;
    }
    let light = lights[row];
    let p = q.position;
    // The sun through the media above (the clouds' transmittance), as the
    // deferred lighting takes it through the sun's visibility: the light
    // whose centre is the transmittance's sun.
    var air = 1.0;
    if light.light_type == LIGHT_DIRECTIONAL && dot(-sun_transmittance_frame.forward.xyz, normalize(-light.direction_outer.xyz)) > 0.99999 {
        air = sun_transmittance_at(p - params.eye.xyz);
    }
    if light_query_is_at(q) {
        let at = light_shape_at(light, p, light_query_at_point(q), params.eye.xyz);
        let distance = select(at.distance, LIGHT_SAMPLE_FAR, light.light_type == LIGHT_DIRECTIONAL);
        samples[i] = light_sample_at(q, chosen.pdf, at.seen * at.measure * air, at.L, distance, at.pdf);
        return;
    }
    let drawn = light_sample_evaluate(light, p, q.random, params.eye.xyz);
    let distance = select(drawn.distance, LIGHT_SAMPLE_FAR, light.light_type == LIGHT_DIRECTIONAL);
    samples[i] = light_sample_of(chosen.light, chosen.pdf, drawn.radiance * air, drawn.L, distance, drawn.pdf, drawn.point);
}
