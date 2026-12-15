/// Batched clear of serviced shadow faces' transmittance tiles to zero (zero is
/// unfiltered): one quad per job, sharing `clear_jobs` and `face_dirty` with
/// `depth_clear.wgsl`.
///
/// `jobs[0].x` is the full depth atlas edge in texels (transmittance is half
/// resolution, so normalized UV `texel / atlas` maps identically into the
/// transmittance texture). Job `j` is `jobs[1 + j]`: (face, gate, tile x | tile
/// y << 16, tile size).

@group(0) @binding(0) var<storage, read> jobs: array<vec4<u32>>;
@group(0) @binding(1) var<storage, read> dirty: array<u32>;

const OFF_SCREEN: vec4f = vec4f(2.0, 2.0, 2.0, 1.0);

@vertex
fn vs_main(@builtin(vertex_index) vid: u32, @builtin(instance_index) instance: u32) -> @builtin(position) vec4<f32> {
    let job = jobs[1u + instance];
    let face = job.x;
    let gate = job.y;
    if gate != 0u && (dirty[face] & gate) == 0u { return OFF_SCREEN; }
    var corners = array<vec2f, 6>(
        vec2f(0, 0), vec2f(1, 0), vec2f(0, 1),
        vec2f(0, 1), vec2f(1, 0), vec2f(1, 1),
    );
    let local = corners[vid];
    let atlas = f32(jobs[0].x);
    let origin = vec2f(f32(job.z & 0xffffu), f32(job.z >> 16u));
    let texel = origin + vec2f(local.x, 1.0 - local.y) * f32(job.w);
    let ndc = vec2f(texel.x / atlas * 2.0 - 1.0, 1.0 - texel.y / atlas * 2.0);
    return vec4f(ndc, 0.0, 1.0);
}

@fragment
fn fs_main() -> @location(0) vec4<f32> {
    return vec4<f32>(0.0);
}
