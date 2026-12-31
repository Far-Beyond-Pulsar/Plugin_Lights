//! `SURFACE_FLAG_BROAD_TRANSMISSION` on a device (skipped without one): a crown's light through its
//! leaves is `subsurface_color / pi * (1 - cos) / 2` over the whole sphere of directions, added to the
//! front's diffuse; without the flag the back is one leaf's `subsurface_color / pi * |cos|` and the
//! front has no through term; the flag does nothing on a surface that is not two-sided. Runs on a
//! software adapter only: it never takes the machine's GPU.

use helio_frame_api::gbuffer::{BSDF_SNIPPET, SURFACE_SNIPPET};

const KERNEL: &str = r#"//!use frame_surface
//!use frame_bsdf
@group(0) @binding(0) var<storage, read_write> out: array<vec4<f32>>;

fn leaf(broad: bool, two_sided: bool) -> SurfaceData {
    // Black albedo and no specular: only the through term remains.
    var s = surface_data(vec3<f32>(0.0), vec3<f32>(0.0, 0.0, 1.0), 1.0, 0.0, vec3<f32>(0.0));
    s.specular_f0 = vec3<f32>(0.0);
    if two_sided { s.flags |= SURFACE_FLAG_TWO_SIDED; }
    if broad { s.flags |= SURFACE_FLAG_BROAD_TRANSMISSION; }
    s.subsurface_color = vec3<f32>(0.6, 0.4, 0.2);
    return s;
}

@compute @workgroup_size(1)
fn main() {
    let wo = vec3<f32>(0.0, 0.0, 1.0);
    // The sun's directions: behind the normal, along it, at 60 degrees on each side.
    let dirs = array<vec3<f32>, 4>(
        vec3<f32>(0.0, 0.0, -1.0),
        vec3<f32>(0.0, 0.0, 1.0),
        vec3<f32>(0.866025, 0.0, 0.5),
        vec3<f32>(0.866025, 0.0, -0.5),
    );
    for (var i = 0u; i < 4u; i++) {
        out[i] = vec4<f32>(bsdf_eval(leaf(true, true), wo, dirs[i]), 0.0);
        out[4u + i] = vec4<f32>(bsdf_eval(leaf(false, true), wo, dirs[i]), 0.0);
        out[8u + i] = vec4<f32>(bsdf_eval(leaf(true, false), wo, dirs[i]), 0.0);
        out[12u + i] = vec4<f32>(bsdf_eval(surface_with_directional_transmission(leaf(false, true), 1.0), wo, dirs[i]), 0.0);
    }
}
"#;

fn device() -> Option<(wgpu::Device, wgpu::Queue)> {
    pollster::block_on(async {
        let instance = wgpu::Instance::new(helio_core::wgpu_instance_descriptor().with_env());
        let adapter = instance
            .request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::LowPower,
                force_fallback_adapter: true,
                compatible_surface: None,
                ..Default::default()
            })
            .await
            .ok()?;
        adapter.request_device(&Default::default()).await.ok()
    })
}

#[test]
fn a_crowns_light_through_its_leaves_is_a_broad_lobe() {
    let Some((device, queue)) = device() else {
        eprintln!("no software adapter: skipped");
        return;
    };
    let source = helio_core::shader::resolve_with(KERNEL, &[SURFACE_SNIPPET, BSDF_SNIPPET]);
    #[allow(clippy::disallowed_methods)] // a test's one-off module, not a pass's
    let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: None,
        source: wgpu::ShaderSource::Wgsl(source),
    });
    let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: None,
        layout: None,
        module: &module,
        entry_point: Some("main"),
        compilation_options: Default::default(),
        cache: None,
    });
    let size = 16 * 16;
    let out = device.create_buffer(&wgpu::BufferDescriptor {
        label: None,
        size,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    });
    let read = device.create_buffer(&wgpu::BufferDescriptor {
        label: None,
        size,
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: None,
        layout: &pipeline.get_bind_group_layout(0),
        entries: &[wgpu::BindGroupEntry {
            binding: 0,
            resource: out.as_entire_binding(),
        }],
    });
    let mut encoder = device.create_command_encoder(&Default::default());
    {
        let mut pass = encoder.begin_compute_pass(&Default::default());
        pass.set_pipeline(&pipeline);
        pass.set_bind_group(0, &group, &[]);
        pass.dispatch_workgroups(1, 1, 1);
    }
    encoder.copy_buffer_to_buffer(&out, 0, &read, 0, size);
    queue.submit([encoder.finish()]);
    read.slice(..)
        .map_async(wgpu::MapMode::Read, |r| r.unwrap());
    device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
    let mapped = read.slice(..).get_mapped_range().expect("mapped");
    let v: &[[f32; 4]] = bytemuck::cast_slice(&mapped);
    let tint = [0.6f32, 0.4, 0.2];
    let pi = std::f32::consts::PI;
    let close = |got: [f32; 4], k: f32, what: &str| {
        for c in 0..3 {
            let want = tint[c] / pi * k;
            assert!(
                (got[c] - want).abs() < 1e-4,
                "{what}: channel {c} is {} not {want}",
                got[c]
            );
        }
    };
    // Broad: (1 - cos) / 2 at cos -1, 1, 0.5 and -0.5.
    close(v[0], 1.0, "broad, behind");
    close(v[1], 0.0, "broad, along the normal");
    close(v[2], 0.25, "broad, 60 degrees in front");
    close(v[3], 0.75, "broad, 60 degrees behind");
    // One leaf's cosine: |cos| behind, nothing in front.
    close(v[4], 1.0, "leaf, behind");
    close(v[5], 0.0, "leaf, in front");
    close(v[6], 0.0, "leaf, 60 degrees in front");
    close(v[7], 0.5, "leaf, 60 degrees behind");
    // The flag without two sides does nothing.
    for (i, got) in v[8..12].iter().enumerate() {
        close(*got, 0.0, &format!("one-sided {i}"));
    }
    // One leaf whose light through follows its direction: brightest where the eye looks at the sun through it,
    // far less 60 degrees off, nothing with the sun in front.
    assert!(
        v[12][0] > 2.0 * v[15][0] && v[15][0] > 0.0,
        "{:?} {:?}",
        v[12],
        v[15]
    );
    assert!(
        (v[12][0] * tint[1] - v[12][1] * tint[0]).abs() < 1e-4,
        "in the leaf's own colour"
    );
    close(v[13], 0.0, "directional, in front");
}
