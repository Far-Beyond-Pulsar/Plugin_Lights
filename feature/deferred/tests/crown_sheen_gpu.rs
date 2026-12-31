//! `SURFACE_FLAG_CROWN_SHEEN` on a device (software adapter only, never the machine's GPU): a crown's gloss is
//! a Fresnel sheen of the view and sun directions, `1.05 F / (8 pi)` with `F = 0.04 + 0.96 (1 - V.H)^5`, the same
//! whatever the crown's normal and on both sides of it. This also validates the composed surface and BSDF
//! snippets (`surface_as_crown`, the sheen branches) through the device's shader front end.

use helio_frame_api::gbuffer::{BSDF_SNIPPET, SURFACE_SNIPPET};

const KERNEL: &str = r#"//!use frame_surface
//!use frame_bsdf
@group(0) @binding(0) var<storage, read_write> out: array<vec4<f32>>;

fn crown(normal: vec3<f32>) -> SurfaceData {
    var s = surface_data(vec3<f32>(0.0), normal, 0.3, 0.0, vec3<f32>(0.0));
    s.specular_f0 = vec3<f32>(0.0);
    s.flags |= SURFACE_FLAG_TWO_SIDED;
    return surface_as_crown(s);
}

@compute @workgroup_size(1)
fn main() {
    let wo = normalize(vec3<f32>(0.3, 0.0, 1.0));
    let wi = normalize(vec3<f32>(-0.5, 0.2, 0.6));
    // The same view and sun, the crown's normal up, sideways and away from the sun.
    out[0] = vec4<f32>(bsdf_eval(crown(vec3<f32>(0.0, 0.0, 1.0)), wo, wi), 0.0);
    out[1] = vec4<f32>(bsdf_eval(crown(vec3<f32>(1.0, 0.0, 0.0)), wo, wi), 0.0);
    out[2] = vec4<f32>(bsdf_eval(crown(-wi), wo, wi), 0.0);
    // A rough crown has no sheen flag.
    var rough = surface_data(vec3<f32>(0.0), vec3<f32>(0.0, 0.0, 1.0), 0.8, 0.0, vec3<f32>(0.0));
    rough.flags |= SURFACE_FLAG_TWO_SIDED;
    out[3] = vec4<f32>(f32(surface_as_crown(rough).flags & SURFACE_FLAG_CROWN_SHEEN), 0.0, 0.0, 0.0);
    out[4] = vec4<f32>(f32(crown(vec3<f32>(0.0, 0.0, 1.0)).flags & SURFACE_FLAG_CROWN_SHEEN), 0.0, 0.0, 0.0);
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
fn a_crowns_gloss_is_a_fresnel_sheen_of_the_view_and_sun() {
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
    let size = 5 * 16;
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

    let norm = |a: [f32; 3]| {
        let l = (a[0] * a[0] + a[1] * a[1] + a[2] * a[2]).sqrt();
        [a[0] / l, a[1] / l, a[2] / l]
    };
    let wo = norm([0.3, 0.0, 1.0]);
    let wi = norm([-0.5, 0.2, 0.6]);
    let h = norm([wo[0] + wi[0], wo[1] + wi[1], wo[2] + wi[2]]);
    let vdh = (wo[0] * h[0] + wo[1] * h[1] + wo[2] * h[2]).max(0.0);
    let f = 0.04 + 0.96 * (1.0 - vdh).powi(5);
    let want = 1.05 * f / (8.0 * std::f32::consts::PI);
    for (i, what) in ["normal up", "normal sideways", "normal away from the sun"]
        .iter()
        .enumerate()
    {
        for c in 0..3 {
            assert!(
                (v[i][c] - want).abs() < 1e-5,
                "{what}: channel {c} is {} not {want}",
                v[i][c]
            );
        }
    }
    assert_eq!(v[3][0], 0.0, "a rough crown is not glossy");
    assert_eq!(v[4][0], 128.0, "a glossy crown carries the flag");
}
