//! The indirect light through a leaf (`ambient_through`) on a device (skipped without one): the bounced
//! light behind the leaf where it is known, else the sky's on that side. Runs on a software adapter only: it never takes the machine's GPU.

const KERNEL: &str = r#"
@group(0) @binding(0) var<storage, read_write> out: array<vec4<f32>>;

@compute @workgroup_size(1)
fn main() {
    let sky = vec3<f32>(0.2, 0.4, 0.9);
    let green = vec3<f32>(0.05, 0.1, 0.02);
    out[0] = vec4<f32>(ambient_through(sky, green, 1.0), 0.0);
    out[1] = vec4<f32>(ambient_through(sky, green, 0.0), 0.0);
    out[2] = vec4<f32>(ambient_through(sky, vec3<f32>(0.0), 1.0), 0.0);
    out[3] = vec4<f32>(ambient_through(vec3<f32>(0.0), green, 0.5), 0.0);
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

/// The WGSL function `name` as the pass has it.
fn function(source: &str, name: &str) -> String {
    let source = source.replace("\r\n", "\n");
    let from = source
        .find(&format!("fn {name}("))
        .expect("the pass has the function");
    let to = source[from..].find("\n}\n").expect("it ends") + from + 3;
    source[from..to].to_string()
}

/// What `kernel` writes with the pass's functions `names`: `count` values. `None` without a device.
fn run(kernel: &str, names: &[&str], count: u64) -> Option<Vec<[f32; 4]>> {
    let Some((device, queue)) = device() else {
        eprintln!("no software adapter: skipped");
        return None;
    };
    let mut source = kernel.to_string();
    for name in names {
        source.push_str(&function(
            include_str!("../shaders/deferred_lighting.wgsl"),
            name,
        ));
    }
    #[allow(clippy::disallowed_methods)] // a test's one-off module, not a pass's
    let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: None,
        source: wgpu::ShaderSource::Wgsl(source.into()),
    });
    let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: None,
        layout: None,
        module: &module,
        entry_point: Some("main"),
        compilation_options: Default::default(),
        cache: None,
    });
    let size = count * 16;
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
    Some(bytemuck::cast_slice(&mapped).to_vec())
}

#[test]
fn light_through_a_leaf_is_the_light_behind_it() {
    let Some(out) = run(KERNEL, &["ambient_through"], 4) else {
        return;
    };
    let close = |a: [f32; 4], b: [f32; 3]| (0..3).all(|c| (a[c] - b[c]).abs() < 1e-5);
    // What is known behind, whatever the sky says.
    assert!(close(out[0], [0.05, 0.1, 0.02]), "{:?}", out[0]);
    // Nothing known: the sky on that side.
    assert!(close(out[1], [0.2, 0.4, 0.9]), "{:?}", out[1]);
    // A dark underside stays dark.
    assert!(close(out[2], [0.0, 0.0, 0.0]), "{:?}", out[2]);
    assert!(close(out[3], [0.025, 0.05, 0.01]), "{:?}", out[3]);
}
