//! The indirect light through a leaf (`ambient_through`) on a device (skipped without one): its amount
//! is the sky's behind the leaf, cut by the share the front receives, its colour that of the bounced
//! light where that is known. Runs on a software adapter only: it never takes the machine's GPU.

const KERNEL: &str = r#"
@group(0) @binding(0) var<storage, read_write> out: array<vec4<f32>>;

@compute @workgroup_size(1)
fn main() {
    let sky = vec3<f32>(0.2, 0.4, 0.9);
    let green = vec3<f32>(0.05, 0.1, 0.02);
    out[0] = vec4<f32>(ambient_through(sky, sky, green, 1.0), 0.0);
    out[1] = vec4<f32>(ambient_through(sky, sky, green, 0.0), 0.0);
    out[2] = vec4<f32>(ambient_through(sky, sky, vec3<f32>(0.0), 1.0), 0.0);
    out[3] = vec4<f32>(ambient_through(sky, sky, sky * 3.0, 1.0), 0.0);
    out[4] = vec4<f32>(ambient_through(sky, sky * 0.01, green, 1.0), 0.0);
    out[5] = vec4<f32>(ambient_through(sky, vec3<f32>(0.0), green, 1.0), 0.0);
    out[6] = vec4<f32>(ambient_through(sky * 0.1, sky, sky, 1.0), 0.0);
}
"#;

fn device() -> Option<(wgpu::Device, wgpu::Queue)> {
    pollster::block_on(async {
        let instance = wgpu::Instance::default();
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
fn light_through_a_leaf_has_the_bounced_light_s_colour() {
    let Some(v) = run(KERNEL, &["ambient_through"], 7) else {
        return;
    };
    let (sky, green) = ([0.2f32, 0.4, 0.9], [0.05f32, 0.1, 0.02]);
    let close = |got: [f32; 4], want: [f32; 3], what: &str| {
        for c in 0..3 {
            assert!(
                (got[c] - want[c]).abs() < 1e-4,
                "{what}: channel {c} is {} not {}",
                got[c],
                want[c]
            );
        }
    };
    // The same sky on both sides: the front's share of it comes back as what the front receives.
    close(v[0], green, "under a canopy");
    close(v[1], sky, "with no bounced light known");
    close(v[2], [0.0; 3], "in the dark");
    close(v[3], sky, "never more than the sky behind");
    // A leaf seen from below: its front faces a ground the sky is dark toward, its back the open sky.
    close(v[4], green, "front to a dark ground, under a canopy");
    close(v[5], green, "front to a black ground, under a canopy");
    // The other way round: the bright side is the front, and all of its sky reaches it.
    close(
        v[6],
        [0.02, 0.04, 0.09],
        "back to a dark ground, in the open",
    );
}

/// Each weight of the bounced light, on a leaf and not: the blend with the sky as the pass reads it (none
/// where it says it does not show), beside the blend with the sky always read.
const SKY_KERNEL: &str = r#"
@group(0) @binding(0) var<storage, read_write> out: array<vec4<f32>>;

@compute @workgroup_size(1)
fn main() {
    let sky = vec3<f32>(0.2, 0.4, 0.9);
    let gi = vec3<f32>(0.05, 0.1, 0.02);
    for (var i = 0u; i < 10u; i++) {
        let weight = f32(i / 2u) * 0.25;
        let leaf = (i & 1u) == 1u;
        let read = select(vec3<f32>(0.0), sky, sky_light_shows(weight, leaf));
        out[2u * i] = vec4<f32>(mix(read, gi, weight), select(0.0, 1.0, all(read == sky)));
        out[2u * i + 1u] = vec4<f32>(mix(sky, gi, weight), select(0.0, 1.0, leaf));
    }
}
"#;

#[test]
fn the_sky_is_left_unread_only_where_none_of_it_shows() {
    let Some(v) = run(SKY_KERNEL, &["sky_light_shows"], 20) else {
        return;
    };
    for (i, pair) in v.chunks(2).enumerate() {
        for c in 0..3 {
            assert!((pair[0][c] - pair[1][c]).abs() < 1e-6, "case {i}: {pair:?}");
        }
        // Light through a leaf reads the sky at every weight.
        assert!(pair[1][3] == 0.0 || pair[0][3] == 1.0, "case {i}: {pair:?}");
    }
    assert_eq!(
        v[16][3], 0.0,
        "under bounced light alone the sky is not read"
    );
}
