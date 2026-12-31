//! The distance a local light's soft shadows read from their map
//! (`perspective_shadow_linear_depth`), against the matrix the depth was made
//! with: what blocks the light and what it falls on have to be as far from it
//! as they are, or the soft edge has the wrong width. Returns without checking
//! when there is no GPU.

use glam::{Mat4, Vec3};
use wgpu::util::DeviceExt;

const FILTER: &str = include_str!("../../../api/src/shaders/shadow_filter.wgsl");

/// The text of the filter's `name`.
fn function(name: &str) -> &'static str {
    let from = &FILTER[FILTER.find(&format!("fn {name}(")).expect("the function")..];
    &from[..from.find("\n}").expect("its end") + 2]
}

/// The distance the shader reads for each matrix and depth.
fn distances(faces: &[(Mat4, f32)]) -> Option<Vec<f32>> {
    let instance = wgpu::Instance::new(helio_core::wgpu_instance_descriptor().with_env());
    let adapter = pollster::block_on(instance.request_adapter(&Default::default())).ok()?;
    let (device, queue) = pollster::block_on(adapter.request_device(&Default::default())).ok()?;
    let source = format!(
        "struct Face {{ m: mat4x4<f32>, depth: vec4<f32> }}
@group(0) @binding(0) var<storage, read_write> faces: array<Face>;
{}
@compute @workgroup_size(1) fn main(@builtin(global_invocation_id) id: vec3<u32>) {{
    let face = faces[id.x];
    faces[id.x].depth.y = perspective_shadow_linear_depth(face.m, face.depth.x);
}}",
        function("perspective_shadow_linear_depth")
    );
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
    let rows: Vec<[f32; 20]> = faces
        .iter()
        .map(|(m, depth)| {
            let mut row = [0.0; 20];
            row[..16].copy_from_slice(&m.to_cols_array());
            row[16] = *depth;
            row
        })
        .collect();
    let buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: None,
        contents: bytemuck::cast_slice(&rows),
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
    });
    let staging = device.create_buffer(&wgpu::BufferDescriptor {
        label: None,
        size: buffer.size(),
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: None,
        layout: &pipeline.get_bind_group_layout(0),
        entries: &[wgpu::BindGroupEntry {
            binding: 0,
            resource: buffer.as_entire_binding(),
        }],
    });
    let mut encoder = device.create_command_encoder(&Default::default());
    {
        let mut pass = encoder.begin_compute_pass(&Default::default());
        pass.set_pipeline(&pipeline);
        pass.set_bind_group(0, &group, &[]);
        pass.dispatch_workgroups(faces.len() as u32, 1, 1);
    }
    encoder.copy_buffer_to_buffer(&buffer, 0, &staging, 0, buffer.size());
    queue.submit([encoder.finish()]);
    staging
        .slice(..)
        .map_async(wgpu::MapMode::Read, |r| r.expect("maps"));
    device
        .poll(wgpu::PollType::wait_indefinitely())
        .expect("the device answers");
    let mapped = staging.slice(..).get_mapped_range().expect("mapped");
    let rows: &[[f32; 20]] = bytemuck::cast_slice(&mapped);
    Some(rows.iter().map(|row| row[17]).collect())
}

#[test]
fn a_faces_depth_is_the_distance_from_its_light_wherever_that_is() {
    let mut faces = Vec::new();
    let mut wanted = Vec::new();
    // At the origin and far from it, along each cube face and a spot's way.
    for at in [Vec3::ZERO, Vec3::new(-37.0, 12.0, 81.0)] {
        for way in [
            Vec3::X,
            Vec3::NEG_X,
            Vec3::Y,
            Vec3::NEG_Y,
            Vec3::Z,
            Vec3::NEG_Z,
            Vec3::new(0.3, -0.8, 0.5).normalize(),
        ] {
            let up = way.any_orthonormal_vector();
            let view = glam::camera::rh::view::look_at_mat4(at, at + way, up);
            for (fov, far) in [(std::f32::consts::FRAC_PI_2, 25.0f32), (1.2, 100.0)] {
                // `mat4_perspective_rh` of shadow_matrices.wgsl.
                let (f, near) = (1.0 / (fov * 0.5).tan(), 0.05);
                let nf = 1.0 / (near - far);
                let projection = Mat4::from_cols_array(&[
                    f,
                    0.0,
                    0.0,
                    0.0, //
                    0.0,
                    f,
                    0.0,
                    0.0, //
                    0.0,
                    0.0,
                    far * nf,
                    -1.0, //
                    0.0,
                    0.0,
                    near * far * nf,
                    0.0,
                ]);
                let m = projection * view;
                for metres in [0.5f32, 3.0, 9.0] {
                    let point = at + way * metres + up * 0.2 * metres;
                    let clip = m * point.extend(1.0);
                    faces.push((m, clip.z / clip.w));
                    wanted.push(metres);
                }
            }
        }
    }
    let Some(seen) = distances(&faces) else {
        eprintln!("skipped: no GPU adapter");
        return;
    };
    for (seen, wanted) in seen.into_iter().zip(wanted) {
        // A 32-bit depth of a far range tells a few centimetres apart.
        assert!(
            (seen - wanted).abs() < 0.02 * wanted,
            "{seen} m, not {wanted}"
        );
    }
}
