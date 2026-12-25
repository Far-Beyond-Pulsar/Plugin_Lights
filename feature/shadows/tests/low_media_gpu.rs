//! [`LowMediaPass`] on a GPU: the low part of the frame's sun transmittance is
//! placed along the brightest directional light round the eye and emptied, it
//! is off in the frames no caster has a row, and the clouds' part is left as
//! it was. Returns without checking when there is no GPU.

use std::sync::Arc;

use glam::Vec3;
use helio_core::{BufferHandle, BufferKey, GpuCameraUniforms, SceneBufferProjection, SceneInput};
use helio_frame_api::lighting::sun_transmittance::{self as sun, Maps};
use helio_light_api::{DirectionalLights, DIRECTIONAL_LIGHTS};
use helio_pass_shadow_matrix::LowMediaPass;

const MEDIA: &str = "test_media";
const EYE: Vec3 = Vec3::new(1000.3, 5.0, -7.7);

struct Scene {
    device: Arc<wgpu::Device>,
    queue: Arc<wgpu::Queue>,
    camera: wgpu::Buffer,
    data: GpuCameraUniforms,
    directional: wgpu::Buffer,
    media: wgpu::Buffer,
    buffers: SceneBufferProjection,
    frame: u64,
}

impl SceneInput for Scene {
    fn world_origin(&self) -> glam::DVec3 {
        glam::DVec3::ZERO
    }
    fn device(&self) -> &Arc<wgpu::Device> {
        &self.device
    }
    fn queue(&self) -> &Arc<wgpu::Queue> {
        &self.queue
    }
    fn camera(&self) -> &wgpu::Buffer {
        &self.camera
    }
    fn camera_data(&self) -> &GpuCameraUniforms {
        &self.data
    }
    fn camera_generation(&self) -> u64 {
        0
    }
    fn frame_count(&self) -> u64 {
        self.frame
    }
    fn scene_buffers(&self) -> &SceneBufferProjection {
        &self.buffers
    }
}

impl Scene {
    fn new(device: Arc<wgpu::Device>, queue: Arc<wgpu::Queue>, lights: &DirectionalLights) -> Self {
        use wgpu::util::DeviceExt;
        let projection = helio_core::depth::perspective(0.75, 1.0, 0.1);
        let view = glam::camera::rh::view::look_at_mat4(EYE, EYE + Vec3::X, Vec3::Y);
        let data =
            GpuCameraUniforms::new(view, projection, EYE, 0.1, 100.0, 0, [0.0; 2], projection);
        let buffer = |bytes: &[u8]| {
            device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: None,
                contents: bytes,
                usage: wgpu::BufferUsages::STORAGE
                    | wgpu::BufferUsages::COPY_SRC
                    | wgpu::BufferUsages::COPY_DST,
            })
        };
        let mut scene = Self {
            camera: buffer(bytemuck::cast_slice(&[data; 2])),
            data,
            directional: buffer(bytemuck::bytes_of(lights)),
            media: buffer(&[0; 16]),
            buffers: SceneBufferProjection::empty(),
            frame: 0,
            device,
            queue,
        };
        scene.set_media(0);
        scene
    }

    /// The caster's one row: `value`, 0 for none.
    fn set_media(&mut self, value: u32) {
        self.queue
            .write_buffer(&self.media, 0, bytemuck::cast_slice(&[value; 4]));
        let handle = |buffer: &wgpu::Buffer, generation| BufferHandle {
            buffer: buffer.clone(),
            epoch: 0,
            row_bytes: buffer.size(),
            content_generation: generation,
        };
        self.buffers = SceneBufferProjection::from_handles([
            (
                BufferKey::of(DIRECTIONAL_LIGHTS),
                handle(&self.directional, 1),
            ),
            (
                BufferKey::of(MEDIA),
                handle(&self.media, u64::from(value) + 1),
            ),
        ]);
    }

    /// Enough frames for the graph to have read the caster's row.
    fn frames(&mut self, graph: &mut helio_core::RenderGraph) {
        let view = |format| {
            self.device
                .create_texture(&wgpu::TextureDescriptor {
                    label: None,
                    size: wgpu::Extent3d {
                        width: 16,
                        height: 16,
                        depth_or_array_layers: 1,
                    },
                    mip_level_count: 1,
                    sample_count: 1,
                    dimension: wgpu::TextureDimension::D2,
                    format,
                    usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
                    view_formats: &[],
                    texture_binding_view_dimension: None,
                })
                .create_view(&Default::default())
        };
        let target = view(wgpu::TextureFormat::Rgba16Float);
        let depth = view(wgpu::TextureFormat::Depth32Float);
        for _ in 0..6 {
            self.frame += 1;
            graph.execute(&*self, &target, &depth).expect("a frame");
            self.device
                .poll(wgpu::PollType::wait_indefinitely())
                .unwrap();
        }
    }
}

fn read<T: bytemuck::Pod>(scene: &Scene, source: &wgpu::Buffer) -> Vec<T> {
    let staging = scene.device.create_buffer(&wgpu::BufferDescriptor {
        label: None,
        size: source.size(),
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let mut encoder = scene.device.create_command_encoder(&Default::default());
    encoder.copy_buffer_to_buffer(source, 0, &staging, 0, source.size());
    scene.queue.submit([encoder.finish()]);
    staging
        .slice(..)
        .map_async(wgpu::MapMode::Read, |r| r.unwrap());
    scene
        .device
        .poll(wgpu::PollType::wait_indefinitely())
        .unwrap();
    let mapped = staging.slice(..).get_mapped_range().unwrap();
    bytemuck::pod_collect_to_vec(&mapped)
}

/// Copies the maps' axes and three texels: the clouds' part, and each cascade
/// of the low one.
const PROBE: &str = r#"
@group(0) @binding(0) var map: texture_2d<f32>;
@group(0) @binding(1) var<uniform> frame: array<vec4<f32>, 10>;
@group(0) @binding(2) var<storage, read_write> out: array<vec4<f32>, 13>;
@compute @workgroup_size(1)
fn main() {
    for (var i = 0; i < 10; i++) { out[i] = frame[i]; }
    out[10] = textureLoad(map, vec2<i32>(100, 255), 0);
    out[11] = textureLoad(map, vec2<i32>(0, 256), 0);
    out[12] = textureLoad(map, vec2<i32>(1023, 767), 0);
}
"#;

fn probe(scene: &Scene, maps: &Maps) -> Vec<Vec<f32>> {
    let device = &scene.device;
    let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: None,
        source: wgpu::ShaderSource::Wgsl(PROBE.into()),
    });
    let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: None,
        layout: None,
        module: &module,
        entry_point: Some("main"),
        compilation_options: Default::default(),
        cache: None,
    });
    let out = device.create_buffer(&wgpu::BufferDescriptor {
        label: None,
        size: 13 * 16,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    });
    let entry = |binding, resource| wgpu::BindGroupEntry { binding, resource };
    let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: None,
        layout: &pipeline.get_bind_group_layout(0),
        entries: &[
            entry(0, wgpu::BindingResource::TextureView(&maps.map)),
            entry(1, maps.frame.as_entire_binding()),
            entry(2, out.as_entire_binding()),
        ],
    });
    let mut encoder = device.create_command_encoder(&Default::default());
    {
        let mut pass = encoder.begin_compute_pass(&Default::default());
        pass.set_pipeline(&pipeline);
        pass.set_bind_group(0, &group, &[]);
        pass.dispatch_workgroups(1, 1, 1);
    }
    scene.queue.submit([encoder.finish()]);
    let out: Vec<f32> = read(scene, &out);
    out.chunks(4).map(<[f32]>::to_vec).collect()
}

/// Fills the whole map with `value`.
fn fill(scene: &Scene, maps: &Maps, value: wgpu::Color) {
    let mut encoder = scene.device.create_command_encoder(&Default::default());
    encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
        label: None,
        color_attachments: &[Some(wgpu::RenderPassColorAttachment {
            view: &maps.map,
            resolve_target: None,
            depth_slice: None,
            ops: wgpu::Operations {
                load: wgpu::LoadOp::Clear(value),
                store: wgpu::StoreOp::Store,
            },
        })],
        depth_stencil_attachment: None,
        timestamp_writes: None,
        occlusion_query_set: None,
        multiview_mask: None,
    });
    scene.queue.submit([encoder.finish()]);
}

#[test]
fn the_low_part_follows_the_brightest_light_while_a_medium_is_there() {
    let Some((device, queue)) = pollster::block_on(async {
        let instance = wgpu::Instance::new(helio_core::wgpu_instance_descriptor().with_env());
        let adapter = instance.request_adapter(&Default::default()).await.ok()?;
        let wanted = wgpu::DeviceDescriptor {
            required_limits: adapter.limits(),
            ..Default::default()
        };
        adapter.request_device(&wanted).await.ok()
    }) else {
        return;
    };
    let (device, queue) = (Arc::new(device), Arc::new(queue));
    // The moon first, the sun after it.
    let sun_toward = Vec3::new(0.6, 0.8, 0.0);
    let mut lights = DirectionalLights::default();
    lights.lights[0].toward = [0.0, 1.0, 0.0, 1.0];
    lights.lights[0].radiance = [0.1, 0.1, 0.2, 0.0];
    lights.lights[1].toward = sun_toward.extend(1.0).to_array();
    lights.lights[1].radiance = [3.0, 2.8, 2.5, 0.0];
    lights.count[0] = 2;

    let mut scene = Scene::new(device.clone(), queue.clone(), &lights);
    let maps = Maps::new(&device, vec![MEDIA]);
    let mut graph = helio_core::RenderGraph::new_with_external_device(&device, &queue);
    graph.add_pass(Box::new(sun::MapsPass::new(maps.clone())));
    graph.add_pass(Box::new(LowMediaPass::new(&device, maps.clone())));
    graph.lock(16, 16);
    let clouds = wgpu::Color {
        r: 0.25,
        g: 0.5,
        b: 0.75,
        a: 1.0,
    };
    fill(&scene, &maps, clouds);

    scene.frames(&mut graph);
    assert_eq!(probe(&scene, &maps)[5][3], 0.0, "no medium, no maps");

    scene.set_media(1);
    scene.frames(&mut graph);
    let seen = probe(&scene, &maps);
    let axis = |i: usize| Vec3::from_slice(&seen[i][..3]);
    let (right, up, forward) = (axis(5), axis(6), axis(7));
    assert_eq!(seen[5][3], 1.0, "a medium, and maps for it");
    assert!((forward + sun_toward).length() < 1e-5, "{forward}");
    assert!(
        (right.cross(up) - forward).length() < 1e-5 || (right.cross(up) + forward).length() < 1e-5
    );
    assert_eq!(seen[6][3], sun::HIGH_SIDE as f32);
    assert_eq!(seen[7][3], sun::LOW_SIDE as f32);
    for (cascade, half) in [8, 9].into_iter().zip(sun::LOW_HALF_METRES) {
        let half = half / 1000.0;
        let texel = 2.0 * half / sun::LOW_SIDE as f32;
        assert!((seen[cascade][3] - half).abs() < 1e-6);
        // The nearest corner of a lattice that stays in the world.
        assert!(axis(cascade).length() <= texel, "{:?}", seen[cascade]);
        let corner = (axis(cascade) + EYE * 0.001).dot(right) / texel;
        assert!((corner - corner.round()).abs() < 0.02, "{corner}");
    }
    assert_eq!(seen[10], [0.25, 0.5, 0.75, 1.0], "the clouds' part stands");
    for low in [11, 12] {
        assert!(
            seen[low][0] < -50000.0 && seen[low][3] == 0.0,
            "{:?}",
            seen[low]
        );
    }

    scene.set_media(0);
    scene.frames(&mut graph);
    assert_eq!(probe(&scene, &maps)[5][3], 0.0, "the medium has gone");
}
