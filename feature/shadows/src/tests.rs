use super::*;

fn validate(label: &str, source: &str) {
    let module = naga::front::wgsl::parse_str(source)
        .unwrap_or_else(|e| panic!("{label}: {}", e.emit_to_string(source)));
    naga::valid::Validator::new(
        naga::valid::ValidationFlags::all(),
        naga::valid::Capabilities::all(),
    )
    .validate(&module)
    .unwrap_or_else(|e| panic!("{label}: {}", e.emit_to_string(source)));
}

/// The snippets the lights' shaders opt into, as their passes compose them.
const SNIPPETS: &[helio_core::shader::ShaderSnippet] = &[
    helio_frame_api::gbuffer::SURFACE_SNIPPET,
    helio_frame_api::gbuffer::BSDF_SNIPPET,
    helio_frame_api::denoise::IRRADIANCE_SNIPPET,
    helio_frame_api::sampling::HASH_SNIPPET,
    helio_frame_api::rays::light_samples::SNIPPET,
    helio_light_api::LIGHT_INCIDENCE_SNIPPET,
    helio_frame_api::rays::stream::SNIPPET,
    helio_light_api::LIGHT_SHAPES_SNIPPET,
    helio_light_api::LIGHT_LTC_SNIPPET,
    helio_frame_api::lighting::sky::SKY_SNIPPET,
    helio_frame_api::lighting::sky::SKY_TABLE_SNIPPET,
    helio_frame_api::lighting::sky::SKY_RADIANCE_SNIPPET,
    helio_frame_api::lighting::sun_transmittance::SNIPPET,
    helio_light_api::SUN_OCCLUSION_SNIPPET,
    helio_light_api::LIGHT_LIST_SNIPPET,
    helio_light_api::LIGHT_ZBINS_SNIPPET,
    helio_light_api::SHADOW_ATLAS_SNIPPET,
    helio_light_api::SHADOW_LOOKUP_SNIPPET,
    helio_light_api::SHADOW_FILTER_SNIPPET,
    helio_light_api::CONTACT_SHADOW_SNIPPET,
    helio_frame_api::lighting::sky::SURFACE_AMBIENT_SNIPPET,
    helio_frame_api::lighting::sky::SURFACE_ENVIRONMENT_SNIPPET,
    helio_frame_api::lighting::INDIRECT_DIFFUSE_SNIPPET,
    helio_frame_api::lighting::INDIRECT_SPECULAR_SNIPPET,
    helio_frame_api::lighting::indirect_occlusion::SNIPPET,
    helio_frame_api::rays::RAY_TRANSMISSION_SNIPPET,
];

/// The lights' shadow shaders as their passes build them. (What casts into
/// the views, the meshes' shadow passes, and what samples them, fog,
/// validate in their own crates.)
#[test]
fn production_shadow_shaders_validate() {
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap();
    for path in [
        "shadows/shaders/shadow_casters.wgsl",
        "shadows/shaders/shadow_matrices.wgsl",
        "shadows/shaders/view_depth_bounds.wgsl",
        "shadows/shaders/atlas_occlusion.wgsl",
        "cull/shaders/directional_lights.wgsl",
        "deferred/shaders/deferred_lighting.wgsl",
        "cull/shaders/light_zbin.wgsl",
    ] {
        let source = std::fs::read_to_string(root.join(path))
            .unwrap()
            .replace("__PP_HEAD_VEC4__", "8")
            .replace("__PP_TAIL_VEC4__", "64");
        validate(path, &helio_core::shader::resolve_with(&source, SNIPPETS));
    }
}

/// Every reader that builds a `ShadowLight` takes the
/// light's size from the one rule (`light_shadow_size`), so a sun's penumbra
/// is as wide in the deferred and forward lookups as traced.
#[test]
fn every_shadow_light_takes_its_penumbra_from_one_rule() {
    let lights = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("..");
    let mut seen = 0;
    for path in [
        "deferred/shaders/deferred_lighting.wgsl",
        "../api/src/shaders/forward_shadows.wgsl",
    ] {
        let source = std::fs::read_to_string(lights.join(path)).unwrap();
        for line in source.lines().filter(|l| l.contains("ShadowLight(")) {
            if line.contains("fn ") {
                continue;
            }
            seen += 1;
            assert!(line.contains("light_shadow_size(light)"), "{path}: {line}");
        }
    }
    assert_eq!(seen, 2);
    let filter = include_str!("../../../api/src/shaders/shadow_filter.wgsl");
    // The disk path is the quality's own taps, not its own constants.
    assert!(filter.contains("shadow_config.pcss_blocker_samples"));
    assert!(filter.contains("shadow_config.pcss_filter_samples"));
}

#[test]
fn configuration_obeys_memory_and_update_budgets() {
    for mb in [1, 4, 16, 40, 160, 640] {
        let b = ShadowBudget {
            memory_bytes: mb * 1024 * 1024,
            ..Default::default()
        }
        .validate()
        .unwrap();
        let size = b.atlas_size(16384);
        assert!(u64::from(size).pow(2) * 10 <= b.memory_bytes);
        assert!(size.is_power_of_two());
    }
    assert!(ShadowBudget {
        updates_per_frame: 1,
        ..Default::default()
    }
    .validate()
    .is_err());
    assert!(ShadowBudget {
        max_resolution: 300,
        ..Default::default()
    }
    .validate()
    .is_err());
    assert_eq!(std::mem::size_of::<GpuShadowMatrix>(), 96);
    assert_eq!(std::mem::size_of::<ShadowResident>(), 128);
}

struct Gpu {
    device: wgpu::Device,
    queue: wgpu::Queue,
    pass: ShadowMatrixPass,
    lights: wgpu::Buffer,
    params: CasterParams,
}
impl Gpu {
    fn new(rows: u32, capacity: u32) -> Self {
        let mut descriptor = helio_core::wgpu_instance_descriptor();
        descriptor.backends = wgpu::Backends::VULKAN;
        let instance = wgpu::Instance::new(descriptor);
        let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            compatible_surface: None,
            force_fallback_adapter: false,
            apply_limit_buckets: false,
        }))
        .expect("GPU required");
        // Timestamps where the adapter has them (`run_timed`).
        let timestamps =
            wgpu::Features::TIMESTAMP_QUERY | wgpu::Features::TIMESTAMP_QUERY_INSIDE_ENCODERS;
        let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            required_limits: adapter.limits(),
            required_features: adapter.features() & timestamps,
            ..Default::default()
        }))
        .unwrap();
        device.on_uncaptured_error(std::sync::Arc::new(|e| panic!("{e:?}")));
        let buf = |size| {
            buffer(
                &device,
                "test",
                size,
                wgpu::BufferUsages::STORAGE
                    | wgpu::BufferUsages::COPY_SRC
                    | wgpu::BufferUsages::COPY_DST,
            )
        };
        let lights = buf(rows as u64 * helio_light_api::GPU_LIGHT_BYTES as u64);
        let matrices = buf(MAX_SHADOW_FACES as u64 * 96);
        let camera = buf(2 * std::mem::size_of::<helio_core::GpuCameraUniforms>() as u64);
        let pass = ShadowMatrixPass::new(
            &device,
            &lights,
            &matrices,
            &camera,
            &buf(1024),
            &buf(1024),
            2048,
        );
        let identity = glam::Mat4::IDENTITY.to_cols_array();
        let params = CasterParams {
            row_count: rows,
            caster_capacity: capacity,
            nonce: 1,
            atlas_size: 2048,
            view_proj: identity,
            inv_view_proj: identity,
            camera: [0., 0., 0., 100.],
            tuning: [1024., 2048., 0.2, 0.],
        };
        Self {
            device,
            queue,
            pass,
            lights,
            params,
        }
    }
    fn read(&self, src: &wgpu::Buffer) -> Vec<u8> {
        let staging = buffer(
            &self.device,
            "read",
            src.size(),
            wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        );
        let mut e = self.device.create_command_encoder(&Default::default());
        e.copy_buffer_to_buffer(src, 0, &staging, 0, src.size());
        self.queue.submit([e.finish()]);
        let (tx, rx) = std::sync::mpsc::channel();
        staging
            .slice(..)
            .map_async(wgpu::MapMode::Read, move |r| tx.send(r).unwrap());
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(30);
        loop {
            self.device.poll(wgpu::PollType::Poll).unwrap();
            if let Ok(r) = rx.try_recv() {
                r.unwrap();
                break;
            }
            assert!(
                std::time::Instant::now() < deadline,
                "GPU readback timed out"
            );
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
        let bytes = staging.slice(..).get_mapped_range().unwrap().to_vec();
        staging.unmap();
        bytes
    }
    fn run(&self, rows: &[[u32; ROW_WORDS]], active: &ResidencyTable) -> ResidencyTable {
        self.run_timed(rows, active, None)
    }
    /// `run`, its solve's GPU time written to timestamps 0 and 1 of `query`.
    fn run_timed(
        &self,
        rows: &[[u32; ROW_WORDS]],
        active: &ResidencyTable,
        query: Option<&wgpu::QuerySet>,
    ) -> ResidencyTable {
        self.queue
            .write_buffer(&self.lights, 0, bytemuck::cast_slice(rows));
        self.queue
            .write_buffer(&self.pass.committed, 0, bytemuck::bytes_of(active));
        self.queue.write_buffer(
            &self.pass.caster_params_buf,
            0,
            bytemuck::bytes_of(&self.params),
        );
        let mut e = self.device.create_command_encoder(&Default::default());
        if let Some(query) = query {
            e.write_timestamp(query, 0);
        }
        let mut cmds = CommandRecorder::from_encoder(&mut e);
        self.pass
            .dispatch(&mut cmds, 0, self.params.row_count.div_ceil(64));
        self.pass.dispatch(&mut cmds, 1, 1);
        self.pass.dispatch(&mut cmds, 2, 1);
        drop(cmds);
        if let Some(query) = query {
            e.write_timestamp(query, 1);
        }
        self.queue.submit([e.finish()]);
        bytemuck::pod_read_unaligned(&self.read(&self.pass.proposed))
    }
    fn commit(&self, table: &ResidencyTable) -> Vec<u32> {
        self.queue
            .write_buffer(&self.pass.committed, 0, bytemuck::bytes_of(table));
        let mut e = self.device.create_command_encoder(&Default::default());
        self.pass.dispatch(
            &mut CommandRecorder::from_encoder(&mut e),
            3,
            self.params.row_count.div_ceil(64),
        );
        self.queue.submit([e.finish()]);
        bytemuck::cast_slice::<u8, u32>(&self.read(&self.lights)).to_vec()
    }
}
/// Words of a light row (`GpuLight`).
const ROW_WORDS: usize = helio_light_api::GPU_LIGHT_BYTES / 4;

fn light(x: f32, radius: f32, kind: u32) -> [u32; ROW_WORDS] {
    let mut l = [0u32; ROW_WORDS];
    l[0] = x.to_bits();
    l[2] = 0.5f32.to_bits();
    l[3] = radius.to_bits();
    l[5] = (-1f32).to_bits();
    l[11] = 1f32.to_bits();
    l[13] = kind;
    l
}
fn no_overlap(t: &ResidencyTable, extent: u32) {
    let tiles: Vec<_> = t
        .residents
        .iter()
        .filter(|r| r.owner != 0)
        .flat_map(|r| r.tiles)
        .filter(|t| t.size > 0)
        .collect();
    for (i, a) in tiles.iter().enumerate() {
        assert!(a.x + a.size <= extent && a.y + a.size <= extent);
        for b in &tiles[i + 1..] {
            assert!(
                a.x + a.size <= b.x
                    || b.x + b.size <= a.x
                    || a.y + a.size <= b.y
                    || b.y + b.size <= a.y,
                "overlapping tiles: {a:?} {b:?}"
            );
        }
    }
}
#[test]
fn gpu_ranking_tiers_hysteresis_fades_faces_and_fallback() {
    let mut gpu = Gpu::new(600, 64);
    let mut rows = vec![[0u32; ROW_WORDS]; 600];
    // Hundreds of requests, including sparse rows and offscreen high intensity lights.
    for i in 0..500 {
        rows[i] = light(0., 0.01 + (i as f32) * 0.0001, 2);
    }
    rows[599] = light(100., 1., 2);
    rows[599][11] = 1e9f32.to_bits();
    let table = gpu.run(&rows, &ResidencyTable::default());
    assert_eq!(table.header[0], 64);
    assert_eq!(table.residents.iter().filter(|r| r.owner > 0).count(), 64);
    assert!(table
        .residents
        .iter()
        .filter(|r| r.owner > 0)
        .all(|r| r.owner >= 437 && r.owner <= 500));
    no_overlap(&table, 2048);
    let committed = gpu.commit(&table);
    assert_eq!(committed[12], u32::MAX);
    assert_eq!(
        committed[15] & 15,
        15,
        "nonresident preserves shadow request and RT intent"
    );
    assert_eq!(committed[599 * ROW_WORDS + 12], u32::MAX);
    // Small perturbation cannot evict an incumbent; substantial change fades it first.
    gpu.params.caster_capacity = 1;
    rows.fill([0; ROW_WORDS]);
    rows[0] = light(0., 0.1, 2);
    rows[1] = light(0., 0.105, 2);
    let mut active = ResidencyTable::default();
    active.residents[0] = ShadowResident {
        owner: 1,
        resolution: 128,
        strength: 1.,
        target: 65535,
        tiles: [ShadowTile {
            x: 0,
            y: 0,
            size: 128,
            valid: 0,
        }; 6],
        ..Default::default()
    };
    for f in 1..6 {
        active.residents[0].tiles[f] = Default::default();
    }
    rows[0][15] = 12;
    rows[0][12] = 0;
    let stable = gpu.run(&rows, &active);
    assert_eq!(stable.residents[0].owner, 1);
    assert!(stable.residents[0].target > 0);
    rows[1][3] = 0.3f32.to_bits();
    let fading = gpu.run(&rows, &active);
    assert_eq!(fading.residents[0].owner, 1);
    assert_eq!(fading.residents[0].target, 0);
    assert_eq!(fading.residents[0].strength, 1.);
    active = fading;
    active.residents[0].strength = 0.;
    let replaced = gpu.run(&rows, &active);
    assert_eq!(replaced.residents[0].owner, 2);
    // Quantized coverage tiers and an author cap.
    gpu.params.caster_capacity = 4;
    rows.fill([0; ROW_WORDS]);
    for (i, r) in [0.08, 0.2, 0.4, 0.8].iter().enumerate() {
        rows[i] = light(0., *r, 2);
    }
    rows[3][15] = 8 << 16;
    let tiers = gpu.run(&rows, &ResidencyTable::default());
    for (owner, res) in [(1, 128), (2, 256), (3, 512), (4, 256)] {
        assert_eq!(
            tiers
                .residents
                .iter()
                .find(|r| r.owner == owner)
                .unwrap()
                .resolution,
            res
        );
    }
    no_overlap(&tiers, 2048);
    // Tier hysteresis retains 256 just above its ordinary 256-pixel cutoff.
    let mut active = ResidencyTable::default();
    active.residents[0] = ShadowResident {
        owner: 1,
        resolution: 256,
        strength: 1.,
        ..Default::default()
    };
    rows.fill([0; ROW_WORDS]);
    rows[0] = light(0., 0.26, 2);
    rows[0][15] = 12;
    let tier = gpu.run(&rows, &active);
    assert_eq!(tier.residents[0].resolution, 256);
    assert!(tier.residents[0].target > 0);
    // Outside the receiver frustum, only the cube face pointing back toward it is resident.
    rows.fill([0; ROW_WORDS]);
    rows[0] = light(3., 2.1, 1);
    let faces = gpu.run(&rows, &ResidencyTable::default());
    let r = faces.residents.iter().find(|r| r.owner == 1).unwrap();
    assert!(r.tiles[1].size > 0);
    assert_eq!(r.tiles[0].size, 0);
    assert!(r.tiles.iter().filter(|t| t.size > 0).count() < 6);
    // Explicitly disabling both caster sets yields no map; RT explicit-off stays off.
    rows.fill([0; ROW_WORDS]);
    rows[0] = light(0., 0.5, 2);
    rows[0][15] = 48 | 1;
    let disabled = gpu.run(&rows, &ResidencyTable::default());
    assert_eq!(disabled.header[0], 0);
    let flags = gpu.commit(&disabled);
    assert_eq!(flags[15] & 3, 1);
}

#[test]
fn gpu_tile_sampling_fades_and_honors_author_policy() {
    let gpu = Gpu::new(1, 1);
    let texture = gpu.device.create_texture(&wgpu::TextureDescriptor {
        label: Some("shadow test depth"),
        size: wgpu::Extent3d {
            width: 128,
            height: 128,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Depth32Float,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
        view_formats: &[],
        texture_binding_view_dimension: None,
    });
    let attachment = texture.create_view(&Default::default());
    let sampled = texture.create_view(&wgpu::TextureViewDescriptor {
        dimension: Some(wgpu::TextureViewDimension::D2Array),
        ..Default::default()
    });
    let sampler = gpu.device.create_sampler(&wgpu::SamplerDescriptor {
        compare: Some(wgpu::CompareFunction::LessEqual),
        ..Default::default()
    });
    let mut e = gpu.device.create_command_encoder(&Default::default());
    {
        let _pass = e.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: None,
            color_attachments: &[],
            depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                view: &attachment,
                depth_ops: Some(wgpu::Operations {
                    load: wgpu::LoadOp::Clear(0.25),
                    store: wgpu::StoreOp::Store,
                }),
                stencil_ops: None,
            }),
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        });
    }
    gpu.queue.submit([e.finish()]);
    let mut faces = [GpuShadowMatrix {
        light_view_proj: [0.; 16],
        atlas: [0., 0., 1., 1.],
        policy: [0, 0, 128, 2],
    }; 6];
    faces[1].atlas[3] = 0.5;
    faces[2].policy[3] = 1;
    faces[3].policy[1] = 16;
    faces[4].policy[1] = 32;
    faces[5].atlas[2] = 0.;
    let matrices = buffer(
        &gpu.device,
        "sampling matrices",
        6 * 96,
        wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
    );
    gpu.queue
        .write_buffer(&matrices, 0, bytemuck::cast_slice(&faces));
    let output = buffer(
        &gpu.device,
        "sampling result",
        6 * 8,
        wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
    );
    // The atlas's addressing and sampling, as every reader takes them (over
    // the prelude, whose screen-space helpers the snippet uses).
    let helpers = format!(
        "{}\n{}\n{}",
        helio_core::shader::PRELUDE,
        helio_light_api::SHADOW_ATLAS_SNIPPET.source,
        "fn budget_compare_dynamic(uv:vec2f,layer:u32,depth:f32)->f32 {return budget_compare(shadow_atlas,shadow_sampler,uv,layer,depth,32u);}\n\
         fn budget_compare_static(uv:vec2f,layer:u32,depth:f32)->f32 {return budget_compare(static_shadow_atlas,shadow_sampler,uv,layer,depth,16u);}"
    );
    let source = format!(
        "{}\n{}\n{}",
        r#"
        @group(0) @binding(0) var<storage,read> shadow_matrices:array<LightMatrix>;
        @group(0) @binding(1) var shadow_atlas:texture_depth_2d_array;
        @group(0) @binding(2) var static_shadow_atlas:texture_depth_2d_array;
        @group(0) @binding(3) var shadow_sampler:sampler_comparison;
        @group(0) @binding(4) var<storage,read_write> result:array<vec2f>;
    "#,
        helpers,
        r#"
        @compute @workgroup_size(1) fn main() {
            for(var i=0u;i<6u;i++) {result[i]=vec2f(budget_compare_dynamic(vec2f(0.5),i,0.5),budget_compare_static(vec2f(0.5),i,0.5));}
        }
    "#
    );
    let shader = gpu
        .device
        .create_shader_module(wgpu::ShaderModuleDescriptor {
            label: None,
            source: wgpu::ShaderSource::Wgsl(source.into()),
        });
    let pipeline = gpu
        .device
        .create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: None,
            layout: None,
            module: &shader,
            entry_point: Some("main"),
            compilation_options: Default::default(),
            cache: None,
        });
    let bg = gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: None,
        layout: &pipeline.get_bind_group_layout(0),
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: matrices.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: wgpu::BindingResource::TextureView(&sampled),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: wgpu::BindingResource::TextureView(&sampled),
            },
            wgpu::BindGroupEntry {
                binding: 3,
                resource: wgpu::BindingResource::Sampler(&sampler),
            },
            wgpu::BindGroupEntry {
                binding: 4,
                resource: output.as_entire_binding(),
            },
        ],
    });
    let mut e = gpu.device.create_command_encoder(&Default::default());
    {
        let mut p = e.begin_compute_pass(&Default::default());
        p.set_pipeline(&pipeline);
        p.set_bind_group(0, &bg, &[]);
        p.dispatch_workgroups(1, 1, 1);
    }
    gpu.queue.submit([e.finish()]);
    let values = gpu.read(&output);
    let values: &[f32] = bytemuck::cast_slice(&values);
    assert_eq!(values, &[0., 0., 0.5, 0.5, 1., 1., 0., 1., 1., 0., 1., 1.]);
}

/// Helio#330 (from #303): with a real camera, equal lights rank by how near
/// they are. The nearest win the budget, resolution never grows with distance,
/// and lights behind the camera get nothing however large they are.
#[test]
fn gpu_ranking_prefers_the_lights_nearest_the_camera() {
    let mut gpu = Gpu::new(320, 64);
    let view =
        glam::camera::rh::view::look_at_mat4(glam::Vec3::ZERO, glam::Vec3::NEG_Z, glam::Vec3::Y);
    let projection = helio_core::depth::perspective(60f32.to_radians(), 1.0, 0.1);
    let view_proj = projection * view;
    gpu.params.view_proj = view_proj.to_cols_array();
    gpu.params.inv_view_proj = view_proj.inverse().to_cols_array();
    let mut rows = vec![[0u32; ROW_WORDS]; 320];
    // Row i sits 2 + i/4 units in front of the camera, on the view axis.
    for (i, row) in rows.iter_mut().take(300).enumerate() {
        *row = light(0., 1.0, 2);
        row[1] = 0f32.to_bits();
        row[2] = (-(2.0 + i as f32 * 0.25)).to_bits();
    }
    // Larger than any of them, but wholly behind the camera: their range
    // ends before the near plane, so nothing they shadow is on screen.
    for row in rows.iter_mut().skip(300) {
        *row = light(0., 4.0, 2);
        row[2] = 6f32.to_bits();
    }
    let table = gpu.run(&rows, &ResidencyTable::default());
    let mut residents: Vec<_> = table.residents.iter().filter(|r| r.owner > 0).collect();
    assert_eq!(residents.len(), 64, "the budget is used in full");
    residents.sort_by_key(|r| r.owner);
    let owners: Vec<u32> = residents.iter().map(|r| r.owner).collect();
    assert_eq!(
        owners,
        (1..=64).collect::<Vec<u32>>(),
        "the 64 nearest lights win"
    );
    for pair in residents.windows(2) {
        assert!(
            pair[0].resolution >= pair[1].resolution,
            "a farther light never gets more resolution: {:?} then {:?}",
            (pair[0].owner, pair[0].resolution),
            (pair[1].owner, pair[1].resolution),
        );
    }
    assert!(
        residents[0].resolution > residents[63].resolution,
        "resolution follows screen coverage"
    );
    no_overlap(&table, 2048);
}

/// A crowded scene facing the camera: thousands of point lights competing
/// for 256 residents and a full atlas (`crowded_lights`).
fn crowded_lights(gpu: &mut Gpu, rows: u32) -> Vec<[u32; ROW_WORDS]> {
    let view =
        glam::camera::rh::view::look_at_mat4(glam::Vec3::ZERO, glam::Vec3::NEG_Z, glam::Vec3::Y);
    let projection = helio_core::depth::perspective(70f32.to_radians(), 16.0 / 9.0, 0.1);
    let view_proj = projection * view;
    gpu.params.view_proj = view_proj.to_cols_array();
    gpu.params.inv_view_proj = view_proj.inverse().to_cols_array();
    let mut lights = vec![[0u32; ROW_WORDS]; rows as usize];
    for (i, row) in lights.iter_mut().enumerate() {
        let (a, b) = ((i % 64) as f32, (i / 64) as f32);
        *row = light(0., 6.0 + (i % 7) as f32, 1);
        row[0] = ((a - 32.0) * 1.5).to_bits();
        row[1] = ((b % 8.0) * 2.0 - 6.0).to_bits();
        row[2] = (-6.0 - b * 0.9).to_bits();
    }
    lights
}

/// Under that pressure the solve stays tile-correct, solve after solve: it
/// runs every few frames while the camera turns.
#[test]
fn gpu_residency_solve_holds_under_pressure() {
    const ROWS: u32 = 4096;
    let mut gpu = Gpu::new(ROWS, 256);
    let rows = crowded_lights(&mut gpu, ROWS);
    let mut table = gpu.run(&rows, &ResidencyTable::default());
    for _ in 0..20 {
        table = gpu.run(&rows, &table);
        assert!(table.residents.iter().filter(|r| r.owner > 0).count() >= 200);
        no_overlap(&table, 2048);
    }
}

/// And cheap: under 2 ms of GPU time (timestamps around its dispatches, the
/// fastest of 20; 0.55 ms on an RTX 3060). A timing, so run on its own on a
/// quiet GPU (`--include-ignored`): other contexts on a shared GPU stretch
/// even GPU timestamps by tens of milliseconds.
#[test]
#[ignore = "timing: run alone on a quiet GPU"]
fn gpu_residency_solve_is_cheap_under_pressure() {
    const ROWS: u32 = 4096;
    let mut gpu = Gpu::new(ROWS, 256);
    let timestamps =
        wgpu::Features::TIMESTAMP_QUERY | wgpu::Features::TIMESTAMP_QUERY_INSIDE_ENCODERS;
    if !gpu.device.features().contains(timestamps) {
        return;
    }
    let rows = crowded_lights(&mut gpu, ROWS);
    let mut table = gpu.run(&rows, &ResidencyTable::default());
    let query = gpu.device.create_query_set(&wgpu::QuerySetDescriptor {
        label: Some("residency solve"),
        ty: wgpu::QueryType::Timestamp,
        count: 2,
    });
    let resolve = buffer(
        &gpu.device,
        "solve times",
        16,
        wgpu::BufferUsages::QUERY_RESOLVE | wgpu::BufferUsages::COPY_SRC,
    );
    let mut fastest = f64::INFINITY;
    for _ in 0..20 {
        table = gpu.run_timed(&rows, &table, Some(&query));
        let mut e = gpu.device.create_command_encoder(&Default::default());
        e.resolve_query_set(&query, 0..2, &resolve, 0);
        gpu.queue.submit([e.finish()]);
        let t: [u64; 2] = bytemuck::pod_read_unaligned(&gpu.read(&resolve));
        fastest = fastest.min(
            t[1].saturating_sub(t[0]) as f64 * f64::from(gpu.queue.get_timestamp_period()) / 1e6,
        );
    }
    eprintln!("residency solve: {fastest:.3} ms on the GPU");
    assert!(
        fastest < 2.0,
        "residency solve took {fastest:.3} ms on the GPU"
    );
}

/// A light that turns out of view keeps its map while the pool has room, so
/// turning back does not re-render it and fade it in again.
#[test]
fn gpu_residency_keeps_lights_that_leave_the_view() {
    let mut gpu = Gpu::new(8, 16);
    let projection = helio_core::depth::perspective(60f32.to_radians(), 1.0, 0.1);
    let look = |dir: glam::Vec3| {
        let vp =
            projection * glam::camera::rh::view::look_at_mat4(glam::Vec3::ZERO, dir, glam::Vec3::Y);
        (vp.to_cols_array(), vp.inverse().to_cols_array())
    };
    let (vp, inv) = look(glam::Vec3::NEG_Z);
    gpu.params.view_proj = vp;
    gpu.params.inv_view_proj = inv;
    let mut rows = vec![[0u32; ROW_WORDS]; 8];
    rows[0] = light(0., 3.0, 2);
    rows[0][1] = 0f32.to_bits();
    rows[0][2] = (-8f32).to_bits();
    let table = gpu.run(&rows, &ResidencyTable::default());
    let slot = table
        .residents
        .iter()
        .position(|r| r.owner == 1)
        .expect("visible light is resident");
    // The light is now committed; the camera turns around.
    rows[0][12] = slot as u32 * 6;
    rows[0][15] = 1 | 4 | 8;
    let (vp, inv) = look(glam::Vec3::Z);
    gpu.params.view_proj = vp;
    gpu.params.inv_view_proj = inv;
    let after = gpu.run(&rows, &table);
    assert!(
        after
            .residents
            .iter()
            .any(|r| r.owner == 1 && r.tiles.iter().any(|t| t.size > 0)),
        "a light behind the camera keeps its tiles while capacity is free"
    );
}

/// A sun that rays shadow and nobody samples takes no map faces; a second sun
/// in another direction, and a local light, keep theirs. Asking again gives
/// the faces back.
#[test]
fn gpu_a_traced_sun_nobody_samples_takes_no_faces() {
    let mut gpu = Gpu::new(64, 8);
    // Tiles small enough that every light fits the test atlas.
    gpu.params.tuning[1] = 512.;
    let primary = buffer(
        &gpu.device,
        "primary sun",
        16,
        wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
    );
    gpu.queue
        .write_buffer(&primary, 0, bytemuck::cast_slice(&[0f32, 1., 0., 1.]));
    gpu.pass.bound_sun = primary;
    gpu.pass.caster_bind_group = gpu.pass.allocation_bindings(&gpu.device);

    let mut rows = vec![[0u32; ROW_WORDS]; 64];
    rows[0] = light(0., 1., 0); // down: toward the light is up, the traced sun
    rows[1] = light(0., 1., 0);
    rows[1][4] = 1f32.to_bits(); // another direction
    rows[2] = light(0., 0.5, 2); // a spot
    let owners = |table: &ResidencyTable| {
        let mut owners: Vec<u32> = table
            .residents
            .iter()
            .filter(|r| r.owner != 0 && r.tiles.iter().any(|t| t.size > 0))
            .map(|r| r.owner - 1)
            .collect();
        owners.sort_unstable();
        owners
    };

    let drawn = gpu.run(&rows, &ResidencyTable::default());
    assert_eq!(owners(&drawn), [0, 1, 2]);
    gpu.params.tuning[3] = 1.;
    let skipped = gpu.run(&rows, &ResidencyTable::default());
    assert_eq!(owners(&skipped), [1, 2]);
    gpu.params.tuning[3] = 0.;
    assert_eq!(owners(&gpu.run(&rows, &skipped)), [0, 1, 2]);
}

/// Calls `with` with the context of a frame that has a sun, whose graph collected
/// `demands` (`None`: a host that collects none).
fn frame<R>(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    demands: Option<&helio_core::FrameDemands>,
    with: impl FnOnce(&PrepareContext) -> R,
) -> R {
    let usage = wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST;
    let sun = buffer(device, "sun", 16, usage);
    let mut scene_buffers = helio_core::SceneBufferProjection::empty();
    scene_buffers.insert(
        helio_core::BufferKey::of(helio_light_api::DIRECTIONAL_LIGHTS),
        helio_core::BufferHandle {
            buffer: sun,
            epoch: 1,
            row_bytes: 16,
            content_generation: 1,
        },
    );
    let mut registry = helio_core::ResourceRegistry::empty();
    if let Some(demands) = demands {
        registry.write(
            helio_core::ResourceKey::new(helio_core::FRAME_DEMANDS),
            demands,
            "graph",
        );
    }
    let camera_data: helio_core::GpuCameraUniforms = bytemuck::Zeroable::zeroed();
    let camera = buffer(device, "camera", 16, usage);
    with(&PrepareContext {
        device,
        queue,
        frame_num: 0,
        camera: &camera,
        camera_data: &camera_data,
        camera_generation: 0,
        scene_buffers: &scene_buffers,
        registry: &registry,
        resize: false,
        width: 64,
        height: 64,
        delta_time: 0.0,
        time: 0.0,
        time_delta: 0.0,
        world_origin: glam::DVec3::ZERO,
        owns_device: true,
        uploads: None,
    })
}

/// The sun's maps are skipped only on positive evidence: the direct pass has the sun, and the
/// frame's demands were collected and do not name its maps. With them the cascades, so
/// the nearest pyramid that places them, are not asked for.
#[test]
fn gpu_the_suns_maps_follow_the_frames_demands_only_with_the_direct_pass() {
    let Gpu {
        device,
        queue,
        mut pass,
        ..
    } = Gpu::new(64, 8);
    let nobody = helio_core::FrameDemands::default();
    let mut other = helio_core::FrameDemands::default();
    other.demand(helio_light_api::SHADOW_ATLAS);
    let mut fog = helio_core::FrameDemands::default();
    fog.demand(helio_light_api::SUN_SHADOW_MAPS);
    for (built, demands, drawn, why) in [
        (
            false,
            Some(&nobody),
            true,
            "no direct pass: maps shadow the sun",
        ),
        (
            true,
            Some(&nobody),
            false,
            "its visibility does, and nobody samples the maps",
        ),
        (
            true,
            Some(&other),
            false,
            "another resource is not a demand for them",
        ),
        (true, Some(&fog), true, "a consumer asks for them"),
        (true, Some(&nobody), false, "it stopped asking"),
        (true, None, true, "no demands were collected"),
        (false, Some(&nobody), true, "no direct pass again"),
    ] {
        pass.direct = DirectBuilt::default();
        if built {
            pass.direct.set(helio_light_api::DirectQuality::Resampled);
        }
        let asked = frame(&device, &queue, demands, |ctx| {
            pass.prepare(ctx).unwrap();
            let mut asked = helio_core::FrameDemands::default();
            pass.declare_frame_demands(ctx, &mut asked);
            asked
        });
        assert_eq!(!pass.sun_skipped, drawn, "{why}");
        let pyramid = asked.contains(helio_frame_api::depth::HIZ_NEAREST);
        assert_eq!(pyramid, drawn, "the cascades' pyramid: {why}");
    }
}

/// The atlas's transmittance layer is drawn from the sun's maps while something
/// transmissive casts, and only then keeps them.
#[test]
fn gpu_the_atlas_asks_for_the_suns_maps_only_for_transmissive_casters() {
    let Gpu { device, queue, .. } = Gpu::new(64, 8);
    let dirty = helio_light_api::ShadowDirtyBuffers::new(&device);
    let (mut atlas, _retire) =
        ShadowAtlasPass::new_pair(&device, 256, dirty, Default::default(), false);
    for transmissive in [false, true, false] {
        atlas.has_transmissive = transmissive;
        let mut asked = helio_core::FrameDemands::default();
        frame(&device, &queue, None, |ctx| {
            atlas.declare_frame_demands(ctx, &mut asked)
        });
        assert_eq!(
            asked.contains(helio_light_api::SUN_SHADOW_MAPS),
            transmissive
        );
    }
}

/// The farthest and the nearest depth pyramids of a reversed-Z depth image.
fn view_pyramids(gpu: &Gpu, size: [u32; 2], depths: &[f32]) -> [wgpu::Texture; 2] {
    [f32::min as fn(f32, f32) -> f32, f32::max].map(|reduce| {
        let levels = size[0].max(size[1]).ilog2() + 1;
        let (mut texels, mut level, mut of) = (depths.to_vec(), depths.to_vec(), size);
        for _ in 1..levels {
            let next = of.map(|n| (n / 2).max(1));
            let mut reduced = vec![None; (next[0] * next[1]) as usize];
            for (i, &depth) in level.iter().enumerate() {
                let (x, y) = (i as u32 % of[0], i as u32 / of[0]);
                let to = (y / 2).min(next[1] - 1) * next[0] + (x / 2).min(next[0] - 1);
                let cell: &mut Option<f32> = &mut reduced[to as usize];
                *cell = Some(cell.map_or(depth, |held| reduce(held, depth)));
            }
            level = reduced.into_iter().map(Option::unwrap).collect();
            texels.extend(&level);
            of = next;
        }
        wgpu::util::DeviceExt::create_texture_with_data(
            &gpu.device,
            &gpu.queue,
            &wgpu::TextureDescriptor {
                label: Some("test HiZ"),
                size: wgpu::Extent3d {
                    width: size[0],
                    height: size[1],
                    depth_or_array_layers: 1,
                },
                mip_level_count: levels,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::R32Float,
                usage: wgpu::TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
                texture_binding_view_dimension: None,
            },
            wgpu::util::TextureDataOrder::LayerMajor,
            bytemuck::cast_slice(&texels),
        )
    })
}

/// Runs the depth range reduction and the cascade matrices for one sun over a
/// view's reversed-Z `depths` of `size`. The splits and the four cascade
/// matrices.
fn sun_cascades(
    gpu: &Gpu,
    camera: helio_core::GpuCameraUniforms,
    (size, depths): ([u32; 2], &[f32]),
    sun_travel: glam::Vec3,
    media_reach: f32,
) -> ([f32; 4], [glam::Mat4; 4]) {
    let sun = helio_light_api::GpuLight {
        direction_outer: sun_travel.extend(0.0).to_array(),
        color_intensity: [1.0, 1.0, 1.0, 100_000.0],
        shadow_index: 0,
        light_type: helio_light_api::LightType::Directional as u32,
        ..Default::default()
    };
    gpu.queue
        .write_buffer(&gpu.lights, 0, bytemuck::bytes_of(&sun));
    gpu.queue
        .write_buffer(&gpu.pass.camera_buf, 0, bytemuck::cast_slice(&[camera; 2]));
    gpu.queue.write_buffer(
        &gpu.pass.uniform_buf,
        0,
        bytemuck::bytes_of(&ShadowMatrixUniforms {
            light_count: 1,
            shadow_atlas_size: 2048,
            split_hold: 0,
            media_reach,
        }),
    );
    let pyramids = view_pyramids(gpu, size, depths);
    let [far, near] = pyramids
        .each_ref()
        .map(|t| t.create_view(&Default::default()));
    let entry = |binding, resource| wgpu::BindGroupEntry { binding, resource };
    let bounds = gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("test depth bounds"),
        layout: &gpu.pass.depth_bounds_layout,
        entries: &[
            entry(0, wgpu::BindingResource::TextureView(&far)),
            entry(1, wgpu::BindingResource::TextureView(&near)),
            entry(2, gpu.pass.camera_buf.as_entire_binding()),
            entry(3, gpu.pass.depth_bounds_buf.as_entire_binding()),
            entry(4, gpu.pass.uniform_buf.as_entire_binding()),
            entry(5, gpu.pass.view_range_buf.as_entire_binding()),
        ],
    });
    let mut e = gpu.device.create_command_encoder(&Default::default());
    {
        let mut pass = e.begin_compute_pass(&Default::default());
        pass.set_bind_group(0, &bounds, &[]);
        let [measure, split] = &gpu.pass.depth_bounds_pipelines;
        pass.set_pipeline(measure);
        let [x, y] = view_range_groups(Some(&pyramids[0]));
        pass.dispatch_workgroups(x, y, 1);
        pass.set_pipeline(split);
        pass.dispatch_workgroups(1, 1, 1);
    }
    {
        let mut pass = e.begin_compute_pass(&Default::default());
        pass.set_pipeline(&gpu.pass.pipeline);
        pass.set_bind_group(0, &gpu.pass.bind_group, &[]);
        pass.dispatch_workgroups(1, 1, 1);
    }
    gpu.queue.submit([e.finish()]);
    let faces: Vec<GpuShadowMatrix> =
        bytemuck::pod_collect_to_vec(&gpu.read(&gpu.pass.desired_matrices));
    // Slot 4's first column holds the splits.
    let splits = faces[4].light_view_proj[..4].try_into().unwrap();
    let cascades = std::array::from_fn(|i| glam::Mat4::from_cols_array(&faces[i].light_view_proj));
    (splits, cascades)
}

/// A wide, level view over flat ground: the horizon's texels share their
/// pyramid cells with the sky, and the view's corners are farther from the eye
/// than they are deep. Every surface the view shows lies inside the last split,
/// by its distance from the eye, which is what picks a cascade.
#[test]
fn gpu_the_cascades_reach_the_horizon_and_the_corners_of_the_view() {
    let gpu = Gpu::new(1, 1);
    let eye = glam::Vec3::new(0.0, 1.8, 0.0);
    let (fov_y, near) = (70f32.to_radians(), 0.1);
    // Odd halves on the way down: the last cells hold what is left over.
    let size = [350u32, 150];
    let aspect = size[0] as f32 / size[1] as f32;
    let view = glam::camera::rh::view::look_to_mat4(eye, glam::Vec3::NEG_Z, glam::Vec3::Y);
    let proj = helio_core::depth::perspective(fov_y, aspect, near);
    let camera = helio_core::GpuCameraUniforms::new(
        view,
        proj,
        eye,
        near,
        10_000.0,
        0,
        [0.0; 2],
        proj * view,
    );
    let tan_y = (fov_y * 0.5).tan();
    let mut farthest = 0.0f32;
    let depths: Vec<f32> = (0..size[0] * size[1])
        .map(|i| {
            let (x, y) = (i % size[0], i / size[0]);
            let across = ((x as f32 + 0.5) / size[0] as f32 * 2.0 - 1.0) * tan_y * aspect;
            let down = ((y as f32 + 0.5) / size[1] as f32 * 2.0 - 1.0) * tan_y;
            if down <= 0.0 {
                return 0.0;
            }
            let depth = eye.y / down;
            farthest = farthest.max(depth * glam::Vec3::new(across, down, 1.0).length());
            near / depth
        })
        .collect();
    let sun = glam::Vec3::new(0.3, -0.8, 0.2).normalize();
    let (splits, _) = sun_cascades(&gpu, camera, (size, &depths), sun, 0.0);
    // Past the farthest surface by the reduction's margin (1.1) and its
    // lattice (an eighth), no more: the maps' texels are for what is seen.
    assert!(
        (farthest..farthest * 1.1 * 1.125).contains(&splits[3]),
        "the last split of {splits:?}, the farthest surface at {farthest} m"
    );
}

/// Pulsar-Native#2380's camera, looking up at a canopy with sky behind it: a
/// medium marches the sky rays far past the farthest leaf, and every sample
/// must still fall inside the cascade it is looked up in. Outside reads as
/// lit, which drew a straight-edged white wedge in the ray fog.
#[test]
fn gpu_media_reach_keeps_sky_rays_inside_the_sun_cascades() {
    let gpu = Gpu::new(1, 1);
    let eye = glam::Vec3::new(-12.0, 1.75, -42.0);
    let (yaw, pitch) = (-0.61f32, 0.96f32);
    let forward = glam::Vec3::new(
        yaw.sin() * pitch.cos(),
        pitch.sin(),
        -yaw.cos() * pitch.cos(),
    );
    let (fov_y, aspect, near) = (std::f32::consts::FRAC_PI_4, 16.0 / 9.0, 0.1);
    let view = glam::camera::rh::view::look_to_mat4(eye, forward, glam::Vec3::Y);
    let proj = helio_core::depth::perspective(fov_y, aspect, near);
    let camera = helio_core::GpuCameraUniforms::new(
        view,
        proj,
        eye,
        near,
        10_000.0,
        0,
        [0.0; 2],
        proj * view,
    );
    let right = forward.cross(glam::Vec3::Y).normalize();
    let up = right.cross(forward);
    let tan_y = (fov_y * 0.5).tan();
    const REACH: f32 = 120.0;

    // Sky samples that the cascade they are looked up in does not hold.
    let outside = |splits: [f32; 4], cascades: &[glam::Mat4; 4]| {
        let mut count = 0;
        for x in [-1.0f32, -0.5, 0.0, 0.5, 1.0] {
            for y in [-1.0f32, -0.5, 0.0, 0.5, 1.0] {
                let dir = (forward + right * (x * tan_y * aspect) + up * (y * tan_y)).normalize();
                for step in 1..=240 {
                    let t = step as f32 * REACH / 240.0;
                    // `shadow_csm_select`'s primary cascade.
                    let cascade = splits[..3].iter().position(|&s| t < s * 1.05).unwrap_or(3);
                    let clip = cascades[cascade] * (eye + dir * t).extend(1.0);
                    let inside = clip.x.abs() <= clip.w
                        && clip.y.abs() <= clip.w
                        && clip.z >= 0.0
                        && clip.z <= clip.w;
                    count += u32::from(!inside);
                }
            }
        }
        count
    };

    // Leaves from 6 to 40 m with sky between them.
    let depths: Vec<f32> = (0..16 * 9)
        .map(|i| match i % 4 {
            0 => near / 6.0,
            2 => near / 40.0,
            _ => 0.0,
        })
        .collect();
    let leaves = ([16, 9], depths.as_slice());
    let (elevation, mut bare_total) = (38f32.to_radians(), 0);
    for azimuth in [35f32, 215.0, 270.0] {
        let azimuth = azimuth.to_radians();
        let toward_sun = glam::Vec3::new(
            azimuth.sin() * elevation.cos(),
            elevation.sin(),
            -azimuth.cos() * elevation.cos(),
        );
        let (bare, bare_cascades) = sun_cascades(&gpu, camera, leaves, -toward_sun, 0.0);
        let (covered, cascades) = sun_cascades(&gpu, camera, leaves, -toward_sun, REACH);
        assert!(
            bare[3] < REACH,
            "the surfaces end before the medium: {bare:?}"
        );
        bare_total += outside(bare, &bare_cascades);
        assert!(covered[3] >= REACH, "{covered:?}");
        // The surfaces' nearer cascades are what they were.
        assert_eq!(covered[..3], bare[..3]);
        assert_eq!(outside(covered, &cascades), 0, "sun azimuth {azimuth} rad");
    }
    assert!(bare_total > 0, "the camera no longer leaves the cascades");
}

/// A receiver behind glass is filtered by the surface tint of layer 0 and, when
/// the atlas has the optical depth layer, by `exp(-|optical depth|)` of the
/// volume (the sign only says which way the faces were wound). A receiver in
/// front of the glass is not, and a one layer atlas reads exactly as it did.
#[test]
fn gpu_the_glass_tint_absorbs_by_the_optical_depth_layer() {
    let Gpu { device, queue, .. } = Gpu::new(64, 8);
    let source = helio_core::shader::resolve_with(
        "//!use shadow_atlas
@group(0) @binding(0) var<storage, read> shadow_matrices: array<LightMatrix>;
@group(0) @binding(1) var one: texture_2d_array<f32>;
@group(0) @binding(2) var two: texture_2d_array<f32>;
@group(0) @binding(3) var<storage, read_write> out: array<vec4f>;
@compute @workgroup_size(1)
fn main() {
    out[0] = vec4f(budget_glass_tint(one, vec2f(0.5), 0, 0.2), 0.0);
    out[1] = vec4f(budget_glass_tint(two, vec2f(0.5), 0, 0.2), 0.0);
    out[2] = vec4f(budget_glass_tint(two, vec2f(0.5), 0, 0.9), 0.0);
}
",
        &[helio_light_api::SHADOW_ATLAS_SNIPPET],
    );
    let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("glass tint"),
        source: wgpu::ShaderSource::Wgsl(source.into()),
    });
    let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some("glass tint"),
        layout: None,
        module: &module,
        entry_point: Some("main"),
        compilation_options: Default::default(),
        cache: None,
    });
    // One unbudgeted face (all zero: layer 0, whole atlas, full strength).
    let matrices = buffer(&device, "matrices", 96, wgpu::BufferUsages::STORAGE);
    // Every texel: a surface that blocks half the red, its nearest pane at
    // `1 - depth` 0.5; then the optical depth -1, 0, 2.
    let half = |v: f32| -> u16 {
        match v {
            v if v == 0.0 => 0,
            0.5 => 0x3800,
            -1.0 => 0xbc00,
            2.0 => 0x4000,
            _ => unreachable!("half float of {v}"),
        }
    };
    let atlas = |layers: u32| {
        let texels: Vec<u16> = (0..layers)
            .flat_map(|layer| {
                let texel = if layer == 0 {
                    [0.5, 0.0, 0.0, 0.5]
                } else {
                    [-1.0, 0.0, 2.0, 0.0]
                };
                std::iter::repeat_n(texel.map(half), 16).flatten()
            })
            .collect();
        wgpu::util::DeviceExt::create_texture_with_data(
            &device,
            &queue,
            &wgpu::TextureDescriptor {
                label: Some("transmittance"),
                size: wgpu::Extent3d {
                    width: 4,
                    height: 4,
                    depth_or_array_layers: layers,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: helio_light_api::SHADOW_TRANSMITTANCE_FORMAT,
                usage: wgpu::TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
                texture_binding_view_dimension: None,
            },
            wgpu::util::TextureDataOrder::LayerMajor,
            bytemuck::cast_slice(&texels),
        )
        .create_view(&wgpu::TextureViewDescriptor {
            dimension: Some(wgpu::TextureViewDimension::D2Array),
            ..Default::default()
        })
    };
    let (one, two) = (atlas(1), atlas(2));
    let out = buffer(
        &device,
        "out",
        48,
        wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
    );
    let staging = buffer(
        &device,
        "staging",
        48,
        wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
    );
    let entry = |binding, resource| wgpu::BindGroupEntry { binding, resource };
    let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("glass tint"),
        layout: &pipeline.get_bind_group_layout(0),
        entries: &[
            entry(0, matrices.as_entire_binding()),
            entry(1, wgpu::BindingResource::TextureView(&one)),
            entry(2, wgpu::BindingResource::TextureView(&two)),
            entry(3, out.as_entire_binding()),
        ],
    });
    let mut encoder = device.create_command_encoder(&Default::default());
    {
        let mut pass = encoder.begin_compute_pass(&Default::default());
        pass.set_pipeline(&pipeline);
        pass.set_bind_group(0, &group, &[]);
        pass.dispatch_workgroups(1, 1, 1);
    }
    encoder.copy_buffer_to_buffer(&out, 0, &staging, 0, 48);
    queue.submit([encoder.finish()]);
    staging.slice(..).map_async(wgpu::MapMode::Read, |_| {});
    device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
    let bytes = staging.slice(..).get_mapped_range().unwrap();
    let tint: &[f32] = bytemuck::cast_slice(&bytes);
    let near = |at: usize, want: [f32; 3]| {
        for c in 0..3 {
            let got = tint[at * 4 + c];
            assert!(
                (got - want[c]).abs() < 1e-3,
                "tint {at}: {got} for {}",
                want[c]
            );
        }
    };
    near(0, [0.5, 1.0, 1.0]);
    near(1, [0.5 * (-1.0f32).exp(), 1.0, (-2.0f32).exp()]);
    near(2, [1.0, 1.0, 1.0]);
}
