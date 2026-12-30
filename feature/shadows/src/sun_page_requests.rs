//! The sun's occlusion pages the G-buffer reads, found from the depth buffer
//! (`shaders/sun_page_requests.wgsl`): the request step of a virtual shadow
//! map of the sun. It is a pass of the page manager's frame, not a node:
//! the manager that holds the clipmap's epochs and physical pages
//! (`helio_light_api::sun_occlusion`: today the voxel terrain's) records it
//! on the frame's G-buffer, reads the bitmap back a frame or two later and
//! renders the pages missing.
//!
//! Requests are by footprint: each pixel asks for the level whose texel is
//! about its own width on the surface, so the pages that become resident are
//! the ones visible pixels sample, a near surface at texel-per-pixel
//! precision and a far one coarse. Nothing scales with the scene, only with
//! the pixels (a quarter of them a frame) and the bitmap
//! ([`helio_light_api::SUN_OCCLUSION_REQUEST_BYTES`]).

use bytemuck::{Pod, Zeroable};

/// `RequestParams` (sun_page_requests.wgsl).
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub struct SunPageRequestParams {
    pub size: [u32; 2],
    /// The pixel of each 2x2 block asked for this frame: x bit 0, y bit 1.
    pub turn: u32,
    /// Metres a pixel spans per metre of distance.
    pub pixel_scale: f32,
}

/// The inputs of one dispatch.
pub struct SunPageInputs<'a> {
    pub params: &'a wgpu::Buffer,
    /// The frame's cameras (`array<Camera, 2>`).
    pub camera: &'a wgpu::Buffer,
    pub depth: &'a wgpu::TextureView,
    pub normal: &'a wgpu::TextureView,
    /// The clipmap as its manager publishes it (`SUN_OCCLUSION_FRAME`,
    /// `SUN_OCCLUSION_MAPS`, `SUN_OCCLUSION_PAGES`).
    pub frame: &'a wgpu::Buffer,
    pub maps: &'a wgpu::TextureView,
    pub pages: &'a wgpu::Buffer,
    /// The request bitmap (`SUN_OCCLUSION_REQUEST_BYTES`, cleared by the
    /// manager when it has read it back).
    pub requests: &'a wgpu::Buffer,
}

fn buffer_entry(binding: u32, b: &wgpu::Buffer) -> wgpu::BindGroupEntry<'_> {
    wgpu::BindGroupEntry {
        binding,
        resource: b.as_entire_binding(),
    }
}

fn view_entry(binding: u32, v: &wgpu::TextureView) -> wgpu::BindGroupEntry<'_> {
    wgpu::BindGroupEntry {
        binding,
        resource: wgpu::BindingResource::TextureView(v),
    }
}

/// The request kernel and its layouts.
pub struct SunPageRequests {
    pipeline: wgpu::ComputePipeline,
    layouts: [wgpu::BindGroupLayout; 2],
}

fn entry(binding: u32, ty: wgpu::BindingType) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty,
        count: None,
    }
}

fn buffer(ty: wgpu::BufferBindingType) -> wgpu::BindingType {
    wgpu::BindingType::Buffer {
        ty,
        has_dynamic_offset: false,
        min_binding_size: None,
    }
}

fn texture(sample_type: wgpu::TextureSampleType) -> wgpu::BindingType {
    wgpu::BindingType::Texture {
        sample_type,
        view_dimension: wgpu::TextureViewDimension::D2,
        multisampled: false,
    }
}

impl SunPageRequests {
    pub fn new(device: &wgpu::Device) -> Self {
        use wgpu::BufferBindingType::{Storage, Uniform};
        let layout = |label, entries: &[wgpu::BindGroupLayoutEntry]| {
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some(label),
                entries,
            })
        };
        let layouts = [
            layout(
                "Sun page requests: view",
                &[
                    entry(0, buffer(Uniform)),
                    entry(1, buffer(Storage { read_only: true })),
                    entry(2, texture(wgpu::TextureSampleType::Depth)),
                    entry(3, texture(wgpu::TextureSampleType::Uint)),
                ],
            ),
            layout(
                "Sun page requests: clipmap",
                &[
                    entry(0, buffer(Uniform)),
                    entry(
                        1,
                        texture(wgpu::TextureSampleType::Float { filterable: false }),
                    ),
                    entry(2, buffer(Storage { read_only: true })),
                    entry(3, buffer(Storage { read_only: false })),
                ],
            ),
        ];
        let module = helio_core::shader::module_with(
            device,
            "Sun page requests",
            helio_core::include_wgsl!("../shaders/sun_page_requests.wgsl"),
            &[
                helio_light_api::SUN_OCCLUSION_SNIPPET,
                helio_light_api::SUN_OCCLUSION_REQUESTS_SNIPPET,
            ],
        );
        let pipeline = helio_core::shader::create_compute_pipeline(
            device,
            wgpu::ComputePipelineDescriptor {
                label: Some("Sun page requests"),
                layout: Some(
                    &device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                        label: Some("Sun page requests"),
                        bind_group_layouts: &[Some(&layouts[0]), Some(&layouts[1])],
                        immediate_size: 0,
                    }),
                ),
                module: &module,
                entry_point: Some("cs_sun_page_requests"),
                compilation_options: Default::default(),
                cache: None,
            },
        );
        Self { pipeline, layouts }
    }

    /// Records the kernel over `size` pixels into `pass`.
    pub fn record(
        &self,
        device: &wgpu::Device,
        pass: &mut wgpu::ComputePass<'_>,
        inputs: &SunPageInputs<'_>,
        size: [u32; 2],
    ) {
        let bind = |layout: &wgpu::BindGroupLayout, entries: &[wgpu::BindGroupEntry<'_>]| {
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("Sun page requests"),
                layout,
                entries,
            })
        };
        let view_group = bind(
            &self.layouts[0],
            &[
                buffer_entry(0, inputs.params),
                buffer_entry(1, inputs.camera),
                view_entry(2, inputs.depth),
                view_entry(3, inputs.normal),
            ],
        );
        let clipmap = bind(
            &self.layouts[1],
            &[
                buffer_entry(0, inputs.frame),
                view_entry(1, inputs.maps),
                buffer_entry(2, inputs.pages),
                buffer_entry(3, inputs.requests),
            ],
        );
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, &view_group, &[]);
        pass.set_bind_group(1, &clipmap, &[]);
        pass.dispatch_workgroups(size[0].div_ceil(8), size[1].div_ceil(8), 1);
    }
}
