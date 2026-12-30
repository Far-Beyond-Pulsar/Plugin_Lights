//! What a filler that draws its casters needs to fill the sun's pages
//! ([`crate::SunLayer::Meshes`]); terrain traces its pages and needs none of
//! it. A [`SunDraw`] becomes one orthographic view of its window
//! ([`SunPageDraw::new`]), drawn into a depth map [`SUN_DRAW_SIDE`] square
//! with the depth test a shadow map uses, and [`SunPageResolve`] copies the
//! window's pages from it to where they are in the filler's atlas.

use crate::sun_pages::{EpochGrid, VIEW_PAGES};
use crate::{SunDraw, SunLayer, SUN_OCCLUSION_ATLAS_PAGES, SUN_OCCLUSION_PAGE};
use bytemuck::{Pod, Zeroable};
use glam::DVec3;

/// Texels along the side of a window's depth map.
pub const SUN_DRAW_SIDE: u32 = VIEW_PAGES as u32 * SUN_OCCLUSION_PAGE;

/// The least depth (m) a view spans, so that a window whose casters are flat
/// across the sun still has a near and a far plane.
const LEAST_SPAN: f64 = 1.0e-3;

/// A page to resolve: where it is in the drawn view (pages right and down of
/// the window's corner) and its physical page.
#[repr(C)]
#[derive(Clone, Copy, PartialEq, Eq, Debug, Pod, Zeroable)]
pub struct SunDrawPage {
    pub at: [u32; 2],
    pub physical: u32,
    pub pad: u32,
}

/// One draw of a window for a filler that draws.
pub struct SunPageDraw {
    /// Column-major, from positions relative to `origin` to the view's clip
    /// space: x right, y up, depth 0 on the draw's near plane and 1 on its
    /// far one.
    pub view_proj: [f32; 16],
    /// The metres from depth 0 to depth 1.
    pub depth_span: f32,
    /// The pages of the view this draw fills; the rest of it is not kept.
    pub pages: Vec<SunDrawPage>,
}

impl SunPageDraw {
    /// `draw`'s view in `epoch`, whose level's texels are `texel` m wide, for
    /// casters given relative to `origin` (world). None where it has no page
    /// for the mesh casters.
    pub fn new(epoch: &EpochGrid, texel: f64, draw: &SunDraw, origin: DVec3) -> Option<Self> {
        let corner = draw.window.origin;
        let pages: Vec<SunDrawPage> = draw
            .window
            .pages_for(SunLayer::Meshes)
            .filter_map(|(key, physical)| {
                let at = [0, 1].map(|k| u32::try_from(key.page[k] - corner[k]).ok());
                Some(SunDrawPage {
                    at: [at[0]?, at[1]?],
                    physical: u32::from(physical),
                    pad: 0,
                })
            })
            .collect();
        if pages.is_empty() {
            return None;
        }
        let page_m = f64::from(SUN_OCCLUSION_PAGE) * texel;
        let side = f64::from(SUN_DRAW_SIDE) * texel;
        let low = corner.map(|p| f64::from(p) * page_m);
        let span = (draw.near - draw.far).max(LEAST_SPAN);
        // The large world terms cancel in f64, before the matrix narrows.
        let across = epoch.across(origin);
        let x = [
            epoch.axes[0] * (2.0 / side),
            DVec3::splat((across[0] - low[0]) * 2.0 / side - 1.0),
        ];
        // Down is the map's rows, and clip y is up.
        let y = [
            epoch.axes[1] * (-2.0 / side),
            DVec3::splat(1.0 - (across[1] - low[1]) * 2.0 / side),
        ];
        let z = [
            epoch.sun * (-1.0 / span),
            DVec3::splat((draw.near - epoch.depth(origin)) / span),
        ];
        let mut view_proj = [0.0f32; 16];
        for column in 0..3 {
            view_proj[column * 4] = x[0][column] as f32;
            view_proj[column * 4 + 1] = y[0][column] as f32;
            view_proj[column * 4 + 2] = z[0][column] as f32;
        }
        view_proj[12] = x[1].x as f32;
        view_proj[13] = y[1].x as f32;
        view_proj[14] = z[1].x as f32;
        view_proj[15] = 1.0;
        Some(Self {
            view_proj,
            depth_span: span as f32,
            pages,
        })
    }
}

/// `Params` (sun_page_resolve.wgsl).
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct ResolveParams {
    depth_span: f32,
    atlas_pages: u32,
    pad: [u32; 2],
}

/// The kernel that copies a drawn view's pages into a layer's atlas.
pub struct SunPageResolve {
    pipeline: wgpu::ComputePipeline,
    layout: wgpu::BindGroupLayout,
}

impl SunPageResolve {
    pub fn new(device: &wgpu::Device) -> Self {
        let entry = |binding, ty| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty,
            count: None,
        };
        let buffer = |ty| wgpu::BindingType::Buffer {
            ty,
            has_dynamic_offset: false,
            min_binding_size: None,
        };
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("Sun page resolve"),
            entries: &[
                entry(0, buffer(wgpu::BufferBindingType::Uniform)),
                entry(
                    1,
                    buffer(wgpu::BufferBindingType::Storage { read_only: true }),
                ),
                entry(
                    2,
                    wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Depth,
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                ),
                entry(
                    3,
                    wgpu::BindingType::StorageTexture {
                        access: wgpu::StorageTextureAccess::WriteOnly,
                        format: crate::SUN_OCCLUSION_FORMAT,
                        view_dimension: wgpu::TextureViewDimension::D2,
                    },
                ),
            ],
        });
        let module = helio_core::shader::module_with(
            device,
            "Sun page resolve",
            helio_core::include_wgsl!("sun_page_resolve.wgsl"),
            &[],
        );
        let pipeline = helio_core::shader::create_compute_pipeline(
            device,
            wgpu::ComputePipelineDescriptor {
                label: Some("Sun page resolve"),
                layout: Some(
                    &device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                        label: Some("Sun page resolve"),
                        bind_group_layouts: &[Some(&layout)],
                        immediate_size: 0,
                    }),
                ),
                module: &module,
                entry_point: Some("cs_sun_page_resolve"),
                compilation_options: Default::default(),
                cache: None,
            },
        );
        Self { pipeline, layout }
    }

    /// Records the copy of `draw`'s pages from its depth map `drawn` into
    /// `layer`, an atlas of [`crate::SUN_OCCLUSION_FORMAT`] the size of the
    /// terrain's, with storage use.
    pub fn record(
        &self,
        device: &wgpu::Device,
        pass: &mut helio_core::ComputeCmds<'_>,
        draw: &SunPageDraw,
        drawn: &wgpu::TextureView,
        layer: &wgpu::TextureView,
    ) {
        use wgpu::util::DeviceExt;
        let buffer = |contents: &[u8], usage| {
            device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("Sun page resolve"),
                contents,
                usage,
            })
        };
        let params = buffer(
            bytemuck::bytes_of(&ResolveParams {
                depth_span: draw.depth_span,
                atlas_pages: SUN_OCCLUSION_ATLAS_PAGES,
                pad: [0; 2],
            }),
            wgpu::BufferUsages::UNIFORM,
        );
        let pages = buffer(
            bytemuck::cast_slice(&draw.pages),
            wgpu::BufferUsages::STORAGE,
        );
        let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("Sun page resolve"),
            layout: &self.layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: params.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: pages.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::TextureView(drawn),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: wgpu::BindingResource::TextureView(layer),
                },
            ],
        });
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, &group, &[]);
        let side = SUN_OCCLUSION_PAGE / 8;
        pass.dispatch_workgroups(side, side, draw.pages.len() as u32);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sun_pages::{planned_pages, texel, PageKey, Window};
    use crate::SunLayers;
    use glam::{Mat4, Vec3};

    /// A point of the world lands on the clip position of its texel and on
    /// the depth of its distance below the near plane, however far from the
    /// world's origin it is.
    #[test]
    fn the_view_is_the_pages_grid() {
        let sun = DVec3::new(0.3, 0.8, 0.4).normalize();
        for place in [DVec3::new(0.0, 2.0, 0.0), DVec3::new(6.4e6, 2.0, -3.1e6)] {
            let (epoch, frame, _) = planned_pages(0.1, sun, place, place, 1);
            let level = 2u8;
            let texel = texel(f64::from(frame.info[0]), usize::from(level));
            let page_m = f64::from(SUN_OCCLUSION_PAGE) * texel;
            let corner = [-8, 16];
            let key = PageKey {
                level,
                page: [corner[0] + 3, corner[1] + 5],
            };
            let near = epoch.depth(place) + 40.0;
            let draw = SunDraw {
                window: Window {
                    level,
                    origin: corner,
                    pages: vec![(key, 70)],
                    fill: vec![SunLayers::only(SunLayer::Meshes)],
                },
                near,
                far: near - 100.0,
            };
            let origin = place + DVec3::new(5.0, -1.0, 7.0);
            let made = SunPageDraw::new(&epoch, texel, &draw, origin).unwrap();
            assert_eq!(
                made.pages,
                [SunDrawPage {
                    at: [3, 5],
                    physical: 70,
                    pad: 0
                }]
            );
            // The middle of texel (10, 20) of that page, 25 m below the near
            // plane.
            let across = [
                f64::from(key.page[0]) * page_m + 10.5 * texel,
                f64::from(key.page[1]) * page_m + 20.5 * texel,
            ];
            let on_plane = epoch.point(across);
            let at = on_plane + epoch.sun * (near - 25.0 - epoch.depth(on_plane));
            let clip =
                Mat4::from_cols_array(&made.view_proj).transform_point3((at - origin).as_vec3());
            let map = Vec3::new(
                (clip.x + 1.0) * 0.5 * SUN_DRAW_SIDE as f32,
                (1.0 - clip.y) * 0.5 * SUN_DRAW_SIDE as f32,
                clip.z * made.depth_span,
            );
            let want = Vec3::new(3.0 * 64.0 + 10.5, 5.0 * 64.0 + 20.5, 25.0);
            assert!(map.abs_diff_eq(want, 0.05), "{map} for {want}");
        }
    }

    #[test]
    fn a_window_of_terrain_alone_has_no_view() {
        let sun = DVec3::Y;
        let eye = DVec3::new(0.0, 2.0, 0.0);
        let (epoch, _, _) = planned_pages(0.1, sun, eye, eye, 1);
        let draw = SunDraw {
            window: Window {
                level: 0,
                origin: [0, 0],
                pages: vec![(
                    PageKey {
                        level: 0,
                        page: [0, 0],
                    },
                    0,
                )],
                fill: vec![SunLayers::only(SunLayer::Terrain)],
            },
            near: 1.0,
            far: 0.0,
        };
        assert!(SunPageDraw::new(&epoch, 0.0625, &draw, eye).is_none());
    }
}
