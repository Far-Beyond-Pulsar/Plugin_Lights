//! The light list's row and the lights' WGSL contracts have the layouts and
//! numbers their Rust sides promise: every offset of `GpuLight` (Rust and
//! WGSL, naga's layout), the shapes' numbers, the closed form's table size,
//! and the shape snippets resolve and validate.

use helio_light_api::{GpuLight, LightShape, GPU_LIGHT_BYTES, LTC_SIZE};

const SNIPPETS: [helio_core::shader::ShaderSnippet; 9] = [
    helio_frame_api::rays::stream::SNIPPET,
    helio_frame_api::gbuffer::SURFACE_SNIPPET,
    helio_frame_api::gbuffer::BSDF_SNIPPET,
    helio_frame_api::lighting::sky::SKY_SNIPPET,
    helio_light_api::LIGHT_LIST_SNIPPET,
    helio_light_api::LIGHT_INCIDENCE_SNIPPET,
    helio_light_api::LIGHT_SHAPES_SNIPPET,
    helio_light_api::LIGHT_LTC_SNIPPET,
    helio_frame_api::sampling::HASH_SNIPPET,
];

/// A module that reads every function of the shape snippets.
const READER: &str = "//!use frame_surface
//!use frame_ray_stream
//!use frame_bsdf
//!use frame_sky
//!use light_list
//!use light_incidence
//!use light_shapes
//!use light_ltc
@group(0) @binding(0) var<uniform> sky_frame: SkyFrame;
@group(0) @binding(1) var ies_textures: texture_2d_array<f32>;
@group(0) @binding(2) var ies_sampler: sampler;
@group(0) @binding(3) var ltc_table: texture_2d<f32>;
@group(0) @binding(4) var<storage, read> lights: array<GpuLight>;
@group(0) @binding(5) var<storage, read_write> out: array<vec4<f32>>;
@compute @workgroup_size(1)
fn main() {
    let light = lights[0];
    let s = light_sample_evaluate(light, vec3<f32>(0.0), 0x80008000u, vec3<f32>(0.0));
    let at = light_shape_at(light, vec3<f32>(1.0), s.point, vec3<f32>(0.0));
    let surface = surface_data(vec3<f32>(0.5), vec3<f32>(0.0, 1.0, 0.0), 0.5, 0.0, vec3<f32>(0.0));
    out[0] = vec4<f32>(s.radiance + light_ltc(light, vec3<f32>(0.0), surface, vec3<f32>(0.0, 1.0, 0.0)), light_shape_pdf(light, vec3<f32>(0.0), s.L) + at.pdf * at.measure);
}
";

fn module(source: &str) -> naga::Module {
    naga::front::wgsl::parse_str(source).unwrap_or_else(|e| panic!("{}", e.emit_to_string(source)))
}

fn resolved() -> String {
    helio_core::shader::resolve_with(READER, &SNIPPETS).into_owned()
}

/// Each member of struct `name` in `module`: (name, offset), and its size.
fn members(module: &naga::Module, name: &str) -> (Vec<(String, u32)>, u32) {
    let mut layouter = naga::proc::Layouter::default();
    layouter
        .update(module.to_ctx())
        .expect("the module lays out");
    let (handle, ty) = module
        .types
        .iter()
        .find(|(_, ty)| ty.name.as_deref() == Some(name))
        .unwrap_or_else(|| panic!("no struct `{name}`"));
    let naga::TypeInner::Struct { members, .. } = &ty.inner else {
        panic!("`{name}` is not a struct");
    };
    (
        members
            .iter()
            .map(|m| (m.name.clone().unwrap_or_default(), m.offset))
            .collect(),
        layouter[handle].size,
    )
}

#[test]
fn the_light_row_is_the_same_in_rust_and_wgsl() {
    let module = module(&resolved());
    let (wgsl, size) = members(&module, "GpuLight");
    assert_eq!(size as usize, GPU_LIGHT_BYTES);
    assert_eq!(std::mem::size_of::<GpuLight>(), GPU_LIGHT_BYTES);
    // A storage array strides by the size rounded to the alignment (16).
    assert_eq!(GPU_LIGHT_BYTES % 16, 0);
    macro_rules! offsets {
        ($($field:ident),*) => {
            vec![$((stringify!($field).to_string(), std::mem::offset_of!(GpuLight, $field) as u32)),*]
        };
    }
    // The packed vectors and scalars, field for field and in order.
    let rust = offsets!(
        position_range,
        direction_outer,
        color_intensity,
        shadow_index,
        light_type,
        inner_angle,
        _pad,
        god_rays_enabled,
        god_rays_density,
        god_rays_weight,
        god_rays_decay,
        god_rays_exposure,
        flare_enabled,
        flare_type,
        flare_intensity,
        indirect_intensity,
        flare_tint_r,
        flare_tint_g,
        flare_tint_b,
        ies_profile_index,
        light_function_index,
        ies_angle_scale,
        ies_angle_offset,
        shape,
        tangent
    );
    assert_eq!(wgsl, rust);
}

#[test]
fn the_shape_numbers_are_the_wgsl_constants() {
    let source = resolved();
    let constant = |name: &str| -> u32 {
        let line = source
            .lines()
            .find(|l| l.starts_with(&format!("const {name}: u32 = ")))
            .unwrap_or_else(|| panic!("no `{name}`"));
        line.split('=')
            .nth(1)
            .unwrap()
            .trim()
            .trim_end_matches(';')
            .trim_end_matches('u')
            .parse()
            .unwrap()
    };
    assert_eq!(constant("LIGHT_SHAPE_SPHERE"), LightShape::Sphere as u32);
    assert_eq!(constant("LIGHT_SHAPE_RECT"), LightShape::Rect as u32);
    assert_eq!(constant("LIGHT_SHAPE_DISK"), LightShape::Disk as u32);
    assert_eq!(constant("LIGHT_SHAPE_TUBE"), LightShape::Tube as u32);
    assert_eq!(
        constant("LIGHT_AREA"),
        helio_light_api::LightType::Area as u32
    );
    assert_eq!(constant("LIGHT_LTC_SIZE"), LTC_SIZE);
    assert_eq!(helio_light_api::LTC_TABLE.len(), lights_ltc_gen::BYTES);
    assert_eq!(LTC_SIZE as usize, lights_ltc_gen::SIZE);
}

#[test]
fn the_shape_snippets_validate() {
    let module = module(&resolved());
    naga::valid::Validator::new(
        naga::valid::ValidationFlags::all(),
        naga::valid::Capabilities::all(),
    )
    .validate(&module)
    .unwrap_or_else(|e| panic!("{e:?}"));
}

#[test]
fn sun_occlusion_requests_header_matches_rust_and_wgsl() {
    use helio_light_api::{
        SunOcclusionRequestHeader, SUN_OCCLUSION_REQUESTS_SNIPPET,
        SUN_OCCLUSION_REQUEST_HEADER_BYTES, SUN_OCCLUSION_SNIPPET,
    };
    const SRC: &str = "//!use sun_occlusion
//!use sun_occlusion_requests
@group(0) @binding(0) var<uniform> sun_occlusion_frame: SunOcclusionFrame;
@group(0) @binding(1) var sun_occlusion_maps: texture_2d<f32>;
@group(0) @binding(2) var<storage, read> sun_occlusion_pages: array<u32>;
@group(0) @binding(3) var<storage, read_write> sun_requests: SunOcclusionRequests;
@compute @workgroup_size(1)
fn main() {
    sun_occlusion_request(vec3<f32>(0.0), 1.0);
}
";
    let resolved = helio_core::shader::resolve_with(
        SRC,
        &[SUN_OCCLUSION_SNIPPET, SUN_OCCLUSION_REQUESTS_SNIPPET],
    );
    let m = module(&resolved);
    naga::valid::Validator::new(
        naga::valid::ValidationFlags::all(),
        naga::valid::Capabilities::all(),
    )
    .validate(&m)
    .unwrap_or_else(|e| panic!("{e:?}"));
    let (wgsl, _size) = members(&m, "SunOcclusionRequests");
    let expected = vec![
        (
            "epoch".to_string(),
            std::mem::offset_of!(SunOcclusionRequestHeader, epoch) as u32,
        ),
        (
            "frame".to_string(),
            std::mem::offset_of!(SunOcclusionRequestHeader, frame) as u32,
        ),
        (
            "eye_pages".to_string(),
            std::mem::offset_of!(SunOcclusionRequestHeader, eye_pages) as u32,
        ),
        (
            "words".to_string(),
            SUN_OCCLUSION_REQUEST_HEADER_BYTES as u32,
        ),
    ];
    assert_eq!(wgsl, expected);
}
