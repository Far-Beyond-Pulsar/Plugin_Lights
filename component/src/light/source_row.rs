//! The light a `LightComponent` instance casts, as the renderer's scene join
//! reads it (Pulsar-Native#1035, Phase 2).
//!
//! A second GPU registration on [`LightComponent`]: SceneDB derives this row
//! from the authored value on every insert, guarded write, removal, despawn
//! and mirror replay, through the same `LightComponent` -> `GpuLight`
//! mapping the companion row uses ([`super::LightComponentGpuMirror::
//! to_helio_gpu_light`]). It is the light in its own space: position and
//! direction are zero, because they come from the owner object's transform,
//! which the scene join applies on the GPU together with the owner's
//! visibility and the instance's enabled state.
//!
//! Layout: `helio_light_api::GpuLight` field for field, except that bit 31 of
//! `GpuLight::_pad` (which carries the light's shadow intent and policy bits,
//! see `GpuLight::shadow_policy_bits`, and leaves bit 31 unused) holds the
//! authored `general.enabled` flag. The join clears that bit in its output
//! and keeps the rest.

use pulsar_scenedb::gpu::GpuMirrorHandle;
use pulsar_scenedb_derive::SceneStore;

use super::LightComponent;
use pulsar_world_registry::GpuMirrored;

/// Buffer the rows register under; keyed by the light instance entity.
pub const LIGHT_SOURCES_BUFFER: &str = "light_sources";

/// Bit of [`LightSourceRow::enabled`] set when the authored light is enabled.
pub const LIGHT_SOURCE_ENABLED_BIT: u32 = 1 << 31;
/// Marks the existing optical metadata lanes as a solid sky emitter disk.
pub const LIGHT_EMITTER_SOLID_DISK: u32 = 253;
/// Marks the existing optical metadata lanes as a textured sky emitter disk.
pub const LIGHT_EMITTER_TEXTURED_DISK: u32 = 254;

#[derive(SceneStore, bytemuck::Pod, bytemuck::Zeroable, Clone, Copy, Debug, PartialEq)]
#[repr(C)]
#[gpu(layout = packed, buffer = "light_sources")]
pub struct LightSourceRow {
    #[gpu]
    pub position_range: [f32; 4],
    #[gpu]
    pub direction_outer: [f32; 4],
    #[gpu]
    pub color_intensity: [f32; 4],
    #[gpu]
    pub shadow_index: u32,
    #[gpu]
    pub light_type: u32,
    #[gpu]
    pub inner_angle: f32,
    /// `GpuLight::_pad`: the light's shadow policy bits, with
    /// [`LIGHT_SOURCE_ENABLED_BIT`] set when the authored light is enabled.
    #[gpu]
    pub enabled: u32,
    #[gpu]
    pub god_rays_enabled: u32,
    #[gpu]
    pub god_rays_density: f32,
    #[gpu]
    pub god_rays_weight: f32,
    #[gpu]
    pub god_rays_decay: f32,
    #[gpu]
    pub god_rays_exposure: f32,
    #[gpu]
    pub flare_enabled: u32,
    #[gpu]
    pub flare_type: u32,
    #[gpu]
    pub flare_intensity: f32,
    #[gpu]
    pub flare_scale: f32,
    #[gpu]
    pub flare_tint_r: f32,
    #[gpu]
    pub flare_tint_g: f32,
    #[gpu]
    pub flare_tint_b: f32,
    #[gpu]
    pub ies_profile_index: i32,
    #[gpu]
    pub light_function_index: i32,
    #[gpu]
    pub ies_angle_scale: f32,
    #[gpu]
    pub ies_angle_offset: f32,
    #[gpu]
    pub shape: [f32; 4],
    /// The tangent in the light's own space, turned by its rotation offset
    /// (the join turns it by the owner's rotation, as the direction).
    #[gpu]
    pub tangent: [f32; 4],
}

// Field for field the light list's row: the join reads these rows as
// `GpuLight`.
const _: () = {
    assert!(
        std::mem::size_of::<LightSourceRow>() == std::mem::size_of::<helio_light_api::GpuLight>()
    );
    assert!(
        std::mem::offset_of!(LightSourceRow, enabled)
            == std::mem::offset_of!(helio_light_api::GpuLight, _pad)
    );
    assert!(
        std::mem::offset_of!(LightSourceRow, ies_angle_offset)
            == std::mem::offset_of!(helio_light_api::GpuLight, ies_angle_offset)
    );
    assert!(
        std::mem::offset_of!(LightSourceRow, shape)
            == std::mem::offset_of!(helio_light_api::GpuLight, shape)
    );
    assert!(
        std::mem::offset_of!(LightSourceRow, tangent)
            == std::mem::offset_of!(helio_light_api::GpuLight, tangent)
    );
};

/// The widest angular radius, in degrees, a directional light's shadow takes.
pub const MAX_SUN_ANGULAR_RADIUS_DEGREES: f32 = 10.0;
/// The angular radius of the real sun's disk, in degrees (0.53 across): what a
/// directional light with no authored radius (0) shadows with.
pub const SUN_ANGULAR_RADIUS_DEGREES: f32 = 0.2679;

/// A directional light's disk as its shadow reads it (WGSL `ShadowLight::
/// penumbra`): the tangent of its angular radius, `source_radius` in degrees
/// (0, unauthored: the real sun's), scaled by `shadow_softness` (0: a point
/// source, a hard edge). Carried in `GpuLight::inner_angle`, which only a spot
/// light's cone reads.
pub fn sun_penumbra(light: &LightComponent) -> f32 {
    let authored = light.attenuation.source_radius;
    let softness = light.shadows.shadow_softness;
    if !(authored.is_finite() && softness.is_finite()) || authored < 0.0 || softness <= 0.0 {
        return 0.0;
    }
    let degrees = if authored == 0.0 {
        SUN_ANGULAR_RADIUS_DEGREES
    } else {
        authored
    };
    degrees
        .min(MAX_SUN_ANGULAR_RADIUS_DEGREES)
        .to_radians()
        .tan()
        * softness.min(10.0)
}

impl LightSourceRow {
    pub fn of(light: &LightComponent) -> Self {
        let mut row: Self = bytemuck::cast(light.to_gpu_mirror().to_helio_gpu_light());
        if light.general.light_type == super::LightType::Directional {
            row.inner_angle = sun_penumbra(light);
        }
        let rotation = light.advanced.rotation_offset.map(f32::to_radians);
        let turn =
            glam::Quat::from_euler(glam::EulerRot::XYZ, rotation[0], rotation[1], rotation[2]);
        row.direction_outer[..3].copy_from_slice(&(turn * glam::Vec3::NEG_Y).to_array());
        row.tangent[..3].copy_from_slice(&(turn * glam::Vec3::X).to_array());
        row.ies_angle_scale = light.light_function.ies_angle_scale.max(0.05);
        row.ies_angle_offset = light.light_function.ies_angle_offset;
        if light.emitter_disk.disk_enabled {
            row.flare_enabled = 1;
            row.flare_type = match light.emitter_disk.texture {
                super::EmitterDiskTexture::None => LIGHT_EMITTER_SOLID_DISK,
                super::EmitterDiskTexture::MoonSolarSystemScopeCCBY40 => {
                    LIGHT_EMITTER_TEXTURED_DISK
                }
            };
            // Its angular radius is the light's shape (`shape.y`), which
            // the directional lights publish as the disc's.
            row.flare_intensity = 18.0;
        }
        row.enabled = (row.enabled & !LIGHT_SOURCE_ENABLED_BIT)
            | if light.general.enabled {
                LIGHT_SOURCE_ENABLED_BIT
            } else {
                0
            };
        row
    }
}

fn light_source_dispatch(mirror: &GpuMirrorHandle, row: u32, data: *const (), is_new_insert: bool) {
    // SAFETY: SceneDB reaches this only through `LightComponent`'s own
    // `ComponentId`, with a pointer to a live `LightComponent`.
    let light = unsafe { &*(data as *const LightComponent) };
    pulsar_scenedb::gpu::write_derived_row(mirror, row, &LightSourceRow::of(light), is_new_insert);
}

fn light_source_clear(mirror: &GpuMirrorHandle, row: u32) {
    pulsar_scenedb::gpu::clear_derived_row::<LightSourceRow>(mirror, row);
}

pulsar_scenedb::pulsar_reflection::inventory::submit! {
    pulsar_scenedb::gpu::GpuMirrorRegistration {
        component_id: pulsar_scenedb::component_id::<LightComponent>,
        dispatch: light_source_dispatch,
    }
}

pulsar_scenedb::pulsar_reflection::inventory::submit! {
    pulsar_scenedb::gpu::GpuClearRegistration {
        component_id: pulsar_scenedb::component_id::<LightComponent>,
        clear: light_source_clear,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sun(source_radius: f32, softness: f32) -> LightComponent {
        let mut light = LightComponent::default();
        light.general.light_type = crate::LightType::Directional;
        light.attenuation.source_radius = source_radius;
        light.shadows.shadow_softness = softness;
        light
    }

    #[test]
    fn a_suns_default_radius_is_the_real_suns_and_zero_softness_a_point_source() {
        let real = SUN_ANGULAR_RADIUS_DEGREES.to_radians().tan();
        assert!((LightSourceRow::of(&sun(0.0, 1.0)).inner_angle - real).abs() < 1e-7);
        assert_eq!(LightSourceRow::of(&sun(0.0, 0.0)).inner_angle, 0.0);
        // A spot's cone is untouched by the sun's disk.
        let mut spot = sun(5.0, 1.0);
        spot.general.light_type = crate::LightType::Spot;
        assert_eq!(
            LightSourceRow::of(&spot).inner_angle,
            spot.attenuation.inner_cone_angle.to_radians().cos()
        );
    }

    #[test]
    fn a_suns_radius_and_softness_set_the_penumbra_tangent() {
        let real = LightSourceRow::of(&sun(0.2675, 1.0)).inner_angle;
        assert!((real - 0.2675_f32.to_radians().tan()).abs() < 1e-7);
        let doubled = LightSourceRow::of(&sun(0.2675, 2.0)).inner_angle;
        assert!((doubled - 2.0 * real).abs() < 1e-7);
        assert_eq!(LightSourceRow::of(&sun(0.2675, 0.0)).inner_angle, 0.0);
        // The radius is bounded, and bad values are a hard edge.
        let widest = LightSourceRow::of(&sun(90.0, 1.0)).inner_angle;
        assert!((widest - MAX_SUN_ANGULAR_RADIUS_DEGREES.to_radians().tan()).abs() < 1e-7);
        assert_eq!(LightSourceRow::of(&sun(f32::NAN, 1.0)).inner_angle, 0.0);
        assert_eq!(LightSourceRow::of(&sun(-1.0, 1.0)).inner_angle, 0.0);
        assert_eq!(LightSourceRow::of(&sun(1.0, f32::NAN)).inner_angle, 0.0);
    }

    #[test]
    fn the_row_is_a_gpu_light_with_the_enabled_flag_in_its_padding() {
        assert_eq!(
            std::mem::size_of::<LightSourceRow>(),
            std::mem::size_of::<helio_light_api::GpuLight>()
        );
        let mut light = LightComponent::default();
        light.general.enabled = true;
        let row = LightSourceRow::of(&light);
        assert_eq!(
            row.enabled & LIGHT_SOURCE_ENABLED_BIT,
            LIGHT_SOURCE_ENABLED_BIT
        );
        let mut expected = light.to_gpu_mirror().to_helio_gpu_light();
        assert_eq!(
            expected._pad & LIGHT_SOURCE_ENABLED_BIT,
            0,
            "policy bits leave bit 31 free"
        );
        expected._pad |= LIGHT_SOURCE_ENABLED_BIT;
        assert_eq!(bytemuck::bytes_of(&row), bytemuck::bytes_of(&expected));
        light.general.enabled = false;
        assert_eq!(
            LightSourceRow::of(&light).enabled & LIGHT_SOURCE_ENABLED_BIT,
            0
        );
    }
}
