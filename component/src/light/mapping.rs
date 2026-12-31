use std::f32::consts::PI;

use helio_light_api::{GpuLight, LightShape, LightType as HelioLightType};
impl super::LightComponentGpuMirror {
    /// Translate this `#[gpu]`-mirrored companion into Helio's GPU light
    /// representation -- single source of truth for the `LightComponent` ->
    /// `GpuLight` mapping (Pulsar-Native#561).
    ///
    /// Every field this reads (`general.light_type`, `intensity.intensity`,
    /// `color.color`, `attenuation.{range,inner_cone_angle,outer_cone_
    /// angle}`, `shadows.cast_shadows`) is ALREADY in `GpuLight`'s own units
    /// and value space by the time it lands here -- degrees->cosines and
    /// the `LightType`->`u32`/`bool`->shadow-request-sentinel remaps happen
    /// once, upload-time, via each field's own `#[gpu(as = .., with = ..)]`
    /// (`sub_props/attenuation.rs`/`general.rs`/`shadows.rs`), not in this
    /// function. What's left here is ONLY reshaping already-transformed
    /// values into `GpuLight`'s packed-vec4 field grouping (a GPU memory-
    /// layout choice, unrelated to units or semantics) plus the one piece
    /// that structurally cannot happen any earlier:
    ///
    /// The shape (`GpuLight::shape`, `tangent`): none for a directional
    /// light, whose disc [`super::sun_angular_radius`] writes in its source
    /// row; a point or spot light's sphere of
    /// `source_radius`, a tube where `source_length` is set; an area light's
    /// `area_shape`. The tangent is the light's own X (the tube's axis, the
    /// rect's width); `LightSourceRow::of` turns it with the light's
    /// rotation offset and the join with its owner.
    ///
    /// `position_range`'s xyz is always `[0.0; 0.0; 0.0]` here -- `GpuLight`
    /// bakes in world-space position, which lives on a COMPLETELY SEPARATE
    /// component (`Transform`, updated every frame the object moves, on no
    /// schedule related to this component's own property edits) and simply
    /// doesn't exist yet at the moment THIS mirror gets built. The
    /// renderer's scene join combines the two on the GPU, reading the
    /// derived [`super::LightSourceRow`] (this mapping's output) and the
    /// owner object's transform row.
    ///
    /// Translates whatever row it is given; a disabled light's row carries
    /// `general.enabled == 0`, and consumers skip it.
    pub fn to_helio_gpu_light(&self) -> GpuLight {
        let [x, y, z] = super::LOCAL_LIGHT_DIRECTION;
        let shape = self.shape();
        let two_sided = self.attenuation.two_sided.0 != 0;
        let mut row = GpuLight {
            position_range: [0.0, 0.0, 0.0, self.attenuation.range.0],
            direction_outer: [x, y, z, self.attenuation.outer_cone_angle.0],
            color_intensity: [
                self.color.color.0[0],
                self.color.color.0[1],
                self.color.color.0[2],
                physical_intensity(
                    self.intensity.intensity.0,
                    self.intensity.intensity_units.0,
                    self.general.light_type.0,
                    self.attenuation.outer_cone_angle.0,
                    shape,
                    two_sided,
                ),
            ],
            shadow_index: self.shadows.cast_shadows.0,
            light_type: self.general.light_type.0,
            // `smoothstep` between them needs the inner cone inside the outer one.
            inner_angle: self
                .attenuation
                .inner_cone_angle
                .0
                .max(self.attenuation.outer_cone_angle.0 + LEAST_CONE_EDGE),
            _pad: GpuLight::shadow_policy_bits(
                self.shadows.shadow_priority.0,
                self.shadows.shadow_max_resolution.0,
                self.shadows.cast_static_shadows.0 != 0,
                self.shadows.cast_dynamic_shadows.0 != 0,
                self.shadows.cast_contact_shadows.0 != 0,
            ),
            god_rays_enabled: self.volumetrics.affects_volumetric_fog.0,
            // Density belongs to the medium. Preserve the legacy inscattering
            // gain by multiplying it into the new per-light scattering gain.
            god_rays_density: 1.0,
            god_rays_weight: nonnegative(self.volumetrics.volumetric_scattering_intensity.0)
                * nonnegative(self.volumetrics.fog_inscattering_intensity.0),
            // Agreed fog-pass contract: geometric visibility strength, no
            // longer a per-step decay. Absorption is still medium-owned.
            god_rays_decay: self.shadows.cast_volumetric_shadow.0,
            god_rays_exposure: 1.0,
            shape,
            tangent: [1.0, 0.0, 0.0, if two_sided { 1.0 } else { 0.0 }],
            ..Default::default()
        };
        // Shadows off is off for traced rays too, not only for the maps.
        row.set_ray_traced_shadows(self.shadows.cast_shadows.0 != u32::MAX);
        row
    }

    /// The row's `shape` (see [`Self::to_helio_gpu_light`]).
    fn shape(&self) -> [f32; 4] {
        let a = &self.attenuation;
        let radius = nonnegative(a.source_radius.0);
        let length = nonnegative(a.source_length.0);
        let kind = self.general.light_type.0;
        let tube = [LightShape::Tube as u32 as f32, radius, length, 0.0];
        let sphere = [LightShape::Sphere as u32 as f32, radius, 0.0, 0.0];
        if kind == HelioLightType::Directional as u32 {
            return [0.0; 4];
        }
        if kind != HelioLightType::Area as u32 {
            return if length > 0.0 { tube } else { sphere };
        }
        match a.area_shape.0 {
            s if s == LightShape::Rect as u32 => [
                s as f32,
                0.0,
                nonnegative(a.source_width.0),
                nonnegative(a.source_height.0),
            ],
            s if s == LightShape::Disk as u32 => [s as f32, radius, 0.0, 0.0],
            s if s == LightShape::Tube as u32 => tube,
            _ => sphere,
        }
    }
}

/// The least difference of a spot's two cosines: a hard edge.
const LEAST_CONE_EDGE: f32 = 1e-4;

fn nonnegative(value: f32) -> f32 {
    if value.is_finite() {
        value.max(0.0)
    } else {
        0.0
    }
}

/// The area of a shape projected along its axis (across a tube's), m^2: what
/// the row's axial intensity is spread over (WGSL `light_projected_area`).
fn projected_area(shape: [f32; 4]) -> f32 {
    let r = shape[1];
    match shape[0] as u32 {
        s if s == LightShape::Rect as u32 => shape[2] * shape[3],
        s if s == LightShape::Tube as u32 => 2.0 * r * shape[2] + PI * r * r,
        _ => PI * r * r,
    }
}

/// Lighting shaders consume a local light's axial intensity in candela (a
/// shape's radiance is that over its projected area) and a directional
/// light's illuminance in lux. Lumens: a point or sphere spreads them over
/// the full sphere (cd = lm / 4 pi); a spot over a uniform outer cone,
/// cd = lm / (2 pi (1 - cos theta)) (the inner-cone falloff is artistic
/// shaping after that normalisation, so it does not preserve flux); a flat
/// Lambertian shape over its hemisphere, lm = pi cd (both faces: 2 pi cd); a
/// tube over its surface, lm = pi L (2 pi r l + 4 pi r^2) with cd = L (2 r l
/// + pi r^2). Nits (luminance) are a shaped light's radiance: cd = nits times
/// its projected area. Directional values are always lux, including legacy
/// scenes whose unit selector remained at its default (lumens). Unitless and
/// candela pass through; a local light's lux, and nits for a point, remain
/// legacy numeric values (a distance or an area would be needed).
fn physical_intensity(
    value: f32,
    units: u32,
    kind: u32,
    outer_cos: f32,
    shape: [f32; 4],
    two_sided: bool,
) -> f32 {
    let value = nonnegative(value);
    if kind == HelioLightType::Directional as u32 {
        return value;
    }
    let area = projected_area(shape);
    if units == super::IntensityUnits::Nits as u32 && area > 0.0 {
        return (value * area).min(f32::MAX);
    }
    if units != super::IntensityUnits::Lumens as u32 {
        return value;
    }
    let shape_kind = shape[0] as u32;
    let lumens_per_candela = if kind == HelioLightType::Spot as u32 {
        // Bound a degenerate cone so imported zero-angle lights stay finite.
        2.0 * PI * (1.0 - outer_cos.clamp(-1.0, 1.0)).max(1e-6)
    } else if kind == HelioLightType::Area as u32
        && (shape_kind == LightShape::Rect as u32 || shape_kind == LightShape::Disk as u32)
    {
        if two_sided { 2.0 * PI } else { PI }
    } else if shape_kind == LightShape::Tube as u32 && area > 0.0 {
        let (r, l) = (shape[1], shape[2]);
        PI * (2.0 * PI * r * l + 4.0 * PI * r * r) / area
    } else {
        4.0 * PI
    };
    (value / lumens_per_candela).min(f32::MAX)
}

#[cfg(test)]
mod tests {
    use super::super::{AreaShape, IntensityUnits, LightComponent, LightType};
    use super::*;
    use pulsar_world_registry::GpuMirrored;

    // NOTE: "a disabled light produces no GpuLight" is not this function's
    // responsibility -- `to_helio_gpu_light` translates whatever row it is
    // given, and the row's `general.enabled` tells consumers to skip it.

    #[test]
    fn mirror_carries_color_and_intensity_with_a_zeroed_position_placeholder() {
        let mut light = LightComponent::default();
        light.color.color = [0.25, 0.5, 0.75, 1.0];
        light.intensity.intensity = 42.0;
        light.attenuation.range = 10.0;

        let gpu = light.to_gpu_mirror().to_helio_gpu_light();

        // xyz is always the zeroed placeholder here: the scene join fills it
        // from the owner's transform on the GPU (see this fn's own doc).
        assert_eq!(gpu.position_range, [0.0, 0.0, 0.0, 10.0]);
        // The default unit is lumens; a point light spreads them over the
        // full sphere, so the shader gets candela.
        let candela = 42.0 / (4.0 * std::f32::consts::PI);
        assert_eq!(&gpu.color_intensity[..3], &[0.25, 0.5, 0.75]);
        assert!((gpu.color_intensity[3] - candela).abs() < 1e-5);

        light.intensity.intensity_units = super::super::IntensityUnits::Candelas;
        let gpu = light.to_gpu_mirror().to_helio_gpu_light();
        assert_eq!(
            gpu.color_intensity,
            [0.25, 0.5, 0.75, 42.0],
            "candela pass through"
        );
    }

    #[test]
    fn an_inner_cone_wider_than_the_outer_is_a_hard_edge_at_the_outer() {
        let mut light = LightComponent::default();
        light.general.light_type = LightType::Spot;
        light.attenuation.inner_cone_angle = 30.0;
        for outer in [20.0_f32, 30.0] {
            light.attenuation.outer_cone_angle = outer;
            let row = light.to_gpu_mirror().to_helio_gpu_light();
            assert_eq!(row.direction_outer[3], outer.to_radians().cos());
            assert!(row.inner_angle > row.direction_outer[3]);
            assert!(row.inner_angle < row.direction_outer[3] + 1e-3);
        }
    }

    #[test]
    fn light_type_maps_onto_the_matching_helio_discriminant() {
        let cases = [
            (LightType::Directional, HelioLightType::Directional),
            (LightType::Point, HelioLightType::Point),
            (LightType::Spot, HelioLightType::Spot),
            (LightType::Area, HelioLightType::Area),
        ];
        for (editor_type, expected) in cases {
            let mut light = LightComponent::default();
            light.general.light_type = editor_type;
            let gpu = light.to_gpu_mirror().to_helio_gpu_light();
            assert_eq!(
                gpu.light_type, expected as u32,
                "{editor_type:?} should map to {expected:?}"
            );
        }
    }

    #[test]
    fn cast_shadows_toggle_maps_to_the_shadow_index_sentinel() {
        let mut light = LightComponent::default();

        light.shadows.cast_shadows = true;
        assert_eq!(light.to_gpu_mirror().to_helio_gpu_light().shadow_index, 0);
        assert!(
            light
                .to_gpu_mirror()
                .to_helio_gpu_light()
                .ray_traced_shadows()
        );

        light.shadows.cast_shadows = false;
        assert!(
            !light
                .to_gpu_mirror()
                .to_helio_gpu_light()
                .ray_traced_shadows()
        );
        assert_eq!(
            light.to_gpu_mirror().to_helio_gpu_light().shadow_index,
            u32::MAX
        );
    }

    #[test]
    fn spot_cone_angles_land_on_gpulight_as_cosines_with_inner_inside_outer() {
        // #172: these two fields were uploaded as raw radians while every
        // lighting shader treats them as cosines -- `smoothstep(outer_cos,
        // inner_cos, dot(-L, dir))` ran with edge0 > edge1, a REVERSED
        // smoothstep: black at the cone's center, full brightness only past
        // ~58 degrees off-axis. The mirror must hand over cosines, with
        // inner >= outer so brightness saturates INSIDE the cone.
        let mut light = LightComponent::default();
        light.general.light_type = LightType::Spot;
        light.attenuation.inner_cone_angle = 30.0;
        light.attenuation.outer_cone_angle = 45.0;

        let gpu = light.to_gpu_mirror().to_helio_gpu_light();

        let expected_inner = 30.0_f32.to_radians().cos();
        let expected_outer = 45.0_f32.to_radians().cos();
        assert!(
            (gpu.inner_angle - expected_inner).abs() < 1e-6,
            "inner_angle must be cos(30deg) = {expected_inner}, got {}",
            gpu.inner_angle
        );
        assert!(
            (gpu.direction_outer[3] - expected_outer).abs() < 1e-6,
            "direction_outer.w must be cos(45deg) = {expected_outer}, got {}",
            gpu.direction_outer[3]
        );
        // The property every shader actually depends on (saturated inside
        // the inner cone, falling off to the outer cone): radians-as-cosines
        // inverted this ordering, which WAS the #172 artifact.
        assert!(gpu.inner_angle > gpu.direction_outer[3]);
    }

    #[test]
    fn area_lights_carry_their_shape_and_lumens_by_it() {
        let mut light = LightComponent::default();
        light.general.light_type = LightType::Area;
        light.intensity.intensity = 100.0;
        // The default shape is the sphere a level saved before shapes had:
        // its lumens spread as a point's.
        light.attenuation.source_radius = 0.25;
        let gpu = light.to_gpu_mirror().to_helio_gpu_light();
        assert_eq!(gpu.light_type, HelioLightType::Area as u32);
        assert_eq!(
            gpu.shape,
            [LightShape::Sphere as u32 as f32, 0.25, 0.0, 0.0]
        );
        assert!((gpu.color_intensity[3] - 100.0 / (4.0 * PI)).abs() < 1e-4);

        light.attenuation.area_shape = AreaShape::Rect;
        light.attenuation.source_width = 2.0;
        light.attenuation.source_height = 0.5;
        let gpu = light.to_gpu_mirror().to_helio_gpu_light();
        assert_eq!(gpu.shape, [LightShape::Rect as u32 as f32, 0.0, 2.0, 0.5]);
        assert_eq!(gpu.tangent, [1.0, 0.0, 0.0, 0.0]);
        // A one-sided Lambertian rect: lm = pi cd.
        assert!((gpu.color_intensity[3] - 100.0 / PI).abs() < 1e-4);
        light.attenuation.two_sided = true;
        let gpu = light.to_gpu_mirror().to_helio_gpu_light();
        assert_eq!(gpu.tangent[3], 1.0);
        assert!((gpu.color_intensity[3] - 100.0 / (2.0 * PI)).abs() < 1e-4);

        // Nits are its radiance: cd = nits times the area.
        light.intensity.intensity_units = IntensityUnits::Nits;
        let gpu = light.to_gpu_mirror().to_helio_gpu_light();
        assert!((gpu.color_intensity[3] - 100.0).abs() < 1e-4);

        light.attenuation.area_shape = AreaShape::Disk;
        light.attenuation.source_radius = 0.5;
        let gpu = light.to_gpu_mirror().to_helio_gpu_light();
        assert_eq!(gpu.shape, [LightShape::Disk as u32 as f32, 0.5, 0.0, 0.0]);
        assert!((gpu.color_intensity[3] - 100.0 * PI * 0.25).abs() < 1e-3);
    }

    #[test]
    fn point_lights_with_a_length_are_tubes_and_suns_take_their_disc() {
        let mut light = LightComponent::default();
        light.attenuation.source_radius = 0.05;
        light.attenuation.source_length = 1.0;
        let gpu = light.to_gpu_mirror().to_helio_gpu_light();
        assert_eq!(gpu.light_type, HelioLightType::Point as u32);
        assert_eq!(gpu.shape, [LightShape::Tube as u32 as f32, 0.05, 1.0, 0.0]);
    }

    /// The axial intensity the shaders get for a light of `kind`, `outer`
    /// degrees from a spot's axis to its edge.
    fn intensity(kind: LightType, units: IntensityUnits, value: f32, outer: f32) -> f32 {
        let mut light = LightComponent::default();
        light.general.light_type = kind;
        light.intensity.intensity = value;
        light.intensity.intensity_units = units;
        light.attenuation.source_radius = 0.0;
        light.attenuation.source_length = 0.0;
        light.attenuation.inner_cone_angle = 0.0;
        light.attenuation.outer_cone_angle = outer;
        light.to_gpu_mirror().to_helio_gpu_light().color_intensity[3]
    }

    fn close(what: &str, got: f32, want: f32) {
        assert!((got / want - 1.0).abs() < 1e-3, "{what}: {got}, not {want}");
    }

    #[test]
    fn a_spot_spreads_its_lumens_over_its_cone() {
        let spot =
            |lumens, outer| intensity(LightType::Spot, IntensityUnits::Lumens, lumens, outer);
        // The solid angles by hand: 2 pi (1 - cos 60) is pi steradians, a
        // half space is 2 pi.
        close("60 degrees", spot(800.0, 60.0), 800.0 / PI);
        close("90 degrees", spot(800.0, 90.0), 800.0 / (2.0 * PI));
        // The cone's candela summed over its directions are its lumens,
        // whatever its angle.
        for outer in [5.0_f32, 20.0, 45.0, 75.0] {
            let candela = f64::from(spot(800.0, outer));
            let (edge, steps) = (f64::from(outer).to_radians(), 2000);
            let ring = edge / f64::from(steps);
            let lumens: f64 = (0..steps)
                .map(|k| ((f64::from(k) + 0.5) * ring).sin() * ring)
                .sum::<f64>()
                * std::f64::consts::TAU
                * candela;
            close(&format!("{outer} degrees"), lumens as f32, 800.0);
        }
        // A closed cone stays finite.
        assert!(spot(800.0, 0.0).is_finite());
    }

    #[test]
    fn lights_of_one_flux_agree_across_types() {
        let point = intensity(LightType::Point, IntensityUnits::Lumens, 1200.0, 45.0);
        close("a point", point, 1200.0 / (4.0 * PI));
        // A spot open to a half space gathers a point's light into half the
        // directions.
        let spot = intensity(LightType::Spot, IntensityUnits::Lumens, 1200.0, 90.0);
        close("a half space spot", spot, 2.0 * point);
        // Candela are the axis' own, for either and for any cone.
        for kind in [LightType::Point, LightType::Spot] {
            for outer in [10.0, 80.0] {
                let candela = intensity(kind, IntensityUnits::Candelas, 95.0, outer);
                assert_eq!(candela, 95.0, "{kind:?}, {outer} degrees");
            }
        }
    }

    #[test]
    fn a_directional_light_is_lux_whatever_its_unit_says() {
        for units in [
            IntensityUnits::Unitless,
            IntensityUnits::Lumens,
            IntensityUnits::Candelas,
            IntensityUnits::Lux,
            IntensityUnits::Nits,
        ] {
            let lux = intensity(LightType::Directional, units, 10_000.0, 45.0);
            assert_eq!(lux, 10_000.0, "{units:?}");
        }
        // Nothing negative or undefined reaches a shader.
        for bad in [-1.0, f32::NAN, f32::INFINITY] {
            let lux = intensity(LightType::Directional, IntensityUnits::Lux, bad, 45.0);
            assert_eq!(lux, 0.0, "{bad}");
        }
    }
}
