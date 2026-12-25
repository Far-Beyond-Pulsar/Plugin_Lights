//! The lights' IES profiles and light functions: one texture array every
//! reader of a light's full incidence binds (`light_incidence` in WGSL: the
//! deferred lighting and the lights' sampler), and what stands in for it.

/// The lights' IES profiles (a renderer config's `features`): a texture array
/// (`R8Unorm`, `D2Array`, one layer per profile; a light's
/// `ies_profile_index` or `light_function_index` selects the layer). Without
/// it lights sample [`ies_stand_in`]. See `examples/ies_demo.rs`.
#[derive(Clone, Debug)]
pub struct IesProfiles(pub wgpu::TextureView);

/// Default resolution (texels per side) when baking `.ies` profiles to GPU.
pub const DEFAULT_IES_TEXTURE_SIZE: u32 = 64;

/// Errors returned by [`parse_ies`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum IesParseError {
    MissingTilt,
    UnsupportedTiltFile,
    UnexpectedEof(&'static str),
    InvalidNumber(&'static str),
    InvalidGrid { vertical: usize, horizontal: usize },
}

impl std::fmt::Display for IesParseError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::MissingTilt => write!(f, "IES file is missing a TILT= directive"),
            Self::UnsupportedTiltFile => {
                write!(f, "external TILT=<file> references are not supported")
            }
            Self::UnexpectedEof(what) => write!(f, "unexpected end of IES file reading {what}"),
            Self::InvalidNumber(what) => write!(f, "invalid numeric token reading {what}"),
            Self::InvalidGrid {
                vertical,
                horizontal,
            } => write!(
                f,
                "IES grid must have at least 1 vertical and 1 horizontal angle (got {vertical}x{horizontal})"
            ),
        }
    }
}

impl std::error::Error for IesParseError {}

/// Parsed photometric distribution from an IESNA LM-63 `.ies` file (Type C).
#[derive(Clone, Debug, PartialEq)]
pub struct IesProfileData {
    /// Vertical (polar) angles in degrees, ascending (0 = nadir along light axis).
    pub vertical_angles: Vec<f32>,
    /// Horizontal (azimuth) angles in degrees, ascending (0..0, 0..90, 0..180, or 0..360).
    pub horizontal_angles: Vec<f32>,
    /// Candela values scaled by multiplier * ballast * input_watts factor,
    /// stored horizontal-major: `candela[h * vertical_angles.len() + v]`.
    pub candela: Vec<f32>,
    /// Peak candela value across the table (used to normalise into `[0, 1]`).
    pub max_candela: f32,
}

/// Parses an IESNA LM-63 ASCII photometric file (`TILT=NONE` or `TILT=INCLUDE`).
pub fn parse_ies(text: &str) -> Result<IesProfileData, IesParseError> {
    let mut lines = text.lines();
    let tilt = loop {
        let Some(line) = lines.next() else {
            return Err(IesParseError::MissingTilt);
        };
        let trimmed = line.trim();
        if let Some(rest) = trimmed.strip_prefix("TILT=") {
            break rest.trim();
        }
    };
    let rest: String = lines.collect::<Vec<_>>().join(" ");
    let mut tokens = rest.split_whitespace();
    let next_f32 = |it: &mut std::str::SplitWhitespace<'_>, what: &'static str| {
        let tok = it.next().ok_or(IesParseError::UnexpectedEof(what))?;
        tok.parse::<f32>()
            .map_err(|_| IesParseError::InvalidNumber(what))
    };
    let next_usize = |it: &mut std::str::SplitWhitespace<'_>, what: &'static str| {
        let tok = it.next().ok_or(IesParseError::UnexpectedEof(what))?;
        tok.parse::<usize>()
            .map_err(|_| IesParseError::InvalidNumber(what))
    };

    if tilt.eq_ignore_ascii_case("INCLUDE") {
        let _lamp_to_luminaire = next_f32(&mut tokens, "tilt lamp-to-luminaire")?;
        let tilt_angles = next_usize(&mut tokens, "tilt angle count")?;
        for _ in 0..tilt_angles {
            let _ = next_f32(&mut tokens, "tilt angle")?;
        }
        for _ in 0..tilt_angles {
            let _ = next_f32(&mut tokens, "tilt multiplying factor")?;
        }
    } else if !tilt.eq_ignore_ascii_case("NONE") {
        return Err(IesParseError::UnsupportedTiltFile);
    }

    // Standard LM-63 numeric header (10 fields + 3 ballast/wattage fields):
    // num_lamps, lumens_per_lamp, candela_multiplier, num_v, num_h,
    // photometric_type, units_type, width, length, height,
    // ballast_factor, future_use, input_watts.
    let _num_lamps = next_f32(&mut tokens, "number of lamps")?;
    let _lumens_per_lamp = next_f32(&mut tokens, "lumens per lamp")?;
    let multiplier = next_f32(&mut tokens, "candela multiplier")?;
    let num_v = next_usize(&mut tokens, "vertical angle count")?;
    let num_h = next_usize(&mut tokens, "horizontal angle count")?;
    if num_v == 0 || num_h == 0 {
        return Err(IesParseError::InvalidGrid {
            vertical: num_v,
            horizontal: num_h,
        });
    }
    let _photometric_type = next_f32(&mut tokens, "photometric type")?;
    let _units_type = next_f32(&mut tokens, "units type")?;
    let _width = next_f32(&mut tokens, "width")?;
    let _length = next_f32(&mut tokens, "length")?;
    let _height = next_f32(&mut tokens, "height")?;
    let ballast = next_f32(&mut tokens, "ballast factor")?;
    let _future_use = next_f32(&mut tokens, "future use")?;
    let _input_watts = next_f32(&mut tokens, "input watts")?;

    let mut vertical_angles = Vec::with_capacity(num_v);
    for _ in 0..num_v {
        vertical_angles.push(next_f32(&mut tokens, "vertical angle")?);
    }
    let mut horizontal_angles = Vec::with_capacity(num_h);
    for _ in 0..num_h {
        horizontal_angles.push(next_f32(&mut tokens, "horizontal angle")?);
    }

    let scale = (multiplier * ballast).max(0.0);
    let mut candela = Vec::with_capacity(num_v * num_h);
    let mut max_candela = 0.0f32;
    for _ in 0..(num_v * num_h) {
        let v = (next_f32(&mut tokens, "candela value")? * scale).max(0.0);
        max_candela = max_candela.max(v);
        candela.push(v);
    }

    Ok(IesProfileData {
        vertical_angles,
        horizontal_angles,
        candela,
        max_candela,
    })
}

fn find_bracket(angles: &[f32], value: f32) -> (usize, usize, f32) {
    if angles.len() <= 1 || value <= angles[0] {
        return (0, 0, 0.0);
    }
    let last = angles.len() - 1;
    if value >= angles[last] {
        return (last, last, 0.0);
    }
    let hi = angles.partition_point(|&a| a < value).min(last);
    let lo = hi.saturating_sub(1);
    let span = (angles[hi] - angles[lo]).max(1e-6);
    (lo, hi, ((value - angles[lo]) / span).clamp(0.0, 1.0))
}

impl IesProfileData {
    /// Normalised relative intensity in `[0, 1]` at polar angle `theta_deg`
    /// (`0` along the light axis, `90` perpendicular, `180` behind) and
    /// azimuth `phi_deg` in `[0, 360)`. Applies LM-63 Type C horizontal
    /// symmetry automatically (rotational, quadrant 0..90°, bilateral 0..180°,
    /// or full 0..360°).
    pub fn sample_normalised(&self, theta_deg: f32, phi_deg: f32) -> f32 {
        if self.max_candela <= 0.0 || self.vertical_angles.is_empty() {
            return 0.0;
        }
        let phi_wrapped = phi_deg.rem_euclid(360.0);
        let h_max = *self.horizontal_angles.last().unwrap_or(&0.0);
        let phi = if self.horizontal_angles.len() == 1 || h_max <= 0.0 {
            0.0
        } else if h_max <= 90.0 + 1e-3 {
            // Quadrant symmetry: fold 0..360 -> 0..180 -> 0..90.
            let p = if phi_wrapped > 180.0 {
                360.0 - phi_wrapped
            } else {
                phi_wrapped
            };
            if p > 90.0 {
                180.0 - p
            } else {
                p
            }
        } else if h_max <= 180.0 + 1e-3 {
            // Bilateral symmetry: fold 0..360 -> 0..180.
            if phi_wrapped > 180.0 {
                360.0 - phi_wrapped
            } else {
                phi_wrapped
            }
        } else {
            phi_wrapped
        };

        let (v0, v1, vt) = find_bracket(&self.vertical_angles, theta_deg);
        let (h0, h1, ht) = find_bracket(&self.horizontal_angles, phi);
        let nv = self.vertical_angles.len();
        let c00 = self.candela[h0 * nv + v0];
        let c01 = self.candela[h0 * nv + v1];
        let c10 = self.candela[h1 * nv + v0];
        let c11 = self.candela[h1 * nv + v1];
        let c0 = c00 + (c01 - c00) * vt;
        let c1 = c10 + (c11 - c10) * vt;
        ((c0 + (c1 - c0) * ht) / self.max_candela).clamp(0.0, 1.0)
    }

    /// Bakes this profile into an `R8Unorm` `side x side` slice matching
    /// `light_incidence.wgsl`'s UV convention (`u = phi / 360°`, `v = theta / 90°`).
    pub fn bake_r8(&self, side: u32) -> Vec<u8> {
        let mut texels = Vec::with_capacity((side * side) as usize);
        for y in 0..side {
            let theta = ((y as f32 + 0.5) / side as f32) * 90.0;
            for x in 0..side {
                let phi = ((x as f32 + 0.5) / side as f32) * 360.0;
                let value = self.sample_normalised(theta, phi);
                texels.push((value * 255.0 + 0.5).clamp(0.0, 255.0) as u8);
            }
        }
        texels
    }
}

impl IesProfiles {
    /// Uploads `profiles` as a `D2Array` `R8Unorm` texture (one layer per
    /// profile, each `side x side`). Falls back to [`ies_stand_in`] if empty.
    pub fn from_profiles(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        side: u32,
        profiles: &[IesProfileData],
    ) -> Self {
        if profiles.is_empty() {
            return Self(ies_stand_in(device, queue));
        }
        let layers = profiles.len() as u32;
        let mut texels = Vec::with_capacity((side * side * layers) as usize);
        for profile in profiles {
            texels.extend(profile.bake_r8(side));
        }
        let texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("Lights IES Profiles"),
            size: wgpu::Extent3d {
                width: side,
                height: side,
                depth_or_array_layers: layers,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::R8Unorm,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
            texture_binding_view_dimension: None,
        });
        queue.write_texture(
            texture.as_image_copy(),
            &texels,
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(side),
                rows_per_image: Some(side),
            },
            wgpu::Extent3d {
                width: side,
                height: side,
                depth_or_array_layers: layers,
            },
        );
        Self(texture.create_view(&wgpu::TextureViewDescriptor {
            dimension: Some(wgpu::TextureViewDimension::D2Array),
            ..Default::default()
        }))
    }
}

/// Side of [`ies_stand_in`]'s layers.
const STAND_IN_SIZE: u32 = 32;

/// What a reader binds without [`IesProfiles`]: 32x32, two layers. Layer 0
/// a spotlight's profile (bright centre, gaussian falloff), layer 1 a
/// checkerboard light function (alternating 4-texel squares). Every reader
/// makes its own from this one definition, so they sample the same values.
pub fn ies_stand_in(device: &wgpu::Device, queue: &wgpu::Queue) -> wgpu::TextureView {
    let side = STAND_IN_SIZE;
    let mut texels = Vec::with_capacity((side * side * 2) as usize);
    for y in 0..side {
        for x in 0..side {
            let u = (x as f32 + 0.5) / side as f32 * 2.0 - 1.0;
            let v = (y as f32 + 0.5) / side as f32 * 2.0 - 1.0;
            let gaussian = (-(u * u + v * v) * 4.0).exp();
            texels.push((gaussian.clamp(0.0, 1.0) * 255.0) as u8);
        }
    }
    for y in 0..side {
        for x in 0..side {
            texels.push(if ((x / 4) + (y / 4)) & 1 == 0 {
                255
            } else {
                40
            });
        }
    }
    let texture = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("Lights IES stand-in"),
        size: wgpu::Extent3d {
            width: side,
            height: side,
            depth_or_array_layers: 2,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::R8Unorm,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
        texture_binding_view_dimension: None,
    });
    queue.write_texture(
        texture.as_image_copy(),
        &texels,
        wgpu::TexelCopyBufferLayout {
            offset: 0,
            bytes_per_row: Some(side),
            rows_per_image: Some(side),
        },
        wgpu::Extent3d {
            width: side,
            height: side,
            depth_or_array_layers: 2,
        },
    );
    texture.create_view(&wgpu::TextureViewDescriptor {
        dimension: Some(wgpu::TextureViewDimension::D2Array),
        ..Default::default()
    })
}

/// The sampler `light_incidence` reads the profiles with (`ies_sampler`):
/// linear, wrapping around the axis, clamped along it.
pub fn ies_sampler(device: &wgpu::Device) -> wgpu::Sampler {
    device.create_sampler(&wgpu::SamplerDescriptor {
        label: Some("Lights IES sampler"),
        min_filter: wgpu::FilterMode::Linear,
        mag_filter: wgpu::FilterMode::Linear,
        mipmap_filter: wgpu::MipmapFilterMode::Linear,
        address_mode_u: wgpu::AddressMode::Repeat,
        address_mode_v: wgpu::AddressMode::ClampToEdge,
        ..Default::default()
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_symmetric_ies_and_bakes_r8() {
        let src = "\
IESNA:LM-63-2002
[TEST] Unit spotlight
TILT=NONE
1 1000 1.0 3 1 1 2 0.1 0.1 0.1
1.0 1.0 15.0
0 45 90
0
1000 500 0
";
        let data = parse_ies(src).expect("valid symmetric IES");
        assert_eq!(data.vertical_angles, vec![0.0, 45.0, 90.0]);
        assert_eq!(data.horizontal_angles, vec![0.0]);
        assert!((data.max_candela - 1000.0).abs() < 1e-5);
        assert!((data.sample_normalised(0.0, 123.0) - 1.0).abs() < 1e-5);
        assert!((data.sample_normalised(45.0, 270.0) - 0.5).abs() < 1e-5);
        assert!((data.sample_normalised(22.5, 0.0) - 0.75).abs() < 1e-5);
        assert!((data.sample_normalised(90.0, 0.0) - 0.0).abs() < 1e-5);
        let texels = data.bake_r8(16);
        assert_eq!(texels.len(), 256);
        // Row 0 is near theta=0 (bright), last row near theta=90 (dark).
        assert!(texels[0] > 230);
        assert!(texels[15 * 16] < 25);
    }

    #[test]
    fn parses_quadrant_and_tilt_include_symmetry() {
        let src = "\
IESNA91
TILT=INCLUDE
1
2
0 90
1.0 0.9
1 1000 2.0 2 2 1 1 0 0 0
0.5 1.0 10.0
0 90
0 90
400 100
200 0
";
        let data = parse_ies(src).expect("valid quadrant IES with TILT=INCLUDE");
        // multiplier 2.0 * ballast 0.5 = 1.0 -> peak 400
        assert!((data.max_candela - 400.0).abs() < 1e-5);
        // phi=0 -> 1.0 at nadir; phi=90 -> 0.5; phi=270 folds to 90 -> 0.5; phi=180 folds to 0 -> 1.0
        assert!((data.sample_normalised(0.0, 0.0) - 1.0).abs() < 1e-5);
        assert!((data.sample_normalised(0.0, 90.0) - 0.5).abs() < 1e-5);
        assert!((data.sample_normalised(0.0, 180.0) - 1.0).abs() < 1e-5);
        assert!((data.sample_normalised(0.0, 270.0) - 0.5).abs() < 1e-5);
    }

    #[test]
    fn rejects_malformed_ies() {
        assert_eq!(parse_ies("no tilt here"), Err(IesParseError::MissingTilt));
        assert_eq!(
            parse_ies("TILT=external.dat\n"),
            Err(IesParseError::UnsupportedTiltFile)
        );
        assert!(matches!(
            parse_ies("TILT=NONE\n1 1000 1 0 1 1 1 0 0 0 1 1 1\n"),
            Err(IesParseError::InvalidGrid {
                vertical: 0,
                horizontal: 1
            })
        ));
    }
}
