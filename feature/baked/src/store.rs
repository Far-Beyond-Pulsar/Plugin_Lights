//! A finished bake ([`Bake`]) and its bytes.

use glam::Vec3;
use helio_mesh_api::LightmapRegion;
use serde::{Deserialize, Serialize};

use crate::scene::SurfaceKey;

/// Light in one texel, `Rgb9e5Ufloat`.
pub(crate) type Light = u32;

/// A level's baked lighting: what a host stores with the level and gives a
/// renderer ([`crate::BakedData::upload`]).
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Bake {
    /// The lightmap's texels a metre of surface: what was asked for, or fewer
    /// where the atlas holds no more.
    pub texels_per_metre: f32,
    /// Surfaces without a lightmap: their UVs (UV1) are missing or overlap.
    pub skipped: Vec<SurfaceKey>,
    pub(crate) lightmap: Option<Lightmap>,
    pub(crate) cubes: Option<Cubes>,
}

/// The atlas, in rows: irradiance over pi.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub(crate) struct Lightmap {
    pub size: [u32; 2],
    #[serde(with = "regions")]
    pub regions: Vec<(SurfaceKey, LightmapRegion)>,
    /// What bounces, and what the sky and emitting surfaces no light sampler
    /// draws give.
    pub light: Vec<Light>,
    /// What emitting surfaces a light sampler draws give, for a frame whose
    /// pixels do not sample them.
    pub emitters: Option<Vec<Light>>,
}

/// The captures' prefiltered cubes: each capture's mips, each mip's faces in
/// rows.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub(crate) struct Cubes {
    pub face: u32,
    pub captures: Vec<u128>,
    pub texels: Vec<Light>,
}

/// `LightmapRegion` as plain numbers.
mod regions {
    use super::*;
    use serde::{Deserializer, Serializer};

    type Rows = Vec<(SurfaceKey, [f32; 8])>;

    pub fn serialize<S: Serializer>(
        regions: &[(SurfaceKey, LightmapRegion)],
        to: S,
    ) -> Result<S::Ok, S::Error> {
        let rows: Rows = regions
            .iter()
            .map(|(key, region)| (*key, bytemuck::cast(*region)))
            .collect();
        rows.serialize(to)
    }

    pub fn deserialize<'de, D: Deserializer<'de>>(
        from: D,
    ) -> Result<Vec<(SurfaceKey, LightmapRegion)>, D::Error> {
        let rows = Rows::deserialize(from)?.into_iter();
        Ok(rows
            .map(|(key, region)| (key, bytemuck::cast(region)))
            .collect())
    }
}

/// Before every bake's bytes: what they are, and the format's version.
const MAGIC: [u8; 8] = *b"PBAKE\0\0\x01";
const FORMAT: bincode::config::Configuration<
    bincode::config::LittleEndian,
    bincode::config::Fixint,
> = bincode::config::legacy();

impl Bake {
    /// A bake from a producer's linear light: a lightmap's size, regions and
    /// texels, and the cubes' face size with each cube's texels, every mip.
    pub(crate) fn from_parts(
        lightmap: Option<([u32; 2], Vec<(SurfaceKey, LightmapRegion)>, Vec<Vec3>)>,
        cubes: Option<(u32, Vec<Vec<Vec3>>)>,
    ) -> Self {
        Self {
            texels_per_metre: 0.0,
            skipped: Vec::new(),
            lightmap: lightmap.map(|(size, regions, light)| Lightmap {
                size,
                regions,
                light: encode(&light),
                emitters: None,
            }),
            cubes: cubes.map(|(face, cubes)| Cubes {
                face,
                captures: (0..cubes.len() as u128).collect(),
                texels: cubes.iter().flat_map(|cube| encode(cube)).collect(),
            }),
        }
    }

    /// Whether it holds anything to show.
    pub fn is_empty(&self) -> bool {
        self.lightmap.is_none() && self.cubes.is_none()
    }

    /// The captures with a cube, each with its layer of the cube array.
    pub fn capture_layers(&self) -> impl Iterator<Item = (u128, u32)> + '_ {
        let captures = self.cubes.iter().flat_map(|cubes| &cubes.captures);
        captures.copied().zip(1..)
    }

    /// The objects with a lightmap, an entry a section.
    pub fn surfaces(&self) -> impl Iterator<Item = SurfaceKey> + '_ {
        let regions = self.lightmap.iter().flat_map(|lightmap| &lightmap.regions);
        regions.map(|(key, _)| *key)
    }

    /// What it takes on the GPU, in bytes.
    pub fn gpu_bytes(&self) -> u64 {
        let lightmap = self
            .lightmap
            .iter()
            .map(|lightmap| lightmap.light.len() + lightmap.emitters.as_ref().map_or(0, Vec::len));
        let cubes = self.cubes.iter().map(|cubes| cubes.texels.len());
        4 * lightmap.chain(cubes).sum::<usize>() as u64
    }

    pub fn to_bytes(&self) -> Result<Vec<u8>, String> {
        let plain = bincode::serde::encode_to_vec(self, FORMAT).map_err(|e| e.to_string())?;
        let mut bytes = MAGIC.to_vec();
        bytes.extend(lz4_flex::compress_prepend_size(&plain));
        Ok(bytes)
    }

    /// Reads [`Self::to_bytes`] back. Bytes that are no bake of this version,
    /// or whose parts do not fit each other, are refused.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, String> {
        let packed = bytes
            .strip_prefix(&MAGIC)
            .ok_or("not a bake of this version")?;
        let plain = lz4_flex::decompress_size_prepended(packed).map_err(|e| e.to_string())?;
        let (bake, _): (Self, _) =
            bincode::serde::decode_from_slice(&plain, FORMAT).map_err(|e| e.to_string())?;
        let whole = bake.lightmap.as_ref().is_none_or(Lightmap::is_whole)
            && bake.cubes.as_ref().is_none_or(Cubes::is_whole);
        whole.then_some(bake).ok_or("its parts do not fit".into())
    }
}

impl Lightmap {
    fn is_whole(&self) -> bool {
        let texels = u64::from(self.size[0]) * u64::from(self.size[1]);
        let fits = |light: &Vec<Light>| light.len() as u64 == texels;
        texels > 0 && fits(&self.light) && self.emitters.as_ref().is_none_or(fits)
    }
}

impl Cubes {
    fn is_whole(&self) -> bool {
        self.face.is_power_of_two()
            && self.face <= 1 << 12
            && !self.captures.is_empty()
            && self.texels.len() == self.captures.len() * self.cube_texels()
    }

    /// Texels of one capture's cube, every mip.
    pub fn cube_texels(&self) -> usize {
        (0..crate::cubes::mips(self.face))
            .map(|mip| 6 * (self.face >> mip).pow(2) as usize)
            .sum()
    }
}

/// `light` as `Rgb9e5Ufloat`: nine bits a channel under one exponent.
pub(crate) fn encode(light: &[Vec3]) -> Vec<Light> {
    light.iter().map(|light| rgb9e5(*light)).collect()
}

fn rgb9e5(light: Vec3) -> u32 {
    const MOST: f32 = 65408.0;
    let light = light.clamp(Vec3::ZERO, Vec3::splat(MOST));
    let largest = light.max_element();
    if largest.is_nan() || largest < f32::powi(2.0, -25) {
        return 0;
    }
    let mut exponent = (largest.log2().floor() as i32).max(-16) + 16;
    let step = |exponent: i32| f32::powi(2.0, exponent - 24);
    if (largest / step(exponent)).round() >= 512.0 {
        exponent += 1;
    }
    let [r, g, b] = (light / step(exponent))
        .round()
        .to_array()
        .map(|x| x as u32);
    r | (g << 9) | (b << 18) | ((exponent as u32) << 27)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn decode(texel: u32) -> Vec3 {
        let step = f32::powi(2.0, (texel >> 27) as i32 - 24);
        Vec3::new(
            (texel & 511) as f32,
            (texel >> 9 & 511) as f32,
            (texel >> 18 & 511) as f32,
        ) * step
    }

    #[test]
    fn light_keeps_nine_bits() {
        for light in [
            Vec3::ONE,
            Vec3::new(0.001, 0.5, 0.2499),
            Vec3::new(511.9, 3.0, 0.0),
            Vec3::new(65000.0, 1.0, 40000.0),
            Vec3::splat(1e-6),
        ] {
            let error = (decode(rgb9e5(light)) - light).abs().max_element();
            let light = light.max_element();
            assert!(error <= light / 511.0 + 3e-8, "{light}: {error}");
        }
        assert_eq!(rgb9e5(Vec3::splat(-1.0)), 0);
        assert_eq!(
            rgb9e5(Vec3::splat(f32::INFINITY)),
            rgb9e5(Vec3::splat(65408.0))
        );
    }

    #[test]
    fn a_bake_reads_back_and_a_torn_one_does_not() {
        let key = SurfaceKey {
            object: 1 << 100,
            section: 3,
        };
        let bake = Bake {
            texels_per_metre: 5.0,
            skipped: vec![key],
            lightmap: Some(Lightmap {
                size: [2, 1],
                regions: vec![(key, LightmapRegion::default())],
                light: vec![1, 2],
                emitters: None,
            }),
            cubes: Some(Cubes {
                face: 2,
                captures: vec![7],
                texels: vec![9; 30],
            }),
        };
        let bytes = bake.to_bytes().unwrap();
        assert_eq!(Bake::from_bytes(&bytes).as_ref(), Ok(&bake));
        assert_eq!(bake.capture_layers().collect::<Vec<_>>(), [(7, 1)]);
        assert!(Bake::from_bytes(&bytes[..bytes.len() - 4]).is_err());
        assert!(Bake::from_bytes(b"something else").is_err());
        let mut short = bake;
        short.lightmap.as_mut().unwrap().light.pop();
        assert!(Bake::from_bytes(&short.to_bytes().unwrap()).is_err());
    }
}
