//! The file a level's bake is in: the bake ([`helio_pass_baked_light::Bake`]) behind what
//! it was made of.

use std::path::{Path, PathBuf};

use engine_fs::virtual_fs;
use helio_pass_baked_light::{Bake, Layout};
use serde::{Deserialize, Serialize};

use crate::BakedLightingPath;

const MAGIC: [u8; 8] = *b"PLIGHT\x02\0";

const FORMAT: bincode::config::Configuration = bincode::config::standard();

/// A level's baked light.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct LevelBake {
    /// The level's lights, surfaces and captures as they were
    /// ([`crate::extract::inputs`]).
    pub inputs: u64,
    pub light: Bake,
    /// The lightmap layouts of meshes that come without one.
    pub layouts: Vec<MeshLayout>,
    /// The objects whose mesh has one of `layouts`, by component instance.
    pub laid_out: Vec<(u128, u32)>,
}

/// A lightmap layout made for a mesh.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct MeshLayout {
    /// The mesh's own geometry ([`meshes_component::MeshGeometryKey`]): another
    /// of the same name fits no layout made for this one.
    pub mesh: u128,
    /// The key of the mesh with this layout.
    pub key: u128,
    pub layout: Layout,
}

impl LevelBake {
    pub fn to_bytes(&self) -> Result<Vec<u8>, String> {
        let layouts = bincode::serde::encode_to_vec((&self.layouts, &self.laid_out), FORMAT);
        let layouts = lz4_flex::compress_prepend_size(&layouts.map_err(|e| e.to_string())?);
        let light = self.light.to_bytes()?;
        let split = layouts.len() as u64;
        let head = [self.inputs, split].map(u64::to_le_bytes).concat();
        Ok([&MAGIC[..], &head, &layouts, &light].concat())
    }

    pub fn from_bytes(bytes: &[u8]) -> Result<Self, String> {
        let parts = || {
            let rest = bytes.strip_prefix(&MAGIC)?;
            let (inputs, rest) = rest.split_first_chunk()?;
            let (split, rest) = rest.split_first_chunk()?;
            let split = usize::try_from(u64::from_le_bytes(*split)).ok()?;
            let (layouts, light) = rest.split_at_checked(split)?;
            Some((u64::from_le_bytes(*inputs), layouts, light))
        };
        let (inputs, layouts, light) =
            parts().ok_or("not a level's baked light, or of another version")?;
        let layouts = lz4_flex::decompress_size_prepended(layouts).map_err(|e| e.to_string())?;
        let ((layouts, laid_out), _): ((Vec<MeshLayout>, Vec<(u128, u32)>), _) =
            bincode::serde::decode_from_slice(&layouts, FORMAT).map_err(|e| e.to_string())?;
        if laid_out.iter().any(|(_, at)| *at as usize >= layouts.len()) {
            return Err("its layouts are not whole".into());
        }
        Ok(Self {
            inputs,
            light: Bake::from_bytes(light)?,
            layouts,
            laid_out,
        })
    }
}

/// Where the open project has `asset`.
pub fn full_path(asset: &str) -> Option<PathBuf> {
    let asset = asset.trim();
    let root = engine_state::get_project_path()?;
    (!asset.is_empty()).then(|| Path::new(&root).join(asset))
}

/// A file for a bake that has none yet.
pub fn new_path() -> BakedLightingPath {
    let [extension, ..] = BakedLightingPath::EXTENSIONS else {
        unreachable!("it has one");
    };
    let id = pulsar_scene_model::attachments::ComponentInstanceId::new();
    BakedLightingPath::from(format!("lighting/{id}.{extension}"))
}

pub fn read(path: &Path) -> Result<LevelBake, String> {
    LevelBake::from_bytes(&virtual_fs::read_file(path).map_err(|error| error.to_string())?)
}

pub fn write(path: &Path, bake: &LevelBake) -> Result<(), String> {
    let bytes = bake.to_bytes()?;
    path.parent()
        .map_or(Ok(()), virtual_fs::create_dir_all)
        .and_then(|()| virtual_fs::write_file_atomically(path, &bytes))
        .map_err(|error| format!("{}: {error}", path.display()))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_bake_reads_back_and_other_files_do_not() {
        let bake = LevelBake {
            inputs: 7,
            light: Bake::default(),
            layouts: vec![MeshLayout {
                mesh: 1,
                key: 2,
                layout: Layout::default(),
            }],
            laid_out: vec![(3, 0)],
        };
        let bytes = bake.to_bytes().unwrap();
        assert_eq!(LevelBake::from_bytes(&bytes), Ok(bake));
        assert!(LevelBake::from_bytes(&bytes[..12]).is_err());
        assert!(LevelBake::from_bytes(b"something else entirely").is_err());
    }
}
