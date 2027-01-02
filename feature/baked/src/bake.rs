//! The lightmap and reflection-probe builders, and baking with them on a
//! renderer's device.

use std::sync::Arc;

use pulsar_nebula::bakers::core::{NullReporter, SceneGeometry};
use pulsar_nebula::bakers::light::LightmapBaker;
use pulsar_nebula::baking::{self, Bake, BakeError, Cards, Split};
use pulsar_nebula::proto::LaneKind;
use pulsar_nebula::{Builder, Input, JobContext, NamedOutput, Resources, ResultStore};
use serde::{Deserialize, Serialize};

use crate::config::LightBakeConfig;
use crate::data::BakedData;
use crate::{Bake as Baked, LightmapConfig, ProbeConfig, SurfaceKey};
use glam::Vec3;
use helio_mesh_api::{baked_object_row, LightmapRegion};

/// The rows one workgroup of the lightmap shader bakes.
const ROWS_PER_GROUP: u32 = 8;

/// The builders of the light bakes, which the plugin's root registers so that
/// hosts that look them up (a cluster's agents) have them:
///
/// - `bake.lightmap`: a `(SceneGeometry, LightmapConfig)` in, the atlas and its
///   regions out. Indirect light only, whatever the settings' `direct` says:
///   direct light stays the lights' own at runtime (dynamic, shadowed by the
///   shadow maps), and baking it too would count it twice.
/// - `bake.lightmap.piece` bakes a band of the atlas's rows, and
///   `bake.lightmap.merge` puts the bands together. The bands meet, so they are
///   all baked on one kind of card.
/// - `bake.probes`: a `(SceneGeometry, positions, ProbeConfig)` in, each
///   position's cube mip chain out. A probe is baked on one card, so its
///   pieces are the same builder on a part of the positions, and
///   `bake.probes.merge` puts them together.
pub fn builders(origin: &'static str) -> [Builder; 5] {
    [
        lightmap_builder(origin),
        lightmap_piece_builder(origin),
        lightmap_merge_builder(origin),
        probes_builder(origin),
        probes_merge_builder(origin),
    ]
}

const fn lightmap_builder(origin: &'static str) -> Builder {
    Builder {
        origin,
        id: "bake.lightmap",
        version: 2,
        lane: LaneKind::Gpu,
        build: build_lightmap,
    }
}

const fn lightmap_piece_builder(origin: &'static str) -> Builder {
    Builder {
        origin,
        id: "bake.lightmap.piece",
        version: 2,
        lane: LaneKind::Gpu,
        build: build_lightmap_piece,
    }
}

const fn lightmap_merge_builder(origin: &'static str) -> Builder {
    Builder {
        origin,
        id: "bake.lightmap.merge",
        version: 2,
        lane: LaneKind::Cpu,
        build: merge_lightmap,
    }
}

const fn probes_builder(origin: &'static str) -> Builder {
    Builder {
        origin,
        id: "bake.probes",
        version: 1,
        lane: LaneKind::Gpu,
        build: build_probes,
    }
}

const fn probes_merge_builder(origin: &'static str) -> Builder {
    Builder {
        origin,
        id: "bake.probes.merge",
        version: 1,
        lane: LaneKind::Cpu,
        build: merge_probes,
    }
}

/// The builders a bake on this device runs, the same as [`builders`] gives.
const ENGINE: &str = env!("CARGO_PKG_NAME");
static LIGHTMAP: Builder = lightmap_builder(ENGINE);
static LIGHTMAP_PIECE: Builder = lightmap_piece_builder(ENGINE);
static LIGHTMAP_MERGE: Builder = lightmap_merge_builder(ENGINE);
static PROBES: Builder = probes_builder(ENGINE);
static PROBES_MERGE: Builder = probes_merge_builder(ENGINE);

/// The input of `bake.lightmap.piece`: the scene, the settings, the band's
/// first row and row count, and the kind of card the band is baked for, so
/// that a kept band of another kind is not taken for it.
type PieceInput = (SceneGeometry, LightmapConfig, u32, u32, Option<String>);

/// A band of the atlas, and the adapter that baked it.
#[derive(Serialize, Deserialize)]
struct LightmapPiece {
    adapter: String,
    first_row: u32,
    /// The band: `height` is its rows.
    lightmap: CachedLightmap,
}

/// A lightmap atlas as its builder makes it.
#[derive(Serialize, Deserialize)]
pub(crate) struct CachedLightmap {
    pub width: u32,
    pub height: u32,
    /// `true` = RGBA32F (4 × f32/texel), `false` = RGBA16F (4 × f16/texel).
    pub is_f32: bool,
    pub texels: Vec<u8>,
    pub atlas_regions: Vec<CachedAtlasRegion>,
}

/// One mesh's region of the lightmap atlas.
#[derive(Serialize, Deserialize, Clone)]
pub(crate) struct CachedAtlasRegion {
    /// The mesh's id (`BakeMesh::id`).
    pub mesh_id: [u8; 16],
    /// Top-left corner in atlas UV space `[0, 1]`.
    pub uv_offset: [f32; 2],
    /// Width/height in atlas UV space.
    pub uv_scale: [f32; 2],
}

/// Every reflection probe of a bake, concatenated.
#[derive(Serialize, Deserialize)]
pub(crate) struct CachedProbes {
    pub face_resolution: u32,
    pub mip_levels: u32,
    pub is_rgbe: bool,
    /// Concatenated face data: probe count × `bytes_per_probe` bytes.
    pub face_data: Vec<u8>,
    pub bytes_per_probe: usize,
    /// Baked positions, in the order of the probes in `face_data`.
    pub positions: Vec<[f32; 3]>,
}

/// Bake the rows `rows` of the atlas: `(first, count)`, or all of it.
fn bake_rows(
    job: &JobContext<'_>,
    resources: &Resources,
    scene: &SceneGeometry,
    mut config: LightmapConfig,
    rows: Option<(u32, u32)>,
) -> Result<(CachedLightmap, String), String> {
    config.direct = false;
    let context = baking::context(resources)?;
    let res = LightmapBaker::resolution(&config);
    let (first, count) = rows.unwrap_or((0, res));
    job.log(format!(
        "Baking indirect lightmap ({count} rows of {res}×{res}, {}spp, {} bounces)",
        config.samples_per_texel, config.bounce_count
    ));
    let out = LightmapBaker::bake_rows(
        scene,
        &config,
        &context,
        first..first + count,
        &NullReporter,
    )
    .map_err(|e| e.to_string())?;
    let lightmap = CachedLightmap {
        width: out.resolution,
        height: count,
        is_f32: config.hdr_output,
        atlas_regions: out
            .atlas_regions
            .iter()
            .map(|r| CachedAtlasRegion {
                mesh_id: *r.mesh_id.as_bytes(),
                uv_offset: r.uv_offset,
                uv_scale: r.uv_scale,
            })
            .collect(),
        texels: out.texels,
    };
    Ok((lightmap, context.adapter_info.name))
}

fn build_lightmap(
    job: &JobContext<'_>,
    resources: &Resources,
    input: &[u8],
) -> Result<Vec<u8>, String> {
    let (scene, config): (SceneGeometry, LightmapConfig) = baking::decode(input)?;
    let (lightmap, _) = bake_rows(job, resources, &scene, config, None)?;
    baking::encode(&lightmap)
}

fn build_lightmap_piece(
    job: &JobContext<'_>,
    resources: &Resources,
    input: &[u8],
) -> Result<Vec<u8>, String> {
    let (scene, config, first_row, rows, _card): PieceInput = baking::decode(input)?;
    let (lightmap, adapter) = bake_rows(job, resources, &scene, config, Some((first_row, rows)))?;
    baking::encode(&LightmapPiece {
        adapter,
        first_row,
        lightmap,
    })
}

/// Put the bands of an atlas, in row order, together.
fn merge_lightmap(
    job: &JobContext<'_>,
    _resources: &Resources,
    _input: &[u8],
) -> Result<Vec<u8>, String> {
    let mut whole: Option<(String, CachedLightmap)> = None;
    for bytes in job.needed() {
        let piece: LightmapPiece = baking::decode(bytes)?;
        let next_row = whole.as_ref().map_or(0, |(_, atlas)| atlas.height);
        if piece.first_row != next_row {
            return Err(format!("the band at row {next_row} is missing"));
        }
        match &mut whole {
            None => whole = Some((piece.adapter, piece.lightmap)),
            Some((adapter, atlas)) => {
                // Two kinds of card may round differently, which would show
                // where their bands meet.
                if *adapter != piece.adapter {
                    return Err(format!(
                        "the bands were baked on different cards ({adapter}, {})",
                        piece.adapter
                    ));
                }
                atlas.height += piece.lightmap.height;
                atlas.texels.extend(piece.lightmap.texels);
            }
        }
    }
    match whole {
        Some((_, atlas)) if atlas.height == atlas.width => baking::encode(&atlas),
        _ => Err("the atlas lacks rows".to_owned()),
    }
}

/// Put the probes of the pieces together, in the order of the pieces.
fn merge_probes(
    job: &JobContext<'_>,
    _resources: &Resources,
    _input: &[u8],
) -> Result<Vec<u8>, String> {
    let mut whole: Option<CachedProbes> = None;
    for bytes in job.needed() {
        let piece: CachedProbes = baking::decode(bytes)?;
        match &mut whole {
            None => whole = Some(piece),
            Some(probes) => {
                if probes.bytes_per_probe != piece.bytes_per_probe {
                    return Err("the pieces disagree on the size of a probe".to_owned());
                }
                probes.positions.extend(piece.positions);
                probes.face_data.extend(piece.face_data);
            }
        }
    }
    baking::encode(&whole.ok_or("no pieces to merge")?)
}

fn build_probes(
    job: &JobContext<'_>,
    resources: &Resources,
    input: &[u8],
) -> Result<Vec<u8>, String> {
    let (scene, positions, config): (SceneGeometry, Vec<[f32; 3]>, ProbeConfig) =
        baking::decode(input)?;
    let context = baking::context(resources)?;
    job.log(format!(
        "Baking {} probe(s) ({}px faces, {} mips)",
        positions.len(),
        config.face_resolution,
        config.specular_mip_levels
    ));
    let mut probes = CachedProbes {
        face_resolution: config.face_resolution,
        mip_levels: config.specular_mip_levels,
        is_rgbe: false,
        face_data: Vec::new(),
        bytes_per_probe: 0,
        positions,
    };
    for (i, position) in probes.positions.iter().enumerate() {
        let (reflection, _irradiance) =
            pollster::block_on(pulsar_nebula::bakers::probe::ProbeBaker::bake_at(
                glam::Vec3::from(*position),
                &scene,
                &config,
                &context,
                &NullReporter,
            ))
            .map_err(|e| e.to_string())?;
        if i == 0 {
            probes.bytes_per_probe = reflection.face_data.len();
            probes.face_resolution = reflection.face_resolution;
            probes.mip_levels = reflection.mip_levels;
            probes.is_rgbe = reflection.is_rgbe;
        }
        probes.face_data.extend_from_slice(&reflection.face_data);
    }
    baking::encode(&probes)
}

fn lightmap_input(scene: &SceneGeometry, config: &LightmapConfig) -> Result<Vec<u8>, BakeError> {
    baking::encode(&(scene, config)).map_err(BakeError)
}

/// The atlas cut into bands for `cards`.
fn split_lightmap<'a>(
    scene: &'a SceneGeometry,
    config: &'a LightmapConfig,
    cards: Cards,
) -> Split<'a> {
    let res = LightmapBaker::resolution(config);
    let requirements = cards.requirements().clone();
    // Whole workgroups of rows, so that no band does a part of one.
    let groups = res.div_ceil(ROWS_PER_GROUP);
    let pieces = cards.pieces(groups);
    let inputs = (0..pieces)
        .map(|n| {
            let first = groups * n / pieces * ROWS_PER_GROUP;
            let end = (groups * (n + 1) / pieces * ROWS_PER_GROUP).min(res);
            let card = requirements.gpu.clone();
            Input::lazy(move || baking::encode(&(scene, config, first, end - first, card)))
        })
        .collect();
    Split {
        piece: &LIGHTMAP_PIECE,
        inputs,
        merge: &LIGHTMAP_MERGE,
        merge_input: Vec::new(),
        requirements,
    }
}

/// The probes cut into runs of positions for `cards`.
fn split_probes<'a>(
    scene: &'a SceneGeometry,
    positions: &'a [[f32; 3]],
    config: &'a ProbeConfig,
    cards: Cards,
) -> Split<'a> {
    let count = positions.len() as u32;
    let pieces = cards.pieces(count);
    let inputs = (0..pieces)
        .map(|n| {
            let part =
                &positions[(count * n / pieces) as usize..(count * (n + 1) / pieces) as usize];
            Input::lazy(move || baking::encode(&(scene, part, config)))
        })
        .collect();
    Split {
        piece: &PROBES,
        inputs,
        merge: &PROBES_MERGE,
        merge_input: Vec::new(),
        requirements: cards.requirements().clone(),
    }
}

/// Bake what `config` asks for of `scene`'s light, on the renderer's device,
/// and upload it there. Blocks until done.
///
/// A bake whose result the config's store holds for the same inputs (the
/// scene, the settings, the builder's version) is read from it without GPU
/// work; any other is baked and stored. Without a store every bake runs. Each
/// bake is a job in Nebula's GPU lane, so bakes from different places queue
/// instead of sharing the card. On a cluster with several cards a bake is cut
/// into pieces, and comes out as it would have whole.
pub fn run_bake_blocking(
    device: &Arc<wgpu::Device>,
    queue: &Arc<wgpu::Queue>,
    scene: &SceneGeometry,
    config: &LightBakeConfig,
) -> Result<BakedData, BakeError> {
    bake_across(device, queue, scene, config, &Cards::available)
}

/// [`run_bake_blocking`] across the cards `cards` gives, of one kind when
/// asked for `true`.
fn bake_across(
    device: &Arc<wgpu::Device>,
    queue: &Arc<wgpu::Queue>,
    scene: &SceneGeometry,
    config: &LightBakeConfig,
    cards: &dyn Fn(bool) -> Cards,
) -> Result<BakedData, BakeError> {
    // A lightmap needs a mesh with lightmap UVs (UV1); without one there is
    // nothing to bake into it.
    let lightmapped = scene.meshes.iter().any(|mesh| mesh.lightmap_uvs.is_some());
    if config.lightmap.is_some() && !lightmapped {
        log::warn!(
            "[baked-light] '{}': no mesh carries lightmap UVs (UV1); no lightmap baked",
            config.scene_name
        );
    }

    let name = &config.scene_name;
    let store_of = |pass: &str| {
        let store = config.store.as_deref()?;
        Some(NamedOutput::new(store, format!("{name}_{pass}")))
    };
    let (lightmap_store, probes_store) = (store_of("lightmap"), store_of("probes"));
    let mut bakes = Vec::new();
    let lightmap = config.lightmap.as_ref().filter(|_| lightmapped);
    if let Some(settings) = lightmap {
        bakes.push(Bake {
            title: format!("Lightmap: {name}"),
            whole: &LIGHTMAP,
            input: lightmap_input(scene, settings)?,
            store: lightmap_store.as_ref().map(|s| s as &dyn ResultStore),
            split: Some(Box::new(move || {
                split_lightmap(scene, settings, cards(true))
            })),
        });
    }
    if let Some(spec) = &config.probes {
        bakes.push(Bake {
            title: format!("Probes: {name}"),
            whole: &PROBES,
            input: baking::encode(&(scene, &spec.positions, &spec.config)).map_err(BakeError)?,
            store: probes_store.as_ref().map(|s| s as &dyn ResultStore),
            split: Some(Box::new(move || {
                split_probes(scene, &spec.positions, &spec.config, cards(false))
            })),
        });
    }

    let mut made = baking::bake(bakes, &baking::resources(device, queue))?.into_iter();
    let lightmap = lightmap
        .and_then(|_| made.next())
        .map(|bytes| baking::decode(&bytes))
        .transpose();
    let probes = config
        .probes
        .as_ref()
        .and_then(|_| made.next())
        .map(|bytes| baking::decode(&bytes))
        .transpose();
    let bake = to_bake(lightmap.map_err(BakeError)?, probes.map_err(BakeError)?);
    let data = BakedData::upload(device, queue, &bake);
    // A builder's mesh id names its object's row.
    let rows = bake.surfaces().map(|key| (key, key.object as u32));
    data.place(device, queue, rows);
    Ok(data)
}

/// The builders' results as a [`Bake`]: one surface a mesh, named by its object
/// row, and a cube a probe position.
fn to_bake(lightmap: Option<CachedLightmap>, probes: Option<CachedProbes>) -> Baked {
    Baked::from_parts(
        lightmap.map(|lm| {
            let size = [lm.width, lm.height];
            let light: Vec<_> = rgb(&lm.texels, lm.is_f32)
                // The bakers give irradiance; the frame reads it over pi.
                .map(|light| light * std::f32::consts::FRAC_1_PI)
                .collect();
            let half = [0.5 / lm.width.max(1) as f32, 0.5 / lm.height.max(1) as f32];
            let regions = lm
                .atlas_regions
                .iter()
                .filter_map(|r| {
                    let key = SurfaceKey {
                        object: u128::from(baked_object_row(r.mesh_id)?),
                        section: 0,
                    };
                    let region = LightmapRegion {
                        offset: r.uv_offset,
                        scale: r.uv_scale,
                        clamp_min: [r.uv_offset[0] + half[0], r.uv_offset[1] + half[1]],
                        clamp_max: [
                            r.uv_offset[0] + r.uv_scale[0] - half[0],
                            r.uv_offset[1] + r.uv_scale[1] - half[1],
                        ],
                    };
                    Some((key, region))
                })
                .collect();
            (size, regions, light)
        }),
        probes
            .filter(|probes| !probes.positions.is_empty() && !probes.is_rgbe)
            .map(|probes| cubes_of(&probes)),
    )
}

/// The RGB of RGBA texels.
fn rgb(texels: &[u8], is_f32: bool) -> impl Iterator<Item = Vec3> + '_ {
    let size = if is_f32 { 16 } else { 8 };
    texels.chunks_exact(size).map(move |texel| {
        let channel = |c: usize| {
            if is_f32 {
                bytemuck::pod_read_unaligned::<f32>(&texel[4 * c..4 * c + 4])
            } else {
                half::f16::from_le_bytes([texel[2 * c], texel[2 * c + 1]]).to_f32()
            }
        };
        Vec3::new(channel(0), channel(1), channel(2))
    })
}

/// The probes' cubes with every mip down to one texel: the face size, and each
/// probe's texels. A mip the baker left out is averaged from the one above.
fn cubes_of(probes: &CachedProbes) -> (u32, Vec<Vec<Vec3>>) {
    let face = probes.face_resolution;
    let cubes = probes
        .face_data
        .chunks_exact(probes.bytes_per_probe.max(1))
        .map(|bytes| {
            let texels: Vec<Vec3> = rgb(bytes, true).collect();
            let mut cube: Vec<Vec3> = Vec::new();
            let (mut from, mut above) = (0, 0);
            for mip in 0..crate::cubes::mips(face) {
                let side = (face >> mip) as usize;
                let len = 6 * side * side;
                let start = cube.len();
                if mip < probes.mip_levels && from + len <= texels.len() {
                    cube.extend_from_slice(&texels[from..from + len]);
                    from += len;
                } else {
                    for i in 0..len {
                        let (f, x, y) = (i / (side * side), i % side, (i / side) % side);
                        let up = |dx: usize, dy: usize| {
                            cube[above + f * 4 * side * side + (2 * y + dy) * 2 * side + 2 * x + dx]
                        };
                        let sum = up(0, 0) + up(1, 0) + up(0, 1) + up(1, 1);
                        cube.push(sum * 0.25);
                    }
                }
                above = start;
            }
            cube
        })
        .collect();
    (face, cubes)
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;
    use std::sync::Mutex;

    use helio_mesh_api::bake_mesh_id;
    use pulsar_nebula::bakers::core::{BakeMesh, LightSource, LightSourceKind};
    use pulsar_nebula::proto::{BuildId, Event, EventKind, Graph, Outcome};
    use pulsar_nebula::ByteStore;

    use super::*;

    /// A store in memory.
    #[derive(Default)]
    struct Memory(Mutex<HashMap<String, Vec<u8>>>);

    impl ByteStore for Memory {
        fn read(&self, name: &str) -> Option<Vec<u8>> {
            self.0.lock().unwrap().get(name).cloned()
        }

        fn write(&self, name: &str, bytes: &[u8]) -> std::io::Result<()> {
            self.0
                .lock()
                .unwrap()
                .insert(name.to_owned(), bytes.to_vec());
            Ok(())
        }
    }

    /// A unit-normal quad over `[x0, x1] x [z0, z1]` at height `y`, facing
    /// `ny` (+1 up, -1 down), with UV1 over the whole quad when `uv1`.
    fn quad(
        id: uuid::Uuid,
        (x0, x1): (f32, f32),
        (z0, z1): (f32, f32),
        y: f32,
        ny: f32,
        uv1: bool,
    ) -> BakeMesh {
        let positions = vec![[x0, y, z0], [x1, y, z0], [x1, y, z1], [x0, y, z1]];
        let uvs = vec![[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]];
        BakeMesh {
            id,
            positions,
            normals: vec![[0.0, ny, 0.0]; 4],
            uvs: uvs.clone(),
            lightmap_uvs: uv1.then_some(uvs),
            indices: vec![0, 1, 2, 0, 2, 3],
            material_ids: vec![0; 2],
            world_transform: Default::default(),
        }
    }

    fn gpu() -> Option<(Arc<wgpu::Device>, Arc<wgpu::Queue>)> {
        let instance = wgpu::Instance::new(helio_core::wgpu_instance_descriptor());
        let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            ..Default::default()
        }))
        .ok()?;
        let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            required_limits: adapter.limits(),
            ..Default::default()
        }))
        .ok()?;
        Some((Arc::new(device), Arc::new(queue)))
    }

    /// The texels of `lightmap` as linear RGB.
    fn texels(lightmap: &CachedLightmap) -> Vec<[f32; 3]> {
        let floats: Vec<f32> = if lightmap.is_f32 {
            bytemuck::cast_slice(&lightmap.texels).to_vec()
        } else {
            bytemuck::cast_slice::<u8, u16>(&lightmap.texels)
                .iter()
                .map(|&bits| half::f16::from_bits(bits).to_f32())
                .collect()
        };
        floats
            .as_chunks::<4>()
            .0
            .iter()
            .map(|t| [t[0], t[1], t[2]])
            .collect()
    }

    /// Each lightmapped mesh is baked into its own atlas region, a mesh
    /// without UV1 gets none yet still bounces light, and nothing else
    /// lands in a region: floor A under a lit ceiling (no UV1) holds the
    /// ceiling's bounce, floor B far away in the dark holds none. Laying
    /// both floors over the whole atlas (the old bake) mixes them.
    #[test]
    fn each_lightmapped_mesh_bakes_into_its_own_region() {
        let Some((device, queue)) = gpu() else {
            eprintln!("no GPU adapter: skipped");
            return;
        };
        let mut scene = SceneGeometry::new();
        scene.add_mesh(quad(
            bake_mesh_id(3),
            (-1.0, 1.0),
            (-1.0, 1.0),
            0.0,
            1.0,
            true,
        ));
        scene.add_mesh(quad(
            uuid::Uuid::nil(),
            (-2.0, 2.0),
            (-2.0, 2.0),
            2.0,
            -1.0,
            false,
        ));
        scene.add_mesh(quad(
            bake_mesh_id(5),
            (99.0, 101.0),
            (-1.0, 1.0),
            0.0,
            1.0,
            true,
        ));
        scene.add_light(LightSource {
            kind: LightSourceKind::Point {
                position: [0.0, 1.0, 0.0],
                range: 3.0,
            },
            color: [1.0; 3],
            intensity: 10.0,
            bake_enabled: true,
            casts_shadows: true,
        });
        let store = Arc::new(Memory::default());
        let mut config = LightBakeConfig::fast("regions").with_store(store.clone());
        if let Some(lightmap) = config.lightmap.as_mut() {
            lightmap.resolution = 128;
            lightmap.samples_per_texel = 64;
        }
        let baked = run_bake_blocking(&device, &queue, &scene, &config).expect("bake");
        assert!(baked.has_lightmap());

        let input = lightmap_input(&scene, config.lightmap.as_ref().unwrap()).unwrap();
        let stored = NamedOutput::new(store.as_ref(), "regions_lightmap")
            .read(&LIGHTMAP.key(&input))
            .expect("the bake stored its lightmap");
        let lightmap: CachedLightmap = baking::decode(&stored).unwrap();

        // Two regions, side by side, keyed by the floors' object rows.
        let regions = &lightmap.atlas_regions;
        assert_eq!(regions.len(), 2, "only the UV1 meshes get regions");
        let region = |row: u32| {
            regions
                .iter()
                .find(|r| r.mesh_id == *bake_mesh_id(row).as_bytes())
                .unwrap_or_else(|| panic!("no region for row {row}"))
        };
        let (a, b) = (region(3), region(5));
        let disjoint = a.uv_offset[0] + a.uv_scale[0] <= b.uv_offset[0]
            || b.uv_offset[0] + b.uv_scale[0] <= a.uv_offset[0]
            || a.uv_offset[1] + a.uv_scale[1] <= b.uv_offset[1]
            || b.uv_offset[1] + b.uv_scale[1] <= a.uv_offset[1];
        assert!(
            disjoint,
            "regions overlap: {:?} {:?}",
            (a.uv_offset, a.uv_scale),
            (b.uv_offset, b.uv_scale)
        );

        // The texels well inside a region (one texel in from its edges).
        let texels = texels(&lightmap);
        let (w, h) = (lightmap.width as usize, lightmap.height as usize);
        let inside = |r: &CachedAtlasRegion| {
            let x0 = (r.uv_offset[0] * w as f32).ceil() as usize + 1;
            let x1 = ((r.uv_offset[0] + r.uv_scale[0]) * w as f32).floor() as usize - 1;
            let y0 = (r.uv_offset[1] * h as f32).ceil() as usize + 1;
            let y1 = ((r.uv_offset[1] + r.uv_scale[1]) * h as f32).floor() as usize - 1;
            (y0..y1)
                .flat_map(move |y| (x0..x1).map(move |x| y * w + x))
                .map(|i| texels[i])
                .map(|t| (t[0] + t[1] + t[2]) / 3.0)
                .collect::<Vec<f32>>()
        };
        let (lit, dark) = (inside(a), inside(b));
        let lit_texels = lit.iter().filter(|&&v| v > 1e-4).count();
        assert!(
            lit_texels * 10 > lit.len() * 9,
            "floor A: {lit_texels} of {} texels hold the ceiling's bounce",
            lit.len()
        );
        let brightest = dark.iter().copied().fold(0.0f32, f32::max);
        assert!(
            brightest < 1e-5,
            "floor B is in the dark but its region holds {brightest}"
        );
    }

    /// Bake `scene` with its lightmap and probes across `cards` cards, and
    /// return what was stored of each.
    fn stored_bakes(
        device: &Arc<wgpu::Device>,
        queue: &Arc<wgpu::Queue>,
        scene: &SceneGeometry,
        cards: u32,
    ) -> (Vec<u8>, Vec<u8>, usize) {
        let store = Arc::new(Memory::default());
        let mut config = LightBakeConfig::fast("split").with_store(store.clone());
        let lightmap = config.lightmap.as_mut().expect("a lightmap");
        lightmap.resolution = 128;
        lightmap.samples_per_texel = 8;
        let mut probes = ProbeConfig::fast();
        probes.face_resolution = 32;
        probes.samples_per_face = 16;
        config.probes = Some(crate::ProbeSpec {
            positions: (0..5).map(|i| [i as f32 * 0.4 - 0.8, 1.0, 0.0]).collect(),
            config: probes,
        });
        bake_across(device, queue, scene, &config, &move |_| {
            Cards::new(cards, Default::default())
        })
        .expect("bake");
        let lightmap = store.read("split_lightmap").expect("a stored lightmap");
        let probes = store.read("split_probes").expect("stored probes");
        let names = store.0.lock().unwrap().len();
        (lightmap, probes, names)
    }

    /// The titles of the merge jobs that have succeeded, of every build: a
    /// bake whose pieces failed would have run again whole and shown none.
    #[derive(Default)]
    struct Merged(Mutex<Vec<String>>);

    impl pulsar_nebula::Observer for Merged {
        fn event(&self, _: BuildId, graph: &Graph, event: &Event) {
            if event.kind == EventKind::Finished(Outcome::Succeeded) {
                let title = &graph.jobs()[event.job.0 as usize].title;
                if title.ends_with("(merge)") {
                    self.0.lock().unwrap().push(title.clone());
                }
            }
        }
    }

    /// A bake cut across cards (here pieces on one device) comes out byte for
    /// byte as it does whole, and is stored the same way.
    #[test]
    fn a_bake_in_pieces_is_the_whole_bake() {
        let Some((device, queue)) = gpu() else {
            eprintln!("no GPU adapter: skipped");
            return;
        };
        let mut scene = SceneGeometry::new();
        scene.add_mesh(quad(
            bake_mesh_id(1),
            (-1.0, 1.0),
            (-1.0, 1.0),
            0.0,
            1.0,
            true,
        ));
        scene.add_mesh(quad(
            bake_mesh_id(2),
            (-2.0, 2.0),
            (-2.0, 2.0),
            2.0,
            -1.0,
            true,
        ));
        scene.add_light(LightSource {
            kind: LightSourceKind::Point {
                position: [0.3, 1.0, 0.2],
                range: 5.0,
            },
            color: [1.0, 0.8, 0.6],
            intensity: 10.0,
            bake_enabled: true,
            casts_shadows: true,
        });
        let merged = Arc::new(Merged::default());
        pulsar_nebula::local().observe(merged.clone());
        let whole = stored_bakes(&device, &queue, &scene, 1);
        let pieces = stored_bakes(&device, &queue, &scene, 3);
        let mut merged = merged.0.lock().unwrap().clone();
        merged.retain(|title| title.contains(": split "));
        merged.sort();
        assert_eq!(merged, ["Lightmap: split (merge)", "Probes: split (merge)"]);
        assert!(whole.0 == pieces.0, "the lightmaps differ");
        assert!(whole.1 == pieces.1, "the probes differ");
        // The pieces keep nothing of their own.
        assert_eq!((whole.2, pieces.2), (2, 2));
    }

    /// Bands baked on different cards are not put together.
    #[test]
    fn a_lightmap_of_two_kinds_of_card_is_refused() {
        let band = |adapter: &str, first_row| {
            let piece = LightmapPiece {
                adapter: adapter.into(),
                first_row,
                lightmap: CachedLightmap {
                    width: 16,
                    height: 8,
                    is_f32: true,
                    texels: vec![0; 16 * 8 * 16],
                    atlas_regions: Vec::new(),
                },
            };
            Arc::new(baking::encode(&piece).unwrap())
        };
        let merge = |needed: &[Arc<Vec<u8>>]| {
            let context = JobContext::new(&|_| {}, &|_| {}, needed);
            merge_lightmap(&context, &Resources::default(), &[])
        };
        assert!(merge(&[band("a", 0), band("a", 8)]).is_ok());
        assert!(merge(&[band("a", 0), band("b", 8)]).is_err_and(|e| e.contains("different cards")));
        assert!(merge(&[band("a", 0)]).is_err());
    }

    /// A scene with no UV1 mesh bakes no lightmap: the frame then requests
    /// no surface payload and runs no irradiance pass.
    #[test]
    fn a_scene_without_lightmap_uvs_bakes_no_lightmap() {
        let Some((device, queue)) = gpu() else {
            eprintln!("no GPU adapter: skipped");
            return;
        };
        let mut scene = SceneGeometry::new();
        scene.add_mesh(quad(
            bake_mesh_id(0),
            (-1.0, 1.0),
            (-1.0, 1.0),
            0.0,
            1.0,
            false,
        ));
        let config = LightBakeConfig::fast("no_uv1");
        let baked = run_bake_blocking(&device, &queue, &scene, &config).expect("bake");
        assert!(!baked.has_lightmap());
    }
}
