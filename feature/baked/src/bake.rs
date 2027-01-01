//! The lightmap and reflection-probe builders, and baking with them on a
//! renderer's device.

use std::sync::Arc;

use pulsar_nebula::bakers::core::{BakePass, NullReporter, SceneGeometry};
use pulsar_nebula::baking::{self, BakeError};
use pulsar_nebula::proto::{BuildId, LaneKind};
use pulsar_nebula::{Build, Builder, BuilderJob, JobContext, NamedOutput, Resources, ResultStore};
use serde::{Deserialize, Serialize};

use crate::config::LightBakeConfig;
use crate::data::BakedData;
use crate::{LightmapConfig, ProbeConfig};

/// Bakes lightmaps: a `(SceneGeometry, LightmapConfig)` in, the atlas and its
/// regions out. Indirect light only, whatever the settings' `direct` says:
/// direct light stays the lights' own at runtime (dynamic, shadowed by the
/// shadow maps), and baking it too would count it twice.
pub const fn lightmap_builder(origin: &'static str) -> Builder {
    Builder {
        origin,
        id: "bake.lightmap",
        version: 1,
        lane: LaneKind::Gpu,
        build: build_lightmap,
    }
}

/// Bakes reflection probes: a `(SceneGeometry, positions, ProbeConfig)` in,
/// each position's cube mip chain out.
pub const fn probes_builder(origin: &'static str) -> Builder {
    Builder {
        origin,
        id: "bake.probes",
        version: 1,
        lane: LaneKind::Gpu,
        build: build_probes,
    }
}

/// The builders a bake on this device runs. The plugin's root registers the
/// same ones, for hosts that look them up.
static LIGHTMAP: Builder = lightmap_builder(env!("CARGO_PKG_NAME"));
static PROBES: Builder = probes_builder(env!("CARGO_PKG_NAME"));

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

fn build_lightmap(
    job: &JobContext<'_>,
    resources: &Resources,
    input: &[u8],
) -> Result<Vec<u8>, String> {
    let (scene, mut config): (SceneGeometry, LightmapConfig) = baking::decode(input)?;
    config.direct = false;
    let context = baking::context(resources)?;
    job.log(format!(
        "Baking indirect lightmap ({0}×{0}, {1}spp, {2} bounces)",
        config.resolution, config.samples_per_texel, config.bounce_count
    ));
    let out = pollster::block_on(pulsar_nebula::bakers::light::LightmapBaker.execute(
        &scene,
        &config,
        &context,
        &NullReporter,
    ))
    .map_err(|e| e.to_string())?;
    baking::encode(&CachedLightmap {
        width: out.width,
        height: out.height,
        is_f32: out.is_f32,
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
    })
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

/// Bake what `config` asks for of `scene`'s light, on the renderer's device,
/// and upload it there. Blocks until done.
///
/// A bake whose result the config's store holds for the same inputs (the
/// scene, the settings, the builder's version) is read from it without GPU
/// work; any other is baked and stored. Without a store every bake runs. Each
/// bake is a job in Nebula's GPU lane, so bakes from different places queue
/// instead of sharing the card.
pub fn run_bake_blocking(
    device: &Arc<wgpu::Device>,
    queue: &Arc<wgpu::Queue>,
    scene: &SceneGeometry,
    config: &LightBakeConfig,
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

    let mut jobs = Vec::new();
    let name = &config.scene_name;
    let store_of = |pass: &str| {
        let store = config.store.as_deref()?;
        Some(NamedOutput::new(store, format!("{name}_{pass}")))
    };
    let (lightmap_store, probes_store) = (store_of("lightmap"), store_of("probes"));
    let (mut lightmap, mut probes) = (None, None);
    if let Some(settings) = config.lightmap.as_ref().filter(|_| lightmapped) {
        jobs.push((
            format!("Lightmap: {name}"),
            &LIGHTMAP,
            lightmap_input(scene, settings)?,
            lightmap_store.as_ref(),
            &mut lightmap,
        ));
    }
    if let Some(spec) = &config.probes {
        jobs.push((
            format!("Probes: {name}"),
            &PROBES,
            baking::encode(&(scene, &spec.positions, &spec.config)).map_err(BakeError)?,
            probes_store.as_ref(),
            &mut probes,
        ));
    }

    let mut build = Build::new(BuildId::new());
    let resources = baking::resources(device, queue);
    for (title, builder, input, store, output) in jobs {
        build
            .builder_job(
                BuilderJob {
                    title,
                    builder,
                    input: input.into(),
                    store: store.map(|store| store as &dyn ResultStore),
                    resources: resources.clone(),
                    output,
                },
                &[],
            )
            .map_err(|e| BakeError(e.to_string()))?;
    }
    baking::run(build)?;

    let lightmap = lightmap.map(|bytes| baking::decode(&bytes)).transpose();
    let probes = probes.map(|bytes| baking::decode(&bytes)).transpose();
    Ok(BakedData::upload_to_gpu(
        device,
        queue,
        lightmap.map_err(BakeError)?,
        probes.map_err(BakeError)?,
    ))
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;
    use std::sync::Mutex;

    use helio_mesh_api::bake_mesh_id;
    use pulsar_nebula::bakers::core::{BakeMesh, LightSource, LightSourceKind};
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
