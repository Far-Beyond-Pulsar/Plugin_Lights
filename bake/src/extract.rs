//! What a level's bake lights ([`extract`]) and what it is made of
//! ([`inputs`]).

use std::collections::BTreeMap;
use std::hash::Hasher as _;

use glam::{DMat4, DVec3, Mat3, Vec3};
use helio_mesh_api::{INSTANCE_FLAG_MOVABLE, INSTANCE_FLAG_VIRTUAL_GEOMETRY, PackedVertex};
use helio_pass_baked_light::{
    BakeCapture, BakeScene, BakeSurface, Layout, SurfaceKey, is_laid_out,
};
use lights_component::{LightComponent, ReflectionCaptureComponent};
use meshes_component::{
    LaidOutGeometry, MeshGeometryKey, MeshSectionDraw, StaticMeshComponent, StaticMeshDraw,
};
use pulsar_scene_model::attachments::{self, ComponentMeta};
use pulsar_scene_model::{hierarchy_transform::world_matrix_of, shown};
use pulsar_scenedb::{Component, Entity, World};
use rayon::prelude::*;

use crate::file::MeshLayout;

/// The enabled `T`s of the level's shown objects: each one's id, where its
/// object stands, and itself.
fn placed<T: Component>(world: &World) -> impl Iterator<Item = (u128, DMat4, &T)> {
    attachments::enabled_components::<T>(world)
        .filter(|(_, object, _)| shown::is_shown(world, *object))
        .filter_map(|(instance, object, value)| {
            let id = world.get::<ComponentMeta>(instance)?.id;
            Some((id.0, world_matrix_of(world, object)?, value))
        })
}

/// What a level's bake lights, and the lightmap layouts made for it.
pub struct Extracted {
    pub scene: BakeScene,
    /// As [`LevelBake`](crate::file::LevelBake) has them.
    pub layouts: Vec<MeshLayout>,
    pub laid_out: Vec<(u128, u32)>,
}

/// A mesh a bake lights.
struct Lit<'a> {
    id: u128,
    /// From its own space to metres from the scene's origin.
    at: DMat4,
    sections: Vec<[usize; 2]>,
    key: u128,
    vertices: &'a [PackedVertex],
    indices: &'a [u32],
}

impl<'a> Lit<'a> {
    /// `None` for what has no lightmap: it moves, or virtual geometry draws it,
    /// whose drawer reads none.
    fn new(id: u128, at: DMat4, mesh: &'a StaticMeshComponent) -> Option<Self> {
        let draw = StaticMeshDraw::of(mesh);
        if draw.flags & (INSTANCE_FLAG_MOVABLE | INSTANCE_FLAG_VIRTUAL_GEOMETRY) != 0 {
            return None;
        }
        let (vertices, indices) = own_geometry(mesh);
        let range = |part: &MeshSectionDraw| [part.first_index, part.index_count];
        Some(Self {
            id,
            at,
            sections: draw
                .sections
                .iter()
                .map(|part| range(part).map(|x| x as usize))
                .collect(),
            key: mesh.source_key().0,
            vertices,
            indices,
        })
    }

    /// Its surfaces, a section each, with its own lightmap UVs or `layout`'s.
    fn surfaces(&self, layout: Option<&Layout>) -> Vec<BakeSurface> {
        let indices = layout.map_or(self.indices, |layout| &layout.indices);
        (0..)
            .zip(&self.sections)
            .map(|(section, [first, count])| {
                let key = SurfaceKey {
                    object: self.id,
                    section,
                };
                self.surface(key, &indices[*first..first + count], layout)
            })
            .collect()
    }

    fn surface(&self, key: SurfaceKey, indices: &[u32], layout: Option<&Layout>) -> BakeSurface {
        let normals = Mat3::from_mat4(self.at.as_mat4()).inverse().transpose();
        // The vertices these triangles use alone.
        let mut used = indices.to_vec();
        used.sort_unstable();
        used.dedup();
        let place = |vertex: &u32| {
            let (vertex, uv) = match layout {
                Some(layout) => {
                    let (own, uv) = layout.vertices[*vertex as usize];
                    (&self.vertices[own as usize], Layout::uv(uv))
                }
                None => {
                    let vertex = &self.vertices[*vertex as usize];
                    (vertex, vertex.lightmap_uv())
                }
            };
            let position = Vec3::from(vertex.position).as_dvec3();
            let position = self.at.transform_point3(position).as_vec3();
            let [x, y, z, _] = vertex
                .normal
                .to_le_bytes()
                .map(|byte| f32::from(byte as i8) / 127.0);
            let normal = (normals * Vec3::new(x, y, z)).normalize_or_zero();
            (position.to_array(), (normal.to_array(), uv))
        };
        let (positions, (normals, uvs)) = used.iter().map(place).unzip();
        let index = |vertex| used.binary_search(vertex).expect("collected above") as u32;
        BakeSurface {
            key,
            positions,
            normals,
            uvs,
            indices: indices.iter().map(index).collect(),
        }
    }

    /// How it is stretched: its scale along its axes against the largest, in
    /// half powers of two. A layout is made for one shape, so a wall that is a
    /// stretched cube gets each side as large as it is.
    fn stretch(&self) -> ([i8; 3], f32) {
        let scale = [self.at.x_axis, self.at.y_axis, self.at.z_axis].map(|a| a.length());
        let largest = scale.into_iter().fold(f64::MIN_POSITIVE, f64::max);
        let steps = scale.map(|s| (2.0 * (s / largest).log2()).round().max(-40.0) as i8);
        (steps, largest as f32)
    }

    /// A layout of it stretched by `steps`, for a lightmap of
    /// `texels_per_metre` at `scale`.
    fn lay_out(&self, (steps, scale): ([i8; 3], f32), texels_per_metre: f32) -> MeshLayout {
        let stretch = Vec3::from(steps.map(|step| (f32::from(step) * 0.5).exp2()));
        let positions: Vec<Vec3> = self
            .vertices
            .iter()
            .map(|vertex| Vec3::from(vertex.position) * stretch)
            .collect();
        let corners = self.indices.as_chunks::<3>().0.iter();
        let corners = corners.map(|t| t.map(|vertex| positions[vertex as usize]));
        let area: f32 = corners
            .map(|[a, b, c]| (b - a).cross(c - a).length() * 0.5)
            .sum();
        let texels = area.sqrt() * scale * texels_per_metre;
        let sections = self.sections.iter().copied();
        let layout = Layout::new(&positions, self.indices, sections, texels);
        let mut hasher = twox_hash::XxHash3_128::new();
        hasher.write(&self.key.to_le_bytes());
        hasher.write(bytemuck::cast_slice(&layout.indices));
        for (own, uv) in &layout.vertices {
            hasher.write(&own.to_le_bytes());
            hasher.write(bytemuck::bytes_of(uv));
        }
        MeshLayout {
            mesh: self.key,
            key: hasher.finish_128().max(1),
            layout,
        }
    }
}

/// `mesh`'s vertices and indices as its file has them, whatever layout an
/// earlier bake gave it.
fn own_geometry(mesh: &StaticMeshComponent) -> (&[PackedVertex], &[u32]) {
    match &mesh.laid_out_from {
        Some(own) => (&own.vertices, &own.indices),
        None => (&mesh.vertices, &mesh.indices),
    }
}

/// The surfaces and reflection captures of `world` for a bake of
/// `texels_per_metre`: heavy, so off the thread that draws. The meshes must be
/// loaded.
pub fn extract(world: &World, texels_per_metre: f32) -> Extracted {
    let mut meshes: Vec<Lit> = placed::<StaticMeshComponent>(world)
        .filter_map(|(id, at, mesh)| Lit::new(id, at, mesh))
        .collect();
    // Near the surfaces, for their positions are kept in f32.
    let origin = meshes.iter().map(|mesh| mesh.at.w_axis.truncate());
    let origin = origin.sum::<DVec3>() / meshes.len().max(1) as f64;
    for mesh in &mut meshes {
        mesh.at = DMat4::from_translation(-origin) * mesh.at;
    }
    // Those with a layout of their own keep it.
    let own: Vec<Option<Vec<BakeSurface>>> = meshes
        .par_iter()
        .map(|mesh| Some(mesh.surfaces(None)).filter(|of| of.iter().all(is_laid_out)))
        .collect();
    // One layout for all of a mesh stretched alike, for the smallest of them.
    let mut wanted: BTreeMap<(u128, [i8; 3]), (f32, usize)> = BTreeMap::new();
    for (index, mesh) in meshes.iter().enumerate() {
        if own[index].is_none() {
            let (steps, scale) = mesh.stretch();
            let smallest = wanted.entry((mesh.key, steps)).or_insert((scale, index));
            if scale < smallest.0 {
                *smallest = (scale, index);
            }
        }
    }
    let made = wanted.par_iter().map(|((_, steps), (scale, index))| {
        meshes[*index].lay_out((*steps, *scale), texels_per_metre)
    });
    let layouts: Vec<MeshLayout> = made.collect();
    let at: BTreeMap<_, _> = wanted.keys().copied().zip(0u32..).collect();
    let laid_out: Vec<(u128, u32)> = meshes
        .iter()
        .zip(&own)
        .filter(|(_, own)| own.is_none())
        .map(|(mesh, _)| (mesh.id, at[&(mesh.key, mesh.stretch().0)]))
        .collect();
    let surfaces = meshes.par_iter().zip(own).flat_map_iter(|(mesh, own)| {
        own.unwrap_or_else(|| {
            let layout = &layouts[at[&(mesh.key, mesh.stretch().0)] as usize];
            mesh.surfaces(Some(&layout.layout))
        })
    });
    Extracted {
        scene: BakeScene {
            origin,
            surfaces: surfaces.collect(),
            captures: placed::<ReflectionCaptureComponent>(world)
                .filter(|(.., capture)| capture.enabled)
                .map(|(id, at, _)| BakeCapture {
                    id,
                    position: at.w_axis.truncate(),
                })
                .collect(),
        },
        layouts,
        laid_out,
    }
}

/// `mesh` as `made` lays it out; `None` for another mesh.
pub(crate) fn laid_out(mesh: &StaticMeshComponent, made: &MeshLayout) -> Option<LaidOutGeometry> {
    let (vertices, indices) = own_geometry(mesh);
    if !waits_for(mesh, made) || !made.layout.fits(vertices.len(), indices.len()) {
        return None;
    }
    let vertex = |(own, uv): &(u32, [u16; 2])| PackedVertex {
        tex_coords1: *uv,
        ..vertices[*own as usize]
    };
    let vertices: Vec<PackedVertex> = made.layout.vertices.iter().map(vertex).collect();
    Some(LaidOutGeometry {
        key: MeshGeometryKey(made.key),
        vertices: vertices.into(),
        indices: made.layout.indices.clone().into(),
    })
}

/// Whether `mesh` shows the geometry `made` is for, without its layout.
pub(crate) fn waits_for(mesh: &StaticMeshComponent, made: &MeshLayout) -> bool {
    mesh.full_geometry.is_none()
        && mesh.source_key().0 == made.mesh
        && mesh.geometry_key.0 != made.key
}

/// The lightmapped surfaces of `world` whose object `is_wanted`, each with the
/// `static_objects` row its section draws from.
pub(crate) fn rows(
    world: &World,
    objects: impl Iterator<Item = u128>,
) -> Vec<(Entity, SurfaceKey, u32)> {
    let Some(mirror) = world.gpu_mirror() else {
        return Vec::new();
    };
    objects
        .filter_map(|object| {
            let id = attachments::ComponentInstanceId(object);
            let instance = attachments::instance_by_id(world, id)?;
            let mesh = world.get::<StaticMeshComponent>(instance)?;
            let moves = helio::Movability::from(mesh.movability).can_move();
            let rows = StaticMeshDraw::sections_gpu_handle(mirror.store(), instance.index())?;
            (!moves).then_some((instance, object, rows))
        })
        .flat_map(|(instance, object, rows)| {
            (0..rows.count).map(move |section| {
                let key = SurfaceKey { object, section };
                (instance, key, rows.offset + section)
            })
        })
        .collect()
}

/// What the level's bake is made of, as a hash: the lights that never move,
/// the meshes that never move with the materials they name, and the captures.
/// A bake whose own is another is out of date.
pub fn inputs(world: &World) -> u64 {
    let hash_of = |id: u128, at: DMat4, value: &dyn Fn(&mut twox_hash::XxHash3_64)| {
        let mut hasher = twox_hash::XxHash3_64::default();
        hasher.write_u128(id);
        for number in at.to_cols_array() {
            hasher.write_u64(number.to_bits());
        }
        value(&mut hasher);
        hasher.finish()
    };
    fn write(hasher: &mut twox_hash::XxHash3_64, value: &impl serde::Serialize) {
        // What does not turn to JSON does not save either.
        hasher.write(&serde_json::to_vec(value).unwrap_or_default());
    }
    let lights = placed::<LightComponent>(world)
        .filter(|(.., light)| !helio::Movability::from(light.general.movability).can_move())
        .map(|(id, at, light)| hash_of(id, at, &|to| write(to, light)));
    let meshes = placed::<StaticMeshComponent>(world)
        .filter(|(.., mesh)| !helio::Movability::from(mesh.movability).can_move())
        .map(|(id, at, mesh)| {
            hash_of(id, at, &|to| {
                write(to, mesh);
                to.write_u128(mesh.source_key().0);
            })
        });
    let captures = placed::<ReflectionCaptureComponent>(world)
        // Only where it stands is baked.
        .map(|(id, at, _)| hash_of(id, DMat4::from_translation(at.w_axis.truncate()), &|_| ()));
    // In no order: a level that streamed in otherwise is the same.
    let all = lights.chain(meshes).chain(captures);
    all.fold(0, u64::wrapping_add)
}
