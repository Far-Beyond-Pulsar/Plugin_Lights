//! What a renderer shows of the level's bake: its textures while a level has
//! one, and which object rows its lightmaps are on.

use std::any::Any;
use std::collections::HashSet;
use std::sync::Arc;

use engine_backend::scene::SharedScene;
use engine_backend::scene::lock::SceneLockExt as _;
use engine_backend::subsystems::render::helio_renderer::RenderHostPart;
use helio_pass_baked_light::{BakeQuality, BakedData, BakedLighting};
use meshes_component::StaticMeshComponent;
use pulsar_scene_model::attachments::ComponentMeta;
use pulsar_scenedb::{ChangeCursor, ChangeRead, Entity, World};

use crate::file::LevelBake;
use crate::{extract, loaded};

/// One renderer's.
#[derive(Default)]
pub struct BakedLightPart {
    /// Set on a renderer that bakes: it traces at this quality, and shows no
    /// earlier bake.
    baking: Option<BakeQuality>,
    shown: Option<Shown>,
}

struct Shown {
    bake: Arc<LevelBake>,
    data: Arc<BakedData>,
    /// The meshes with a lightmap, by component instance.
    objects: HashSet<u128>,
    /// Those that are in the world.
    placed: HashSet<Entity>,
    meshes: ChangeCursor,
}

impl BakedLightPart {
    /// Makes the renderer one that bakes.
    pub fn bake(&mut self, quality: BakeQuality) {
        self.baking = Some(quality);
    }
}

impl Shown {
    fn new(bake: Arc<LevelBake>, world: &World, renderer: &mut helio::Renderer) -> Self {
        let data = BakedData::upload(renderer.device(), renderer.queue(), &bake.light);
        let data = Arc::new(data);
        renderer.set_feature(BakedLighting::new(data.clone()));
        let mut shown = Self {
            objects: bake.light.surfaces().map(|key| key.object).collect(),
            placed: HashSet::new(),
            meshes: world.open_change_cursor::<StaticMeshComponent>(),
            bake,
            data,
        };
        shown.place(world, renderer);
        shown
    }

    fn place(&mut self, world: &World, renderer: &helio::Renderer) {
        let rows = extract::rows(world, self.objects.iter().copied());
        self.placed = rows.iter().map(|(instance, ..)| *instance).collect();
        let rows = rows.into_iter().map(|(_, key, row)| (key, row));
        self.data.place(renderer.device(), renderer.queue(), rows);
    }

    /// Places the lightmaps again when one of their meshes came, went or was
    /// written, which may give it other rows.
    fn follow(&mut self, world: &World, renderer: &helio::Renderer) {
        let mut changes = Vec::new();
        let read = world.read_changes(&mut self.meshes, &mut changes);
        let is_ours = |instance: Entity| {
            let meta = world.get::<ComponentMeta>(instance);
            self.placed.contains(&instance)
                || meta.is_some_and(|meta| self.objects.contains(&meta.id.0))
        };
        if read != ChangeRead::Complete || changes.iter().any(|change| is_ours(change.entity)) {
            self.place(world, renderer);
        }
    }
}

impl RenderHostPart for BakedLightPart {
    fn configure(&mut self, config: helio::RendererConfig) -> helio::RendererConfig {
        match &self.baking {
            Some(quality) => config.with_feature(quality.reference()),
            None => config,
        }
    }

    fn publish_frame(
        &mut self,
        scene: &SharedScene,
        renderer: &mut helio::Renderer,
        _: Option<&helio::Camera>,
    ) {
        if self.baking.is_some() {
            return;
        }
        let scene = scene.read_traced();
        let world = &scene.world;
        let bake = loaded::of(world).filter(|bake| !bake.light.is_empty());
        match (&mut self.shown, bake) {
            (Some(shown), Some(bake)) if Arc::ptr_eq(&shown.bake, bake) => {
                shown.follow(world, renderer);
            }
            (_, Some(bake)) => {
                profiling::profile_scope!("Bake::Show");
                self.shown = Some(Shown::new(bake.clone(), world, renderer));
            }
            (Some(_), None) => {
                self.shown = None;
                renderer.set_feature(BakedLighting::default());
            }
            (None, None) => {}
        }
    }

    fn as_any(&self) -> &dyn Any {
        self
    }

    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
}
