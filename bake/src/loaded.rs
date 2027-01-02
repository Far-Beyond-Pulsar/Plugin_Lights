//! Keeps a level's bake with it: [`BakedLight`] on the component that names
//! the file, each reflection capture told which of its cubes is its own, and
//! the meshes the bake made a lightmap layout for drawn with it.

use std::any::Any;
use std::collections::HashMap;
use std::collections::hash_map::Entry;
use std::sync::mpsc::{Receiver, TryRecvError, channel};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use lights_component::ReflectionCaptureComponent;
use meshes_component::{LaidOutGeometry, StaticMeshComponent};
use pulsar_scene_model::attachments::{self, ComponentInstanceId, ComponentMeta};
use pulsar_scenedb::phase::SimulateA;
use pulsar_scenedb::{ChangeCursor, ChangeRead, Entity, Subsystem, World};

use crate::extract;
use crate::file::{self, LevelBake};

/// A bake in use. On the instance whose component names `asset`.
#[derive(Clone)]
pub struct BakedLight {
    pub asset: String,
    pub bake: Arc<LevelBake>,
}

/// The bake the level shows.
pub fn of(world: &World) -> Option<&Arc<LevelBake>> {
    let (instance, held) = crate::of(world)?;
    let light = world.get::<BakedLight>(instance)?;
    (light.asset == held.light_asset.trim()).then_some(&light.bake)
}

/// Whether a level still waits for its bake: a host that draws on demand draws
/// on meanwhile, so that the loader steps.
pub fn is_settling(world: &World) -> bool {
    world.query::<&Settling>().next().is_some()
}

/// On the instance that names the bake, until the loader took it from the
/// disk and every mesh has its layout.
struct Settling;

type Read = Result<LevelBake, String>;

/// Loads the level's bake when its component names another file, and gives the
/// captures their cubes. Once a frame, before the frame reads the scene.
#[derive(Default)]
pub struct BakedLightLoader {
    /// What was asked for last, read or not.
    asked: Option<(Entity, String)>,
    from: Option<Mutex<Receiver<Read>>>,
    given: Option<Given>,
}

impl BakedLightLoader {
    pub const NAME: &'static str = "pulsar.lights.bake_loader";

    pub fn step(&mut self, world: &mut World) {
        self.load(world);
        let is_laying_out = self.give(world);
        let Some((instance, _)) = crate::of(world) else {
            return;
        };
        let is_settling = self.from.is_some() || is_laying_out;
        if !is_settling {
            world.remove::<Settling>(instance);
        } else if world.get::<Settling>(instance).is_none() {
            world.insert(instance, Settling);
        }
    }

    fn load(&mut self, world: &mut World) {
        let named = crate::of(world)
            .map(|(instance, held)| (instance, held.light_asset.trim().to_owned()))
            .filter(|(_, asset)| !asset.is_empty());
        if self.asked != named {
            self.asked = named;
            self.from = None;
            // One that was baked just now is there already.
            if of(world).is_none()
                && let Some(path) = self.asked.as_ref().and_then(|(_, at)| file::full_path(at))
            {
                let (send, from) = channel();
                editor_task_queue::pools::spawn_background(move || {
                    // Nobody listens once the level is gone.
                    let _ = send.send(file::read(&path));
                });
                self.from = Some(Mutex::new(from));
            }
        }
        let (Some(from), Some((instance, asset))) = (&mut self.from, &self.asked) else {
            return;
        };
        let from = from.get_mut().unwrap_or_else(|poison| poison.into_inner());
        let read = match from.try_recv() {
            Err(TryRecvError::Empty) => return,
            read => read.unwrap_or_else(|_| Err("reading it stopped".into())),
        };
        self.from = None;
        match read {
            Ok(bake) => world.insert(
                *instance,
                BakedLight {
                    asset: asset.clone(),
                    bake: Arc::new(bake),
                },
            ),
            Err(why) => tracing::warn!("the level's baked light {asset} does not load: {why}"),
        }
    }

    /// Takes up another bake than the last, and gives the level what it has
    /// for its captures and meshes. Whether meshes still wait for theirs.
    fn give(&mut self, world: &mut World) -> bool {
        let bake = of(world).cloned();
        let known = self.given.as_ref().map(|given| &given.bake);
        let is_same = match (&bake, known) {
            (Some(bake), Some(known)) => Arc::ptr_eq(bake, known),
            (None, None) => true,
            _ => false,
        };
        if !is_same {
            self.given = bake.map(|bake| Given::new(bake, world));
        }
        give_layers(self.given.as_ref().map(|given| &given.layers), world);
        self.given.as_mut().is_some_and(|given| {
            given.lay_out(world);
            !given.waiting.is_empty()
        })
    }
}

/// Tells each capture its cube.
fn give_layers(layers: Option<&HashMap<ComponentInstanceId, u32>>, world: &mut World) {
    let wrong: Vec<(Entity, u32)> = world
        .query::<(&ReflectionCaptureComponent, &ComponentMeta)>()
        .filter_map(|(instance, (capture, meta))| {
            let layer = layers.and_then(|layers| layers.get(&meta.id));
            let layer = layer.copied().unwrap_or(0);
            (capture.layer != layer).then_some((instance, layer))
        })
        .collect();
    for (instance, layer) in wrong {
        if let Some(mut capture) = world.get_mut::<ReflectionCaptureComponent>(instance) {
            capture.layer = layer;
        }
    }
}

/// How long a frame lays meshes out, which copies their vertices.
const LAYING: Duration = Duration::from_millis(2);

/// What a bake gives the level it is in.
struct Given {
    bake: Arc<LevelBake>,
    /// Each capture's cube.
    layers: HashMap<ComponentInstanceId, u32>,
    /// Each object's layout, by its place in the bake.
    layouts: HashMap<ComponentInstanceId, u32>,
    /// The geometry made of them so far.
    made: HashMap<u32, LaidOutGeometry>,
    meshes: ChangeCursor,
    /// The meshes to look at.
    waiting: Vec<Entity>,
}

impl Given {
    fn new(bake: Arc<LevelBake>, world: &World) -> Self {
        let layers = bake.light.capture_layers();
        let layers = layers.map(|(id, layer)| (ComponentInstanceId(id), layer));
        let laid_out = bake.laid_out.iter();
        let layouts = laid_out.map(|(id, at)| (ComponentInstanceId(*id), *at));
        let layouts: HashMap<_, _> = layouts.collect();
        Self {
            layers: layers.collect(),
            made: HashMap::new(),
            meshes: world.open_change_cursor::<StaticMeshComponent>(),
            waiting: in_world(&layouts, world),
            layouts,
            bake,
        }
    }

    /// Gives the meshes that came or were loaded since their layout.
    fn lay_out(&mut self, world: &mut World) {
        if self.layouts.is_empty() {
            return;
        }
        let mut changes = Vec::new();
        if world.read_changes(&mut self.meshes, &mut changes) == ChangeRead::Complete {
            self.waiting
                .extend(changes.iter().map(|change| change.entity));
        } else {
            self.waiting = in_world(&self.layouts, world);
        }
        if self.waiting.is_empty() {
            return;
        }
        profiling::profile_scope!("Bake::LayOut");
        let started = Instant::now();
        while let Some(instance) = self.waiting.pop() {
            let id = world.get::<ComponentMeta>(instance).map(|meta| meta.id);
            let Some(at) = id.and_then(|id| self.layouts.get(&id)) else {
                continue;
            };
            let made = &self.bake.layouts[*at as usize];
            let mesh = world.get::<StaticMeshComponent>(instance);
            let Some(mesh) = mesh.filter(|mesh| extract::waits_for(mesh, made)) else {
                continue;
            };
            let geometry = match self.made.entry(*at) {
                Entry::Occupied(known) => known.into_mut(),
                Entry::Vacant(place) => match extract::laid_out(mesh, made) {
                    Some(geometry) => place.insert(geometry),
                    None => continue,
                },
            };
            if let Some(mut mesh) = world.get_mut::<StaticMeshComponent>(instance) {
                mesh.lay_out(geometry);
            }
            if started.elapsed() > LAYING {
                break;
            }
        }
    }
}

fn in_world(layouts: &HashMap<ComponentInstanceId, u32>, world: &World) -> Vec<Entity> {
    let ids = layouts.keys();
    ids.filter_map(|id| attachments::instance_by_id(world, *id))
        .collect()
}

impl Subsystem for BakedLightLoader {
    fn name(&self) -> &'static str {
        Self::NAME
    }

    fn simulate_a(&mut self, world: &mut World, _: &SimulateA) {
        self.step(world);
    }

    fn as_any(&self) -> &dyn Any {
        self
    }

    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
}
