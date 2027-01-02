//! The bake that runs: one in the editor at a time, for it asks everything of
//! the graphics card, as an editor task that goes on with its panel closed.

use std::sync::Arc;
use std::time::Duration;

use editor_task_queue::{TaskContext, TaskDescription, TaskDuration, TaskId};
use engine_backend::scene::{SceneWorldExt as _, SharedScene, attachments};
use lights_bake::bake::Stage;
use lights_bake::file::{self, LevelBake};
use lights_bake::loaded::BakedLight;
use lights_bake::remote;
use lights_bake::{BAKED_LIGHTING_CLASS_NAME, BakedLightingComponent, LightingQuality};
use parking_lot::{Mutex, RwLock};
use rust_i18n::t;
use ui_level_editor::LevelEditorState;
use ui_level_editor::commands::{SceneCommand, TypedComponent, execute_command};
use ui_level_editor::extend::add_object;
use ui_level_editor::scene_edit::{ObjectType, Transform};

pub type SharedState = Arc<RwLock<LevelEditorState>>;

/// Where the last bake is, or how it ended.
struct Job {
    scene: SharedScene,
    task: Option<TaskId>,
    at: Status,
}

static JOB: Mutex<Option<Job>> = Mutex::new(None);

#[derive(Clone, Debug, Default, PartialEq)]
pub enum Status {
    #[default]
    Idle,
    Running(Stage),
    /// Another level is being baked.
    Busy,
    Failed(String),
}

/// How the bake of `scene` goes.
pub fn status(scene: &SharedScene) -> Status {
    match &*JOB.lock() {
        Some(job) if Arc::ptr_eq(&job.scene, scene) => job.at.clone(),
        Some(job) if matches!(job.at, Status::Running(_)) => Status::Busy,
        _ => Status::Idle,
    }
}

/// Stops the bake of `scene`; what the level had stays.
pub fn cancel(scene: &SharedScene) {
    let job = JOB.lock();
    let ours = job.as_ref().filter(|job| Arc::ptr_eq(&job.scene, scene));
    if let Some(task) = ours.and_then(|job| job.task) {
        editor_task_queue::global().cancel(task);
    }
}

/// Bakes the open level's light, and gives a level that has none the object
/// that holds it.
pub fn start(state: &SharedState) -> Result<(), String> {
    let mut editor = state.write();
    if !editor.scene.is_edit_mode() {
        return Err(t!("Bake.StopPlay").to_string());
    }
    let scene = editor.scene.shared_scene();
    {
        let mut job = JOB.lock();
        if job
            .as_ref()
            .is_some_and(|job| matches!(job.at, Status::Running(_)))
        {
            return Err(t!("Bake.Busy").to_string());
        }
        *job = Some(Job {
            scene: scene.clone(),
            task: None,
            at: Status::Running(Stage::Loading),
        });
    }
    let held = lights_bake::of(&editor.scene.world()).map(|(_, held)| held.clone());
    let held = held.unwrap_or_else(|| {
        let new = BakedLightingComponent::default();
        add(&mut editor, new.clone());
        new
    });
    let level = editor.scene.current_scene.clone();
    drop(editor);
    let state = state.clone();
    let task = editor_task_queue::global().submit(
        TaskDescription::new(t!("Bake.Task").to_string(), "bake", TaskDuration::Long),
        move |ctx| {
            let ctx = Arc::new(ctx);
            let heard = ctx.clone();
            let go_on = Box::new(move |stage| {
                say(&heard, stage);
                !heard.is_cancelled()
            });
            let baked = remote::run(&scene, level.as_deref(), &held, go_on);
            let ended = baked.and_then(|baked| match baked {
                Some(baked) => keep(&ctx, &state, baked),
                None => Ok(false),
            });
            if ended == Ok(false) {
                ctx.mark_cancelled();
            }
            let failed = ended.as_ref().err().cloned();
            set(failed.map_or(Status::Idle, Status::Failed));
            ended.map(drop)
        },
    );
    if let Some(job) = &mut *JOB.lock() {
        job.task = Some(task);
    }
    Ok(())
}

/// Gives the level the object that holds its baked light.
fn add(editor: &mut LevelEditorState, held: BakedLightingComponent) {
    add_object(
        editor,
        &t!("Bake.Object"),
        ObjectType::Empty,
        Transform::default(),
        vec![TypedComponent::new(held)],
    );
}

/// What the next bake is to spend, in a level that may have none yet.
pub fn set_quality(editor: &mut LevelEditorState, quality: LightingQuality) {
    if set_property(editor, "quality", Box::new(quality)).is_none() {
        add(
            editor,
            BakedLightingComponent {
                quality,
                ..BakedLightingComponent::default()
            },
        );
    }
}

fn set(at: Status) {
    if let Some(job) = &mut *JOB.lock() {
        job.at = at;
    }
}

pub fn stage_name(stage: Stage) -> String {
    match stage {
        Stage::Loading => t!("Bake.Loading"),
        Stage::Tracing(_) => t!("Bake.Tracing"),
        Stage::Finishing => t!("Bake.Finishing"),
    }
    .to_string()
}

/// How much of a bake is behind `stage`, 0 to 1.
pub fn progress(stage: Stage) -> f32 {
    match stage {
        Stage::Loading => 0.0,
        Stage::Tracing(done) => done,
        Stage::Finishing => 1.0,
    }
}

fn say(ctx: &TaskContext, stage: Stage) {
    ctx.report_progress(progress(stage), stage_name(stage));
    set(Status::Running(stage));
}

/// Writes `baked` to the level's file and shows it. `false` when it was
/// cancelled before.
fn keep(ctx: &TaskContext, state: &SharedState, baked: LevelBake) -> Result<bool, String> {
    // A level being played goes back to what it was before.
    while !state.read().scene.is_edit_mode() {
        if ctx.is_cancelled() {
            return Ok(false);
        }
        std::thread::sleep(Duration::from_millis(200));
    }
    let gone = || t!("Bake.Gone").to_string();
    let named = {
        let editor = state.read();
        let world = editor.scene.world();
        let (_, held) = lights_bake::of(&world).ok_or_else(gone)?;
        held.light_asset.clone()
    };
    let is_new = named.trim().is_empty();
    let asset = if is_new { file::new_path() } else { named };
    let path = file::full_path(&asset).ok_or_else(|| t!("Bake.NoProject").to_string())?;
    file::write(&path, &baked)?;

    let mut editor = state.write();
    if is_new {
        set_property(&mut editor, "light_asset", Box::new(asset.clone())).ok_or_else(gone)?;
    }
    let mut world = editor.scene.world_mut();
    let (instance, _) = lights_bake::of(&world).ok_or_else(gone)?;
    world.insert(
        instance,
        BakedLight {
            asset: asset.trim().to_owned(),
            bake: Arc::new(baked),
        },
    );
    Ok(true)
}

/// Sets a property of the level's baked lighting, as one undo step.
fn set_property(
    editor: &mut LevelEditorState,
    property: &str,
    value: Box<dyn std::any::Any + Send>,
) -> Option<()> {
    let (id, component_index) = {
        let world = editor.scene.world();
        let (instance, _) = lights_bake::of(&world)?;
        let object = attachments::owner_of(&world, instance)?;
        let index = attachments::instances(&world, object)
            .iter()
            .position(|other| *other == instance)?;
        (world.stable_id_of(object)?.to_owned(), index)
    };
    drop(execute_command(
        editor,
        SceneCommand::SetComponentProperty {
            id,
            class_name: BAKED_LIGHTING_CLASS_NAME.into(),
            component_index,
            prop_name: property.into(),
            value,
        },
    ));
    Some(())
}
