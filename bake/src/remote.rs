//! The bake as a Nebula job ([`builder`]): in the editor's process it bakes the
//! level that is open, and on a cluster's agent it unpacks the project it was
//! given, loads the level and bakes that.

use std::collections::BTreeSet;
use std::path::{Component, Path};
use std::sync::{Arc, Mutex};

use engine_backend::scene::lock::SceneLockExt as _;
use engine_backend::scene::{RuntimeLevel, SharedScene};
use engine_backend::services::render_runtimes;
use engine_fs::virtual_fs;
use pulsar_nebula::proto::{BuildId, LaneKind, Outcome};
use pulsar_nebula::{Build, Builder, BuilderJob, Input, JobContext, Resources};
use serde::{Deserialize, Serialize};

use crate::bake::{self, Stage};
use crate::file::LevelBake;
use crate::{BakedLightingComponent, LightingQuality, extract};

const ID: &str = "bake.level.light";
const VERSION: u32 = 1;
/// A level that needs more than this is not sent to an agent.
const LARGEST_INPUT: u64 = 1 << 30;

/// The builder, which the plugin's root registers.
pub const fn builder(origin: &'static str) -> Builder {
    Builder {
        origin,
        id: ID,
        version: VERSION,
        lane: LaneKind::Gpu,
        build: run_builder,
    }
}

static HERE: Builder = builder(env!("CARGO_PKG_NAME"));

/// What an agent needs to bake a level it has never seen.
#[derive(Default, Serialize, Deserialize)]
struct Job {
    /// The level's file, in the project.
    level: String,
    /// The project's files the level needs, by their paths in it, in order.
    files: Vec<(String, Vec<u8>)>,
    /// The ids its file index records for them, as `(kind, id, path)`.
    ids: Vec<(String, String, String)>,
    quality: LightingQuality,
    detail: f32,
    /// [`extract::inputs`] of the level as it is open: an agent that loads
    /// another says so instead of baking it.
    inputs: u64,
}

/// What hears where a bake is and says whether to go on with it.
pub type GoOn = Box<dyn FnMut(Stage) -> bool + Send>;

/// The level that is open, which this process lends the builder.
struct Open {
    scene: SharedScene,
    go_on: Mutex<GoOn>,
    stopped: Arc<std::sync::atomic::AtomicBool>,
}

/// Bakes the level open as `scene` at `held`'s quality, as a Nebula job: on the
/// configured cluster when there is one, else here. `level` is the file it was
/// saved in. Blocks until done; `Ok(None)` when `go_on` said not to go on.
pub fn run(
    scene: &SharedScene,
    level: Option<&Path>,
    held: &BakedLightingComponent,
    mut go_on: GoOn,
) -> Result<Option<LevelBake>, String> {
    if !go_on(Stage::Loading) {
        return Ok(None);
    }
    let job = match pulsar_nebula::cluster_config() {
        Some(_) => {
            let root = engine_state::get_project_path().ok_or("no project is open")?;
            let inputs = extract::inputs(&scene.read_traced().world);
            let level = level.ok_or("save the level, then bake")?;
            pack(Path::new(&root), level, held, inputs)?
        }
        None => Job {
            quality: held.quality,
            detail: held.detail,
            ..Job::default()
        },
    };
    let stopped = Arc::new(std::sync::atomic::AtomicBool::new(false));
    let resources = Resources::default().with(Open {
        scene: scene.clone(),
        go_on: Mutex::new(go_on),
        stopped: stopped.clone(),
    });
    let mut output = None;
    let mut build = Build::new(BuildId::new());
    build
        .builder_job(
            BuilderJob {
                title: "Lighting".into(),
                builder: &HERE,
                input: Input::from(pulsar_nebula::encode(&job)?),
                store: None,
                resources,
                output: &mut output,
            },
            &[],
        )
        .map_err(|error| error.to_string())?;
    let report = pulsar_nebula::run(build);
    if stopped.load(std::sync::atomic::Ordering::Relaxed) {
        return Ok(None);
    }
    match output {
        Some(bytes) => LevelBake::from_bytes(&bytes).map(Some),
        None => Err(report
            .outcomes
            .into_iter()
            .find_map(|outcome| match outcome {
                Outcome::Failed(why) => Some(why),
                _ => None,
            })
            .unwrap_or_else(|| "the bake made nothing".into())),
    }
}

/// The input of [`builder`] that bakes the level saved at `level`, of the
/// project at `root`, on an agent. `inputs` is [`extract::inputs`] of the level
/// as it is open.
pub fn input(
    root: &Path,
    level: &Path,
    held: &BakedLightingComponent,
    inputs: u64,
) -> Result<Vec<u8>, String> {
    pulsar_nebula::encode(&pack(root, level, held, inputs)?)
}

/// What every level's load reads of a project besides what the level names.
const ALWAYS: [&str; 5] = [
    pulsar_plugins::PROJECT_FILE,
    "Pulsar/project.json",
    ".pulsar/project",
    ".pulsar/import_db.json",
    ".pulsar/texture_groups.json",
];

/// What of the project an agent loads the level from.
fn pack(
    root: &Path,
    level: &Path,
    held: &BakedLightingComponent,
    inputs: u64,
) -> Result<Job, String> {
    let in_project = level
        .strip_prefix(root)
        .map_err(|_| "the level is not saved in the project")?;
    let needed =
        pulsar_content::needed(root, &[level.to_path_buf()]).map_err(|error| error.to_string())?;
    let mut paths: BTreeSet<String> = needed.files.into_iter().collect();
    for always in ALWAYS {
        take_all(root, always, &mut paths)?;
    }
    let mut size = 0;
    let mut files = Vec::with_capacity(paths.len());
    for path in paths {
        let bytes =
            virtual_fs::read_file(&root.join(&path)).map_err(|error| format!("{path}: {error}"))?;
        size += bytes.len() as u64;
        if size > LARGEST_INPUT {
            return Err(format!(
                "the level needs more than the {} MB a build cluster is sent",
                LARGEST_INPUT >> 20
            ));
        }
        files.push((path, bytes));
    }
    Ok(Job {
        level: in_project.to_string_lossy().replace('\\', "/"),
        files,
        ids: needed.ids,
        quality: held.quality,
        detail: held.detail,
        inputs,
    })
}

/// Adds the file at `path` of the project, or every file under it.
fn take_all(root: &Path, path: &str, into: &mut BTreeSet<String>) -> Result<(), String> {
    let at = root.join(path);
    if !virtual_fs::exists(&at).unwrap_or(false) {
        return Ok(());
    }
    if !virtual_fs::is_dir(&at) {
        into.insert(path.to_owned());
        return Ok(());
    }
    let entries = virtual_fs::list_dir(&at).map_err(|error| format!("{path}: {error}"))?;
    for entry in entries {
        take_all(root, &format!("{path}/{}", entry.name), into)?;
    }
    Ok(())
}

fn run_builder(
    context: &JobContext<'_>,
    resources: &Resources,
    input: &[u8],
) -> Result<Vec<u8>, String> {
    let job: Job = pulsar_nebula::decode(input)?;
    let held = BakedLightingComponent {
        quality: job.quality,
        detail: job.detail,
        ..BakedLightingComponent::default()
    };
    let baked = match resources.get::<Open>() {
        Some(open) => {
            let mut go_on = open
                .go_on
                .lock()
                .unwrap_or_else(|poison| poison.into_inner());
            let baked = bake::bake(&open.scene, bake::quality(&held), &mut *go_on)?;
            if baked.is_none() {
                open.stopped
                    .store(true, std::sync::atomic::Ordering::Relaxed);
            }
            baked.ok_or("stopped")?
        }
        None => bake_packed(context, resources, job, &held)?,
    };
    baked.to_bytes()
}

/// The folder this process unpacked a project into, kept until the next.
static SCRATCH: Mutex<Option<tempfile::TempDir>> = Mutex::new(None);

fn bake_packed(
    context: &JobContext<'_>,
    resources: &Resources,
    job: Job,
    held: &BakedLightingComponent,
) -> Result<LevelBake, String> {
    let (Some(device), Some(queue)) = (
        resources.get::<Arc<wgpu::Device>>(),
        resources.get::<Arc<wgpu::Queue>>(),
    ) else {
        return Err("no graphics device to bake on".to_owned());
    };
    if !device
        .features()
        .contains(wgpu::Features::EXPERIMENTAL_RAY_QUERY)
    {
        return Err(
            "this machine's graphics card cannot trace rays, which a bake needs".to_owned(),
        );
    }
    let mut scratch = SCRATCH.lock().unwrap_or_else(|poison| poison.into_inner());
    // A process with a project of its own (an editor) keeps it.
    if let Some(open) = engine_state::get_project_path()
        && scratch
            .as_ref()
            .is_none_or(|dir| dir.path() != Path::new(&open))
    {
        return Err("a bake cannot replace the project this process has open".to_owned());
    }
    context.log(format!("Unpacking {} project files", job.files.len()));
    let dir = tempfile::tempdir().map_err(|error| error.to_string())?;
    for (relative, bytes) in &job.files {
        let path = dir.path().join(inside(relative)?);
        path.parent()
            .map_or(Ok(()), virtual_fs::create_dir_all)
            .and_then(|()| virtual_fs::write_file(&path, bytes))
            .map_err(|error| format!("{relative}: {error}"))?;
    }
    if !job.ids.is_empty() {
        let index = engine_fs::open_project_file_index(dir.path())
            .map_err(|error| error.to_string())?
            .ok_or("the unpacked project has no file index")?;
        for (kind, id, relative) in &job.ids {
            index
                .record_typed_asset_id(kind, id, &dir.path().join(inside(relative)?))
                .map_err(|error| error.to_string())?;
        }
    }
    if engine_state::EngineContext::global().is_none() {
        engine_state::EngineContext::new().set_global();
    }
    engine_state::set_project_path(dir.path().display().to_string());
    let level = dir.path().join(inside(&job.level)?);
    *scratch = Some(dir);
    // The card this job was given is the one to bake on.
    render_runtimes::global().offer_device((**device).clone(), (**queue).clone());
    let scene = RuntimeLevel::load(&level)
        .map_err(|error| format!("the level does not load: {error}"))?
        .scene();
    let mut last = None;
    let baked = bake::bake_alone(&scene, bake::quality(held), |stage| {
        let tenth = match stage {
            Stage::Tracing(done) => (done * 10.0) as u32,
            _ => 0,
        };
        let now = (std::mem::discriminant(&stage), tenth);
        if last != Some(now) {
            last = Some(now);
            context.log(format!("{stage:?}"));
        }
        true
    })?
    .ok_or("stopped")?;
    if baked.inputs != job.inputs {
        return Err("the level loaded here is not the one open: save it, then bake".to_owned());
    }
    Ok(baked)
}

/// `path` as one inside a project.
fn inside(path: &str) -> Result<&Path, String> {
    let path = Path::new(path);
    let is_inside = path.components().all(|c| matches!(c, Component::Normal(_)));
    is_inside
        .then_some(path)
        .ok_or_else(|| format!("`{}` is no path in a project", path.display()))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn paths_stay_inside_the_project() {
        assert!(inside("a/b.level").is_ok());
        assert!(inside("../b.level").is_err());
        assert!(inside("/etc/passwd").is_err());
    }
}
