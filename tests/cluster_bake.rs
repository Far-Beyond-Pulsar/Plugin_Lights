//! A level baked as a cluster's agent bakes it: a second process, which never
//! had the project open, is given the builder's input and nothing else.
//! Needs an adapter that traces rays (lavapipe does); skips without one.

#![cfg(feature = "gpu")]
#![expect(clippy::disallowed_methods)]

// What the level is made of, linked as a builder host loads it.
use default_pipelines_plugin as _;
use materials_plugin as _;
use meshes_plugin as _;
use post_plugin as _;

#[path = "support/room.rs"]
mod room;

use std::path::Path;
use std::sync::Arc;

use engine_backend::scene::lock::SceneLockExt as _;
use lights_plugin::lights_bake::file::LevelBake;
use lights_plugin::lights_bake::{BakedLightingComponent, LightingQuality, extract, remote};
use pulsar_nebula::{JobContext, Resources};

/// Set in the process that plays the agent: the folder the job is in.
const AGENT: &str = "PULSAR_TEST_AGENT";

fn agent(folder: &Path) {
    let (device, queue) = room::device().expect("the parent found one");
    let input = std::fs::read(folder.join("input")).unwrap();
    let resources = Resources::default()
        .with(Arc::new(device))
        .with(Arc::new(queue));
    let builder = remote::builder("test");
    let context = JobContext::new(&|_| {}, &|line| println!("{line}"), &[]);
    let output = (builder.build)(&context, &resources, &input).expect("the agent bakes");
    std::fs::write(folder.join("output"), output).unwrap();
}

#[test]
fn an_agent_bakes_a_level_it_is_sent() {
    if let Some(folder) = std::env::var_os(AGENT) {
        return agent(Path::new(&folder));
    }
    if room::device().is_none() {
        eprintln!("skipping: no adapter that traces rays");
        return;
    }
    let folder = tempfile::tempdir().unwrap();
    let project = folder.path().join("project");
    room::write_project(&project);
    let scene = room::load(&project, "");
    let inputs = extract::inputs(&scene.read_traced().world);
    let held = BakedLightingComponent {
        quality: LightingQuality::Preview,
        ..BakedLightingComponent::default()
    };
    let input = remote::input(&project, &project.join("room.level"), &held, inputs).unwrap();
    std::fs::write(folder.path().join("input"), input).unwrap();
    // The agent has only what it was sent.
    std::fs::remove_dir_all(&project).unwrap();

    let status = std::process::Command::new(std::env::current_exe().unwrap())
        .args([
            "an_agent_bakes_a_level_it_is_sent",
            "--exact",
            "--nocapture",
        ])
        .env(AGENT, folder.path())
        .status()
        .unwrap();
    assert!(status.success());
    let output = std::fs::read(folder.path().join("output")).unwrap();
    let baked = LevelBake::from_bytes(&output).unwrap();
    assert_eq!(baked.inputs, inputs);
    assert_eq!(baked.light.surfaces().count(), 2);
    assert_eq!(baked.laid_out.len(), 2);
}
