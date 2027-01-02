//! Importing a glTF or an FBX with lamps gives a class that places its model
//! and its lights; importing it again neither doubles a light nor undoes what
//! the user changed; and a file without lamps imports as it always did.

// The plugins as the editor links them: their roots, with every registration.

#![expect(clippy::disallowed_methods)]

use lights_plugin as _;
use meshes_plugin as _;

use std::path::{Path, PathBuf};
use std::sync::Arc;

use asset_import::{ImportDb, ImportMode, OptionValues};
use editor_task_queue::TaskStatus;
use engine_backend::scene::{
    ObjectType, SceneWorldExt, SpawnObject, attachments, classes, new_scene,
};
use glam::{DVec3, Vec3};
use lights_component::{IntensityUnits, LightComponent, LightType};
use lights_editor::model_lights::COMPANION_ID;
use meshes_component::StaticMeshComponent;
use parking_lot::Mutex;
use pulsar_class::{ClassInstance, PrefabAsset, PrefabComponent};
use pulsar_scene_model::hierarchy_transform::world_matrix_of;
use pulsar_scenedb::{Entity, World};

/// The files of the meshes' reader tests: a bulb two nodes share, a spot in a
/// moved, turned and doubled room, a sun, and a wall.
fn fixture(file: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../meshes/asset-compat/tests/fixtures")
        .join(file)
}

fn wait(id: editor_task_queue::TaskId) {
    for _ in 0..1200 {
        let task = editor_task_queue::global()
            .snapshots()
            .into_iter()
            .find(|task| task.id == id);
        if let Some(task) = task
            && !matches!(task.status, TaskStatus::Queued | TaskStatus::Running)
        {
            assert_eq!(task.status, TaskStatus::Succeeded, "{:?}", task.error);
            return;
        }
        std::thread::sleep(std::time::Duration::from_millis(25));
    }
    panic!("the import did not finish");
}

/// Import `source` as the import window does, with what it offers by default.
fn import(root: &Path, source: &Path) {
    let companions = asset_import::offers_for("mesh", &[source.to_path_buf()])
        .into_iter()
        .filter(|offer| offer.offer.default_enabled)
        .map(|offer| offer.companion_id)
        .collect();
    let ids = asset_import::submit_import_with_companions(
        root.to_path_buf(),
        vec![source.to_path_buf()],
        ImportMode::Link,
        Arc::new(Mutex::new(OptionValues::new())),
        companions,
    );
    wait(ids[0]);
}

/// Every file under `dir`, but the project's own data.
fn files(dir: &Path) -> Vec<String> {
    let mut found: Vec<String> = std::fs::read_dir(dir)
        .unwrap()
        .map(|entry| entry.unwrap().file_name().into_string().unwrap())
        .filter(|name| name != ".pulsar")
        .collect();
    found.sort();
    found
}

/// Place the class `dir` and give what stands there: each light, where it is
/// and which way it shines; and how many meshes there are.
fn placed(dir: &Path) -> (Vec<(LightComponent, DVec3, Vec3)>, usize) {
    let mut scene = new_scene();
    let world: &mut World = &mut scene.world;
    let definition = classes::registry_for_class_dir(dir)
        .resolve_script_asset(&dir.display().to_string())
        .expect("a class directory")
        .load_definition()
        .expect("a class definition");
    let spawn = SpawnObject::new("Lamps").with_object_type(ObjectType::Blueprint);
    let root =
        pulsar_class::world::instantiate_class(world, &definition, ClassInstance::default(), spawn)
            .expect("placed")
            .root();
    let mut objects = vec![root];
    let mut at = 0;
    while let Some(&object) = objects.get(at) {
        objects.extend(world.children_of(Some(object)));
        at += 1;
    }
    let mut lights = Vec::new();
    let mut meshes = 0;
    for object in objects {
        meshes += attachments::enabled_components_of::<StaticMeshComponent>(world, object).len();
        for (light, _) in attachments::enabled_components_of::<LightComponent>(world, object) {
            lights.push(standing(world, object, light));
        }
    }
    (lights, meshes)
}

fn standing(world: &World, object: Entity, light: Entity) -> (LightComponent, DVec3, Vec3) {
    let matrix = world_matrix_of(world, object).expect("an object with a place");
    let down = Vec3::from_array(lights_component::LOCAL_LIGHT_DIRECTION).as_dvec3();
    (
        world.get::<LightComponent>(light).unwrap().clone(),
        matrix.transform_point3(DVec3::ZERO),
        matrix.transform_vector3(down).normalize().as_vec3(),
    )
}

fn components(class: &Path) -> Vec<PrefabComponent> {
    PrefabAsset::load_from_dir(class).unwrap().components
}

#[test]
fn a_gltf_and_an_fbx_bring_their_lamps() {
    for file in ["lamps.gltf", "lamps.fbx"] {
        let project = tempfile::tempdir().unwrap();
        let source = project.path().join(file);
        std::fs::copy(fixture(file), &source).unwrap();
        import(project.path(), &source);
        assert_eq!(files(project.path()), ["lamps.class", file, "lamps.mesh"]);

        let (lights, meshes) = placed(&project.path().join("lamps.class"));
        assert_eq!(meshes, 1, "{file}: the model stands with its lamps");
        assert_eq!(lights.len(), 4, "{file}");
        let of = |kind| {
            lights
                .iter()
                .filter(move |(light, ..)| light.general.light_type == kind)
        };
        let near = |a: Vec3, b: [f32; 3]| {
            assert!(a.distance(Vec3::from_array(b)) < 1e-3, "{file}: {a} {b:?}");
        };

        let mut depths = Vec::new();
        for (bulb, at, _) in of(LightType::Point) {
            assert_eq!(bulb.intensity.intensity_units, IntensityUnits::Candelas);
            assert!((bulb.intensity.intensity - 120.0).abs() < 1e-3);
            assert_eq!(bulb.color.color, [1.0, 0.5, 0.25, 1.0]);
            assert!((at.y - 1.0).abs() < 1e-6 && at.x.abs() < 1e-6);
            depths.push(at.z.round() as i32);
        }
        depths.sort();
        assert_eq!(depths, [0, 5], "{file}: one light a node, in its place");

        let (spot, at, shines) = of(LightType::Spot).next().expect("the spot");
        near(at.as_vec3(), [16.0, 4.0, -2.0]);
        near(*shines, [-1.0, 0.0, 0.0]);
        assert!((spot.attenuation.inner_cone_angle - 15.0).abs() < 1e-2);
        assert!((spot.attenuation.outer_cone_angle - 30.0).abs() < 1e-2);
        assert_eq!(spot.attenuation.range, 20.0);
        assert!((spot.intensity.intensity - 300.0).abs() < 1e-3);

        let (sun, _, shines) = of(LightType::Directional).next().expect("the sun");
        near(*shines, [0.0, -(0.75f32.sqrt()), -0.5]);
        assert_eq!(sun.intensity.intensity_units, IntensityUnits::Lux);
        assert!((sun.intensity.intensity - 5000.0).abs() < 1e-2);
    }
}

#[test]
fn importing_again_follows_the_file_and_keeps_the_user_s_changes() {
    let project = tempfile::tempdir().unwrap();
    let root = project.path();
    let source = root.join("lamps.gltf");
    std::fs::copy(fixture("lamps.gltf"), &source).unwrap();
    import(root, &source);
    let class = root.join("lamps.class");
    let first = components(&class);
    let slots = |components: &[PrefabComponent]| {
        let slots = components.iter().map(|c| c.slot_id.clone());
        slots.collect::<Vec<_>>()
    };

    // The user paints the spot red in the class, whose editor shows and sets
    // each property where the import put it.
    let mut prefab = PrefabAsset::load_from_dir(&class).unwrap();
    let spot = first
        .iter()
        .position(|c| c.data["general"]["light_type"] == "Spot")
        .unwrap();
    let layout = pulsar_class::template::layout("LightComponent");
    let data = &mut prefab.components[spot].data;
    assert_eq!(layout.value_in(data, "light_type").unwrap(), "Spot");
    assert_eq!(layout.value_in(data, "intensity").unwrap(), 300.0);
    layout.set_value_in(data, "color", serde_json::json!([1.0, 0.0, 0.0, 1.0]));
    // A property field gives an enum's number; the class keeps its name.
    layout.set_value_in(data, "light_type", serde_json::json!(2));
    assert_eq!(data["general"]["light_type"], "Spot");
    prefab.save_to_dir(&class).unwrap();

    // The file's spot and bulb become brighter.
    let text = std::fs::read_to_string(&source).unwrap();
    let edited = text
        .replace("\"intensity\": 300", "\"intensity\": 900")
        .replace("\"intensity\": 120", "\"intensity\": 240");
    assert_ne!(text, edited);
    std::fs::write(&source, edited).unwrap();
    wait(asset_import::submit_reimport(root.to_path_buf(), "lamps.gltf").unwrap());

    let again = components(&class);
    assert_eq!(slots(&again), slots(&first), "nothing doubled or replaced");
    assert_eq!(again[spot].data["intensity"]["intensity"], 900.0);
    assert_eq!(
        again[spot].data["color"]["color"],
        serde_json::json!([1.0, 0.0, 0.0, 1.0])
    );
    let (lights, _) = placed(&class);
    let bulbs = lights
        .iter()
        .filter(|(light, ..)| light.intensity.intensity == 240.0);
    assert_eq!(bulbs.count(), 2);

    // Importing the file once more from the window is the same as re-importing.
    import(root, &source);
    assert_eq!(components(&class), again);
    assert_eq!(files(root), ["lamps.class", "lamps.gltf", "lamps.mesh"]);
}

#[test]
fn a_file_without_lamps_imports_as_before() {
    let project = tempfile::tempdir().unwrap();
    let source = project.path().join("cube.fbx");
    std::fs::copy(
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../../../assets/meshes/primitives/SM_Cube.fbx"),
        &source,
    )
    .unwrap();
    import(project.path(), &source);
    assert_eq!(files(project.path()), ["cube.fbx", "cube.mesh"]);
    let record = ImportDb::load(project.path());
    let record = record.find_source("cube.fbx").expect("linked");
    assert!(record.outputs.is_empty());
    assert_eq!(record.companions, [COMPANION_ID], "ready for a later lamp");
}
