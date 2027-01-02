//! The room the bake's tests bake: a floor and a red wall under a lamp.

use std::path::Path;

use engine_backend::scene::{RuntimeLevel, SharedScene};
use lights_plugin::lights_component::ReflectionCaptureComponent;
use serde_json::{Value, json};

pub fn device() -> Option<(wgpu::Device, wgpu::Queue)> {
    let instance = wgpu::Instance::new(helio_core::wgpu_instance_descriptor().with_env());
    let adapter = pollster::block_on(instance.request_adapter(&Default::default())).ok()?;
    let features = adapter.features();
    if !features.contains(wgpu::Features::EXPERIMENTAL_RAY_QUERY) {
        return None;
    }
    pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
        required_features: helio::required_wgpu_features(features),
        required_limits: helio::required_wgpu_limits(adapter.limits()),
        experimental_features: helio::required_experimental_features(features),
        ..Default::default()
    }))
    .ok()
}

/// A floor and a red wall under a lamp, a capture between them, and a crate
/// that moves; its bake at `light`.
fn room(light: &str) -> Value {
    let object = |id: &str, at: [f32; 3], size: [f32; 3]| {
        json!({
            "id": id, "name": id, "object_type": "Empty",
            "transform": { "position": at, "rotation": [0.0, 0.0, 0.0], "scale": size },
            "parent": null, "visible": true, "locked": false, "props": {}
        })
    };
    // In metres: the cube's file is 200 across.
    let block = |id, at, size: [f32; 3]| object(id, at, size.map(|metres| metres / 200.0));
    // As the editor saves them, with ids that stay: a bake is kept by them.
    let ids = std::cell::Cell::new(0);
    let of = |class: &str, mut data: Value| {
        ids.set(ids.get() + 1);
        data["__instance_id"] = json!(format!("{:032x}", ids.get()));
        json!([{ "index": 0, "class_name": class, "data": data, "enabled": true }])
    };
    let mesh = |color: [f32; 4], movability: &str| {
        of(
            "StaticMeshComponent",
            json!({
                "mesh_asset": "meshes/cube.fbx", "movability": movability,
                "legacy_material_override": {
                    "base_color": color, "metallic": 0.0, "roughness": 0.9,
                    "emissive_color": [0.0, 0.0, 0.0], "emissive_intensity": 0.0, "alpha": 1.0
                }
            }),
        )
    };
    json!({
        "version": "2.1",
        "objects": [
            block("floor", [0.0, -0.1, 0.0], [4.0, 0.1, 4.0]),
            block("wall", [-2.0, 1.0, 0.0], [0.1, 2.0, 4.0]),
            block("crate", [1.0, 0.3, 0.0], [0.4, 0.4, 0.4]),
            object("lamp", [0.0, 1.5, 0.5], [1.0; 3]),
            object("mirror", [0.0, 1.0, 0.0], [1.0; 3]),
            object("light", [0.0; 3], [1.0; 3]),
        ],
        "components": {
            "floor": mesh([0.8, 0.8, 0.8, 1.0], "Static"),
            "wall": mesh([0.9, 0.05, 0.05, 1.0], "Static"),
            "crate": mesh([0.1, 0.1, 0.9, 1.0], "Movable"),
            "lamp": of("LightComponent", json!({
                "general": { "light_type": "Point", "movability": "Static" },
                "intensity": { "intensity": 2000.0 }
            })),
            "mirror": of("ReflectionCaptureComponent", json!(ReflectionCaptureComponent::default())),
            "light": of("BakedLightingComponent", json!({ "quality": "Preview", "light_asset": light })),
        },
        "metadata": {}
    })
}

/// Writes `room(light)` into `project` and loads it.
pub fn load(project: &Path, light: &str) -> SharedScene {
    let path = project.join("room.level");
    std::fs::write(&path, room(light).to_string()).unwrap();
    RuntimeLevel::load(&path).expect("level loads").scene()
}

/// The project a level of the room is in: its mesh, and this process's.
pub fn write_project(project: &Path) {
    std::fs::create_dir_all(project.join("meshes")).unwrap();
    std::fs::copy(
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../../../assets/meshes/primitives/SM_Cube.fbx"),
        project.join("meshes/cube.fbx"),
    )
    .unwrap();
    engine_state::EngineContext::new().set_global();
    engine_state::set_project_path(project.display().to_string());
}
