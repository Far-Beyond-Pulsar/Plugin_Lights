//! Components this engine keeps but does not consume yet say so
//! (`declare_unfinished_component!`). None of the lights' or meshes' is one.

// The plugin as a game links it: its root, with every registration.
use lights_plugin as _;

// Link the components into this test binary.
#[allow(unused_imports)]
use lights_component::ReflectionCaptureComponent as _;
#[allow(unused_imports)]
use meshes_component as _;

#[test]
fn no_component_of_the_lights_or_meshes_is_unfinished() {
    for class in [
        "ReflectionCaptureComponent",
        "StaticMeshComponent",
        "LODComponent",
        "LightComponent",
    ] {
        assert!(
            pulsar_world_registry::unfinished_component(class).is_none(),
            "{class}"
        );
    }
}
