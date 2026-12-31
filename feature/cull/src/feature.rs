//! Light binning as a feature: the scene's lights binned into 16 px screen
//! tiles once the depth pyramid is built, for what lights per pixel from a
//! tile's list (deferred lighting, the forward function's drawers,
//! transparency, a terrain's local shadows).

use helio_feature_api::{pass_node, Feature, FeatureRegistrar};
use helio_frame_api::lighting::{
    model, InputsOrder, LightingModel, RegisterLightingModel, Shading, SpecularLayers,
};
use helio_frame_api::surface_route::SurfaceRoute;
use helio_frame_api::{FrameNode, Slot};

use crate::forward_resolve::POINT;
use crate::{ForwardResolvePass, ForwardResolvePorts, LightCullPass};
use helio_light_api::ForwardLighting;

/// Tiled light binning ([`crate`]).
pub struct LightCullFeature;

impl Feature for LightCullFeature {
    fn id(&self) -> &'static str {
        "helio.lights.binning"
    }

    fn register(&self, registrar: &mut FeatureRegistrar<'_>) {
        registrar.consumes(helio_light_api::SCENE_LIGHTS);
        // What shader hot reload may swap without rebuilding the graph.
        registrar.swappable::<LightCullPass>();
        // The forward model: the drawers light what they draw from the tile
        // lists this binning writes (the lights' forward function), and the
        // node at its point lights the same way what the kinds with no forward
        // version drew. No screen-space layers apply and the frame's inputs run
        // after the phase that lit the scene.
        registrar.lighting_model(
            LightingModel::new(model::FORWARD, Shading::Forward)
                .with_specular_layers(SpecularLayers::None)
                .with_inputs_order(InputsOrder::AfterLighting)
                .at(POINT),
        );
        registrar.swappable::<ForwardResolvePass>();
        registrar.node(
            pass_node(
                "forward_resolve",
                "Lighting: Forward Resolve",
                "Passes: Lighting",
                "Lights what a forward frame drew into the G-buffer (the kinds with no forward version) with the forward drawers' own light. A member only while such a kind draws.",
                |build| {
                    let light = ForwardLighting::of_finished(build.env, crate::forward_resolve::ROOM);
                    let pass = ForwardResolvePass::new(
                        build.env.device,
                        build.env.scene_format(),
                        light,
                    )
                    .with_route(build.env.setting::<SurfaceRoute>().cloned());
                    build.graph.add_pass(Box::new(pass));
                    Ok(())
                },
            )
            .with_ports::<ForwardResolvePorts>()
            .at(POINT, 0)
            .over_the_gbuffer(),
        );
        // The directional light of a light list a host wrote itself (the
        // lights' join records its own): what the sky, GI and media read.
        registrar.scene_derivation(crate::DirectionalLightsDerivation::FACTORY);
        registrar.node(
            pass_node(
                "light_cull",
                "Lighting: Tile Light Binning",
                "Passes: Scene Prep",
                "Bins the scene's lights into screen tiles.",
                |build| {
                    let (iw, ih) = build.env.internal_size();
                    let pass = LightCullPass::new(build.env.device, iw, ih);
                    build.graph.add_pass(Box::new(pass));
                    Ok(())
                },
            )
            .with_ports::<crate::LightCullPorts>()
            // After a kind's culling against the pyramid.
            .in_slot(Slot::Visibility, 100),
        );
    }
}
