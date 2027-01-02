use std::sync::Arc;

use helio_core::graph::ports::{Buffer, Io, Port, PortDecl, Ports, Texture, Value};
use helio_core::{PassContext, PassIo, RenderPass, Result as HelioResult};
use helio_frame_api::lighting::{ENVIRONMENT_CUBES, ENVIRONMENT_CUBES_SAMPLER};

use crate::data::BakedData;

/// The inject pass's ports: what a bake supplies to the frame.
#[derive(Clone, Copy)]
pub struct InjectPorts {
    regions: Port<Buffer>,
    cubes: Port<Texture>,
    sampler: Port<Value<wgpu::Sampler>>,
}

impl Ports for InjectPorts {
    fn declare(io: &mut Io) -> Self {
        Self {
            regions: io.publish("lightmap_regions", helio_mesh_api::LIGHTMAP_REGIONS),
            cubes: io.publish("environment_cubes", ENVIRONMENT_CUBES),
            sampler: io.publish("environment_cubes_sampler", ENVIRONMENT_CUBES_SAMPLER),
        }
    }
}

/// Publishes a bake's results: the lightmap regions
/// (`helio_mesh_api::LIGHTMAP_REGIONS`, which the meshes' G-buffer drawer
/// reads) and the reflection captures (the frame's environment cubes). What
/// the bake does not hold stays unpublished.
///
/// No GPU work.
pub struct BakeInjectPass {
    decls: Vec<PortDecl>,
    io: InjectPorts,
    data: Arc<BakedData>,
}

impl BakeInjectPass {
    pub fn new(data: Arc<BakedData>) -> Self {
        let (decls, io) = InjectPorts::declared(Vec::new());
        Self { decls, io, data }
    }
}

impl RenderPass for BakeInjectPass {
    fn ports(&self) -> &[PortDecl] {
        &self.decls
    }

    fn name(&self) -> &'static str {
        "BakeInject"
    }

    fn execute(&mut self, _ctx: &mut PassContext) -> HelioResult<()> {
        Ok(()) // no GPU commands
    }

    fn publish(&self, ports: &mut PassIo<'_>) {
        if let Some(lightmap) = &self.data.lightmap {
            ports.publish_buffer(self.io.regions, &lightmap.regions.lock().unwrap());
        }
        if let Some(reflection) = &self.data.reflection {
            ports.publish_view(self.io.cubes, &reflection.view);
            ports.publish(self.io.sampler, reflection.sampler.clone());
        }
    }
}
