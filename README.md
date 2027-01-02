# Lights

Light your levels with point, spot, directional and rectangular lights. Reflection captures give shiny surfaces their surroundings, and IES profiles shape a lamp like a real fitting.

## Get started

1. Choose **Create > Point Light**, **Spot Light**, **Directional Light** or **Rect Light**.
2. Move and rotate the light in the viewport.
3. Set its **Intensity** and **Color** in Properties.

The default intensity of a directional light is high. The guide [Lighting and sky](https://github.com/Far-Beyond-Pulsar/docs/blob/main/public/docs/guides/game-dev/lighting-and-sky.md) shows good starting values.

The plugin comes with Pulsar and is on by default, so there is nothing to add to your project. To turn it off for a project, add this to the project's `Pulsar.toml`:

```toml
[plugins]
"pulsar.lights" = false
```

## What you need

- The Pulsar editor.

## For developers

Lights and reflection captures: the light list, shadow views, the lighting models, IES profiles and light icons.

`pulsar.lights` ("Lights") is a plugin of
[Pulsar-Native](https://github.com/Far-Beyond-Pulsar/Pulsar-Native), the engine and editor that renders with
[Helio](https://github.com/Far-Beyond-Pulsar/Helio). Pulsar-Native vendors this repository as a git submodule
at `plugins/vendor/lights`.

### What it owns

The plugin brings everything about its kind: its data and methods, the contracts other plugins read, how it is
drawn, its settings and its editor UI. The engine and Helio do not know it by name.
[How Pulsar fits together](https://github.com/Far-Beyond-Pulsar/Pulsar-Native/blob/main/ARCHITECTURE.md) explains this on one page.

| Crate | Path | What |
|---|---|---|
| `helio-light-api` | `api/` | The lights' public contract: the light list and its directional light, the screen-tile binning, the shadow views' matrices, budget, settings and dirty flags, the sun's occlusion pages and their manager (`SunPageManager`, planner `sun_pages`), one a view's graph, which every filler takes from the graph's `SunPagesSlot`, with a layer a filler (terrain, mesh casters) and the reports of what changed (`SunPageReports`), the coarse sun map of casters left out of the shadow maps (`coarse_sun`; new, not yet checked in a running editor), the light another plugin's object gives (`LiveLight`), and their WGSL (the light row, the forward light function, the shadow atlas). The one crate another kind reads a light concept from. |
| `lights_plugin` | `./` (`src/`) | The plugin's root crate: the one place it registers everything it contributes (`src/runtime.rs`; `src/editor.rs` with the `editor` feature). Its integration tests are in `tests/`. |
| `lights_component` | `component/` | The light and reflection capture components, the light's source row, its join, its editor icon and the plugin's Helio feature set (shadow views, light binning, the light sampler, deferred lighting) and settings. Its editor icon image is drawn by the viewport icons plugin |
| `lights_editor` | `editor/` | The editor crate: the level editor's light icon, Create menu lights, environment mixer entries and starter setups, and the lights of an imported model's lamps (`model_lights`, an import companion) |
| `lights-examples` | `examples/` | The examples whose subject is the lights (IES profiles, many lights, light icons), over Helio's presets with the meshes' and the lights' features |
| `helio-pass-light-cull` | `feature/cull/` | Tiled light culling (Forward+ style) |
| `helio-pass-light-sampler` | `feature/sampler/` | The lights' sampler behind the frame's direct-light contract (`rays::light_samples`): the lights' records for the frame's light tree (one a light-list row, written when the list or the frame's origin changes, the changed rows listed for the tree's refit), and the evaluation of the lights the tree chose for each point a consumer asks about (GI's probe hits, the reference path tracer's bounces) by `light_sample_evaluate` |
| `helio-pass-light-direct` | `feature/direct/` | Direct light at the pixels from every local light and emitter, by ReSTIR DI over the frame's light contract, and the infinite lights' visibility |
| `helio-pass-deferred-light` | `feature/deferred/` | The deferred lighting model, over the frame's lighting inputs |
| `helio-pass-shadow-matrix` | `feature/shadows/` | The shadow views' matrices, and the sun's view the media in the scene draw their shadow into |
| `lights_ltc_gen` | `tools/ltc_gen/` | A tool: fits the table the closed form of area lights reads (`helio_light_api::ltc`) |
| `helio-light-host` | `host/` | The lights' Helio features and row components for standalone Helio hosts (pulsar.lights): the plugins' examples, tests and demos. Engines register their own components and install the lights' join. |

- **Root crate** `lights_plugin`: the only crate that registers anything
  (component classes, the Helio features and their shadow settings, the
  lights' join, the view icon, movability; with `editor`, the hierarchy
  icon, the Create menu's lights, the environment mixer's entries and the
  starter setups). A game links it without `editor`; the editor links it
  with. Other plugins never depend on it, only on `helio-light-api`.
- **Requires**: nothing. A project enables or disables the plugin in its
  `Pulsar.toml` (`[plugins]`); disabled, the kind is absent and the frame
  draws without it.
- **Works with, when they are enabled**: view icons and meshes, through
  `view-icons-api` and `helio-mesh-api`. All optional.
- **What another plugin simulates lights the scene** through `LiveLight` (`helio-light-api`): a plain component with
  the candela an object gives and the ball it comes from, or the level disc, which shines up as a pool of lava does.
  The plugin keeps a point light on each such object, or a disc light
  (`lights_component::live`), so a fire has the shadows and the light tree's sampling that a placed lamp has, and
  whoever simulates it names no light component.
- **How a light is evaluated** has one owner: `light_arrival` (the falloff and
  the spot cone, in `light_list`) and `light_incidence` (with the IES
  profile, the light function and the air a sun crosses), which the
  deferred lighting, the forward function and the sampler call; how a
  surface returns it is the frame's BSDF (`helio_frame_api::gbuffer::
  BSDF_SNIPPET`), not the lights'.
- **Its examples and GPU tests** draw whole scenes, so they also use the plugins for meshes, materials and view icons.
  The plugin itself does not need them.

### Render graph nodes

Every pass the plugin's feature adds to the default pipeline is a node of `.rendergraph` assets, registered from its feature (`registrar.node`, so only while the plugin is enabled) with generated pins, an `Enabled` parameter and the default placement below. A graph naming one while `pulsar.lights` is disabled fails validation with the plugin named. Test: `tests/graph_node.rs`; see Pulsar-Native's `docs/public/docs/engine-dev/rendering/render-graph.md` ("Plugin nodes").

| Node kind | Title | Default placement |
|---|---|---|
| `helio.pass.shadow_matrix` | Shadows: Light Matrices | Scene Prep, before the shadow-caster phase |
| `low_media` | Shadows: Media In The Scene | Scene Prep, only with a medium that casts |
| `helio.pass.shadow_atlas` | Shadows: Atlas | opens the shadow-caster phase; builds something only where shadow maps are drawn (no ray queries, analytic direct light, a sun on shadow maps, forward lighting, captures, or a feature that asks) |
| `helio.pass.shadow_atlas_retire` | Shadows: Retire Atlas | after the shadow-caster drawers |
| `helio.pass.light_cull` | Lighting: Tile Light Binning | Visibility slot, order 100 |
| `helio.pass.lights_direct` | Lights: Direct Light | Lighting Inputs slot, order 1; the primary view only |
| `helio.pass.deferred_light` | Lighting: Deferred | the deferred model's point `lighting.model.deferred` |

### Building and testing

Like [Plugin_Physics](https://github.com/Far-Beyond-Pulsar/Plugin_Physics), this plugin's crates are members
of Pulsar-Native's workspace: their dependencies are `workspace = true`, and
Helio comes from Pulsar-Native's `crates/renderer/helio` submodule. It builds
only inside a Pulsar-Native checkout:

```bash
git clone --recursive https://github.com/Far-Beyond-Pulsar/Pulsar-Native
cd Pulsar-Native
cargo check -p helio-light-api -p lights_component -p lights_editor -p lights_plugin --features lights_plugin/editor -p lights-examples -p helio-pass-light-cull -p helio-pass-light-sampler -p helio-pass-light-direct -p helio-pass-deferred-light -p helio-pass-shadow-matrix -p lights_ltc_gen -p helio-light-host --tests
cargo test -p helio-light-api -p lights_component -p lights_plugin -p helio-pass-light-cull -p helio-pass-light-sampler -p helio-pass-light-direct -p helio-pass-deferred-light -p helio-pass-shadow-matrix
```

Suites that render real frames need a GPU; CI leaves them out by name
(Pulsar-Native's `.config/nextest.toml`, `ci` profile). This repository's CI
checks the plugin inside a Pulsar-Native checkout: rustfmt, clippy and the
`ci` profile's tests.

A change that spans this plugin and Pulsar-Native (or Helio) merges
dependency-first: merge here, re-pin `plugins/vendor/lights` in Pulsar-Native to
this repository's `main`, then merge the Pulsar-Native PR (Pulsar-Native's
`docs/public/docs/engine-dev/foundations/crates.md`, "Submodule pins").

### Architecture

- [Every object kind is a plugin](https://github.com/Far-Beyond-Pulsar/Helio/blob/main/docs/architecture/plugin-migration.md): the
  rule, what Helio is, the plugin table and the "As built" notes of each
  phase.
- [The layered rewrite](https://github.com/Far-Beyond-Pulsar/Helio/blob/main/docs/architecture/layered-rewrite.md): layers, buffer
  contracts, extension points and why the renderer has this shape.
- [The `helio-architecture` skill](https://github.com/Far-Beyond-Pulsar/Helio/blob/main/.agents/skills/helio-architecture/SKILL.md): required reading for any change
  here (see `AGENTS.md`).
- Pulsar-Native's `docs/public/docs/engine-dev/foundations/plugin-system.md` and `docs/public/docs/engine-dev/foundations/crates.md`: plugin
  descriptors, the installed set and the submodule pins.

History before 2026-11-02 (when the plugin moved into Pulsar-Native) is in
Helio's repository; this repository's history starts with that move
(`git subtree split` of `plugins/vendor/lights`).

### License

MPL-2.0, as the rest of Pulsar (`LICENSE`).
