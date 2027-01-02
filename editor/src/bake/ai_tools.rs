//! What an assistant can do with a level's baked light: bake it, watch the
//! bake, and stop it.

use anyhow::{Result, anyhow, bail};
use lights_bake::LightingQuality;
use serde_json::Value;
use tool_registry::ToolContext;
use tool_registry_macros::tool;
use ui_level_editor::ai_tools::{edit_scene, open_scene};

use crate::bake::{job, panel};

/// Where the `#[tool]` macro lists the tools of this file.
pub const AI_TOOL_NAMESPACE: &str = module_path!();

/// Bake the open level's lighting: the light that bounces between surfaces
/// that never move, and the picture each reflection capture mirrors. Runs on
/// after this returns; follow it with level_editor_lighting_status. The baked
/// light is kept in a file of its own; save the level afterwards to keep which.
///
/// # Arguments
/// * `quality` - "Preview", "Medium" or "High". Default: what the level is set
///   to.
#[tool(category = "level_editor")]
pub fn level_editor_bake_lighting(ctx: &ToolContext, quality: Option<String>) -> Result<Value> {
    let state = edit_scene(ctx)?;
    if let Some(quality) = quality {
        let quality = match quality.to_lowercase().as_str() {
            "preview" => LightingQuality::Preview,
            "medium" => LightingQuality::Medium,
            "high" => LightingQuality::High,
            _ => bail!("Unknown quality '{quality}': use Preview, Medium or High."),
        };
        job::set_quality(&mut state.write(), quality);
    }
    job::start(&state).map_err(|why| anyhow!(why))?;
    Ok(panel::summary(&state))
}

/// How the open level's baked lighting is: whether it has any, whether the
/// level changed since, how far a running bake is, and why the last one failed.
#[tool(category = "level_editor")]
pub fn level_editor_lighting_status(ctx: &ToolContext) -> Result<Value> {
    Ok(panel::summary(&open_scene(ctx)?))
}

/// Stop the bake of the open level's lighting. What the level had stays.
#[tool(category = "level_editor")]
pub fn level_editor_cancel_lighting_bake(ctx: &ToolContext) -> Result<Value> {
    let state = open_scene(ctx)?;
    job::cancel(&state.read().scene.shared_scene());
    Ok(panel::summary(&state))
}
