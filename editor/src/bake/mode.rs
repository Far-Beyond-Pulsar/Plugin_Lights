//! The Lighting mode. The pointer selects and moves objects as in Level Edit:
//! only the panel is its own.

use std::sync::Arc;

use gpui::AppContext as _;
use rust_i18n::t;
use ui_level_editor::{
    ModeLayout, ModePanelContext, ToolMode, ToolModeContext, ToolModeId, ToolPointerEvent,
    ToolPointerResult,
};

use crate::bake::panel::LightingPanel;

pub const LIGHTING_MODE: ToolModeId = ToolModeId("lights.baking");

#[derive(Clone, Copy, Default)]
pub struct LightingMode;

impl ToolMode for LightingMode {
    fn id(&self) -> ToolModeId {
        LIGHTING_MODE
    }

    fn label(&self) -> String {
        t!("Bake.Title").to_string()
    }

    fn icon(&self) -> ui::IconName {
        ui::IconName::LightBulb
    }

    fn description(&self) -> String {
        t!("Bake.Description").to_string()
    }

    fn layout(&self) -> ModeLayout {
        ModeLayout {
            show_right_dock: true,
            dock_width: None,
        }
    }

    fn build_panels(
        &self,
        ctx: &mut ModePanelContext<'_, '_>,
    ) -> Vec<Arc<dyn ui::dock::PanelView>> {
        let state = ctx.state.clone();
        let window = &mut *ctx.window;
        vec![Arc::new(
            ctx.cx.new(|cx| LightingPanel::new(state, window, cx)),
        )]
    }

    fn on_mode_entered(&mut self, _: &mut ToolModeContext) {}

    fn on_mode_exited(&mut self, _: &mut ToolModeContext) {}

    fn on_pointer(&mut self, _: &ToolPointerEvent, _: &mut ToolModeContext) -> ToolPointerResult {
        ToolPointerResult::PassThrough
    }

    fn clone_box(&self) -> Box<dyn ToolMode> {
        Box::new(*self)
    }
}
