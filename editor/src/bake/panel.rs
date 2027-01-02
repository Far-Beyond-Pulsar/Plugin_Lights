//! The Lighting panel: bake, how it goes, and what the level has. The baked
//! light's other settings are in Properties, as everything's are.

use std::time::{Duration, Instant};

use engine_backend::scene::lock::SceneLockExt as _;
use engine_backend::scene::{SceneWorldExt as _, attachments};
use gpui::prelude::FluentBuilder as _;
use gpui::*;
use lights_bake::{LightingQuality, bake, extract, loaded};
use rust_i18n::t;
use ui::button::{Button, ButtonVariants as _};
use ui::progress::Progress;
use ui::{ActiveTheme as _, Disableable as _, Icon, IconName, Selectable as _, Sizable as _};
use ui::{h_flex, v_flex};
use ui_common::{chrome, tokens};
use ui_level_editor::commands::{SceneCommand, execute_command};
use ui_level_editor::extend::spawn_frame_pump;

use crate::bake::job::{self, SharedState, Status};

const QUALITIES: [(LightingQuality, &str, &str); 3] = [
    (LightingQuality::Preview, "Bake.Preview", "Bake.PreviewHint"),
    (LightingQuality::Medium, "Bake.Medium", "Bake.MediumHint"),
    (LightingQuality::High, "Bake.High", "Bake.HighHint"),
];

/// How often a level that changed is compared with its bake.
const COMPARE_EVERY: Duration = Duration::from_secs(3);

/// What a level has of baked light.
#[derive(Clone, Debug, Default, PartialEq)]
pub(crate) enum Light {
    /// Nothing holds any.
    #[default]
    None,
    NotBaked,
    Loading,
    /// The file it names is gone, or is not one.
    Unreadable,
    Baked(Facts),
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(crate) struct Facts {
    /// What it was made of ([`extract::inputs`]).
    pub inputs: u64,
    pub surfaces: usize,
    pub captures: usize,
    pub texels_per_metre: f32,
    /// Fewer texels than the settings ask for.
    pub is_coarser: bool,
    /// Surfaces no lightmap could be laid out for.
    pub skipped: usize,
}

impl Light {
    pub fn read(state: &SharedState) -> (Self, LightingQuality) {
        let state = state.read();
        let world = state.scene.world();
        let Some((_, held)) = lights_bake::of(&world) else {
            return Default::default();
        };
        let light = if held.light_asset.trim().is_empty() {
            Self::NotBaked
        } else if let Some(bake) = loaded::of(&world) {
            Self::Baked(Facts {
                inputs: bake.inputs,
                surfaces: bake.light.surfaces().count(),
                captures: bake.light.capture_layers().count(),
                texels_per_metre: bake.light.texels_per_metre,
                is_coarser: bake.light.texels_per_metre
                    < bake::quality(held).texels_per_metre * 0.99,
                skipped: bake.light.skipped.len(),
            })
        } else if loaded::is_settling(&world) {
            Self::Loading
        } else {
            Self::Unreadable
        };
        (light, held.quality)
    }
}

/// Everything the panel shows; it is drawn again when this changes.
#[derive(Clone, Default, PartialEq)]
struct Shown {
    light: Light,
    quality: LightingQuality,
    job: Status,
    is_playing: bool,
    /// The level is not as it was baked.
    is_old: bool,
}

/// What the level is made of now, worked out off the UI thread.
#[derive(Default)]
struct Compared {
    /// The world's revision it was read at.
    revision: Option<u64>,
    last: Option<Instant>,
    inputs: Option<u64>,
    running: Option<Task<()>>,
}

pub struct LightingPanel {
    state: SharedState,
    focus: FocusHandle,
    shown: Shown,
    compared: Compared,
    /// Why the last press of Bake started nothing.
    refused: Option<String>,
}

impl LightingPanel {
    pub fn new(state: SharedState, window: &mut Window, cx: &mut Context<Self>) -> Self {
        spawn_frame_pump(&cx.entity(), window, |this, _, cx| {
            this.compare(cx);
            let shown = this.read();
            if shown != this.shown {
                this.shown = shown;
                cx.notify();
            }
        });
        let mut panel = Self {
            state,
            focus: cx.focus_handle(),
            shown: Shown::default(),
            compared: Compared::default(),
            refused: None,
        };
        panel.shown = panel.read();
        panel
    }

    fn read(&self) -> Shown {
        let (light, quality) = Light::read(&self.state);
        let state = self.state.read();
        let is_old = match (&light, self.compared.inputs) {
            (Light::Baked(facts), Some(inputs)) => facts.inputs != inputs,
            _ => false,
        };
        Shown {
            light,
            quality,
            job: job::status(&state.scene.shared_scene()),
            is_playing: !state.scene.is_edit_mode(),
            is_old,
        }
    }

    /// Looks at what the level is made of when it changed.
    fn compare(&mut self, cx: &mut Context<Self>) {
        let has_bake = matches!(self.shown.light, Light::Baked(_));
        let is_due = self
            .compared
            .last
            .is_none_or(|at| at.elapsed() > COMPARE_EVERY);
        let is_idle = !matches!(self.shown.job, Status::Running(_)) && !self.shown.is_playing;
        if !has_bake || !is_due || !is_idle || self.compared.running.is_some() {
            return;
        }
        let state = self.state.read();
        let revision = state.scene.world_revision();
        if self.compared.revision == Some(revision) {
            return;
        }
        let scene = state.scene.shared_scene();
        drop(state);
        self.compared.revision = Some(revision);
        let read = cx.background_spawn(async move {
            let world = &scene.read_traced().world;
            // A mesh that is not loaded yet is no other mesh.
            (!world.asset_work_pending()).then(|| extract::inputs(world))
        });
        self.compared.running = Some(cx.spawn(async move |this, cx| {
            let inputs = read.await;
            // The panel may be gone.
            let _ = this.update(cx, |this, _| {
                this.compared.running = None;
                this.compared.last = Some(Instant::now());
                match inputs {
                    Some(inputs) => this.compared.inputs = Some(inputs),
                    None => this.compared.revision = None,
                }
            });
        }));
    }

    fn bake(&mut self, cx: &mut Context<Self>) {
        self.refused = job::start(&self.state).err();
        self.compared.revision = None;
        cx.notify();
    }

    fn bake_button(&self, label: String, cx: &mut Context<Self>) -> Button {
        let why_not = match self.shown.job {
            Status::Busy => Some(t!("Bake.Busy")),
            _ if self.shown.is_playing => Some(t!("Bake.StopPlay")),
            _ => None,
        };
        Button::new("bake-start")
            .primary()
            .small()
            .label(label)
            .disabled(why_not.is_some())
            .tooltip(why_not.unwrap_or_else(|| t!("Bake.StartHint")).to_string())
            .on_click(cx.listener(|this, _: &ClickEvent, _, cx| this.bake(cx)))
    }

    /// Selects the object that holds the baked light, which shows it in
    /// Properties.
    fn select(&self) {
        let mut state = self.state.write();
        let object = {
            let world = state.scene.world();
            let owner = lights_bake::of(&world)
                .and_then(|(instance, _)| attachments::owner_of(&world, instance));
            owner.and_then(|owner| world.stable_id_of(owner).map(str::to_owned))
        };
        if object.is_some() {
            drop(execute_command(
                &mut state,
                SceneCommand::SelectObject { id: object },
            ));
        }
    }

    fn running(&self, stage: bake::Stage, cx: &mut Context<Self>) -> Div {
        let done = job::progress(stage) * 100.0;
        let scene = self.state.read().scene.shared_scene();
        v_flex()
            .gap_2()
            .child(
                h_flex()
                    .justify_between()
                    .text_sm()
                    .child(job::stage_name(stage))
                    .when(matches!(stage, bake::Stage::Tracing(_)), |row| {
                        row.child(div().font_family(tokens::MONO).child(format!("{done:.0}%")))
                    }),
            )
            .child(Progress::new().value(done))
            .child(
                h_flex().child(
                    Button::new("bake-cancel")
                        .small()
                        .outline()
                        .label(t!("Bake.Cancel").to_string())
                        .on_click(cx.listener(move |_, _: &ClickEvent, _, _| job::cancel(&scene))),
                ),
            )
    }

    fn qualities(&self, cx: &mut Context<Self>) -> Div {
        let chosen = self.shown.quality;
        let buttons = QUALITIES.map(|(quality, label, _)| {
            Button::new(label)
                .small()
                .outline()
                .selected(quality == chosen)
                .label(t!(label).to_string())
                .on_click(cx.listener(move |this, _: &ClickEvent, _, cx| {
                    let mut state = this.state.write();
                    job::set_quality(&mut state, quality);
                    cx.notify();
                }))
        });
        let hint = QUALITIES.iter().find(|(quality, ..)| *quality == chosen);
        v_flex()
            .gap_1()
            .child(caption(t!("Bake.Quality").to_string(), cx))
            .child(h_flex().flex_wrap().gap_1().children(buttons))
            .children(hint.map(|(.., hint)| caption(t!(*hint).to_string(), cx)))
    }

    /// What the level has, a line each.
    fn lines(&self, cx: &App) -> Vec<Div> {
        let theme = cx.theme();
        let line = |icon: IconName, tone: Hsla, text: String| {
            h_flex()
                .gap_1()
                .items_start()
                .child(Icon::new(icon).size(tokens::ICON_BUTTON).text_color(tone))
                .child(div().flex_1().min_w_0().text_sm().child(text))
        };
        let warning = |text| line(IconName::TriangleAlert, theme.warning, text);
        let facts = match &self.shown.light {
            Light::None => return Vec::new(),
            Light::NotBaked => return vec![warning(t!("Bake.NotBaked").to_string())],
            Light::Loading => {
                return vec![caption(t!("Bake.Reading").to_string(), cx)];
            }
            Light::Unreadable => return vec![warning(t!("Bake.Unreadable").to_string())],
            Light::Baked(facts) => facts,
        };
        let state = if self.shown.is_old {
            warning(t!("Bake.Old").to_string())
        } else {
            line(
                IconName::CircleCheck,
                theme.success,
                t!("Bake.UpToDate").to_string(),
            )
        };
        let mut lines = vec![
            state,
            caption(
                t!(
                    "Bake.Has",
                    surfaces = facts.surfaces,
                    captures = facts.captures
                )
                .to_string(),
                cx,
            ),
        ];
        if facts.is_coarser {
            let texels = format!("{:.1}", facts.texels_per_metre);
            lines.push(warning(t!("Bake.Coarser", texels = texels).to_string()));
        }
        if facts.skipped > 0 {
            lines.push(warning(
                t!("Bake.Skipped", count = facts.skipped).to_string(),
            ));
        }
        lines
    }
}

fn caption(text: String, cx: &App) -> Div {
    div()
        .text_xs()
        .text_color(cx.theme().muted_foreground)
        .child(text)
}

impl EventEmitter<ui::dock::PanelEvent> for LightingPanel {}

impl Focusable for LightingPanel {
    fn focus_handle(&self, _: &App) -> FocusHandle {
        self.focus.clone()
    }
}

impl ui::dock::Panel for LightingPanel {
    fn panel_name(&self) -> &'static str {
        "bake.lighting"
    }

    fn title(&self, _: &Window, _: &App) -> AnyElement {
        t!("Bake.Title").to_string().into_any_element()
    }
}

impl Render for LightingPanel {
    fn render(&mut self, _: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        let shown = self.shown.clone();
        let failed = match &shown.job {
            Status::Failed(why) => Some(why.clone()),
            _ => self.refused.clone(),
        };
        let danger = cx.theme().danger;
        let root = v_flex()
            .size_full()
            .min_h_0()
            .bg(cx.theme().background)
            .text_color(cx.theme().foreground)
            .track_focus(&self.focus)
            .children(failed.map(|why| {
                let icon = Icon::new(IconName::CircleX).size(tokens::ICON_BUTTON);
                chrome::banner(danger)
                    .child(icon.text_color(danger))
                    .child(div().flex_1().min_w_0().text_sm().child(why))
            }));
        let running = match shown.job {
            Status::Running(stage) => Some(stage),
            _ => None,
        };
        if shown.light == Light::None && running.is_none() {
            let button = self.bake_button(t!("Bake.Start").to_string(), cx);
            return root.child(
                chrome::empty_state(
                    IconName::LightBulb,
                    t!("Bake.Empty").to_string(),
                    t!("Bake.EmptyHelp").to_string(),
                    cx,
                )
                .child(button),
            );
        }
        let act = match running {
            Some(stage) => self.running(stage, cx),
            None => {
                let label = match shown.light {
                    Light::Baked(_) => t!("Bake.Again"),
                    _ => t!("Bake.Start"),
                };
                let more = Button::new("bake-more")
                    .small()
                    .ghost()
                    .label(t!("Bake.More").to_string())
                    .on_click(cx.listener(|this, _: &ClickEvent, _, _| this.select()));
                v_flex().gap_3().child(self.qualities(cx)).child(
                    h_flex()
                        .gap_2()
                        .child(self.bake_button(label.to_string(), cx))
                        .child(more),
                )
            }
        };
        root.child(
            v_flex()
                .flex_shrink_0()
                .p_3()
                .border_b_1()
                .border_color(cx.theme().border)
                .child(act),
        )
        .child(
            v_flex()
                .id("bake-facts")
                .flex_1()
                .min_h_0()
                .overflow_y_scroll()
                .p_3()
                .gap_2()
                .children(self.lines(cx))
                .child(caption(t!("Bake.Rules").to_string(), cx)),
        )
    }
}

/// What a level has, for the assistant.
pub(crate) fn summary(state: &SharedState) -> serde_json::Value {
    let (light, quality) = Light::read(state);
    let facts = match &light {
        Light::Baked(facts) => Some(facts),
        _ => None,
    };
    let scene = state.read().scene.shared_scene();
    let is_old = facts.map(|facts| extract::inputs(&scene.read_traced().world) != facts.inputs);
    let (stage, progress, error) = match job::status(&scene) {
        Status::Running(stage) => (job::stage_name(stage), Some(job::progress(stage)), None),
        Status::Failed(why) => (String::new(), None, Some(why)),
        Status::Busy => (t!("Bake.Busy").to_string(), None, None),
        Status::Idle => (String::new(), None, None),
    };
    serde_json::json!({
        "has_baked_lighting": light != Light::None,
        "is_baked": facts.is_some(),
        "is_out_of_date": is_old,
        "quality": format!("{quality:?}"),
        "surfaces": facts.map(|facts| facts.surfaces),
        "reflection_captures": facts.map(|facts| facts.captures),
        "texels_per_metre": facts.map(|facts| facts.texels_per_metre),
        "surfaces_without_lightmap": facts.map(|facts| facts.skipped),
        "is_baking": progress.is_some(),
        "stage": stage,
        "progress": progress,
        "error": error,
    })
}
