//! The slider for a [`DayHour`] property.

use gpui::{
    App, AppContext as _, Context, Entity, IntoElement, ParentElement as _, Render, Styled as _,
    Subscription, Window, div,
};
use pulsar_reflection::{BoundPropertyEditor, PropertyEditorArgs, PropertyWriteBack};
use ui::h_flex;
use ui::slider::{Slider, SliderEvent, SliderState};

use crate::DayHour;

/// `hour` as a clock shows it.
fn shown(hour: f32) -> String {
    let minutes = (hour.clamp(0.0, 24.0) * 60.0).round() as u32;
    format!("{:02}:{:02}", minutes / 60, minutes % 60)
}

struct DayHourEditor {
    label: String,
    slider: Entity<SliderState>,
    hour: f32,
    write_back: PropertyWriteBack,
    _events: Subscription,
}

impl DayHourEditor {
    fn new(args: &PropertyEditorArgs<'_>, window: &mut Window, cx: &mut Context<Self>) -> Self {
        let hour = args
            .current_value
            .downcast_ref::<DayHour>()
            .map_or(0.0, |hour| hour.0);
        let slider = cx.new(|_| {
            SliderState::new()
                .min(0.0)
                .max(24.0)
                .step(0.25)
                .default_value(hour)
        });
        let events = cx.subscribe_in(
            &slider,
            window,
            |this: &mut Self, _, event: &SliderEvent, window, cx| {
                let SliderEvent::Change(value) = event;
                this.hour = value.end();
                (this.write_back)(Box::new(DayHour(this.hour)), window, cx);
                cx.notify();
            },
        );
        Self {
            label: args.display_name.to_string(),
            slider,
            hour,
            write_back: args.write_back.clone(),
            _events: events,
        }
    }

    /// Take a value that changed elsewhere (undo, a script, the clock).
    fn set_value(&mut self, hour: f32, window: &mut Window, cx: &mut Context<Self>) {
        if self.hour == hour {
            return;
        }
        self.hour = hour;
        self.slider
            .update(cx, |slider, cx| slider.set_value(hour, window, cx));
        cx.notify();
    }
}

impl Render for DayHourEditor {
    fn render(&mut self, _window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        let control = h_flex()
            .w_full()
            .items_center()
            .gap_2()
            .child(div().flex_1().child(Slider::new(&self.slider)))
            .child(div().flex_none().child(shown(self.hour)));
        pulsar_reflection::prims::style::property_row(&self.label, control, cx)
    }
}

pub(crate) fn day_hour_editor(
    args: &PropertyEditorArgs<'_>,
    window: &mut Window,
    cx: &mut App,
) -> BoundPropertyEditor {
    let entity = cx.new(|cx| DayHourEditor::new(args, window, cx));
    BoundPropertyEditor::new(
        entity,
        |editor: &mut DayHourEditor, value: &DayHour, window, cx| {
            editor.set_value(value.0, window, cx)
        },
    )
}

#[cfg(test)]
mod tests {
    use super::shown;

    #[test]
    fn an_hour_reads_as_a_clock() {
        assert_eq!(shown(0.0), "00:00");
        assert_eq!(shown(13.25), "13:15");
        assert_eq!(shown(24.0), "24:00");
    }
}
