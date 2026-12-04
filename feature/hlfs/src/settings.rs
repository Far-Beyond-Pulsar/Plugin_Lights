//! The host settings of many-light shading (HLFS), described once (as
//! `helio_settings` describes the renderer's). They apply to the pipelines
//! that light with it; other pipelines do not read them.

use helio_settings::{choice, integer, number, pick, Group, Resolved};

use crate::HlfsConfig;

/// Many-light shading's quality. A host lists it with its other settings
/// groups.
pub static MANY_LIGHTS: Group = Group {
    key: "many_lights",
    title: "Many Lights (HLFS)",
    description: "Sampled lighting's quality, in the HLFS render pipelines",
    settings: &[
        pick(
            "samples_per_pixel",
            "Light Samples per Pixel",
            "Sampling",
            &[
                choice("1", "Low (1)"),
                choice("2", "Medium (2)"),
                choice("3", "High (3)"),
                choice("4", "Ultra (4)"),
            ],
            "2",
            "Shadowed light samples each shading pixel takes: more are less noisy and cost more",
        ),
        pick(
            "shading_resolution",
            "Shading Resolution",
            "Sampling",
            &[choice("1", "Full"), choice("2", "Half (2x2 pixels)")],
            "1",
            "Half shades one pixel in four and costs less, with more noise",
        ),
        integer(
            "candidates_per_sample",
            "Light Candidates per Sample",
            "Sampling",
            (1, 16),
            8,
            "Lights weighed to pick each sample: more find the lights that matter sooner",
        ),
        integer(
            "history_frames",
            "Lighting History (frames)",
            "Denoising",
            (1, 32),
            16,
            "Most frames the lighting accumulates: more are smoother, and slower to follow \
             moving lights",
        ),
        number(
            "contact_shadow_distance",
            "Contact Shadow Reach (m)",
            "Shadows",
            (0.0, 2.0, 0.05),
            0.5,
            "How far screen-space contact shadows trace, in both the deferred and many-light \n             pipelines, for lights with Cast Contact Shadows (0: none)",
        ),
    ],
};

/// Many-light shading's settings in a graph build ([`MANY_LIGHTS`]
/// describes them).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct ManyLightSettings {
    /// The pass's configuration.
    pub config: HlfsConfig,
}

impl ManyLightSettings {
    /// The settings `settings` (of [`MANY_LIGHTS`]) hold.
    pub fn from_settings(settings: &Resolved) -> Self {
        debug_assert!(std::ptr::eq(settings.group(), &MANY_LIGHTS));
        let defaults = HlfsConfig::default();
        let chosen = |key, default| settings.text(key).parse().unwrap_or(default);
        Self {
            config: HlfsConfig {
                samples_per_pixel: chosen("samples_per_pixel", defaults.samples_per_pixel),
                sample_scale: chosen("shading_resolution", defaults.sample_scale),
                candidates_per_sample: settings.number("candidates_per_sample") as u32,
                max_history_frames: settings.number("history_frames") as u32,
                screen_trace_distance: settings.number("contact_shadow_distance") as f32,
                ..defaults
            },
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use helio_settings::{Kind, Value};

    #[test]
    fn host_defaults_are_the_default_settings() {
        assert_eq!(
            ManyLightSettings::from_settings(&MANY_LIGHTS.defaults()),
            ManyLightSettings::default()
        );
    }

    /// Each setting's every end or choice is a configuration the pass takes
    /// as it is (it clamps what it does not), and changes it.
    #[test]
    fn every_setting_reaches_the_pass_unclamped() {
        for setting in MANY_LIGHTS.settings {
            let others: Vec<Value> = match setting.kind {
                Kind::Number { min, max, .. } => vec![Value::Number(min), Value::Number(max)],
                Kind::Integer { min, max } => {
                    vec![Value::Number(min as f64), Value::Number(max as f64)]
                }
                Kind::Choice(options) => options
                    .iter()
                    .map(|option| Value::Text(option.value.into()))
                    .collect(),
                _ => panic!("`{}`: a kind this test does not vary", setting.key),
            };
            let mut changed_any = false;
            for other in others {
                let settings =
                    MANY_LIGHTS.resolve(|key| (key == setting.key).then(|| other.clone()));
                let config = ManyLightSettings::from_settings(&settings).config;
                assert_eq!(config.normalized(), config, "`{}` = {other:?}", setting.key);
                changed_any |= config != HlfsConfig::default();
            }
            assert!(changed_any, "`{}` reaches nothing", setting.key);
        }
    }
}
