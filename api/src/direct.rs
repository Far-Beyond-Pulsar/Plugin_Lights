//! The direct pass's settings ([`DirectSettings`], host group [`DIRECT`], as
//! `helio_settings` describes the renderer's): direct light at the pixels
//! from every local light and emitter, by ReSTIR DI over the frame's light
//! contract (`helio-pass-light-direct`).

use helio_settings::{choice, integer, pick, toggle, Group, Resolved};
use helio_settings::{following, quality_preset};

/// What the direct pass built into the graph (`None`: nothing), shared via
/// `BuildEnv::shared` with the passes round it. Either way it owns the
/// infinite lights' `DIRECTIONAL_VISIBILITY`, the sun's shadow on surfaces;
/// with `Resampled` the lighting composites its signals, with `Analytic` it
/// shades the local lights in closed form. This is not the setting: the tier
/// without ray queries builds `Analytic` whichever is set.
#[derive(Clone, Default)]
pub struct DirectBuilt(std::sync::Arc<std::sync::OnceLock<DirectQuality>>);

impl DirectBuilt {
    pub fn set(&self, built: DirectQuality) {
        let _ = self.0.set(built);
    }

    pub fn get(&self) -> Option<DirectQuality> {
        self.0.get().copied()
    }
}

/// How direct light is evaluated on the primary view.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum DirectQuality {
    /// Resampled Importance Sampling (ReSTIR DI) over the frame's light tree
    /// and occlusion stream, plus denoised infinite-light visibility.
    Resampled,
    /// Closed-form analytic evaluation over z-binned local lights (LTC for
    /// shaped lights, shadow atlas for shadows) plus denoised infinite-light
    /// visibility on the primary view. The default: it draws no random
    /// sample a local light, so it has none of the resampled method's noise.
    #[default]
    Analytic,
}

impl DirectQuality {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Resampled => "resampled",
            Self::Analytic => "analytic",
        }
    }

    pub fn parse(value: &str) -> Self {
        match value {
            "resampled" => Self::Resampled,
            _ => Self::Analytic,
        }
    }
}

/// How the direct pass estimates direct light at a pixel.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DirectSettings {
    /// Whether the pass builds.
    pub enabled: bool,
    /// Direct lighting method (`Resampled` ReSTIR DI or `Analytic` closed form).
    pub quality: DirectQuality,
    /// Light samples drawn a traced pixel a frame, resampled into one (4, 8
    /// or 16).
    pub candidates: u32,
    /// Whether the kept sample is reused across frames and neighbours (off:
    /// this frame's resampled candidate alone, the estimate the reuse is
    /// checked against).
    pub reuse: bool,
    /// Neighbours a pixel's spatial reuse combines (0 to 4).
    pub neighbours: u32,
    /// The most samples' worth (M, frames) a reservoir keeps.
    pub history: u32,
    /// Internal pixels one traced sample stands for (1, 4 or 16).
    pub block: u32,
    /// Maximum infinite (directional) lights given dedicated visibility
    /// channels and skipped from ReSTIR candidate traversal (0 to 32).
    pub infinite_budget: u32,
    /// Whether the sampled lighting goes dormant while there is nothing it
    /// could sample: no local light and at most one directional light (which
    /// the sun path shadows).
    pub skip_without_local_lights: bool,
    /// Internal pixels one traced sun ray of the denoised path stands for
    /// (1, 4 or 16).
    pub sun_block: u32,
    /// Whether the denoised sun path keeps as many slots as the scene has
    /// directional lights while their rows change, rather than the whole
    /// budget until the new count is read back.
    pub sun_slots_follow_scene: bool,
}

impl Default for DirectSettings {
    /// The host group's defaults ([`DIRECT`]).
    fn default() -> Self {
        Self::from_settings(&DIRECT.defaults())
    }
}

/// The direct pass's host settings: a host lists it with its other settings
/// groups.
pub const DIRECT: Group = Group {
    key: "direct",
    title: "Direct Light",
    description: "Direct light at the pixels from every local light and emitter: computed in \
                  closed form with shadow maps, or sampled and reused (ReSTIR DI)",
    settings: &[
        toggle(
            "enabled",
            "Direct Light Pass",
            "Direct Light",
            true,
            "Estimate direct light from local lights, emitters, and directional discs via ReSTIR DI and denoised visibility",
        ),
        pick(
            "quality",
            "Direct Lighting Method",
            "Direct Light",
            &[
                choice("resampled", "Resampled (ReSTIR DI)"),
                choice("analytic", "Analytic (Closed Form)"),
            ],
            "analytic",
            "Resample lights through the light tree (ReSTIR DI) or evaluate z-binned lights analytically with LTC and shadow maps",
        ),
        following(quality_preset!(Text: "4", "8", "8", "16"), pick(
            "candidates",
            "Light Candidates",
            "Direct Light",
            &[choice("4", "4"), choice("8", "8"), choice("16", "16")],
            "8",
            "Light samples drawn a traced pixel a frame before one is kept",
        )),
        toggle(
            "reuse",
            "Sample Reuse",
            "Direct Light",
            true,
            "Reuse the kept light samples across frames and neighbouring pixels",
        ),
        integer(
            "neighbours",
            "Reuse Neighbours",
            "Direct Light",
            (0, 4),
            2,
            "Neighbouring pixels' samples combined a frame (each costs two visibility rays)",
        ),
        integer(
            "history",
            "Reuse History",
            "Direct Light",
            (1, 64),
            20,
            "The most frames' worth of samples a pixel's reservoir keeps",
        ),
        following(quality_preset!(Text: "16", "4", "4", "1"), pick(
            "block",
            "Traced Pixels",
            "Direct Light",
            &[
                choice("1", "Every pixel"),
                choice("4", "One in 2x2"),
                choice("16", "One in 4x4"),
            ],
            "4",
            "Internal pixels one traced light sample stands for",
        )),
        integer(
            "infinite_budget",
            "Infinite Light Budget",
            "Direct Light",
            (0, crate::MAX_DIRECTIONAL_LIGHTS as i64),
            4,
            "Brightest directional lights given dedicated disc visibility channels instead of ReSTIR candidates",
        ),
        toggle(
            "skip_without_local_lights",
            "Skip Without Local Lights",
            "Direct Light",
            true,
            "Leave the sampled lighting and its denoisers dormant while the scene has no local light and at most one directional light; the sun keeps its shadow. The picture is the same",
        ),
        following(quality_preset!(Text: "4", "1", "1", "1"), pick(
            "sun_block",
            "Sun Traced Pixels",
            "Sun",
            &[
                choice("1", "Every pixel"),
                choice("4", "One in 2x2"),
                choice("16", "One in 4x4"),
            ],
            "1",
            "Internal pixels one denoised sun ray stands for: fewer rays, softer shadow detail",
        )),
        toggle(
            "sun_slots_follow_scene",
            "Sun Slots Follow The Scene",
            "Sun",
            true,
            "Keep tracing only the directional lights the scene has while they change (a moving sun), instead of the whole budget until the count is read back. A newly added one appears a frame or two later",
        ),
    ],
};

impl DirectSettings {
    /// The settings `settings` (of [`DIRECT`]) hold.
    pub fn from_settings(settings: &Resolved) -> Self {
        debug_assert_eq!(settings.group().key, DIRECT.key);
        let int = |key: &str| settings.number(key) as u32;
        Self {
            enabled: settings.bool("enabled"),
            quality: DirectQuality::parse(settings.text("quality")),
            candidates: settings.text("candidates").parse().unwrap_or(8),
            reuse: settings.bool("reuse"),
            neighbours: int("neighbours").min(4),
            history: int("history").clamp(1, 64),
            block: settings.text("block").parse().unwrap_or(4),
            infinite_budget: int("infinite_budget").min(crate::MAX_DIRECTIONAL_LIGHTS as u32),
            skip_without_local_lights: settings.bool("skip_without_local_lights"),
            sun_block: settings.text("sun_block").parse().unwrap_or(1),
            sun_slots_follow_scene: settings.bool("sun_slots_follow_scene"),
        }
    }
}

impl DirectSettings {
    /// These settings with a run's choices over them: `choice(key)` is the
    /// text an A/B run gives [`DIRECT`]'s setting `key`, or `None` to keep
    /// this one (`helio_settings::Group::choices`: a text the setting does
    /// not take panics). An example reads its environment through this.
    pub fn with_choices(self, choice: impl Fn(&str) -> Option<String>) -> Self {
        let chosen = DIRECT.choices(choice);
        if chosen.is_empty() {
            return self;
        }
        let picked = Self::from_settings(&DIRECT.resolve(|key| {
            chosen
                .iter()
                .find(|(k, _)| *k == key)
                .map(|(_, v)| v.clone())
        }));
        let has = |key: &str| chosen.iter().any(|(k, _)| *k == key);
        Self {
            enabled: if has("enabled") {
                picked.enabled
            } else {
                self.enabled
            },
            quality: if has("quality") {
                picked.quality
            } else {
                self.quality
            },
            candidates: if has("candidates") {
                picked.candidates
            } else {
                self.candidates
            },
            reuse: if has("reuse") {
                picked.reuse
            } else {
                self.reuse
            },
            neighbours: if has("neighbours") {
                picked.neighbours
            } else {
                self.neighbours
            },
            history: if has("history") {
                picked.history
            } else {
                self.history
            },
            block: if has("block") {
                picked.block
            } else {
                self.block
            },
            infinite_budget: if has("infinite_budget") {
                picked.infinite_budget
            } else {
                self.infinite_budget
            },
            skip_without_local_lights: if has("skip_without_local_lights") {
                picked.skip_without_local_lights
            } else {
                self.skip_without_local_lights
            },
            sun_block: if has("sun_block") {
                picked.sun_block
            } else {
                self.sun_block
            },
            sun_slots_follow_scene: if has("sun_slots_follow_scene") {
                picked.sun_slots_follow_scene
            } else {
                self.sun_slots_follow_scene
            },
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_choice_maps() {
        let defaults = DirectSettings::default();
        assert!(defaults.enabled && defaults.reuse);
        assert_eq!(defaults.quality, DirectQuality::Analytic);
        let resampled = defaults.with_choices(|k| (k == "quality").then(|| "resampled".into()));
        assert_eq!(resampled.quality, DirectQuality::Resampled);
        let analytic = resampled.with_choices(|k| (k == "quality").then(|| "analytic".into()));
        assert_eq!(analytic.quality, DirectQuality::Analytic);
        assert_eq!(
            (
                defaults.candidates,
                defaults.neighbours,
                defaults.history,
                defaults.block,
                defaults.infinite_budget,
            ),
            (8, 2, 20, 4, 4)
        );
        assert!(defaults.skip_without_local_lights && defaults.sun_slots_follow_scene);
        assert_eq!(defaults.sun_block, 1);
        for (key, values) in [
            ("candidates", ["4", "8", "16"]),
            ("block", ["1", "4", "16"]),
        ] {
            let mut seen = Vec::new();
            for value in values {
                let settings = DIRECT
                    .resolve(|k| (k == key).then(|| helio_settings::Value::Text(value.into())));
                let s = DirectSettings::from_settings(&settings);
                seen.push(if key == "block" {
                    s.block
                } else {
                    s.candidates
                });
            }
            assert_eq!(seen, values.map(|v| v.parse::<u32>().unwrap()));
        }
    }
}
