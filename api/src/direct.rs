//! The direct pass's settings ([`DirectSettings`], host group [`DIRECT`], as
//! `helio_settings` describes the renderer's): direct light at the pixels
//! from every local light and emitter, by ReSTIR DI over the frame's light
//! contract (`helio-pass-light-direct`).

use helio_settings::{choice, integer, pick, toggle, Group, Resolved};

/// Whether `DirectInfinite` built into the active render graph, shared via
/// `BuildEnv::shared` so `SunRayPass` skips building when `DirectInfinite`
/// already owns `DIRECTIONAL_VISIBILITY`.
#[derive(Clone, Default)]
pub struct DirectInfiniteActive(std::sync::Arc<std::sync::atomic::AtomicBool>);

impl DirectInfiniteActive {
    pub fn set(&self, active: bool) {
        self.0.store(active, std::sync::atomic::Ordering::Relaxed);
    }

    pub fn get(&self) -> bool {
        self.0.load(std::sync::atomic::Ordering::Relaxed)
    }
}

/// Non-blocking live light counts published by `LightRecordsPass` via
/// `BuildEnv::shared` so `DirectPass` skips allocating and running on scenes
/// with zero local lights (and all directional lights covered by
/// `DirectInfinite`).
///
/// Packs `local` in the low 32 bits and `directional` in the high 32 bits;
/// `u64::MAX` means no readback has completed yet.
#[derive(Clone)]
pub struct LiveLightCounts(std::sync::Arc<std::sync::atomic::AtomicU64>);

impl Default for LiveLightCounts {
    fn default() -> Self {
        Self(std::sync::Arc::new(std::sync::atomic::AtomicU64::new(
            u64::MAX,
        )))
    }
}

impl LiveLightCounts {
    pub fn set(&self, local: u32, directional: u32) {
        let packed = u64::from(local) | (u64::from(directional) << 32);
        self.0.store(packed, std::sync::atomic::Ordering::Relaxed);
    }

    pub fn get(&self) -> Option<(u32, u32)> {
        let packed = self.0.load(std::sync::atomic::Ordering::Relaxed);
        (packed != u64::MAX).then_some((packed as u32, (packed >> 32) as u32))
    }

    pub fn has_local_or_unbudgeted(&self, infinite_budget: u32) -> bool {
        self.get()
            .is_some_and(|(local, directional)| local > 0 || directional > infinite_budget)
    }
}

/// How direct light is evaluated on the primary view.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum DirectQuality {
    /// Resampled Importance Sampling (ReSTIR DI) over the frame's light tree
    /// and occlusion stream, plus denoised infinite-light visibility.
    #[default]
    Resampled,
    /// Closed-form analytic evaluation over z-binned local lights (LTC for
    /// shaped lights, shadow atlas for shadows) plus denoised infinite-light
    /// visibility on the primary view.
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
            "analytic" => Self::Analytic,
            _ => Self::Resampled,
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
    /// Internal pixels one traced infinite-light visibility sample stands for
    /// (1, 4 or 16).
    pub infinite_block: u32,
}

impl Default for DirectSettings {
    /// The host group's defaults ([`DIRECT`]).
    fn default() -> Self {
        Self::from_settings(&DIRECT.defaults())
    }
}

/// The direct pass's host settings: a host lists it with its other settings
/// groups.
pub static DIRECT: Group = Group {
    key: "direct",
    title: "Direct Light",
    description: "Direct light at the pixels from every local light and emitter: light samples \
                  resampled and reused across frames and neighbours (ReSTIR DI)",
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
            "resampled",
            "Resample lights through the light tree (ReSTIR DI) or evaluate z-binned lights analytically with LTC and shadow maps",
        ),
        pick(
            "candidates",
            "Light Candidates",
            "Direct Light",
            &[choice("4", "4"), choice("8", "8"), choice("16", "16")],
            "8",
            "Light samples drawn a traced pixel a frame before one is kept",
        ),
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
        pick(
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
        ),
        integer(
            "infinite_budget",
            "Infinite Light Budget",
            "Direct Light",
            (0, crate::MAX_DIRECTIONAL_LIGHTS as i64),
            4,
            "Brightest directional lights given dedicated disc visibility channels instead of ReSTIR candidates",
        ),
        pick(
            "infinite_block",
            "Infinite Traced Pixels",
            "Direct Light",
            &[
                choice("1", "Every pixel"),
                choice("4", "One in 2x2"),
                choice("16", "One in 4x4"),
            ],
            "1",
            "Internal pixels one traced directional-light visibility sample stands for",
        ),
    ],
};

impl DirectSettings {
    /// The settings `settings` (of [`DIRECT`]) hold.
    pub fn from_settings(settings: &Resolved) -> Self {
        debug_assert!(std::ptr::eq(settings.group(), &DIRECT));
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
            infinite_block: settings.text("infinite_block").parse().unwrap_or(1),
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
            infinite_block: if has("infinite_block") {
                picked.infinite_block
            } else {
                self.infinite_block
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
        assert_eq!(defaults.quality, DirectQuality::Resampled);
        let analytic = defaults.with_choices(|k| (k == "quality").then(|| "analytic".into()));
        assert_eq!(analytic.quality, DirectQuality::Analytic);
        let resampled = analytic.with_choices(|k| (k == "quality").then(|| "resampled".into()));
        assert_eq!(resampled.quality, DirectQuality::Resampled);
        assert_eq!(
            (
                defaults.candidates,
                defaults.neighbours,
                defaults.history,
                defaults.block,
                defaults.infinite_budget,
                defaults.infinite_block,
            ),
            (8, 2, 20, 4, 4, 1)
        );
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
