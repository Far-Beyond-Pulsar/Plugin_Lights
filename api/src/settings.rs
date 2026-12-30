//! The shadows' host settings ([`SHADOWS`], as `helio_settings` describes
//! the renderer's): engines build their settings UI from it and read the
//! values back into [`ShadowSettings`] ([`ShadowSettings::from_settings`]).

use helio_settings::{choice, integer, number, pick, toggle, Choice, Group, Resolved};
use helio_settings::{following, quality_preset};

use crate::shadows::{ShadowQuality, ShadowSettings, SunMode};

const QUALITY_TIERS: &[Choice] = &[
    choice("low", "Low"),
    choice("medium", "Medium"),
    choice("high", "High"),
    choice("ultra", "Ultra"),
];

/// The shadows' host settings: a host lists it with its other settings
/// groups.
pub const SHADOWS: Group = Group {
    key: "shadows",
    title: "Shadows",
    description: "The lights' shadow maps: their filtering and their atlas budget",
    settings: &[
        following(quality_preset!(Text: "low", "medium", "high", "ultra"), pick(
            "quality",
            "Shadow Quality",
            "Shadows",
            QUALITY_TIERS,
            "medium",
            "Shadow filtering quality",
        )),
        following(quality_preset!(Number: 96.0, 160.0, 256.0, 384.0), number(
            "memory_mb",
            "Shadow Memory (MB)",
            "Shadows",
            (16.0, 2048.0, 16.0),
            160.0,
            "GPU memory of the shadow atlases; sets their size",
        )),
        following(quality_preset!(Text: "1024", "2048", "2048", "2048"), pick(
            "max_resolution",
            "Shadow Max Resolution",
            "Shadows",
            &[
                choice("512", "512"),
                choice("1024", "1024"),
                choice("2048", "2048"),
            ],
            "2048",
            "Largest shadow tile a light gets",
        )),
        following(quality_preset!(Number: 16.0, 32.0, 32.0, 64.0), integer(
            "updates_per_frame",
            "Shadow Updates per Frame",
            "Shadows",
            (3, 1024),
            32,
            "Shadow faces redrawn a frame at most",
        )),
        number(
            "update_megatexels",
            "Shadow Update Texels (M)",
            "Shadows",
            (0.25, 64.0, 0.25),
            4.0,
            "Millions of shadow texels redrawn a frame at most",
        ),
        integer(
            "redraw_megatriangles",
            "Shadow Redraw Triangles per Frame (M)",
            "Shadows",
            (0, 4000),
            150,
            "Millions of caster triangles a frame redraws of a cached shadow; a larger redraw is spread over frames while the old shadow stays (0: never)",
        ),
        following(quality_preset!(Number: 250.0, 500.0, 800.0, 1500.0), number(
            "max_distance",
            "Shadow Distance",
            "Shadows",
            (10.0, 100_000.0, 10.0),
            500.0,
            "Metres from the eye that local lights cast shadows",
        )),
        integer(
            "fade_frames",
            "Shadow Fade Frames",
            "Shadows",
            (0, 240),
            12,
            "Frames a shadow fades in or out over",
        ),
        number(
            "hysteresis",
            "Shadow Hysteresis",
            "Shadows",
            (0.0, 1.0, 0.05),
            0.2,
            "How much a light's shadow resolution must change before its tile is reallocated",
        ),
        following(quality_preset!(Text: "maps", "rays", "rays", "rays"), pick(
            "sun_mode",
            "Sun Shadow",
            "Shadows",
            &[choice("maps", "Shadow maps"), choice("rays", "Ray traced")],
            "rays",
            "What shadows the sun: rays from each pixel to the sun's disk (the default), or its cascaded shadow maps, as on a device without hardware ray queries: cheaper on a slow GPU, coarser and only as far as the cascades reach. Voxel terrain is traced either way",
        )),
        toggle(
            "sun_far_cover",
            "Far Sun From Canopy Cover",
            "Shadows",
            true,
            "Dim the sun by the canopy's cover where a surface lies under it (1 - 0.8 x cover x depth into the canopy: the ground fully, the crown tops not at all), from the cover grid, past the distance below: a far forest's floor stays shaded. Needs the canopy cover grid (ray tracing: canopy cover radius)",
        ),
        number(
            "sun_far_cover_from",
            "Canopy Cover From (m)",
            "Shadows",
            (0.0, 20000.0, 100.0),
            1800.0,
            "Distance from the eye past which the canopy cover dims the sun (fading in over the fifth before it); 0: at every distance. Nearer, the traced impostor shadows (Mesh Impostors: Traced Sun Shadows, stored plants included) shade the canopy and the ground under it tree by tree, out to about 1.8 km, so the cover would shade them twice",
        ),
        toggle(
            "leaf_transmission_lobe",
            "Crown Back-Light Lobe",
            "Shadows",
            true,
            "Light through a crown of leaves (an impostor texel) is a broad lobe of the sun's angle to the crown's normal, as a crown of leaves facing every way returns it, instead of one leaf's cosine, which lit a crown's far side in hot patches and left its near side without back-light. A few more shader instructions on impostor pixels, no memory",
        ),
        integer(
            "cascade_split_hold",
            "Sun Cascade Split Hold",
            "Shadows",
            (0, 8),
            0,
            "Steps of about an eighth the sun cascades' distances hold before they follow the view's depth: 0 follows it every frame (a leaf swaying by the camera can redraw cached cascades); higher redraws less and lets cascade detail sit up to that much off",
        ),
        number(
            "min_caster_texels",
            "Smallest Sun Caster (texels)",
            "Shadows",
            (0.0, 8.0, 0.25),
            0.0,
            "Casters narrower than this many texels of a sun cascade cast no cached shadow in it: fewer draws in far cascades, and their specks of shadow are lost (0: every caster casts)",
        ),
        toggle(
            "page_invalidation",
            "Shadow Page Invalidation",
            "Shadows",
            true,
            "Redraw only the shadow pages a moving caster touches",
        ),
        toggle(
            "glass_thickness",
            "Glass Shadow Thickness",
            "Shadows",
            false,
            "Shadow maps measure how thick the glass a light crosses is and darken and colour its shadow by it, not by its surface tint alone. The coloured shadow map takes twice its memory (on top of Shadow Memory) and translucent casters are drawn once more. Meshes with holes (open, not closed) are wrong. Shadow maps only: traced shadows are unchanged",
        ),
    ],
};

impl ShadowSettings {
    /// The settings `settings` (of [`SHADOWS`]) hold.
    pub fn from_settings(settings: &Resolved) -> Self {
        debug_assert_eq!(settings.group().key, SHADOWS.key);
        let mut shadows = Self {
            quality: match settings.text("quality") {
                "low" => ShadowQuality::Low,
                "high" => ShadowQuality::High,
                "ultra" => ShadowQuality::Ultra,
                _ => ShadowQuality::Medium,
            },
            ..Self::default()
        };
        shadows.glass_thickness = settings.bool("glass_thickness");
        let f = |key| settings.number(key) as f32;
        let budget = &mut shadows.budget;
        budget.memory_bytes = (settings.number("memory_mb") * 1024.0 * 1024.0) as u64;
        budget.max_resolution = settings
            .text("max_resolution")
            .parse()
            .unwrap_or(budget.max_resolution);
        budget.updates_per_frame = settings.number("updates_per_frame") as u32;
        budget.update_texels_per_frame =
            (settings.number("update_megatexels") * 1024.0 * 1024.0) as u32;
        budget.static_triangles_per_frame =
            (settings.number("redraw_megatriangles") * 1_000_000.0) as u32;
        budget.max_distance = f("max_distance");
        budget.fade_frames = settings.number("fade_frames") as u32;
        budget.hysteresis = f("hysteresis");
        budget.page_invalidation = settings.bool("page_invalidation");
        budget.cascade_split_hold = settings.number("cascade_split_hold") as u32;
        budget.min_caster_texels = f("min_caster_texels");
        shadows.sun_mode = match settings.text("sun_mode") {
            "rays" => SunMode::Rays,
            _ => SunMode::Maps,
        };
        shadows.leaf_transmission_lobe = settings.bool("leaf_transmission_lobe");
        shadows.sun_far_cover = settings.bool("sun_far_cover");
        shadows.sun_far_cover_from = (settings.number("sun_far_cover_from") as f32).max(0.0);
        shadows
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn host_defaults_are_the_default_settings() {
        assert_eq!(
            format!("{:?}", ShadowSettings::from_settings(&SHADOWS.defaults())),
            format!("{:?}", ShadowSettings::default())
        );
    }

    /// A value the settings screen accepts must be one the shadow budget
    /// accepts: a rejected budget fails the shadow nodes' graph build.
    #[test]
    fn every_value_a_host_may_set_is_a_valid_budget() {
        use helio_settings::{Kind, Value};
        for setting in SHADOWS.settings {
            let extremes: Vec<Value> = match setting.kind {
                Kind::Toggle => vec![Value::Bool(false), Value::Bool(true)],
                Kind::Number { min, max, .. } => vec![Value::Number(min), Value::Number(max)],
                Kind::Integer { min, max } => {
                    vec![Value::Number(min as f64), Value::Number(max as f64)]
                }
                Kind::Choice(options) => options
                    .iter()
                    .map(|option| Value::Text(option.value.into()))
                    .collect(),
                Kind::Color => Vec::new(),
            };
            for value in extremes {
                let settings = SHADOWS.resolve(|key| (key == setting.key).then(|| value.clone()));
                if let Err(reason) = ShadowSettings::from_settings(&settings).atlas(16_384) {
                    panic!("`{}` = {value:?}: {reason}", setting.key);
                }
            }
        }
    }

    #[test]
    fn the_sun_is_shadowed_by_rays_unless_maps_are_chosen() {
        let sun = |mode: &'static str| {
            let settings = SHADOWS.resolve(|key| match key {
                "sun_mode" => Some(helio_settings::Value::Text(mode.into())),
                _ => None,
            });
            ShadowSettings::from_settings(&settings)
        };
        assert_eq!(ShadowSettings::default().sun_mode, SunMode::Rays);
        assert_eq!(sun("maps").sun_mode, SunMode::Maps);
        assert_eq!(sun("rays").sun_mode, SunMode::Rays);
    }

    #[test]
    fn glass_shadow_thickness_is_off_unless_chosen() {
        let thickness = |value: Option<bool>| {
            let settings = SHADOWS.resolve(|key| {
                (key == "glass_thickness")
                    .then_some(value.map(helio_settings::Value::Bool))
                    .flatten()
            });
            ShadowSettings::from_settings(&settings).glass_thickness
        };
        assert!(!ShadowSettings::default().glass_thickness);
        assert!(!thickness(None));
        assert!(!thickness(Some(false)));
        assert!(thickness(Some(true)));
    }

    #[test]
    fn every_quality_maps() {
        let helio_settings::Kind::Choice(options) = SHADOWS.setting("quality").unwrap().kind else {
            panic!("quality is a choice");
        };
        let mut seen = Vec::new();
        for option in options {
            let settings = SHADOWS.resolve(|key| {
                (key == "quality").then(|| helio_settings::Value::Text(option.value.into()))
            });
            seen.push(ShadowSettings::from_settings(&settings).quality);
        }
        seen.dedup();
        assert_eq!(seen.len(), options.len());
    }
}
