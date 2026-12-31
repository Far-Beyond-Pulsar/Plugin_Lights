//! What the level editor calls this plugin's entries, in the current language (`locales/`).

pub fn point_light() -> String {
    rust_i18n::t!("Lights.Label.Point").into_owned()
}

pub fn spot_light() -> String {
    rust_i18n::t!("Lights.Label.Spot").into_owned()
}

pub fn directional_light() -> String {
    rust_i18n::t!("Lights.Label.Directional").into_owned()
}

pub fn time_of_day() -> String {
    rust_i18n::t!("Lights.Label.TimeOfDay").into_owned()
}

pub fn reflection_capture() -> String {
    rust_i18n::t!("Lights.Label.ReflectionCapture").into_owned()
}

pub fn light() -> String {
    rust_i18n::t!("Lights.Label.Light").into_owned()
}

pub fn clear_day() -> String {
    rust_i18n::t!("Lights.Preset.ClearDay").into_owned()
}

pub fn golden_hour() -> String {
    rust_i18n::t!("Lights.Preset.GoldenHour").into_owned()
}

pub fn overcast() -> String {
    rust_i18n::t!("Lights.Preset.Overcast").into_owned()
}
