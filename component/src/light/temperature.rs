//! The colour of a light by its temperature.

/// How far, in the CIE 1960 chart, a tint of 1 goes from the black body's colours.
const TINT_REACH: f32 = 0.02;

/// Linear sRGB of a black body at `kelvin` (1000 to 20000), pushed toward green
/// (`tint` -1) or magenta (1), at a luminance of 1: it changes a light's colour and
/// not how bright it is.
pub(super) fn color(kelvin: f32, tint: f32) -> [f32; 3] {
    let kelvin = if kelvin.is_finite() {
        kelvin.clamp(1000.0, 20000.0)
    } else {
        6500.0
    };
    let tint = if tint.is_finite() {
        tint.clamp(-1.0, 1.0)
    } else {
        0.0
    };
    let here = planckian(kelvin);
    // Green lies above the curve, magenta below it: across the way it runs to
    // hotter bodies, which is toward smaller u and v.
    let ahead = planckian(kelvin * 1.01);
    let along = [ahead[0] - here[0], ahead[1] - here[1]];
    let length = along[0].hypot(along[1]).max(1e-9);
    let off = tint * TINT_REACH / length;
    let (u, v) = (here[0] - along[1] * off, here[1] + along[0] * off);
    // CIE 1960 (u, v) to xy, to XYZ at Y = 1.
    let scale = 2.0 * u - 8.0 * v + 4.0;
    let (x, y) = (3.0 * u / scale, 2.0 * v / scale);
    let (big_x, big_z) = (x / y, (1.0 - x - y) / y);
    let rgb = [
        3.2406 * big_x - 1.5372 - 0.4986 * big_z,
        -0.9689 * big_x + 1.8758 + 0.0415 * big_z,
        0.0557 * big_x - 0.2040 + 1.0570 * big_z,
    ]
    // A candle's blue is outside sRGB.
    .map(|channel: f32| channel.max(0.0));
    let luminance = luminance(rgb).max(1e-6);
    rgb.map(|channel| channel / luminance)
}

fn luminance([r, g, b]: [f32; 3]) -> f32 {
    0.2126 * r + 0.7152 * g + 0.0722 * b
}

/// The black body's place in the CIE 1960 chart (Krystek, "An algorithm to
/// calculate correlated colour temperature", 1985).
fn planckian(t: f32) -> [f32; 2] {
    let t2 = t * t;
    [
        (0.860_117_76 + 1.541_182_5e-4 * t + 1.286_412e-7 * t2)
            / (1.0 + 8.424_202_4e-4 * t + 7.081_451_6e-7 * t2),
        (0.317_398_73 + 4.228_062_5e-5 * t + 4.204_817e-8 * t2)
            / (1.0 - 2.897_418_2e-5 * t + 1.614_560_5e-7 * t2),
    ]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_warm_light_is_red_a_cold_one_blue_and_daylight_white() {
        let [r, g, b] = color(2700.0, 0.0);
        assert!(r > g && g > b, "{r} {g} {b}");
        let [r, g, b] = color(12000.0, 0.0);
        assert!(b > g && g > r, "{r} {g} {b}");
        for channel in color(6500.0, 0.0) {
            assert!((channel - 1.0).abs() < 0.08, "{channel}");
        }
    }

    #[test]
    fn a_tint_goes_from_green_to_magenta() {
        let green = |tint| {
            let [r, g, b] = color(5000.0, tint);
            g / (r + b)
        };
        assert!(green(-1.0) > green(0.0) && green(0.0) > green(1.0));
    }

    #[test]
    fn it_changes_the_colour_and_not_the_brightness() {
        for (kelvin, tint) in [
            (0.0, 0.0),
            (1000.0, 1.0),
            (6500.0, -1.0),
            (90000.0, 0.0),
            (f32::NAN, f32::NAN),
        ] {
            let color = color(kelvin, tint);
            assert!((luminance(color) - 1.0).abs() < 1e-4, "{color:?}");
        }
    }
}
