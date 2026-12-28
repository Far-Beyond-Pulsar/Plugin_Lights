//! A light that another plugin's object gives, such as a fire's or lava's.

/// The light an object gives, a component of the object that places
/// it. Never saved. Whatever simulates something that glows publishes it and
/// names no light component; the lights plugin lights the scene with it as with
/// a lamp of its own, for as long as the object is there.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct LiveLight {
    /// Candela, linear, a channel: all around, or of a surface straight up.
    pub intensity: [f32; 3],
    /// Metres of the ball or the disc it comes from.
    pub radius: f32,
    /// It comes from a disc that lies in the object and shines up from it, as a
    /// pool of lava does, and not from a ball around it.
    pub is_surface: bool,
}
