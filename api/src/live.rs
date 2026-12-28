//! A light that another plugin's object gives, such as a fire's.

/// The light an object gives all around, a component of the object that places
/// it. Never saved. Whatever simulates something that glows publishes it and
/// names no light component; the lights plugin lights the scene with it as with
/// a lamp of its own, for as long as the object is there.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct LiveLight {
    /// Candela, linear, a channel.
    pub intensity: [f32; 3],
    /// Metres of the ball it comes from.
    pub radius: f32,
}
