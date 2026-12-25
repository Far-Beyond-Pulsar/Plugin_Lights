//! The direct light's denoiser signals: the direct pass traces them, a
//! denoiser resolves them, the deferred lighting composites them.

use helio_frame_api::denoise::{Signal, TraceBlock};

/// The direct pass's diffuse signal (irradiance, with its light's change:
/// `Signal::change`).
pub fn diffuse_signal(block: TraceBlock) -> Signal {
    Signal::irradiance("direct_diffuse", block).with_change()
}

/// The direct pass's specular signal: a lobe-estimate radiance signal
/// (`RadianceSample::Lobe`, with a confidence). Input 0: rgb demodulated by the
/// lobe's split-sum albedo and the light's distance; input 1: the light's
/// direction and confidence.
pub fn specular_signal(block: TraceBlock) -> Signal {
    Signal::radiance_lobe("direct_specular", block).with_confidence()
}
