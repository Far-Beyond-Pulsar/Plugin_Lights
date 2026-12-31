//! Which graphs answer the sun's rays from shadow maps: what the atlas tracer
//! reads them on, and so what a filler draws them for.

use crate::{ShadowSettings, SunMode};
use helio_feature_api::BuildEnv;

/// Whether this graph's sun is read from shadow maps: the device has no ray
/// queries, or the sun is set to its maps.
pub fn sun_reads_shadow_maps(env: &BuildEnv<'_>) -> bool {
    !helio_feature_api::ray_queries_supported(env)
        || env
            .setting::<ShadowSettings>()
            .is_some_and(|shadows| shadows.sun_mode == SunMode::Maps)
}
