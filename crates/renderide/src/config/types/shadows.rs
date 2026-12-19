//! Live renderer overrides for host realtime shadow quality.

use serde::{Deserialize, Serialize};

/// Realtime shadow controls persisted as `[shadows]`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct ShadowSettings {
    /// Allow realtime shadow maps for lights that request them.
    pub enabled: bool,
    /// Percentage of the host-derived map edge, after per-light-type limits.
    pub resolution_percent: u32,
    /// Directional cascade distance in metres, or zero to follow Resonite.
    pub directional_distance: u32,
    /// Upper bound on the host's combined point and spot shadow budget per view.
    pub max_local_lights: u32,
}

impl ShadowSettings {
    /// Maximum manual distance in metres.
    pub const MAX_DISTANCE: u32 = 1000;
    /// Renderer limit for local shadowed lights per view.
    pub const MAX_LOCAL_LIGHTS: u32 = 32;
}

impl Default for ShadowSettings {
    fn default() -> Self {
        Self {
            enabled: true,
            resolution_percent: 150,
            directional_distance: 0,
            max_local_lights: Self::MAX_LOCAL_LIGHTS,
        }
    }
}
