//! OpenXR session: view/projection math ([`view_math`]) and frame loop ([`state::XrSessionState`]).
//!
//! OpenXR [`xr::Posef`] transforms **from the view-local frame to the reference (stage) frame**
//! (right-handed, Y-up, -Z forward). Scene content and render-space rigs from the host use a
//! Unity-style left-handed world basis for parity with FrooxEngine; [`view_math::openxr_pose_to_engine`]
//! and [`view_math::openxr_pose_to_host_tracking`] apply the same RH->LH mapping used for IPC
//! so HMD views and scene transforms share one world basis before [`crate::camera::apply_view_handedness_fix`]
//! applies the clip-space Z handling for the mesh path.
//!
//! ## Stereo convention (runtime `views` order)
//!
//! For the primary stereo view configuration (`PRIMARY_STEREO`), `views[0]` is the left eye and
//! `views[1]` the right eye. [`headset_center_pose_from_stereo_views`] averages both for the
//! center-eye pose sent over IPC via [`view_math::openxr_pose_to_host_tracking`].

mod state;
mod view_math;

#[cfg(test)]
mod tests;

pub(crate) use state::XrProjectionFinalizeInput;
pub use state::XrSessionState;
pub(in crate::xr) use state::XrSessionStateDescriptor;
pub(crate) use view_math::openxr_tracking_pose_to_host;
pub use view_math::{
    eye_view_from_xr_view_aligned, headset_center_pose_from_stereo_views,
    tracking_space_to_world_matrix,
};

/// Rendering can keep rotating during position loss. Only a fully valid pose
/// should make the host report that the headset is tracking.
#[derive(Default)]
pub(in crate::xr) struct LocatedViews {
    pub(in crate::xr) center_pose: Option<(glam::Vec3, glam::Quat)>,
    pub(in crate::xr) views: Vec<openxr::View>,
    position_valid: bool,
}

impl LocatedViews {
    /// Host IPC treats any supplied head pose as tracked.
    pub(in crate::xr) fn tracked_head_pose(&self) -> Option<(glam::Vec3, glam::Quat)> {
        self.center_pose.filter(|_| self.position_valid)
    }
}
