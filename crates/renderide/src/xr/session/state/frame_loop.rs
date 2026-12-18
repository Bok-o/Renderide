//! OpenXR frame wait, view location, and pre-begin synchronisation with deferred finalize.
//!
//! `xrEndFrame` for the previous tick runs on the renderer's driver thread (see
//! [`crate::gpu::driver_thread::run_xr_finalize`]). [`XrSessionState::wait_frame`] consumes
//! the matching finalize signal before issuing `xrBeginFrame` so the OpenXR begin/end
//! ordering invariant is preserved across the deferred handoff.

use std::sync::atomic::Ordering;
use std::sync::mpsc::RecvTimeoutError;
use std::time::Duration;

use openxr as xr;

use super::XrSessionState;
use crate::gpu::driver_thread::{
    DRIVER_WAIT_TIMEOUT, wait_for_finalize, wait_for_previous_finalize,
};
use crate::gpu::flight_recorder::{GpuFlightCallResult, GpuFlightOpenXrCall, GpuFlightRecorder};
use crate::xr::headset_center_pose_from_stereo_views;
use crate::xr::session::LocatedViews;

impl XrSessionState {
    /// Blocks until the next frame, begins the frame stream. Returns `None` if not ready or idle.
    ///
    /// Steps in order:
    /// 1. Drain any pending finalize signal from the previous tick. This is the one place
    ///    the main thread synchronises with the driver thread for VR finalize. In the
    ///    steady state the receiver is already signaled (an entire main-thread tick has
    ///    elapsed since the finalize was queued), so the wait costs nothing.
    /// 2. If the driver recorded a finalize error, surface it instead of beginning a new
    ///    frame. The existing recovery paths handle the failure one tick later.
    /// 3. Finish a deferred STOPPING transition before any new frame can start.
    /// 4. For a running session, call `xrWaitFrame` and take the queue gate for `xrBeginFrame`.
    ///
    /// On a successful `frame_stream.begin()` sets [`Self::frame_open`] (atomic, mirrored
    /// to the driver thread for the deferred end-frame to clear) so the outer loop knows
    /// a matching `end_frame_*` must be queued.
    pub fn wait_frame(
        &mut self,
        gpu_queue_access_gate: &crate::gpu::GpuQueueAccessGate,
        flight_recorder: &GpuFlightRecorder,
    ) -> Result<Option<xr::FrameState>, xr::sys::Result> {
        if !self.wait_previous_finalize_if_pending(gpu_queue_access_gate, flight_recorder) {
            // A stalled finalizer may still own both the queue gate and frame stream.
            // Retry the same signal before issuing another xrWaitFrame.
            return Ok(None);
        }
        if let Some(err) = self.take_finalize_error() {
            flight_recorder.record_openxr_call_result(
                GpuFlightOpenXrCall::WaitFrame,
                GpuFlightCallResult::failed_debug(err),
                None,
                None,
            );
            return Err(err);
        }
        if !self.finish_stop_if_ready()? || !self.session_running {
            std::thread::sleep(Duration::from_millis(10));
            return Ok(None);
        }
        let state = match self.pending_begin.take() {
            Some(state) => state,
            None => self.wait_openxr_frame(flight_recorder)?,
        };
        let Some(_gate) = gpu_queue_access_gate.lock_bounded() else {
            self.pending_begin = Some(state);
            return Ok(None);
        };
        self.begin_openxr_frame(flight_recorder, state)?;
        self.frame_open.store(true, Ordering::Release);
        Ok(Some(state))
    }

    /// Waits for the previous driver-thread finalize signal when one is pending.
    fn wait_previous_finalize_if_pending(
        &mut self,
        gate: &crate::gpu::GpuQueueAccessGate,
        flight_recorder: &GpuFlightRecorder,
    ) -> bool {
        if self.pending_finalize.is_some() {
            profiling::scope!("xr::wait_previous_finalize");
            flight_recorder.record_openxr_call_started(
                GpuFlightOpenXrCall::WaitPreviousFinalize,
                None,
                None,
            );
            match wait_for_previous_finalize(&mut self.pending_finalize, gate, DRIVER_WAIT_TIMEOUT)
            {
                Ok(()) => {
                    flight_recorder.record_openxr_call_result(
                        GpuFlightOpenXrCall::WaitPreviousFinalize,
                        GpuFlightCallResult::Ok,
                        None,
                        None,
                    );
                }
                Err(RecvTimeoutError::Timeout) => {
                    flight_recorder.record_openxr_call_result(
                        GpuFlightOpenXrCall::WaitPreviousFinalize,
                        GpuFlightCallResult::TimedOut("previous_finalize_timeout".to_owned()),
                        None,
                        None,
                    );
                    return false;
                }
                Err(RecvTimeoutError::Disconnected) => {
                    flight_recorder.record_openxr_call_result(
                        GpuFlightOpenXrCall::WaitPreviousFinalize,
                        GpuFlightCallResult::failed_static("previous_finalize_disconnected"),
                        None,
                        None,
                    );
                    logger::warn!(
                        "xr: previous-frame finalize disconnected, shutting down (session_running={} frame_open={})",
                        self.session_running,
                        self.frame_open.load(Ordering::Acquire)
                    );
                    self.frame_open.store(false, Ordering::Release);
                    self.exit_requested = true;
                    self.begin_shutdown();
                    return false;
                }
            }
        }
        true
    }

    /// Runs `xrWaitFrame` and records the active call in diagnostics.
    fn wait_openxr_frame(
        &mut self,
        flight_recorder: &GpuFlightRecorder,
    ) -> Result<xr::FrameState, xr::sys::Result> {
        flight_recorder.record_openxr_call_started(GpuFlightOpenXrCall::WaitFrame, None, None);
        match self.frame_wait.wait() {
            Ok(state) => {
                flight_recorder.record_openxr_call_result(
                    GpuFlightOpenXrCall::WaitFrame,
                    GpuFlightCallResult::Ok,
                    None,
                    Some(state.predicted_display_time.as_nanos()),
                );
                Ok(state)
            }
            Err(error) => {
                flight_recorder.record_openxr_call_result(
                    GpuFlightOpenXrCall::WaitFrame,
                    GpuFlightCallResult::failed_debug(error),
                    None,
                    None,
                );
                Err(error)
            }
        }
    }

    /// Runs `xrBeginFrame` under the GPU queue gate and records diagnostics.
    fn begin_openxr_frame(
        &self,
        flight_recorder: &GpuFlightRecorder,
        state: xr::FrameState,
    ) -> Result<(), xr::sys::Result> {
        profiling::scope!("xr::frame_stream_begin");
        flight_recorder.record_openxr_call_started(
            GpuFlightOpenXrCall::BeginFrame,
            None,
            Some(state.predicted_display_time.as_nanos()),
        );
        let begin_result = self.frame_stream.lock().begin();
        let begin_flight_result = begin_result.as_ref().map_or_else(
            |error| GpuFlightCallResult::failed_debug(*error),
            |()| GpuFlightCallResult::Ok,
        );
        flight_recorder.record_openxr_call_result(
            GpuFlightOpenXrCall::BeginFrame,
            begin_flight_result,
            None,
            Some(state.predicted_display_time.as_nanos()),
        );
        begin_result
    }

    /// Locates stereo views, retaining the latest valid position of each eye.
    pub(in crate::xr) fn locate_views(
        &mut self,
        predicted_display_time: xr::Time,
    ) -> xr::Result<LocatedViews> {
        let (flags, views) = self.session.locate_views(
            xr::ViewConfigurationType::PRIMARY_STEREO,
            predicted_display_time,
            self.stage.as_ref(),
        )?;
        Ok(resolve_views(&mut self.last_eye_positions, flags, views))
    }

    /// Drains a pending finalize signal without beginning a new frame. Called from the
    /// shutdown path so we do not destroy the session while the driver thread is still
    /// holding `xr::FrameStream` / `xr::Swapchain` references. Bounded by
    /// [`AWAIT_FINALIZE_SHUTDOWN_TIMEOUT`] so a hung compositor cannot stall the Drop
    /// chain past the main-thread watchdog threshold.
    pub(in crate::xr) fn await_finalize_pending(&mut self) {
        if let Err(error) =
            wait_for_finalize(&mut self.pending_finalize, AWAIT_FINALIZE_SHUTDOWN_TIMEOUT)
        {
            logger::warn!(
                "xr: shutdown finalize wait failed (limit={}ms session_running={} frame_open={}): {error}",
                AWAIT_FINALIZE_SHUTDOWN_TIMEOUT.as_millis(),
                self.session_running,
                self.frame_open.load(Ordering::Acquire)
            );
        }
    }
}

/// OpenXR reports one set of validity flags for the entire stereo pair.
/// Preserve the current orientations and FOVs when only position is lost.
fn resolve_views(
    last_positions: &mut [xr::Vector3f; 2],
    flags: xr::ViewStateFlags,
    mut views: Vec<xr::View>,
) -> LocatedViews {
    let position_valid = flags.contains(xr::ViewStateFlags::POSITION_VALID);
    views.truncate(last_positions.len());
    for (view, last) in views.iter_mut().zip(last_positions) {
        if position_valid {
            *last = view.pose.position;
        } else {
            view.pose.position = *last;
        }
    }
    if !flags.contains(xr::ViewStateFlags::ORIENTATION_VALID) {
        // Keep the begun frame on the zero-layer end-frame path.
        return LocatedViews::default();
    }
    LocatedViews {
        center_pose: headset_center_pose_from_stereo_views(&views),
        views,
        position_valid,
    }
}

/// Upper bound on how long [`XrSessionState::await_finalize_pending`] will block during
/// shutdown. The cooperative graceful-shutdown drain already bounds the polling loop at
/// `GRACEFUL_SHUTDOWN_TIMEOUT`; this guards the unconditional wait inside Drop so the
/// main thread cannot park here past the watchdog's hang threshold.
const AWAIT_FINALIZE_SHUTDOWN_TIMEOUT: Duration = Duration::from_secs(1);

#[cfg(test)]
mod tests {
    use super::*;
    use glam::Vec3;
    use xr::ViewStateFlags as Flags;

    fn stereo_views(center_x: f32) -> Vec<xr::View> {
        [-0.032, 0.032]
            .map(|offset| xr::View {
                pose: xr::Posef {
                    position: xr::Vector3f {
                        x: center_x + offset,
                        y: 1.6,
                        z: -0.5,
                    },
                    ..xr::Posef::IDENTITY
                },
                ..Default::default()
            })
            .to_vec()
    }

    #[test]
    fn missing_orientation_always_skips_rendering_and_host_tracking() {
        let mut positions = Default::default();
        for flags in [
            Flags::EMPTY,
            Flags::POSITION_VALID,
            Flags::ORIENTATION_TRACKED | Flags::POSITION_TRACKED,
        ] {
            let located = resolve_views(&mut positions, flags, stereo_views(1.0));
            assert!(located.views.is_empty(), "{flags:?}");
            assert!(located.center_pose.is_none());
            assert!(located.tracked_head_pose().is_none());
        }
    }

    #[test]
    fn orientation_only_uses_zero_until_the_first_valid_position() {
        let mut positions = Default::default();
        let located = resolve_views(
            &mut positions,
            Flags::ORIENTATION_VALID,
            stereo_views(f32::NAN),
        );
        assert_eq!(located.views.len(), 2);
        assert_eq!(located.center_pose.unwrap().0, Vec3::ZERO);
        assert!(located.tracked_head_pose().is_none());
        for view in located.views {
            assert_eq!(view.pose.position, xr::Posef::IDENTITY.position);
        }
    }

    #[test]
    fn position_loss_preserves_each_eye_and_live_rotation_until_tracking_resumes() {
        let mut positions = Default::default();
        let valid = Flags::ORIENTATION_VALID | Flags::POSITION_VALID;
        for center_x in [1.0, 2.0] {
            let tracked = resolve_views(&mut positions, valid, stereo_views(center_x));
            let expected_center = Vec3::new(center_x, 1.6, 0.5);
            let (position, _) = tracked.tracked_head_pose().expect("tracking resumed");
            assert!(position.abs_diff_eq(expected_center, 1e-5));

            for turn in [-1.0, 1.0] {
                let mut current = stereo_views(f32::NAN);
                for view in &mut current {
                    view.pose.orientation.y = turn * 0.6;
                    view.pose.orientation.w = 0.8;
                    view.fov.angle_right = 0.75;
                }
                let located = resolve_views(&mut positions, Flags::ORIENTATION_VALID, current);
                assert_eq!(located.views.len(), 2);
                assert!(located.tracked_head_pose().is_none());
                let (center, rotation) = located.center_pose.expect("camera still renders");
                assert!(center.abs_diff_eq(expected_center, 1e-5));
                // The host-space conversion mirrors the OpenXR rotation's Y component.
                assert!((rotation.y + turn * 0.6).abs() < 1e-5);
                for (view, last) in located.views.iter().zip(&tracked.views) {
                    assert_eq!(view.pose.position, last.pose.position);
                    assert_eq!(view.pose.orientation.y, turn * 0.6);
                    assert_eq!(view.fov.angle_right, 0.75);
                }
            }
        }
    }
}
