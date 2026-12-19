//! OpenXR session lifecycle event handling.

use openxr as xr;

use super::{FrameCompletion, XrSessionState, frame_completion};
use crate::gpu::driver_thread::is_xr_loss_error;

/// Renderer-local projection of [`xr::SessionState`] used for exhaustive matching on
/// compositor visibility without depending on the raw OpenXR newtype.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TrackedSessionState {
    /// No `SessionStateChanged` event has been observed yet.
    Unknown,
    /// Runtime-side session exists but no rendering is expected.
    Idle,
    /// Runtime signalled the app should call `xrBeginSession`.
    Ready,
    /// Frame loop is running but the compositor is not displaying the app.
    Synchronized,
    /// Compositor is displaying frames but the app does not have input focus.
    Visible,
    /// Compositor is displaying frames and the app has input focus.
    Focused,
    /// Runtime signalled the app should call `xrEndSession`.
    Stopping,
    /// Runtime plans to lose the session; the app should exit.
    LossPending,
    /// Runtime signalled the app to exit.
    Exiting,
}

/// Projects a raw [`xr::SessionState`] onto [`TrackedSessionState`]; unknown numeric values fall
/// back to [`TrackedSessionState::Unknown`] so future OpenXR additions don't panic.
pub(super) fn tracked_from_xr(state: xr::SessionState) -> TrackedSessionState {
    match state {
        xr::SessionState::IDLE => TrackedSessionState::Idle,
        xr::SessionState::READY => TrackedSessionState::Ready,
        xr::SessionState::SYNCHRONIZED => TrackedSessionState::Synchronized,
        xr::SessionState::VISIBLE => TrackedSessionState::Visible,
        xr::SessionState::FOCUSED => TrackedSessionState::Focused,
        xr::SessionState::STOPPING => TrackedSessionState::Stopping,
        xr::SessionState::LOSS_PENDING => TrackedSessionState::LossPending,
        xr::SessionState::EXITING => TrackedSessionState::Exiting,
        _ => TrackedSessionState::Unknown,
    }
}

/// Whether the compositor is currently displaying the app and will accept projection layers.
pub(super) fn is_visible_tracked(state: TrackedSessionState) -> bool {
    matches!(
        state,
        TrackedSessionState::Visible | TrackedSessionState::Focused
    )
}

/// STOPPING stays latched until the session is stopped. While the old frame is
/// outstanding, leave any subsequent READY event in the runtime's event queue.
fn finish_session_stop(
    state: TrackedSessionState,
    running: &mut bool,
    frame: FrameCompletion,
    end_session: impl FnOnce() -> xr::Result<()>,
) -> xr::Result<bool> {
    if state != TrackedSessionState::Stopping || !*running {
        return Ok(true);
    }
    if frame != FrameCompletion::Idle {
        return Ok(false);
    }
    // A retry may find that the runtime already stopped the session.
    match end_session() {
        Ok(()) | Err(xr::sys::Result::ERROR_SESSION_NOT_RUNNING) => {}
        Err(error) => return Err(error),
    }
    *running = false;
    Ok(true)
}

/// Outcome of inspecting one `xrPollEvent` result, decoded into an owned enum so the caller can
/// release the event borrow before invoking `&mut self` side-effects.
enum PollEventAction {
    /// Session transitioned to a new [`xr::SessionState`]; apply via
    /// [`XrSessionState::handle_session_state_change`].
    SessionStateChanged(xr::SessionState),
    /// Instance is being destroyed; renderer must exit.
    InstanceLoss,
    /// Controller interaction profile was re-bound; informational only.
    InteractionProfileChanged,
    /// Event variant not reacted to by this renderer.
    Ignore,
}

impl XrSessionState {
    /// Input sampling and frame finalization must agree on terminal runtime errors.
    pub(in crate::xr) fn is_loss_error(error: xr::sys::Result) -> bool {
        is_xr_loss_error(error)
    }

    /// Route an unusable session through the same exit latch as a loss event.
    pub(crate) fn observe_runtime_error(&mut self, error: xr::sys::Result) {
        if !Self::is_loss_error(error) || self.exit_requested {
            return;
        }
        logger::warn!("OpenXR reported {error:?}, shutting down the session");
        self.exit_requested = true;
        self.session_running = false;
        // After loss, another xrEndFrame on this handle is invalid. A finalizer
        // already in flight is still tracked separately by pending_finalize.
        self.frame_open
            .store(false, std::sync::atomic::Ordering::Release);
        self.begin_shutdown();
    }

    /// Poll events and return `false` if the session should exit.
    ///
    /// Callers may also read [`Self::exit_requested`] directly; both signals are kept in sync so a
    /// dropped return value (as at [`crate::xr::app_integration::openxr_begin_frame_tick`]) no
    /// longer silently strands the app in a terminating session.
    pub fn poll_events(&mut self) -> Result<bool, xr::sys::Result> {
        profiling::scope!("xr::session_poll_events");
        if self.exit_requested {
            return Ok(false);
        }
        let result = self.poll_session_events();
        if let Err(error) = result {
            self.observe_runtime_error(error);
        }
        result
    }

    fn poll_session_events(&mut self) -> Result<bool, xr::sys::Result> {
        while self.finish_stop_if_ready()? {
            // Bind the next event in an inner scope so its borrow on `self.event_storage` ends
            // before we invoke any `&mut self` state-change side-effects below.
            let action = {
                let Some(event) = self.xr_instance.poll_event(&mut self.event_storage)? else {
                    break;
                };
                use xr::Event::{
                    InstanceLossPending, InteractionProfileChanged, SessionStateChanged,
                };
                match event {
                    SessionStateChanged(e) => PollEventAction::SessionStateChanged(e.state()),
                    InstanceLossPending(_) => PollEventAction::InstanceLoss,
                    InteractionProfileChanged(_) => PollEventAction::InteractionProfileChanged,
                    _ => PollEventAction::Ignore,
                }
            };
            match action {
                PollEventAction::SessionStateChanged(state) => {
                    if !self.handle_session_state_change(state)? {
                        return Ok(false);
                    }
                }
                PollEventAction::InstanceLoss => {
                    self.exit_requested = true;
                    return Ok(false);
                }
                PollEventAction::InteractionProfileChanged => {
                    logger::info!("OpenXR interaction profile changed");
                }
                PollEventAction::Ignore => {}
            }
        }
        Ok(!self.exit_requested)
    }

    /// Returns false while a STOPPING session still owes the runtime an xrEndFrame.
    pub(super) fn finish_stop_if_ready(&mut self) -> xr::Result<bool> {
        let frame = frame_completion(self.frame_open(), self.pending_finalize.as_ref());
        finish_session_stop(
            self.last_session_state,
            &mut self.session_running,
            frame,
            || {
                self.session.end()?;
                logger::info!("OpenXR session end succeeded");
                Ok(())
            },
        )
    }

    /// Applies a `SessionStateChanged` event. The poll loop handles STOPPING before
    /// reading another event. Terminal transitions return `Ok(false)`.
    fn handle_session_state_change(
        &mut self,
        new_state: xr::SessionState,
    ) -> Result<bool, xr::sys::Result> {
        let new_tracked = tracked_from_xr(new_state);
        if new_tracked != self.last_session_state {
            logger::info!(
                "OpenXR session state: {:?} -> {:?}",
                self.last_session_state,
                new_tracked
            );
        }
        self.last_session_state = new_tracked;
        match new_state {
            xr::SessionState::READY => {
                self.session
                    .begin(xr::ViewConfigurationType::PRIMARY_STEREO)?;
                self.session_running = true;
                logger::info!("OpenXR session begin succeeded (PRIMARY_STEREO)");
                Ok(true)
            }
            xr::SessionState::STOPPING => {
                // Cancel a queued begin immediately. The poll loop or the next
                // finalize wait will end the session once the driver is done.
                self.pending_begin = None;
                Ok(true)
            }
            xr::SessionState::EXITING | xr::SessionState::LOSS_PENDING => {
                self.exit_requested = true;
                Ok(false)
            }
            _ => Ok(true),
        }
    }
}

#[cfg(test)]
mod state_machine_tests {
    //! State-machine logic testable without a live OpenXR runtime. Frame-stream integration
    //! (`wait_frame` / `end_frame_*`) requires a real `xr::FrameWaiter` + `xr::FrameStream` and is
    //! exercised by the VR integration path instead of unit tests.
    use super::*;
    use crate::gpu::GpuQueueAccessGate;
    use crate::gpu::driver_thread::wait_for_previous_finalize;
    use std::sync::mpsc::{self, RecvTimeoutError};
    use std::time::Duration;

    #[test]
    fn stopping_blocks_ready_and_frame_start_until_the_finalize_signal() {
        let gate = GpuQueueAccessGate::new();
        let (signal, rx) = mpsc::sync_channel(1);
        let mut pending = Some(rx);
        let mut running = true;
        let stopping = tracked_from_xr(xr::SessionState::STOPPING);
        assert_eq!(
            wait_for_previous_finalize(&mut pending, &gate, Duration::ZERO),
            Err(RecvTimeoutError::Timeout)
        );
        // Even a cleared frame_open flag can precede the actual signal.
        for open in [true, false] {
            let frame = frame_completion(open, pending.as_ref());
            assert!(
                !finish_session_stop(stopping, &mut running, frame, || {
                    panic!("ended the session before the driver signaled")
                })
                .unwrap()
            );
            assert!(running);
        }

        signal.send(()).unwrap();
        wait_for_previous_finalize(&mut pending, &gate, Duration::ZERO).unwrap();
        let frame = frame_completion(false, pending.as_ref());
        let mut ends = 0;
        for _ in 0..2 {
            assert!(
                finish_session_stop(stopping, &mut running, frame, || {
                    ends += 1;
                    Ok(())
                })
                .unwrap()
            );
            assert!(!running);
        }
        assert_eq!(ends, 1);
    }

    #[test]
    fn failed_end_session_keeps_the_stop_latched_for_retry() {
        let mut running = true;
        let stopping = TrackedSessionState::Stopping;
        let error = xr::sys::Result::ERROR_RUNTIME_FAILURE;
        assert_eq!(
            finish_session_stop(stopping, &mut running, FrameCompletion::Idle, || Err(error)),
            Err(error)
        );
        assert!(running);
        let stopped = xr::sys::Result::ERROR_SESSION_NOT_RUNNING;
        let ready = finish_session_stop(stopping, &mut running, FrameCompletion::Idle, || {
            Err(stopped)
        });
        assert_eq!(ready, Ok(true));
        assert!(!running);
    }

    #[test]
    fn api_loss_requires_exit_but_transient_frame_errors_do_not() {
        for error in [
            xr::sys::Result::ERROR_SESSION_LOST,
            xr::sys::Result::ERROR_INSTANCE_LOST,
        ] {
            assert!(XrSessionState::is_loss_error(error));
        }
        for error in [
            xr::sys::Result::TIMEOUT_EXPIRED,
            xr::sys::Result::ERROR_RUNTIME_FAILURE,
            xr::sys::Result::ERROR_SESSION_NOT_RUNNING,
        ] {
            assert!(!XrSessionState::is_loss_error(error));
        }
    }

    #[test]
    fn tracked_from_xr_covers_every_documented_variant() {
        assert_eq!(
            tracked_from_xr(xr::SessionState::IDLE),
            TrackedSessionState::Idle
        );
        assert_eq!(
            tracked_from_xr(xr::SessionState::READY),
            TrackedSessionState::Ready
        );
        assert_eq!(
            tracked_from_xr(xr::SessionState::SYNCHRONIZED),
            TrackedSessionState::Synchronized
        );
        assert_eq!(
            tracked_from_xr(xr::SessionState::VISIBLE),
            TrackedSessionState::Visible
        );
        assert_eq!(
            tracked_from_xr(xr::SessionState::FOCUSED),
            TrackedSessionState::Focused
        );
        assert_eq!(
            tracked_from_xr(xr::SessionState::STOPPING),
            TrackedSessionState::Stopping
        );
        assert_eq!(
            tracked_from_xr(xr::SessionState::LOSS_PENDING),
            TrackedSessionState::LossPending
        );
        assert_eq!(
            tracked_from_xr(xr::SessionState::EXITING),
            TrackedSessionState::Exiting
        );
    }

    #[test]
    fn is_visible_tracked_only_true_for_visible_and_focused() {
        for (s, expected) in [
            (TrackedSessionState::Unknown, false),
            (TrackedSessionState::Idle, false),
            (TrackedSessionState::Ready, false),
            (TrackedSessionState::Synchronized, false),
            (TrackedSessionState::Visible, true),
            (TrackedSessionState::Focused, true),
            (TrackedSessionState::Stopping, false),
            (TrackedSessionState::LossPending, false),
            (TrackedSessionState::Exiting, false),
        ] {
            assert_eq!(is_visible_tracked(s), expected, "state {s:?}");
        }
    }
}
