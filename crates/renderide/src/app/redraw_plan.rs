//! Redraw scheduling decisions for the windowed driver event loop.

use std::num::NonZeroU32;
use std::time::{Duration, Instant};

use crate::config::PresentationModeSetting;

/// Host frame cadence until winit reports a monitor refresh rate.
const DEFAULT_REFRESH_HZ: f64 = 60.0;
/// Refresh intervals to wait for a Wayland frame callback before ticking without it.
const FRAME_CALLBACK_INTERVALS: f64 = 1.1;

/// Redraw action for the next `about_to_wait` event.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum RedrawDecision {
    /// Park the event loop until this deadline.
    WaitUntil(Instant),
    /// Request a redraw immediately.
    RedrawNow,
    /// Request a redraw and park the event loop until it is due or this deadline has passed.
    RedrawBefore(Instant),
    /// Tick directly when the window may not receive redraw events.
    TickWithoutRedraw,
    /// Do not request another redraw.
    Idle,
}

/// Fully resolved redraw scheduling plan.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct RedrawPlan {
    /// Decision to apply to the winit event loop.
    pub(crate) decision: RedrawDecision,
    /// FPS cap active for diagnostics; `0` means uncapped or inactive.
    pub(crate) fps_cap: u32,
    /// Wait time plotted for diagnostics.
    pub(crate) wait_ms: f64,
}

/// Inputs used to compute a redraw scheduling decision.
#[derive(Clone, Copy, Debug)]
pub(crate) struct RedrawInputs {
    /// Whether the app has a window that can receive redraw requests.
    pub(crate) has_window: bool,
    /// Whether the desktop surface is hidden or awaiting recovery.
    pub(crate) surface_suspended: bool,
    /// Last known refresh rate of the monitor containing this window.
    pub(crate) monitor_refresh_millihertz: Option<NonZeroU32>,
    /// Whether the app has already requested event-loop exit.
    pub(crate) exit_requested: bool,
    /// Whether HMD compositor pacing owns frame cadence for the next redraw.
    pub(crate) hmd_compositor_paced: bool,
    /// Swapchain presentation mode.
    pub(crate) presentation_mode: PresentationModeSetting,
    /// Whether winit reports that the renderer window currently has keyboard focus.
    pub(crate) window_has_keyboard_focus: bool,
    /// FPS cap used while the renderer window is the foreground input window; `0` means uncapped.
    pub(crate) foreground_fps_cap: u32,
    /// FPS cap used while the renderer window is not the foreground input window; `0` means uncapped.
    pub(crate) background_fps_cap: u32,
    /// Last frame-start anchor used to schedule capped redraws.
    pub(crate) last_frame_start: Option<Instant>,
    /// Current wall-clock instant.
    pub(crate) now: Instant,
}

/// Wall-clock minimum spacing between redraws for a positive FPS cap.
fn min_interval_for_fps_cap(cap: f64) -> Option<Duration> {
    (cap > 0.0).then(|| Duration::from_secs_f64(1.0 / cap))
}

/// Returns the next redraw deadline for the configured desktop FPS cap.
fn next_redraw_wait_until(
    last_frame_start: Option<Instant>,
    cap: f64,
    now: Instant,
) -> Option<Instant> {
    let min_interval = min_interval_for_fps_cap(cap)?;
    let last = last_frame_start?;
    let next = last.checked_add(min_interval)?;
    (now < next).then_some(next)
}

fn refresh_hz(inputs: RedrawInputs) -> f64 {
    inputs
        .monitor_refresh_millihertz
        .map_or(DEFAULT_REFRESH_HZ, |rate| f64::from(rate.get()) / 1000.0)
}

/// Computes the redraw action for V-Sync on native Wayland, where winit holds a requested redraw
/// back until the compositor wants another frame. It never wants one from a hidden window, so
/// tick without the callback soon after it was due.
pub(crate) fn plan_frame_callback_redraw(inputs: RedrawInputs) -> RedrawPlan {
    let plan = plan_redraw(inputs);
    if plan.decision != RedrawDecision::RedrawNow {
        return plan;
    }
    // The headset must not wait for the mirror window.
    let deadline = (!inputs.hmd_compositor_paced)
        .then(|| {
            let latest_hz = refresh_hz(inputs) / FRAME_CALLBACK_INTERVALS;
            next_redraw_wait_until(inputs.last_frame_start, latest_hz, inputs.now)
        })
        .flatten();
    deadline.map_or(
        RedrawPlan {
            decision: RedrawDecision::TickWithoutRedraw,
            ..plan
        },
        |deadline| RedrawPlan {
            decision: RedrawDecision::RedrawBefore(deadline),
            wait_ms: deadline.saturating_duration_since(inputs.now).as_secs_f64() * 1000.0,
            ..plan
        },
    )
}

/// Computes the event-loop redraw action from the app state without touching winit.
pub(crate) fn plan_redraw(inputs: RedrawInputs) -> RedrawPlan {
    if !inputs.has_window || inputs.exit_requested {
        return RedrawPlan {
            decision: RedrawDecision::Idle,
            fps_cap: 0,
            wait_ms: 0.0,
        };
    }

    let desktop_cap = if inputs.window_has_keyboard_focus {
        inputs.foreground_fps_cap
    } else {
        inputs.background_fps_cap
    };
    let cap_hz = if inputs.hmd_compositor_paced {
        0.0
    } else if inputs.surface_suspended {
        // Without a present there is no vsync to pace host frame exchange.
        let refresh_hz = refresh_hz(inputs);
        if desktop_cap == 0 {
            refresh_hz
        } else {
            refresh_hz.min(f64::from(desktop_cap))
        }
    } else if inputs.presentation_mode.is_presentation_paced() {
        0.0
    } else {
        f64::from(desktop_cap)
    };
    // Only the diagnostics plot uses whole FPS. Preserve fractional refresh for deadlines.
    let fps_cap = cap_hz.round() as u32;
    if let Some(deadline) = next_redraw_wait_until(inputs.last_frame_start, cap_hz, inputs.now) {
        return RedrawPlan {
            decision: RedrawDecision::WaitUntil(deadline),
            fps_cap,
            wait_ms: deadline.saturating_duration_since(inputs.now).as_secs_f64() * 1000.0,
        };
    }

    RedrawPlan {
        decision: if inputs.surface_suspended {
            RedrawDecision::TickWithoutRedraw
        } else {
            RedrawDecision::RedrawNow
        },
        fps_cap,
        wait_ms: 0.0,
    }
}

#[cfg(test)]
mod tests {
    use std::num::NonZeroU32;
    use std::time::{Duration, Instant};

    use super::{
        FRAME_CALLBACK_INTERVALS, PresentationModeSetting, RedrawDecision, RedrawInputs,
        min_interval_for_fps_cap, next_redraw_wait_until, plan_frame_callback_redraw, plan_redraw,
    };

    #[test]
    fn uncapped_never_waits() {
        let t0 = Instant::now();
        assert_eq!(next_redraw_wait_until(Some(t0), 0.0, t0), None);
        assert_eq!(
            next_redraw_wait_until(Some(t0), 0.0, t0 + Duration::from_secs(1)),
            None
        );
    }

    #[test]
    fn cold_start_never_waits() {
        let now = Instant::now();
        assert_eq!(next_redraw_wait_until(None, 60.0, now), None);
    }

    #[test]
    fn cap_60_waits_until_next_tick() {
        let t0 = Instant::now();
        let min_i = min_interval_for_fps_cap(60.0).expect("60 fps");
        let just_after = t0 + min_i / 4;
        assert_eq!(
            next_redraw_wait_until(Some(t0), 60.0, just_after),
            Some(t0 + min_i)
        );
    }

    #[test]
    fn boundary_now_equals_deadline_allows_redraw() {
        let t0 = Instant::now();
        let min_i = min_interval_for_fps_cap(60.0).expect("60 fps");
        let deadline = t0 + min_i;
        assert_eq!(next_redraw_wait_until(Some(t0), 60.0, deadline), None);
    }

    #[test]
    fn redraw_plan_waits_for_foreground_cap() {
        let t0 = Instant::now();
        let now = t0 + Duration::from_millis(1);
        let plan = plan_redraw(RedrawInputs {
            has_window: true,
            surface_suspended: false,
            monitor_refresh_millihertz: None,
            exit_requested: false,
            hmd_compositor_paced: false,
            presentation_mode: PresentationModeSetting::Immediate,
            window_has_keyboard_focus: true,
            foreground_fps_cap: 60,
            background_fps_cap: 15,
            last_frame_start: Some(t0),
            now,
        });
        assert_eq!(plan.fps_cap, 60);
        assert!(matches!(plan.decision, RedrawDecision::WaitUntil(_)));
        assert!(plan.wait_ms > 0.0);
    }

    #[test]
    fn redraw_plan_uses_background_cap() {
        let t0 = Instant::now();
        let now = t0 + Duration::from_millis(1);
        let plan = plan_redraw(RedrawInputs {
            has_window: true,
            surface_suspended: false,
            monitor_refresh_millihertz: None,
            exit_requested: false,
            hmd_compositor_paced: false,
            presentation_mode: PresentationModeSetting::Immediate,
            window_has_keyboard_focus: false,
            foreground_fps_cap: 60,
            background_fps_cap: 15,
            last_frame_start: Some(t0),
            now,
        });
        assert_eq!(plan.fps_cap, 15);
        assert!(matches!(plan.decision, RedrawDecision::WaitUntil(_)));
    }

    #[test]
    fn redraw_plan_keeps_waiting_after_pre_deadline_wakeups() {
        let t0 = Instant::now();
        let min_i = min_interval_for_fps_cap(30.0).expect("30 fps");
        for now in [
            t0 + min_i / 8,
            t0 + min_i / 2,
            (t0 + min_i).checked_sub(Duration::from_millis(1)).unwrap(),
        ] {
            let plan = plan_redraw(RedrawInputs {
                has_window: true,
                surface_suspended: false,
                monitor_refresh_millihertz: None,
                exit_requested: false,
                hmd_compositor_paced: false,
                presentation_mode: PresentationModeSetting::Immediate,
                window_has_keyboard_focus: true,
                foreground_fps_cap: 30,
                background_fps_cap: 15,
                last_frame_start: Some(t0),
                now,
            });
            assert_eq!(plan.fps_cap, 30);
            assert!(matches!(plan.decision, RedrawDecision::WaitUntil(_)));
            assert!(plan.wait_ms > 0.0);
        }
    }

    #[test]
    fn redraw_plan_redraws_immediately_when_uncapped_or_hmd_paced() {
        let now = Instant::now();
        assert_eq!(
            plan_redraw(RedrawInputs {
                has_window: true,
                surface_suspended: false,
                monitor_refresh_millihertz: None,
                exit_requested: false,
                hmd_compositor_paced: false,
                presentation_mode: PresentationModeSetting::Immediate,
                window_has_keyboard_focus: true,
                foreground_fps_cap: 0,
                background_fps_cap: 15,
                last_frame_start: Some(now),
                now,
            })
            .decision,
            RedrawDecision::RedrawNow
        );
        let hmd_paced = plan_redraw(RedrawInputs {
            has_window: true,
            surface_suspended: false,
            monitor_refresh_millihertz: None,
            exit_requested: false,
            hmd_compositor_paced: true,
            presentation_mode: PresentationModeSetting::Immediate,
            window_has_keyboard_focus: true,
            foreground_fps_cap: 60,
            background_fps_cap: 15,
            last_frame_start: Some(now),
            now,
        });
        assert_eq!(hmd_paced.decision, RedrawDecision::RedrawNow);
        assert_eq!(hmd_paced.fps_cap, 0);
        assert_eq!(hmd_paced.wait_ms, 0.0);
    }

    #[test]
    fn redraw_plan_caps_non_hmd_frames_even_after_xr_session_exists() {
        let t0 = Instant::now();
        let now = t0 + Duration::from_millis(1);
        let plan = plan_redraw(RedrawInputs {
            has_window: true,
            surface_suspended: false,
            monitor_refresh_millihertz: None,
            exit_requested: false,
            hmd_compositor_paced: false,
            presentation_mode: PresentationModeSetting::Immediate,
            window_has_keyboard_focus: true,
            foreground_fps_cap: 60,
            background_fps_cap: 15,
            last_frame_start: Some(t0),
            now,
        });

        assert_eq!(plan.fps_cap, 60);
        assert!(matches!(plan.decision, RedrawDecision::WaitUntil(_)));
        assert!(plan.wait_ms > 0.0);
    }

    #[test]
    fn hidden_window_defaults_to_sixty_hz_until_monitor_is_known() {
        let t0 = Instant::now();
        for presentation_mode in [
            PresentationModeSetting::Immediate,
            PresentationModeSetting::Fifo,
        ] {
            let inputs = RedrawInputs {
                has_window: true,
                surface_suspended: true,
                monitor_refresh_millihertz: None,
                exit_requested: false,
                hmd_compositor_paced: false,
                presentation_mode,
                window_has_keyboard_focus: true,
                foreground_fps_cap: 0,
                background_fps_cap: 0,
                last_frame_start: Some(t0),
                now: t0 + Duration::from_millis(1),
            };
            let deadline = t0 + Duration::from_secs_f64(1.0 / 60.0);
            let plan = plan_redraw(inputs);
            assert_eq!(plan.decision, RedrawDecision::WaitUntil(deadline));
            assert_eq!(plan.fps_cap, 60);
            assert_eq!(
                plan_redraw(RedrawInputs {
                    now: deadline,
                    ..inputs
                })
                .decision,
                RedrawDecision::TickWithoutRedraw
            );
            let known_monitor = RedrawInputs {
                monitor_refresh_millihertz: NonZeroU32::new(144_000),
                ..inputs
            };
            assert_eq!(
                plan_redraw(known_monitor).decision,
                RedrawDecision::WaitUntil(t0 + Duration::from_secs_f64(1.0 / 144.0))
            );
            assert_eq!(
                plan_redraw(RedrawInputs {
                    surface_suspended: false,
                    ..known_monitor
                })
                .decision,
                RedrawDecision::RedrawNow
            );
        }
    }

    #[test]
    fn hidden_vsync_ticks_respect_fractional_refresh_and_the_active_cap() {
        let start = Instant::now();
        for (millihertz, focused, expected_hz) in [
            (59_940, true, 59.94_f64),
            (75_000, true, 75.0),
            (144_000, true, 120.0),
            (144_000, false, 30.0),
            (0, false, 30.0),
        ] {
            let inputs = RedrawInputs {
                has_window: true,
                surface_suspended: true,
                monitor_refresh_millihertz: NonZeroU32::new(millihertz),
                exit_requested: false,
                hmd_compositor_paced: false,
                presentation_mode: PresentationModeSetting::Fifo,
                window_has_keyboard_focus: focused,
                foreground_fps_cap: 120,
                background_fps_cap: 30,
                last_frame_start: Some(start),
                now: start,
            };
            let deadline = start + Duration::from_secs_f64(1.0 / expected_hz);
            let plan = plan_redraw(inputs);
            assert_eq!(plan.decision, RedrawDecision::WaitUntil(deadline));
            assert_eq!(plan.fps_cap, expected_hz.round() as u32);
            assert_eq!(
                plan_redraw(RedrawInputs {
                    now: deadline,
                    ..inputs
                })
                .decision,
                RedrawDecision::TickWithoutRedraw
            );
        }
    }

    #[test]
    fn wayland_vsync_ticks_without_a_missing_frame_callback() {
        let start = Instant::now();
        let inputs = RedrawInputs {
            has_window: true,
            surface_suspended: false,
            monitor_refresh_millihertz: NonZeroU32::new(144_000),
            exit_requested: false,
            hmd_compositor_paced: false,
            presentation_mode: PresentationModeSetting::Fifo,
            window_has_keyboard_focus: true,
            foreground_fps_cap: 60,
            background_fps_cap: 15,
            last_frame_start: Some(start),
            now: start,
        };
        let decide = |inputs| plan_frame_callback_redraw(inputs).decision;
        let interval = min_interval_for_fps_cap(144.0 / FRAME_CALLBACK_INTERVALS).unwrap();
        let deadline = start + interval;
        assert_eq!(decide(inputs), RedrawDecision::RedrawBefore(deadline));
        assert_eq!(
            decide(RedrawInputs {
                now: deadline,
                ..inputs
            }),
            RedrawDecision::TickWithoutRedraw
        );
        // The mirror window may be hidden while the headset is in use.
        assert_eq!(
            decide(RedrawInputs {
                hmd_compositor_paced: true,
                ..inputs
            }),
            RedrawDecision::TickWithoutRedraw
        );
        assert_eq!(
            decide(RedrawInputs {
                exit_requested: true,
                ..inputs
            }),
            RedrawDecision::Idle
        );
    }

    #[test]
    fn hidden_mirror_does_not_cap_compositor_paced_ticks() {
        let now = Instant::now();
        let plan = plan_redraw(RedrawInputs {
            has_window: true,
            surface_suspended: true,
            monitor_refresh_millihertz: NonZeroU32::new(60_000),
            exit_requested: false,
            hmd_compositor_paced: true,
            presentation_mode: PresentationModeSetting::Fifo,
            window_has_keyboard_focus: false,
            foreground_fps_cap: 60,
            background_fps_cap: 15,
            last_frame_start: Some(now),
            now,
        });
        assert_eq!(plan.decision, RedrawDecision::TickWithoutRedraw);
        assert_eq!(plan.fps_cap, 0);
    }

    #[test]
    fn redraw_plan_redraws_immediately_when_presentation_mode_is_paced() {
        let t0 = Instant::now();
        let now = t0 + Duration::from_millis(1);
        for presentation_mode in [
            PresentationModeSetting::AutoVsync,
            PresentationModeSetting::Fifo,
            PresentationModeSetting::FifoRelaxed,
            PresentationModeSetting::Mailbox,
        ] {
            for window_has_keyboard_focus in [true, false] {
                let plan = plan_redraw(RedrawInputs {
                    has_window: true,
                    surface_suspended: false,
                    monitor_refresh_millihertz: None,
                    exit_requested: false,
                    hmd_compositor_paced: false,
                    presentation_mode,
                    window_has_keyboard_focus,
                    foreground_fps_cap: 60,
                    background_fps_cap: 15,
                    last_frame_start: Some(t0),
                    now,
                });
                assert_eq!(plan.fps_cap, 0);
                assert_eq!(plan.decision, RedrawDecision::RedrawNow);
                assert_eq!(plan.wait_ms, 0.0);
            }
        }
    }

    #[test]
    fn redraw_plan_caps_low_latency_presentation_modes() {
        let t0 = Instant::now();
        let now = t0 + Duration::from_millis(1);
        for presentation_mode in [
            PresentationModeSetting::AutoNoVsync,
            PresentationModeSetting::Immediate,
        ] {
            let plan = plan_redraw(RedrawInputs {
                has_window: true,
                surface_suspended: false,
                monitor_refresh_millihertz: None,
                exit_requested: false,
                hmd_compositor_paced: false,
                presentation_mode,
                window_has_keyboard_focus: true,
                foreground_fps_cap: 60,
                background_fps_cap: 15,
                last_frame_start: Some(t0),
                now,
            });
            assert_eq!(plan.fps_cap, 60);
            assert!(matches!(plan.decision, RedrawDecision::WaitUntil(_)));
            assert!(plan.wait_ms > 0.0);
        }
    }

    #[test]
    fn redraw_plan_idles_without_window_or_after_exit() {
        let now = Instant::now();
        assert_eq!(
            plan_redraw(RedrawInputs {
                has_window: false,
                surface_suspended: false,
                monitor_refresh_millihertz: None,
                exit_requested: false,
                hmd_compositor_paced: false,
                presentation_mode: PresentationModeSetting::Immediate,
                window_has_keyboard_focus: true,
                foreground_fps_cap: 60,
                background_fps_cap: 15,
                last_frame_start: Some(now),
                now,
            })
            .decision,
            RedrawDecision::Idle
        );
        assert_eq!(
            plan_redraw(RedrawInputs {
                has_window: true,
                surface_suspended: false,
                monitor_refresh_millihertz: None,
                exit_requested: true,
                hmd_compositor_paced: true,
                presentation_mode: PresentationModeSetting::Immediate,
                window_has_keyboard_focus: true,
                foreground_fps_cap: 60,
                background_fps_cap: 15,
                last_frame_start: Some(now),
                now,
            })
            .decision,
            RedrawDecision::Idle
        );
    }
}
