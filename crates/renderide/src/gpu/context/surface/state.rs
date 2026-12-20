//! Window events update the desired extent. Only the frame boundary consumes it.

use std::time::{Duration, Instant};

const FIRST_RETRY: Duration = Duration::from_millis(50);
const MAX_RETRY: Duration = Duration::from_secs(1);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Configuration {
    Unconfigured,
    Configured,
    RecreateAt(Instant),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum SurfaceUpdate {
    Configure,
    Recreate,
}

pub(super) fn has_area((width, height): (u32, u32)) -> bool {
    width != 0 && height != 0
}

/// State shared by resize, hot reload, and acquire recovery. A successful configure
/// alone does not prove a lost surface is usable again.
pub(super) struct SurfaceState {
    /// None means query the live size after winit has finished processing events.
    requested_extent: Option<(u32, u32)>,
    occluded: bool,
    configuration: Configuration,
    retry_delay: Duration,
    probe_at: Option<Instant>,
    timeouts: u8,
}

impl SurfaceState {
    pub(super) fn new(extent: (u32, u32)) -> Self {
        Self {
            requested_extent: has_area(extent).then_some(extent),
            occluded: false,
            configuration: if has_area(extent) {
                Configuration::Configured
            } else {
                Configuration::Unconfigured
            },
            retry_delay: Duration::ZERO,
            probe_at: None,
            timeouts: 0,
        }
    }

    pub(super) fn request_resize(&mut self, extent: Option<(u32, u32)>) {
        if self.requested_extent != extent && extent.is_some_and(has_area) {
            self.resume_probes();
        }
        self.requested_extent = extent;
    }

    pub(super) fn set_occluded(&mut self, occluded: bool) {
        self.occluded = occluded;
        self.resume_probes();
    }

    pub(super) fn resume_probes(&mut self) {
        self.timeouts = 0;
        self.probe_at = None;
    }

    /// Continue timer-driven ticks until a frame boundary can actually resume
    /// presentation. A deadline expiring mid-frame must not enable a late blit.
    pub(super) fn suspended(&self) -> bool {
        self.occluded
            || self.requested_extent.is_some_and(|size| !has_area(size))
            || self.probe_at.is_some()
            || self.configuration != Configuration::Configured
    }

    pub(super) fn update(
        &mut self,
        now: Instant,
        active_extent: (u32, u32),
        mode_changed: bool,
        window_hidden: bool,
        live_extent: impl FnOnce() -> (u32, u32),
    ) -> Option<(SurfaceUpdate, (u32, u32))> {
        // Win32 winit suppresses minimized 0x0 events and can also suppress a
        // same-size restore. Re-read the live size when the window returns.
        if window_hidden {
            self.requested_extent = None;
            return None;
        }
        if self.occluded
            || self.probe_at.is_some_and(|deadline| now < deadline)
            || matches!(self.configuration, Configuration::RecreateAt(deadline) if now < deadline)
        {
            return None;
        }
        self.probe_at = None;
        let extent = self.requested_extent.unwrap_or_else(live_extent);
        if !has_area(extent) {
            // A live query during a display transition can see zero without a
            // corresponding resize event. Keep probing until a size is available.
            if self.requested_extent.is_none() {
                self.defer_probe(now);
            }
            return None;
        }
        self.requested_extent = Some(extent);
        let update = match self.configuration {
            Configuration::RecreateAt(_) => SurfaceUpdate::Recreate,
            Configuration::Configured if extent == active_extent && !mode_changed => return None,
            _ => SurfaceUpdate::Configure,
        };
        Some((update, extent))
    }

    pub(super) fn configured(&mut self) {
        self.configuration = Configuration::Configured;
    }

    pub(super) fn can_acquire(&self, active_extent: (u32, u32)) -> bool {
        self.requested_extent == Some(active_extent) && !self.suspended()
    }

    /// Allow one immediate configure + retry. Another loss before a good image
    /// (even across frames) requires a fresh surface.
    pub(super) fn lost(&mut self, now: Instant) -> bool {
        self.requested_extent = None;
        if self.retry_delay.is_zero() {
            self.retry_delay = FIRST_RETRY;
            self.configuration = Configuration::Unconfigured;
            true
        } else {
            self.retry_recreate(now);
            false
        }
    }

    pub(super) fn retry_recreate(&mut self, now: Instant) {
        let delay = self.retry_delay.max(FIRST_RETRY);
        self.configuration = Configuration::RecreateAt(now + delay);
        self.retry_delay = (delay * 2).min(MAX_RETRY);
    }

    pub(super) fn acquired(&mut self) {
        self.retry_delay = Duration::ZERO;
        self.probe_at = None;
    }

    /// A single missed acquire can be normal. Reuse the occlusion timer
    /// for consecutive misses so IPC ticks continue without a redraw.
    pub(super) fn observe_timeout(&mut self, timeout: bool, now: Instant) -> bool {
        self.timeouts = if timeout {
            self.timeouts.saturating_add(1)
        } else {
            0
        };
        if self.timeouts < 2 {
            return false;
        }
        let delay_ms = (100_u64 << (self.timeouts - 2).min(5)).min(2000);
        self.probe_at = Some(now + Duration::from_millis(delay_ms));
        true
    }

    /// Probe periodically after wgpu occlusion or a zero live size. Neither
    /// observation guarantees a matching winit visibility event.
    pub(super) fn defer_probe(&mut self, now: Instant) {
        self.probe_at = Some(now + Duration::from_millis(100));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const ACTIVE: (u32, u32) = (1280, 720);
    const NEW: (u32, u32) = (1920, 1080);

    #[test]
    fn scale_round_trip_coalesces_resizes_and_blocks_stale_acquires() {
        let now = Instant::now();
        let one = (801, 603);
        let two = (1602, 1206);
        let mut state = SurfaceState::new(one);
        state.request_resize(None);
        assert!(!state.can_acquire(one));
        state.request_resize(Some(two));
        assert_eq!(
            state.update(now, one, false, false, || ACTIVE),
            Some((SurfaceUpdate::Configure, two))
        );
        assert!(!state.can_acquire(one));
        state.configured();
        assert!(state.can_acquire(two));

        state.request_resize(None);
        state.request_resize(Some((0, 0)));
        assert_eq!(state.update(now, two, false, false, || ACTIVE), None);
        assert!(!state.can_acquire(two));
        state.request_resize(Some(one));
        assert_eq!(
            state.update(now, two, false, false, || ACTIVE),
            Some((SurfaceUpdate::Configure, one))
        );
        state.configured();
        assert!(state.can_acquire(one));

        for extent in [two, one] {
            state.request_resize(None);
            state.request_resize(Some(extent));
        }
        assert_eq!(state.update(now, one, false, false, || ACTIVE), None);
        assert!(state.can_acquire(one));
    }

    #[test]
    fn repeated_probes_back_off_until_resize_or_resume() {
        let mut state = SurfaceState::new(ACTIVE);
        let mut now = Instant::now();
        for ms in [0, 100, 200, 400, 800, 1600, 2000, 2000] {
            assert_eq!(state.observe_timeout(true, now), ms != 0);
            now += Duration::from_millis(ms);
            assert_eq!(state.probe_at, (ms != 0).then_some(now));
            state.update(now, ACTIVE, false, false, || ACTIVE);
        }
        state.request_resize(Some(NEW));
        assert!(!state.observe_timeout(true, now));
        assert!(state.observe_timeout(true, now));
        state.resume_probes();
        assert!(!state.suspended());
        assert!(!state.observe_timeout(true, now));
    }

    #[test]
    fn consecutive_timeouts_suspend_until_a_timer_tick_and_reset_on_success() {
        let now = Instant::now();
        let mut state = SurfaceState::new(ACTIVE);
        assert!(!state.observe_timeout(true, now));
        assert!(state.can_acquire(ACTIVE));
        assert!(state.observe_timeout(true, now));
        assert!(state.suspended());
        state.update(
            now + Duration::from_millis(99),
            ACTIVE,
            false,
            false,
            || ACTIVE,
        );
        assert!(!state.can_acquire(ACTIVE));
        let due = now + Duration::from_millis(100);
        state.update(due, ACTIVE, false, false, || ACTIVE);
        assert!(state.can_acquire(ACTIVE));
        assert!(!state.observe_timeout(false, due));
        assert!(!state.observe_timeout(true, due));
        assert!(state.can_acquire(ACTIVE));
    }

    #[test]
    fn resize_burst_and_mode_change_apply_once_at_the_latest_extent() {
        let now = Instant::now();
        let mut state = SurfaceState::new(ACTIVE);
        for size in [Some((0, 0)), Some((800, 600)), None, Some(NEW)] {
            state.request_resize(size);
        }
        assert!(!state.can_acquire(ACTIVE));
        assert_eq!(
            state.update(now, ACTIVE, true, false, || ACTIVE),
            Some((SurfaceUpdate::Configure, NEW))
        );
        state.configured();
        state.request_resize(Some(NEW));
        assert_eq!(state.update(now, NEW, false, false, || ACTIVE), None);
        assert!(state.can_acquire(NEW));
    }

    #[test]
    fn dpi_queries_size_at_frame_boundary_and_coalesces_same_size_restore() {
        let now = Instant::now();
        let mut state = SurfaceState::new(ACTIVE);
        state.request_resize(Some(NEW));
        state.request_resize(None);
        assert_eq!(state.update(now, ACTIVE, false, false, || ACTIVE), None);
        assert!(state.can_acquire(ACTIVE));
        state.request_resize(None);
        assert_eq!(
            state.update(now, ACTIVE, false, false, || NEW),
            Some((SurfaceUpdate::Configure, NEW))
        );
        // A stalled present wait leaves the same resize pending.
        assert_eq!(
            state.update(now, ACTIVE, false, false, || ACTIVE),
            Some((SurfaceUpdate::Configure, NEW))
        );
    }

    #[test]
    fn zero_in_either_dimension_blocks_configure_and_acquire_until_restore() {
        let now = Instant::now();
        for size in [(0, 0), (0, 720), (1280, 0)] {
            let mut state = SurfaceState::new(ACTIVE);
            state.request_resize(Some(size));
            assert!(state.suspended());
            assert_eq!(state.update(now, ACTIVE, true, false, || ACTIVE), None);
            assert!(!state.can_acquire(ACTIVE));
            state.request_resize(Some(ACTIVE));
            assert_eq!(state.update(now, ACTIVE, false, false, || ACTIVE), None);
            assert!(state.can_acquire(ACTIVE));
        }
    }

    #[test]
    fn minimized_at_startup_can_restore_without_a_resize_event() {
        let now = Instant::now();
        let mut state = SurfaceState::new((0, 0));
        assert!(!state.can_acquire((0, 0)));
        assert_eq!(state.update(now, (0, 0), false, true, || ACTIVE), None);
        assert_eq!(
            state.update(now, (0, 0), false, false, || ACTIVE),
            Some((SurfaceUpdate::Configure, ACTIVE))
        );
        assert!(!state.can_acquire(ACTIVE));
        state.configured();
        assert!(state.can_acquire(ACTIVE));
        assert_eq!(state.update(now, ACTIVE, false, true, || ACTIVE), None);
        assert!(!state.can_acquire(ACTIVE));
        assert_eq!(state.update(now, ACTIVE, false, false, || ACTIVE), None);
        assert!(state.can_acquire(ACTIVE));
    }

    #[test]
    fn a_zero_live_size_during_recovery_is_probed_again_without_an_event() {
        let now = Instant::now();
        for initial in [(0, 0), ACTIVE] {
            let mut state = SurfaceState::new(initial);
            if initial == ACTIVE {
                assert!(state.lost(now));
            }
            assert_eq!(state.update(now, initial, false, false, || (0, 0)), None);
            assert!(state.suspended());
            assert!(!state.can_acquire(initial));
            assert_eq!(
                state.update(
                    now + Duration::from_millis(100),
                    initial,
                    false,
                    false,
                    || ACTIVE
                ),
                Some((SurfaceUpdate::Configure, ACTIVE))
            );
        }
    }

    #[test]
    fn winit_occlusion_needs_visibility_but_wgpu_occlusion_allows_probes() {
        let now = Instant::now();
        let mut state = SurfaceState::new(ACTIVE);
        state.set_occluded(true);
        assert_eq!(state.update(now, ACTIVE, true, false, || ACTIVE), None);
        assert!(!state.can_acquire(ACTIVE));
        state.set_occluded(false);
        assert!(state.can_acquire(ACTIVE));
        state.defer_probe(now);
        assert_eq!(state.update(now, ACTIVE, false, false, || ACTIVE), None);
        assert!(!state.can_acquire(ACTIVE));
        let probe = now + Duration::from_millis(100);
        assert_eq!(state.update(probe, ACTIVE, false, false, || ACTIVE), None);
        assert!(state.can_acquire(ACTIVE));
    }

    #[test]
    fn persistent_loss_escalates_even_when_each_configure_succeeds() {
        let mut now = Instant::now();
        let mut state = SurfaceState::new(ACTIVE);
        assert!(state.lost(now));
        assert!(!state.can_acquire(ACTIVE));
        assert_eq!(
            state.update(now, ACTIVE, false, false, || ACTIVE),
            Some((SurfaceUpdate::Configure, ACTIVE))
        );
        state.configured();
        for delay_ms in [50, 100, 200, 400, 800, 1000, 1000] {
            assert!(state.can_acquire(ACTIVE));
            assert!(!state.lost(now));
            now += Duration::from_millis(delay_ms - 1);
            assert_eq!(state.update(now, ACTIVE, true, false, || ACTIVE), None);
            assert!(!state.can_acquire(ACTIVE));
            now += Duration::from_millis(1);
            assert_eq!(
                state.update(now, ACTIVE, false, false, || ACTIVE),
                Some((SurfaceUpdate::Recreate, ACTIVE))
            );
            state.configured();
        }
        state.acquired();
        assert!(state.lost(now));
        assert_eq!(
            state.update(now, ACTIVE, false, false, || ACTIVE),
            Some((SurfaceUpdate::Configure, ACTIVE))
        );
    }

    #[test]
    fn failed_configure_blocks_acquisition_and_resizes_cannot_bypass_backoff() {
        let now = Instant::now();
        let mut state = SurfaceState::new(ACTIVE);
        state.retry_recreate(now);
        assert!(!state.can_acquire(ACTIVE));
        state.request_resize(Some(NEW));
        assert_eq!(state.update(now, ACTIVE, true, false, || ACTIVE), None);
        let retry = now + FIRST_RETRY;
        state.request_resize(Some((0, 0)));
        assert_eq!(state.update(retry, ACTIVE, true, false, || ACTIVE), None);
        state.request_resize(Some(NEW));
        assert_eq!(
            state.update(retry, ACTIVE, true, false, || ACTIVE),
            Some((SurfaceUpdate::Recreate, NEW))
        );
        state.retry_recreate(retry);
        assert_eq!(
            state.update(retry + FIRST_RETRY, ACTIVE, true, false, || ACTIVE),
            None
        );
        assert_eq!(
            state.update(retry + FIRST_RETRY * 2, ACTIVE, true, false, || ACTIVE),
            Some((SurfaceUpdate::Recreate, NEW))
        );
    }
}
