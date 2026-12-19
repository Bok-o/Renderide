//! Headless render cadence: alternates full-frame and lock-step-only ticks.

use std::time::{Duration, Instant};

/// Leave time for GPU execution and PNG encoding inside the harness's 180 s window.
const PIPELINE_WAIT_LIMIT: Duration = Duration::from_secs(120);
/// Normally a worker result triggers the retry. Recheck occasionally in case another
/// submission (such as a camera task) already drained it or the scene changed.
const PIPELINE_RECHECK_INTERVAL: Duration = Duration::from_secs(5);

/// What to do with the just-recorded headless image.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) enum CaptureDecision {
    /// Every draw had its pipeline, or a permanent failure has already selected a fallback.
    Ready,
    /// Keep the current submission and render it again after the workers make progress.
    Defer,
    /// Publish this attempt even though some draws still have pending pipelines.
    TimedOut,
}

/// Headless tick flavor selected by the render cadence.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) enum HeadlessTickKind {
    /// Run a full render frame and optional readback.
    FullFrame,
    /// Keep lock-step IPC responsive without rendering.
    LockstepOnly,
}

/// Decides when the next full headless frame should run.
#[derive(Clone, Copy, Debug)]
pub(super) struct HeadlessSchedule {
    render_interval: Duration,
    next_full_frame_at: Instant,
    pipeline_deadline: Option<Instant>,
}

impl HeadlessSchedule {
    /// Creates a schedule with a render cadence of `interval_ms` (clamped to >= 1 ms).
    pub(super) fn new(interval_ms: u64, now: Instant) -> Self {
        Self {
            render_interval: Duration::from_millis(interval_ms.max(1)),
            next_full_frame_at: now,
            pipeline_deadline: None,
        }
    }

    /// Restrict early retries to pending captures, so unrelated warmups cannot
    /// speed up the normal capture cadence.
    pub(super) fn tick_kind(&self, now: Instant, builds_completed: bool) -> HeadlessTickKind {
        if now >= self.next_full_frame_at || (self.pipeline_deadline.is_some() && builds_completed)
        {
            HeadlessTickKind::FullFrame
        } else {
            HeadlessTickKind::LockstepOnly
        }
    }

    /// The deadline belongs to the capture, so a different pending draw on a retry
    /// cannot restart the clock. Lockstep-only and skipped ticks leave it untouched.
    pub(super) fn finish_render(&mut self, now: Instant, pending: bool) -> CaptureDecision {
        if pending {
            let deadline = *self
                .pipeline_deadline
                .get_or_insert(now + PIPELINE_WAIT_LIMIT);
            if now < deadline {
                self.next_full_frame_at = deadline.min(now + PIPELINE_RECHECK_INTERVAL);
                return CaptureDecision::Defer;
            }
        }
        self.pipeline_deadline = None;
        self.next_full_frame_at = now + self.render_interval;
        if pending {
            CaptureDecision::TimedOut
        } else {
            CaptureDecision::Ready
        }
    }
}

#[cfg(test)]
mod tests {
    use std::time::{Duration, Instant};

    use super::{CaptureDecision, HeadlessSchedule, HeadlessTickKind, PIPELINE_WAIT_LIMIT};

    #[test]
    fn first_tick_is_full_frame() {
        let now = Instant::now();
        let schedule = HeadlessSchedule::new(1000, now);
        assert_eq!(schedule.tick_kind(now, false), HeadlessTickKind::FullFrame);
    }

    #[test]
    fn after_full_frame_waits_until_interval_elapsed() {
        let now = Instant::now();
        let mut schedule = HeadlessSchedule::new(1000, now);
        assert_eq!(schedule.finish_render(now, false), CaptureDecision::Ready);
        assert_eq!(
            schedule.tick_kind(now + Duration::from_millis(999), true),
            HeadlessTickKind::LockstepOnly
        );
        assert_eq!(
            schedule.tick_kind(now + Duration::from_millis(1000), false),
            HeadlessTickKind::FullFrame
        );
    }

    #[test]
    fn zero_interval_is_clamped_to_one_millisecond() {
        let now = Instant::now();
        let mut schedule = HeadlessSchedule::new(0, now);
        schedule.finish_render(now, false);
        assert_eq!(
            schedule.tick_kind(now + Duration::from_nanos(999_999), false),
            HeadlessTickKind::LockstepOnly
        );
        assert_eq!(
            schedule.tick_kind(now + Duration::from_millis(1), false),
            HeadlessTickKind::FullFrame
        );
    }

    #[test]
    fn pending_capture_keeps_ticking_and_retries_before_a_long_interval() {
        let now = Instant::now();
        let mut schedule = HeadlessSchedule::new(300_000, now);
        assert_eq!(schedule.finish_render(now, true), CaptureDecision::Defer);
        assert_eq!(
            schedule.tick_kind(now + Duration::from_millis(5), false),
            HeadlessTickKind::LockstepOnly
        );
        let retry = now + Duration::from_secs(1);
        assert_eq!(
            schedule.tick_kind(retry, false),
            HeadlessTickKind::LockstepOnly
        );
        assert_eq!(schedule.tick_kind(retry, true), HeadlessTickKind::FullFrame);
        assert_eq!(schedule.finish_render(retry, false), CaptureDecision::Ready);
        assert_eq!(
            schedule.tick_kind(retry, true),
            HeadlessTickKind::LockstepOnly
        );
        assert_eq!(
            schedule.finish_render(now + PIPELINE_WAIT_LIMIT, true),
            CaptureDecision::Defer,
            "a new capture gets its own deadline"
        );
    }

    #[test]
    fn pending_capture_rechecks_if_another_submission_drained_the_worker_result() {
        let now = Instant::now();
        let mut schedule = HeadlessSchedule::new(1, now);
        assert_eq!(schedule.finish_render(now, true), CaptureDecision::Defer);
        assert_eq!(
            schedule.tick_kind(now + super::PIPELINE_RECHECK_INTERVAL, false),
            HeadlessTickKind::FullFrame
        );
    }

    #[test]
    fn pipeline_deadline_survives_retries_and_forces_one_capture() {
        let now = Instant::now();
        let mut schedule = HeadlessSchedule::new(500, now);
        let deadline = now + PIPELINE_WAIT_LIMIT;
        for attempt in [
            now,
            deadline.checked_sub(Duration::from_millis(10)).unwrap(),
        ] {
            assert_eq!(
                schedule.finish_render(attempt, true),
                CaptureDecision::Defer
            );
        }
        assert_eq!(
            schedule.tick_kind(deadline, false),
            HeadlessTickKind::FullFrame
        );
        assert_eq!(
            schedule.finish_render(deadline, true),
            CaptureDecision::TimedOut
        );
        assert_eq!(
            schedule.tick_kind(deadline, false),
            HeadlessTickKind::LockstepOnly
        );
        assert_eq!(
            schedule.finish_render(deadline + Duration::from_millis(500), true),
            CaptureDecision::Defer
        );
    }
}
