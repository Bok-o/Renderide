//! Plans another try after a video has failed.
//!
//! An error ends a GStreamer pipeline for good, even when the server is back a moment later.

use std::time::{Duration, Instant};

/// Pause before the first new try. It doubles each time.
const FIRST_PAUSE: Duration = Duration::from_secs(1);

/// Longest pause before a new try.
const LAST_PAUSE: Duration = Duration::from_secs(64);

/// A video that ran this long was healthy.
const STABLE: Duration = Duration::from_secs(30);

/// Plans new tries with growing pauses.
#[derive(Clone)]
pub(super) struct Recovery {
    /// Time of the current try.
    started: Instant,
    /// Pause before the next try.
    pause: Duration,
    /// Time of the next try.
    due: Option<Instant>,
}

impl Recovery {
    /// Starts with the first try at `now`.
    pub(super) fn new(now: Instant) -> Self {
        Self {
            started: now,
            pause: FIRST_PAUSE,
            due: None,
        }
    }

    /// Plans another try. One failure can cause several errors, so only the first one counts.
    pub(super) fn plan(&mut self, now: Instant) {
        if self.is_waiting() {
            return;
        }
        if now.saturating_duration_since(self.started) > STABLE {
            self.pause = FIRST_PAUSE;
        }
        self.due = Some(now + self.pause);
        self.pause = (self.pause * 2).min(LAST_PAUSE);
    }

    /// Whether another try is planned.
    pub(super) fn is_waiting(&self) -> bool {
        self.due.is_some()
    }

    /// Returns the state for the next try once it is time for it.
    pub(super) fn take_due(&mut self, now: Instant) -> Option<Self> {
        self.due.take_if(|due| now >= *due)?;
        Some(Self {
            started: now,
            ..self.clone()
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Lets a try fail after `runtime` and returns the pause before the next one.
    fn fail_after(recovery: &mut Recovery, now: &mut Instant, runtime: Duration) -> u64 {
        *now += runtime;
        let failed = *now;
        recovery.plan(*now);
        recovery.plan(*now);
        loop {
            if let Some(next) = recovery.take_due(*now) {
                assert!(!recovery.is_waiting());
                *recovery = next;
                return now.duration_since(failed).as_secs();
            }
            *now += Duration::from_millis(100);
        }
    }

    #[test]
    fn pauses_grow_until_a_try_was_healthy() {
        let mut now = Instant::now();
        let mut recovery = Recovery::new(now);
        assert!(recovery.take_due(now).is_none());

        let pauses: Vec<u64> = (0..8)
            .map(|_| fail_after(&mut recovery, &mut now, Duration::from_secs(1)))
            .collect();
        assert_eq!(pauses, [1, 2, 4, 8, 16, 32, 64, 64]);

        let healthy = STABLE + Duration::from_secs(1);
        assert_eq!(fail_after(&mut recovery, &mut now, healthy), 1);
        assert_eq!(fail_after(&mut recovery, &mut now, FIRST_PAUSE), 2);
    }
}
