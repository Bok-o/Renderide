//! Tracks fatal device loss and driver failures for the app's shutdown path.

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::time::Instant;

use parking_lot::Mutex;

use crate::log_throttle::LogThrottle;

static DRIVER_WAIT_LOG: LogThrottle = LogThrottle::new();

/// Which bounded operation first observed a lack of driver progress.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::gpu) enum DriverWait {
    Present,
    Flush,
    RingSpace,
    QueueGate,
    XrFinalize,
}

/// A timeout starts a single clock shared by all producers and wait sites. Only
/// actual worker progress can reset it, not another enqueue or another timeout.
#[derive(Debug, Default)]
struct DriverProgress {
    generation: u64,
    stalled_since: Option<(Instant, DriverWait)>,
}

/// Shared generation counter for device-loss events.
///
/// A lost `wgpu::Device` cannot be repaired by resetting mapped staging buffers or
/// reconfiguring the window surface. The renderer reads this counter at frame boundaries and
/// switches into shutdown before any more GPU work is recorded on the invalid device.
#[derive(Debug, Default)]
pub(crate) struct GpuDeviceHealth {
    /// Monotonic count of device-loss notifications reported for the active GPU device.
    lost_generation: AtomicU64,
    /// Latched only on worker failure or expiration of the continuous stall deadline.
    driver_failed: AtomicBool,
    driver_progress: Mutex<DriverProgress>,
}

impl GpuDeviceHealth {
    /// Creates a device-health tracker with no device loss recorded.
    pub(crate) fn new() -> Self {
        Self::default()
    }

    /// Records a newly reported device-loss event and returns its generation.
    pub(crate) fn mark_lost(&self, reason: impl AsRef<str>) -> u64 {
        let generation = self.lost_generation.fetch_add(1, Ordering::AcqRel) + 1;
        let reason = reason.as_ref();
        logger::error!("GPU device loss recorded: generation={generation} reason={reason}");
        generation
    }

    /// Current device-loss generation.
    pub(crate) fn lost_generation(&self) -> u64 {
        self.lost_generation.load(Ordering::Acquire)
    }

    /// Whether wgpu has reported this device as lost.
    pub(crate) fn is_lost(&self) -> bool {
        self.lost_generation() != 0
    }

    /// Latch the first failure so every producer and the app observe the same terminal state.
    pub(in crate::gpu) fn mark_driver_failed(&self, reason: &str) {
        if !self.driver_failed.swap(true, Ordering::AcqRel) {
            logger::error!("GPU driver unavailable: {reason}");
        }
    }

    /// Whether submitting further work to the driver would be unsafe.
    pub(in crate::gpu) fn driver_failed(&self) -> bool {
        self.driver_failed.load(Ordering::Acquire)
    }

    /// Snapshot before a wait so a completion racing the timeout cannot be missed.
    pub(in crate::gpu) fn progress_generation(&self) -> u64 {
        self.driver_progress.lock().generation
    }

    /// Called when a submit, present, or deferred frame finalization completes.
    pub(in crate::gpu) fn note_driver_progress(&self) {
        let mut progress = self.driver_progress.lock();
        progress.generation = progress.generation.wrapping_add(1);
        progress.stalled_since = None;
    }

    /// A queue owner can also be an upload, with no corresponding worker completion.
    pub(in crate::gpu) fn note_gate_available(&self) {
        let mut progress = self.driver_progress.lock();
        if matches!(progress.stalled_since, Some((_, DriverWait::QueueGate))) {
            progress.stalled_since = None;
        }
    }

    /// Returning to the event loop on a timeout leaves the worker free to catch up.
    pub(in crate::gpu) fn note_driver_timeout(&self, wait: DriverWait, generation: u64) {
        let mut progress = self.driver_progress.lock();
        if generation == progress.generation {
            progress
                .stalled_since
                .get_or_insert_with(|| (Instant::now(), wait));
        }
        drop(progress);
        if let Some(occurrence) = DRIVER_WAIT_LOG.should_log(4, 64) {
            logger::warn!(
                "GPU driver wait timed out ({wait:?}), skipping this operation and retrying next frame (occurrence={occurrence})"
            );
        }
    }

    /// The first unbroken timeout interval, shared across wait sites.
    pub(in crate::gpu) fn driver_stall(&self) -> Option<(Instant, DriverWait)> {
        self.driver_progress.lock().stalled_since
    }
}

#[cfg(test)]
mod tests {
    use super::{DriverWait, GpuDeviceHealth};

    #[test]
    fn repeated_timeouts_share_one_clock_and_progress_wins_a_timeout_race() {
        let health = GpuDeviceHealth::new();
        let generation = health.progress_generation();
        health.note_driver_timeout(DriverWait::Flush, generation);
        let first = health.driver_stall().unwrap();
        health.note_driver_timeout(DriverWait::RingSpace, generation);
        health.note_gate_available();
        assert_eq!(health.driver_stall(), Some(first));
        health.note_driver_progress();
        // A producer whose wait started before that completion must not restart
        // a stale watchdog on an idle queue.
        health.note_driver_timeout(DriverWait::Present, generation);
        assert_eq!(health.driver_stall(), None);
    }

    #[test]
    fn lost_generation_advances_on_device_loss() {
        let health = GpuDeviceHealth::new();

        assert_eq!(health.lost_generation(), 0);
        assert!(!health.is_lost());

        assert_eq!(health.mark_lost("first"), 1);
        assert_eq!(health.mark_lost("second"), 2);
        assert_eq!(health.lost_generation(), 2);
        assert!(health.is_lost());
    }
}
