//! Producer/consumer counters for surface-texture pipelining.
//!
//! The renderer relies on wgpu's invariant that only one [`wgpu::SurfaceTexture`] may be
//! outstanding at a time: the previous frame's [`wgpu::SurfaceTexture::present`] must run
//! before the next [`wgpu::Surface::get_current_texture`]. Phase 2 moved `present()` to
//! the driver thread, so the main thread needs a fine-grained wait -- not a full FIFO flush --
//! to block only on the specific event "previous surface texture has been presented".
//!
//! This module provides that primitive: [`SurfaceCounters`] tracks the number of
//! surface-carrying batches submitted by the main thread and the number actually presented
//! by the driver thread, plus a [`Condvar`] signaled on each present so the main thread
//! wakes as soon as the gap closes.

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Condvar, Mutex};
use std::time::Duration;

#[derive(Debug, PartialEq, Eq)]
pub(super) enum PresentWaitError {
    Closed,
    TimedOut,
}

/// Monotonic producer/consumer counters with a condvar for present-gated wait.
///
/// `frames_submitted` is incremented by [`SurfaceCounters::note_submitted`] on the main
/// thread when a surface-carrying batch is pushed to the driver ring.
/// `frames_presented` is incremented by [`SurfaceCounters::note_presented`] on the driver
/// thread after [`wgpu::SurfaceTexture::present`] returns.
///
/// The gap `frames_submitted - frames_presented` equals the number of surface-carrying
/// batches currently in-flight on the driver (queued or being processed).
pub(super) struct SurfaceCounters {
    /// Count of surface-carrying batches pushed to the driver ring by the main thread.
    frames_submitted: AtomicU64,
    /// Count of surface-carrying batches for which the driver has completed `present()`.
    frames_presented: AtomicU64,
    linux_extent: AtomicU64,
    /// Guards both the terminal state and the check-to-wait transition.
    closed: Mutex<bool>,
    /// Signaled by the driver after each present and on exit.
    present_cvar: Condvar,
}

impl Default for SurfaceCounters {
    fn default() -> Self {
        Self {
            frames_submitted: AtomicU64::new(0),
            frames_presented: AtomicU64::new(0),
            linux_extent: AtomicU64::new(0),
            closed: Mutex::new(false),
            present_cvar: Condvar::new(),
        }
    }
}

impl SurfaceCounters {
    /// Records that a surface-carrying batch has been pushed to the driver ring.
    pub(super) fn note_submitted(&self) {
        self.frames_submitted.fetch_add(1, Ordering::Release);
    }

    // Published by note_presented's release increment. Read after catchup,
    // before the app can submit another surface texture.
    pub(super) fn record_linux_extent(&self, width: u32, height: u32) {
        self.linux_extent.store(
            (u64::from(width) << 32) | u64::from(height),
            Ordering::Relaxed,
        );
    }

    pub(super) fn last_present(&self) -> (u64, (u32, u32)) {
        let count = self.frames_presented.load(Ordering::Acquire);
        let size = self.linux_extent.load(Ordering::Relaxed);
        (count, ((size >> 32) as u32, size as u32))
    }

    /// Records that the driver thread has completed `present()` on a surface texture.
    /// Wakes any main-thread waiter blocked in [`Self::wait_for_present_catchup`].
    pub(super) fn note_presented(&self) {
        self.frames_presented.fetch_add(1, Ordering::Release);
        // `notify_all` rather than `notify_one` keeps the primitive correct even if more
        // than one caller ever waits (not expected today, but cheap insurance).
        let _g = self
            .closed
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        self.present_cvar.notify_all();
    }

    /// Wake all waiters without claiming that an abandoned image was presented.
    pub(super) fn close(&self) {
        *self
            .closed
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = true;
        self.present_cvar.notify_all();
    }

    /// Number of submitted surface-carrying batches whose present call has not completed.
    pub(super) fn in_flight_count(&self) -> u64 {
        let submitted = self.frames_submitted.load(Ordering::Acquire);
        let presented = self.frames_presented.load(Ordering::Acquire);
        submitted.saturating_sub(presented)
    }

    /// Blocks until the number of in-flight surface-carrying batches is `<= max_in_flight`.
    ///
    /// With `max_in_flight == 0`, this waits until every previously-submitted surface
    /// texture has been presented -- the precise barrier needed by the main thread before
    /// it calls [`wgpu::Surface::get_current_texture`]. Using a larger value would require
    /// wgpu to support multiple outstanding surface textures, which it does not today.
    ///
    /// Keep the check and wait under the notifier's mutex to prevent a lost wakeup.
    /// The timeout covers all wakeups, including partial progress and spurious signals.
    pub(super) fn wait_for_present_catchup(
        &self,
        max_in_flight: u64,
        timeout: Duration,
    ) -> Result<(), PresentWaitError> {
        let mut closed = self
            .closed
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if self.in_flight_count() > max_in_flight {
            (closed, _) = self
                .present_cvar
                .wait_timeout_while(closed, timeout, |closed| {
                    !*closed && self.in_flight_count() > max_in_flight
                })
                .unwrap_or_else(std::sync::PoisonError::into_inner);
        }
        if *closed {
            Err(PresentWaitError::Closed)
        } else if self.in_flight_count() > max_in_flight {
            Err(PresentWaitError::TimedOut)
        } else {
            Ok(())
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{PresentWaitError, SurfaceCounters};
    use std::sync::Arc;
    use std::thread;
    use std::time::Duration;

    #[test]
    fn wait_for_catchup_returns_immediately_when_no_work() {
        let counters = SurfaceCounters::default();
        // No submissions made; presented == submitted == 0, so wait returns at once.
        counters
            .wait_for_present_catchup(0, Duration::ZERO)
            .unwrap();
        assert_eq!(counters.in_flight_count(), 0);
    }

    #[test]
    fn in_flight_count_tracks_submitted_minus_presented() {
        let counters = SurfaceCounters::default();
        counters.note_submitted();
        counters.note_submitted();
        assert_eq!(counters.in_flight_count(), 2);
        counters.note_presented();
        assert_eq!(counters.in_flight_count(), 1);
        counters.note_presented();
        assert_eq!(counters.in_flight_count(), 0);
    }

    #[test]
    fn wait_blocks_until_present_notifies() {
        let counters = Arc::new(SurfaceCounters::default());
        counters.note_submitted();
        counters.note_submitted();
        let c2 = counters.clone();
        let worker = thread::spawn(move || {
            thread::sleep(Duration::from_millis(20));
            c2.note_presented();
            c2.note_presented();
        });
        counters
            .wait_for_present_catchup(0, Duration::from_secs(2))
            .unwrap();
        worker.join().expect("worker joined cleanly");
    }

    #[test]
    fn cap_of_one_allows_one_frame_in_flight() {
        let counters = SurfaceCounters::default();
        counters.note_submitted();
        // One in-flight; with a cap of 1, wait should return immediately.
        counters
            .wait_for_present_catchup(1, Duration::ZERO)
            .unwrap();
    }

    #[test]
    fn timeout_never_grants_permission_to_reacquire() {
        let counters = SurfaceCounters::default();
        counters.note_submitted();
        assert_eq!(
            counters.wait_for_present_catchup(0, Duration::from_millis(1)),
            Err(PresentWaitError::TimedOut)
        );
        assert_eq!(counters.in_flight_count(), 1);
    }

    #[test]
    fn closed_driver_rejects_waits_even_without_pending_presents() {
        let counters = SurfaceCounters::default();
        counters.close();
        assert_eq!(
            counters.wait_for_present_catchup(0, Duration::ZERO),
            Err(PresentWaitError::Closed)
        );
    }
}
