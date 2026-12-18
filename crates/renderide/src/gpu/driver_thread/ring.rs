//! Bounded FIFO ring shared between the main (producer) and driver (consumer) threads.
//!
//! A single [`std::sync::Mutex`] guards the deque. Two [`std::sync::Condvar`]s separate
//! wake-up reasons: `space_available` wakes the producer when the consumer drains a slot,
//! `message_ready` wakes the consumer when the producer pushes a slot. Capacity is set by
//! the caller (see [`RING_CAPACITY`] in [`super`]).
//!
//! Closing the ring rejects new work and wakes both sides without having to enqueue a
//! shutdown sentinel in a potentially full queue. A healthy worker drains accepted work.

use std::collections::VecDeque;
use std::sync::{Condvar, Mutex};
use std::time::Duration;

struct RingState<T> {
    queue: VecDeque<T>,
    closed: bool,
}

#[derive(Debug, PartialEq, Eq)]
pub(super) enum PushError<T> {
    Closed(T),
    TimedOut(T),
}

/// Bounded blocking FIFO queue tuned for one producer (main thread) and one consumer
/// (driver thread). Pushes block when full; pops block when empty.
pub(super) struct BoundedRing<T> {
    inner: Mutex<RingState<T>>,
    space_available: Condvar,
    message_ready: Condvar,
    capacity: usize,
}

impl<T> BoundedRing<T> {
    /// Creates an empty ring with the given maximum in-flight item count.
    pub(super) fn new(capacity: usize) -> Self {
        assert!(capacity >= 1, "BoundedRing capacity must be at least 1");
        Self {
            inner: Mutex::new(RingState {
                queue: VecDeque::with_capacity(capacity),
                closed: false,
            }),
            space_available: Condvar::new(),
            message_ready: Condvar::new(),
            capacity,
        }
    }

    /// Change the predicate under the same lock as push/pop so neither can miss a wakeup.
    pub(super) fn close(&self) {
        self.inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .closed = true;
        self.space_available.notify_all();
        self.message_ready.notify_all();
    }

    /// Distinguish an orderly drain from a worker leaving an open queue.
    pub(super) fn is_closed(&self) -> bool {
        self.inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .closed
    }

    /// Disconnect queued flush/finalize signals even if producers still own the ring.
    /// Drop GPU resources outside the mutex.
    pub(super) fn mark_consumer_dead(&self) {
        self.close();
        let abandoned = {
            let mut state = self
                .inner
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            std::mem::take(&mut state.queue)
        };
        drop(abandoned);
    }

    /// Snapshot of how many items are currently queued behind the consumer.
    ///
    /// Used by [`super::DriverThread::submit`] and shutdown logging to report ring saturation
    /// next to submit backlog. Acquires the inner mutex; this is fine because the function runs
    /// once per submit and during teardown, not inside GPU command recording loops.
    pub(super) fn depth(&self) -> usize {
        self.inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .queue
            .len()
    }

    #[cfg(test)]
    pub(super) fn push(&self, item: T, timeout: Duration) -> Result<(), PushError<T>> {
        self.push_with(item, timeout, 0, || ())
    }

    /// Assign counters only to accepted work and in FIFO order, before the consumer
    /// can see the item. The callback must not block or call back into the ring.
    /// Only frame completion work may use the reserved slots above the normal budget.
    pub(super) fn push_with<R>(
        &self,
        item: T,
        timeout: Duration,
        reserved: usize,
        on_accept: impl FnOnce() -> R,
    ) -> Result<R, PushError<T>> {
        let limit = self.capacity + reserved;
        let mut guard = self
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if guard.queue.len() >= limit {
            (guard, _) = self
                .space_available
                .wait_timeout_while(guard, timeout, |state| {
                    !state.closed && state.queue.len() >= limit
                })
                .unwrap_or_else(std::sync::PoisonError::into_inner);
        }
        if guard.closed {
            return Err(PushError::Closed(item));
        }
        if guard.queue.len() >= limit {
            return Err(PushError::TimedOut(item));
        }
        guard.queue.push_back(item);
        let accepted = on_accept();
        drop(guard);
        self.message_ready.notify_one();
        Ok(accepted)
    }

    /// Sleeps while idle and returns `None` once the closed queue has drained.
    pub(super) fn pop(&self) -> Option<T> {
        let mut guard = self
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        loop {
            if let Some(item) = guard.queue.pop_front() {
                drop(guard);
                // Producers may have different limits for frame completion work.
                self.space_available.notify_all();
                return Some(item);
            }
            if guard.closed {
                return None;
            }
            guard = self
                .message_ready
                .wait(guard)
                .unwrap_or_else(std::sync::PoisonError::into_inner);
        }
    }
}
