//! Unit tests for the driver thread's ring and payload wiring.
//!
//! The driver thread itself is not exercised here because spawning it requires a real
//! `wgpu::Queue`; integration tests in `renderide-test` cover the full path.

use std::time::Duration;

use super::ring::{BoundedRing, PushError};
use super::submit_batch::SubmitWait;
use super::{
    DESKTOP_SUBMIT_BATCHES_PER_VISIBLE_FRAME, DRIVER_STALL_FAIL_TIMEOUT,
    DRIVER_VISIBLE_FRAMES_IN_FLIGHT, DriverThread, DriverWaitError, RING_CAPACITY, SubmitBatch,
};

const TEST_TIMEOUT: Duration = Duration::from_secs(2);

fn driver_without_gpu() -> DriverThread {
    DriverThread {
        submitter: std::sync::Arc::new(super::DriverQueue::new(
            Default::default(),
            Default::default(),
        )),
        errors: Default::default(),
        handle: None,
    }
}

#[test]
fn short_present_stall_skips_frames_then_recovers_after_progress() {
    let driver = driver_without_gpu();
    driver.submitter.surface_counters.note_submitted();
    assert_eq!(
        driver.wait_for_present(Duration::ZERO),
        Err(DriverWaitError::NotReady)
    );
    let (since, _) = driver.submitter.device_health.driver_stall().unwrap();
    let before_limit = since + DRIVER_STALL_FAIL_TIMEOUT.saturating_sub(Duration::from_millis(1));
    assert_eq!(
        driver.submitter.ready_at(before_limit),
        Err(DriverWaitError::NotReady)
    );
    assert!(!driver.submitter.ring.is_closed());
    assert!(driver.present_pending());
    driver.submitter.note_presented();
    assert_eq!(driver.wait_for_previous_present(), Ok(()));
    assert_eq!(
        driver.submitter.ready_at(since + DRIVER_STALL_FAIL_TIMEOUT),
        Ok(())
    );
    assert!(!driver.submitter.device_health.driver_failed());
}

#[test]
fn continuous_stall_expires_from_first_timeout_and_closes_all_producers() {
    let driver = driver_without_gpu();
    let background = driver.submitter();
    background.surface_counters.note_submitted();
    assert_eq!(
        driver.wait_for_present(Duration::ZERO),
        Err(DriverWaitError::NotReady)
    );
    let (since, _) = background.device_health.driver_stall().unwrap();
    assert_eq!(driver.flush(), Err(DriverWaitError::NotReady));
    assert_eq!(
        background.ready_at(since + DRIVER_STALL_FAIL_TIMEOUT),
        Err(DriverWaitError::Failed)
    );
    assert!(background.device_health.driver_failed());
    assert!(background.ring.is_closed());
    // A late present cannot make it safe to submit to a worker that has been abandoned.
    background.note_presented();
    assert_eq!(
        driver.wait_for_previous_present(),
        Err(DriverWaitError::Failed)
    );
    assert_eq!(driver.flush(), Err(DriverWaitError::Failed));
    let (wait, _rx) = SubmitWait::new();
    assert!(background.submit(SubmitBatch::flush(wait)).is_none());
    assert_eq!(driver.submit_counter_snapshot(), (0, 0));
}

#[test]
fn timed_out_flush_stays_queued_and_submit_progress_resets_the_deadline() {
    let driver = driver_without_gpu();
    assert_eq!(
        driver.flush_with_timeout(Duration::ZERO),
        Err(DriverWaitError::NotReady)
    );
    let (since, _) = driver.submitter.device_health.driver_stall().unwrap();
    assert_eq!(driver.submit_counter_snapshot(), (1, 0));
    assert_eq!(driver.flush(), Err(DriverWaitError::NotReady));
    assert_eq!(driver.submitter.ring.depth(), 1);
    let batch = driver.submitter.ring.pop().unwrap();
    driver.submitter.note_submit_done();
    batch.wait.unwrap().signal();
    assert_eq!(driver.submit_counter_snapshot(), (1, 1));
    assert_eq!(
        driver.submitter.ready_at(since + DRIVER_STALL_FAIL_TIMEOUT),
        Ok(())
    );
    let background = driver.submitter();
    std::thread::scope(|scope| {
        scope.spawn(move || {
            let batch = background.ring.pop().unwrap();
            background.note_submit_done();
            batch.wait.unwrap().signal();
        });
        let result = driver.flush_with_timeout(TEST_TIMEOUT);
        driver.submitter.ring.close();
        assert_eq!(result, Ok(()));
    });
}

#[test]
fn full_queue_timeout_preserves_accepted_work_in_order() {
    let driver = driver_without_gpu();
    let mut accepted = Vec::new();
    for _ in 0..RING_CAPACITY {
        let (signal, rx) = SubmitWait::new();
        assert!(driver.submit(SubmitBatch::flush(signal)).is_some());
        accepted.push(rx);
    }
    assert_eq!(
        driver.flush_with_timeout(Duration::ZERO),
        Err(DriverWaitError::NotReady)
    );
    assert_eq!(driver.submitter.ring.depth(), RING_CAPACITY);
    assert!(!driver.submitter.ring.is_closed());
    for rx in accepted {
        let batch = driver.submitter.ring.pop().unwrap();
        driver.submitter.note_submit_done();
        batch.wait.unwrap().signal();
        assert_eq!(rx.recv_timeout(Duration::ZERO), Ok(()));
    }
    assert_eq!(driver.ready(), Ok(()));
}

#[test]
fn disconnected_flush_is_immediately_terminal() {
    let driver = driver_without_gpu();
    let background = driver.submitter();
    std::thread::scope(|scope| {
        scope.spawn(move || drop(background.ring.pop().unwrap()));
        let result = driver.flush_with_timeout(TEST_TIMEOUT);
        let closed = driver.submitter.ring.is_closed();
        // Wake the simulated consumer even if a regression prevented enqueue.
        driver.submitter.ring.close();
        assert!(closed);
        assert_eq!(result, Err(DriverWaitError::Failed));
    });
    assert!(driver.submitter.device_health.driver_failed());
    assert!(driver.submitter.device_health.driver_stall().is_none());
}

#[test]
fn finished_worker_handle_is_immediately_terminal() {
    let mut driver = driver_without_gpu();
    let worker = std::thread::spawn(|| {});
    let deadline = std::time::Instant::now() + TEST_TIMEOUT;
    while !worker.is_finished() {
        assert!(std::time::Instant::now() < deadline);
        std::thread::yield_now();
    }
    driver.handle = Some(worker);
    assert_eq!(driver.ready(), Err(DriverWaitError::Failed));
    assert!(driver.submitter.ring.is_closed());
    assert!(driver.submitter.device_health.driver_failed());
}

#[test]
fn shutdown_drains_a_full_queue_without_latching_a_driver_failure() {
    let mut driver = driver_without_gpu();
    let worker = driver.submitter();
    let mut accepted = Vec::new();
    for _ in 0..RING_CAPACITY {
        let (wait, rx) = SubmitWait::new();
        assert!(driver.submit(SubmitBatch::flush(wait)).is_some());
        accepted.push(rx);
    }
    driver.handle = Some(std::thread::spawn(move || {
        while let Some(batch) = worker.ring.pop() {
            worker.note_submit_done();
            batch.wait.unwrap().signal();
        }
    }));
    driver.shutdown();
    for rx in accepted {
        assert_eq!(rx.recv_timeout(Duration::ZERO), Ok(()));
    }
    assert!(driver.submitter.ring.is_closed());
    assert!(!driver.submitter.device_health.driver_failed());
}

#[test]
fn worker_queue_disconnect_takes_precedence_over_a_temporary_stall() {
    let driver = driver_without_gpu();
    driver.submitter.surface_counters.note_submitted();
    assert_eq!(
        driver.wait_for_present(Duration::ZERO),
        Err(DriverWaitError::NotReady)
    );
    driver.submitter.ring.mark_consumer_dead();
    assert_eq!(driver.ready(), Err(DriverWaitError::Failed));
    assert_eq!(driver.flush(), Err(DriverWaitError::Failed));
    assert_eq!(
        driver.wait_for_previous_present(),
        Err(DriverWaitError::Failed)
    );
}

#[test]
fn saturated_ring_still_accepts_one_surface_and_one_xr_frame_end() {
    let ring = BoundedRing::new(1);
    ring.push("render", Duration::ZERO).unwrap();
    for completion in ["surface", "xr_end_frame"] {
        ring.push_with(
            completion,
            Duration::ZERO,
            super::FRAME_COMPLETION_SLOTS,
            || (),
        )
        .expect("must return already acquired images even under backpressure");
    }
    assert_eq!(
        ring.push("next frame", Duration::ZERO),
        Err(PushError::TimedOut("next frame"))
    );
    assert_eq!(
        ring.push_with(
            "overflow",
            Duration::ZERO,
            super::FRAME_COMPLETION_SLOTS,
            || ()
        ),
        Err(PushError::TimedOut("overflow"))
    );
    ring.close();
    assert_eq!(ring.pop(), Some("render"));
    assert_eq!(ring.pop(), Some("surface"));
    assert_eq!(ring.pop(), Some("xr_end_frame"));
    assert_eq!(ring.pop(), None);
}

/// The driver ring is sized in visible desktop frames, not raw submit batches.
#[test]
fn ring_capacity_covers_two_desktop_visible_frames() {
    assert_eq!(DESKTOP_SUBMIT_BATCHES_PER_VISIBLE_FRAME, 2);
    assert_eq!(DRIVER_VISIBLE_FRAMES_IN_FLIGHT, 2);
    assert_eq!(
        RING_CAPACITY,
        DESKTOP_SUBMIT_BATCHES_PER_VISIBLE_FRAME * DRIVER_VISIBLE_FRAMES_IN_FLIGHT
    );
}

/// Push blocks when the ring is full and wakes once a pop makes space available.
#[test]
fn ring_blocks_producer_when_full_and_wakes_on_pop() {
    let ring: BoundedRing<u32> = BoundedRing::new(2);
    ring.push(1, TEST_TIMEOUT)
        .expect("push succeeds while consumer is alive");
    ring.push(2, TEST_TIMEOUT)
        .expect("push succeeds while consumer is alive");
    // Ring is now full; consume on a worker so the producer can proceed.
    let ring_arc = std::sync::Arc::new(ring);
    let ring_for_consumer = std::sync::Arc::clone(&ring_arc);

    let handle = std::thread::spawn(move || {
        // Give the main thread time to block on push(3) before popping.
        std::thread::sleep(Duration::from_millis(50));
        let popped = ring_for_consumer.pop();
        assert_eq!(popped, Some(1));
    });

    ring_arc
        .push(3, TEST_TIMEOUT)
        .expect("push succeeds after consumer drains slot");
    handle.join().expect("consumer thread joined");
    assert_eq!(ring_arc.pop(), Some(2));
    assert_eq!(ring_arc.pop(), Some(3));
}

/// Pop blocks when the ring is empty and wakes once a push puts an item in.
#[test]
fn ring_blocks_consumer_when_empty_and_wakes_on_push() {
    let ring: std::sync::Arc<BoundedRing<u32>> = std::sync::Arc::new(BoundedRing::new(2));
    let ring_for_producer = std::sync::Arc::clone(&ring);

    let handle = std::thread::spawn(move || {
        std::thread::sleep(Duration::from_millis(50));
        ring_for_producer
            .push(42, TEST_TIMEOUT)
            .expect("push succeeds while consumer is alive");
    });

    // Blocks briefly, then returns 42.
    assert_eq!(ring.pop(), Some(42));
    handle.join().expect("producer thread joined");
}

/// Capacity 1 still functions correctly (edge case).
#[test]
fn ring_capacity_one_round_trip() {
    let ring: BoundedRing<&'static str> = BoundedRing::new(1);
    ring.push("hello", TEST_TIMEOUT)
        .expect("push succeeds on empty ring");
    assert_eq!(ring.pop(), Some("hello"));
    ring.push("world", TEST_TIMEOUT)
        .expect("push succeeds on empty ring");
    assert_eq!(ring.pop(), Some("world"));
}

/// Once the consumer is marked dead, a producer waiting on a full ring returns the
/// pushed item rather than blocking forever.
#[test]
fn ring_push_returns_err_when_consumer_dies_while_full() {
    let ring: std::sync::Arc<BoundedRing<u32>> = std::sync::Arc::new(BoundedRing::new(1));
    ring.push(1, TEST_TIMEOUT)
        .expect("push succeeds on empty ring");
    // Ring is full; spawn a thread that flips the liveness flag after a short delay.
    let ring_for_killer = std::sync::Arc::clone(&ring);
    let killer = std::thread::spawn(move || {
        std::thread::sleep(Duration::from_millis(50));
        ring_for_killer.mark_consumer_dead();
    });
    // This push would block forever without the liveness wake-up.
    let pushed_item = 99u32;
    let result = ring.push(pushed_item, TEST_TIMEOUT);
    assert_eq!(result, Err(PushError::Closed(pushed_item)));
    killer.join().expect("killer thread joined");
}

#[test]
fn exited_consumer_rejects_submissions_even_with_spare_capacity() {
    let ring = BoundedRing::new(2);
    ring.mark_consumer_dead();
    assert_eq!(ring.push(1, TEST_TIMEOUT), Err(PushError::Closed(1)));
    assert_eq!(ring.depth(), 0);
}

#[test]
fn full_ring_times_out_and_shutdown_can_drain_without_a_spare_slot() {
    let ring = BoundedRing::new(1);
    ring.push(1, TEST_TIMEOUT).unwrap();
    assert_eq!(
        ring.push(2, Duration::from_millis(1)),
        Err(PushError::TimedOut(2))
    );
    ring.close();
    assert_eq!(ring.pop(), Some(1));
    assert_eq!(ring.pop(), None);
    assert_eq!(ring.push(3, TEST_TIMEOUT), Err(PushError::Closed(3)));
}

#[test]
fn join_reports_stalled_worker_and_still_allows_it_to_finish() {
    let (release, blocked) = std::sync::mpsc::channel();
    let (done, finished) = std::sync::mpsc::channel();
    let worker = std::thread::spawn(move || {
        blocked
            .recv_timeout(TEST_TIMEOUT)
            .expect("released after timeout");
        done.send(()).unwrap();
    });
    let error = super::join_with_timeout(worker, Duration::from_millis(1)).unwrap_err();
    assert!(error.contains("timed out"));
    release.send(()).unwrap();
    finished
        .recv_timeout(TEST_TIMEOUT)
        .expect("worker finished");
}

#[test]
fn join_reports_normal_worker_exit_and_panic() {
    super::join_with_timeout(std::thread::spawn(|| {}), TEST_TIMEOUT).unwrap();
    let panic = std::thread::spawn(|| panic!("simulated worker panic"));
    assert!(
        super::join_with_timeout(panic, TEST_TIMEOUT)
            .unwrap_err()
            .contains("panicked")
    );
}

/// Capacity zero is rejected by `BoundedRing::new`.
#[test]
#[should_panic(expected = "capacity")]
fn ring_capacity_zero_panics() {
    let _ring: BoundedRing<u32> = BoundedRing::new(0);
}

/// `SubmitWait::signal` fires the oneshot exactly once; the receiver sees one value and
/// then observes the sender disconnecting (consuming `signal` drops the `SyncSender`).
#[test]
fn submit_wait_oneshot_fires_once() {
    let (wait, rx) = SubmitWait::new();
    wait.signal();
    assert!(rx.recv_timeout(Duration::from_millis(100)).is_ok());
    // The sender was consumed by `signal`, so the second recv sees a disconnected channel.
    assert!(rx.recv_timeout(Duration::from_millis(50)).is_err());
}

/// Dropping the receiver before signaling must not panic; `signal` silently discards.
#[test]
fn submit_wait_signal_tolerates_dropped_receiver() {
    let (wait, rx) = SubmitWait::new();
    drop(rx);
    wait.signal(); // must not panic
}

#[test]
fn dispatch_waits_for_delayed_present_before_scale_dispatch() {
    let driver = driver_without_gpu();
    let worker = driver.submitter();
    worker.surface_counters.note_submitted();
    let handle = std::thread::spawn(move || {
        std::thread::sleep(Duration::from_millis(10));
        worker.surface_counters.record_linux_extent(801, 603);
        worker.note_presented();
    });
    assert_eq!(driver.wait_for_dispatch_present(), Ok(()));
    assert!(!driver.present_pending());
    assert_eq!(driver.last_present(), (1, (801, 603)));
    handle.join().unwrap();
}

#[test]
fn dispatch_does_not_claim_a_failed_workers_present() {
    let driver = driver_without_gpu();
    driver.submitter.surface_counters.note_submitted();
    driver.submitter.fail("test worker exited");
    assert_eq!(
        driver.wait_for_dispatch_present(),
        Err(DriverWaitError::Failed)
    );
    assert!(driver.present_pending());
    assert_eq!(driver.last_present().0, 0);
}

#[test]
fn dispatch_orders_surface_batches_without_flushing_unrelated_work() {
    let driver = driver_without_gpu();
    for (count, width) in [(1, 801), (2, 1602), (3, 801)] {
        driver.submitter.surface_counters.note_submitted();
        driver
            .submitter
            .surface_counters
            .record_linux_extent(width, 600);
        driver.submitter.note_presented();
        let (wait, _rx) = SubmitWait::new();
        driver.submit(SubmitBatch::flush(wait)).unwrap();
        assert_eq!(driver.wait_for_dispatch_present(), Ok(()));
        assert_eq!(driver.last_present(), (count, (width, 600)));
        assert_eq!(driver.submit_counter_snapshot(), (count, 0));
    }
}
