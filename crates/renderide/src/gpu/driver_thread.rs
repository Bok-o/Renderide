//! Dedicated GPU-submission thread.
//!
//! The main tick records command buffers, assembles a [`SubmitBatch`], and hands it to
//! [`DriverThread::submit`]. The driver thread drains a bounded FIFO ring
//! ([`ring::BoundedRing`]) and runs `Queue::submit` + `SurfaceTexture::present` off the
//! main thread. The ring's fixed capacity enforces a small amount of visible-frame pipelining
//! (backpressure when the driver falls behind).
//!
//! # Ordering
//!
//! The ring is FIFO and processed by a single thread, so GPU submit order matches the
//! order the main thread pushed. For one thread producing, one thread consuming, with
//! sequential in-order processing, nothing else is required.
//!
//! # Shutdown
//!
//! Closing the ring rejects new batches immediately. The worker drains accepted work and
//! exits. If a driver call never returns, shutdown stops waiting after a fixed deadline.

mod error;
mod ring;
mod submit_batch;
mod submit_counters;
mod surface_counters;
mod watchdog;
mod worker;
mod xr_finalize;
mod xr_swapchain;

#[cfg(test)]
mod tests;

use std::sync::{Arc, mpsc};
use std::thread;
use std::time::{Duration, Instant};

use crate::crash_context;
use crate::gpu::flight_recorder::{
    GpuFlightCallResult, GpuFlightDriverStage, GpuFlightEventKind, GpuFlightRecorder,
};
use crate::gpu::sync::device_health::{DriverWait, GpuDeviceHealth};
use crate::log_throttle::LogThrottle;
pub use error::DriverError;
pub use submit_batch::{DriverSubmitKind, SubmitBatch, SubmitWait};
pub use submit_counters::SubmitToken;
pub(crate) use watchdog::BlockingCallWatchdog;
pub use xr_finalize::{
    XrCompositionDepthInfo, XrFinalizeErrorSlot, XrFinalizeKind, XrFinalizeReceiver,
    XrFinalizeSignal, XrFinalizeWork, XrProjectionDepthFinalize, XrProjectionFinalize,
    wait_for_finalize,
};
pub(crate) use xr_finalize::{is_xr_loss_error, wait_for_previous_finalize};
pub(crate) use xr_swapchain::XrSwapchain;

use error::DriverErrorState;
use ring::{BoundedRing, PushError};
use submit_counters::SubmitCounters;
use surface_counters::{PresentWaitError, SurfaceCounters};

/// Number of driver-thread submit batches in the normal desktop offscreen presentation path.
///
/// A visible desktop frame submits the world render to the persistent offscreen target, then a
/// separate terminal blit submits the swapchain surface texture for presentation.
pub const DESKTOP_SUBMIT_BATCHES_PER_VISIBLE_FRAME: usize = 2;

/// Number of visible frames the driver ring may cover before applying producer backpressure.
pub const DRIVER_VISIBLE_FRAMES_IN_FLIGHT: usize = 2;

/// Normal submit budget. A surface and an XR frame can each require one final
/// batch even when the normal queue is full.
pub const RING_CAPACITY: usize =
    DESKTOP_SUBMIT_BATCHES_PER_VISIBLE_FRAME * DRIVER_VISIBLE_FRAMES_IN_FLIGHT;
const FRAME_COMPLETION_SLOTS: usize = 2;

const SLOW_DRIVER_ENQUEUE_THRESHOLD: Duration = Duration::from_millis(2);
static SLOW_DRIVER_ENQUEUE_LOG: LogThrottle = LogThrottle::new();
static REJECTED_SUBMIT_LOG: LogThrottle = LogThrottle::new();
/// Maximum time spent in one blocking call before returning to the app loop.
pub(crate) const DRIVER_WAIT_TIMEOUT: Duration = Duration::from_secs(5);
const DRIVER_STALL_FAIL_TIMEOUT: Duration = Duration::from_secs(30);
const DRIVER_SHUTDOWN_TIMEOUT: Duration = Duration::from_secs(5);

/// A temporary stall skips GPU work for this tick. Only a failed driver needs shutdown.
#[derive(Clone, Copy, Debug, PartialEq, Eq, thiserror::Error)]
pub(crate) enum DriverWaitError {
    /// The worker is still alive and can finish its outstanding work.
    #[error("GPU driver not ready, retry next frame")]
    NotReady,
    /// The worker exited, disconnected, or exceeded the continuous stall limit.
    #[error("GPU driver failed")]
    Failed,
}

/// Cloneable producer handle for non-primary driver-thread submits.
///
/// Use this from subsystems that need ordered `Queue::submit` ownership but do not own the full
/// [`DriverThread`] lifecycle. It shares the same bounded ring and counters as the main submit path.
pub(crate) type DriverSubmitter = Arc<DriverQueue>;

/// Shared queue state. Cloning a producer for fallback presentation only copies one Arc.
pub(crate) struct DriverQueue {
    ring: BoundedRing<Box<SubmitBatch>>,
    surface_counters: SurfaceCounters,
    submit_counters: SubmitCounters,
    device_health: Arc<GpuDeviceHealth>,
    flight_recorder: Arc<GpuFlightRecorder>,
}

impl DriverQueue {
    fn new(device_health: Arc<GpuDeviceHealth>, flight_recorder: Arc<GpuFlightRecorder>) -> Self {
        Self {
            ring: BoundedRing::new(RING_CAPACITY),
            surface_counters: SurfaceCounters::default(),
            submit_counters: SubmitCounters::default(),
            device_health,
            flight_recorder,
        }
    }

    /// Enqueues a batch for the driver thread, returning its submit token.
    pub(crate) fn submit(&self, batch: SubmitBatch) -> Option<SubmitToken> {
        submit_to_driver_ring(self, batch, DRIVER_WAIT_TIMEOUT)
    }

    /// Poll instead of sleeping through another full wait on each stalled frame.
    fn ready_at(&self, now: Instant) -> Result<(), DriverWaitError> {
        if self.device_health.driver_failed() || self.ring.is_closed() {
            return Err(DriverWaitError::Failed);
        }
        if let Some((since, wait)) = self.device_health.driver_stall() {
            let elapsed = now.saturating_duration_since(since);
            if elapsed < DRIVER_STALL_FAIL_TIMEOUT {
                return Err(DriverWaitError::NotReady);
            }
            self.fail(&format!(
                "no GPU driver progress for {elapsed:?} after {wait:?} timeout"
            ));
            return Err(DriverWaitError::Failed);
        }
        Ok(())
    }

    fn timeout(&self, wait: DriverWait, generation: u64) -> DriverWaitError {
        self.device_health.note_driver_timeout(wait, generation);
        self.ready_at(Instant::now())
            .err()
            .unwrap_or(DriverWaitError::NotReady)
    }

    fn note_submit_done(&self) {
        self.submit_counters.note_submit_done();
        self.device_health.note_driver_progress();
    }

    fn note_presented(&self) {
        self.surface_counters.note_presented();
        self.device_health.note_driver_progress();
    }

    /// Stop all producers and present waiters, including clones held by background jobs.
    fn fail(&self, reason: &str) {
        self.device_health.mark_driver_failed(reason);
        self.ring.close();
        self.surface_counters.close();
    }
}

/// Handle to the driver thread owned by [`crate::gpu::GpuContext`].
pub struct DriverThread {
    submitter: DriverSubmitter,
    errors: Arc<DriverErrorState>,
    handle: Option<thread::JoinHandle<()>>,
}

impl DriverThread {
    /// Spawns the driver thread. The thread owns its own clone of the wgpu [`wgpu::Queue`];
    /// the main thread keeps the one inside [`crate::gpu::GpuContext`] for
    /// `queue.write_buffer` / `queue.write_texture` use during encoding.
    ///
    /// `gpu_queue_access_gate` is cloned from [`crate::gpu::GpuContext`]; the driver
    /// loop acquires it around every `Queue::submit` so submits cannot overlap with
    /// texture uploads or OpenXR calls that touch the same Vulkan queue. See
    /// [`crate::gpu::GpuQueueAccessGate`] for the queue-access rules it enforces.
    pub fn new(
        queue: Arc<wgpu::Queue>,
        gpu_queue_access_gate: crate::gpu::GpuQueueAccessGate,
        device_health: Arc<GpuDeviceHealth>,
        flight_recorder: Arc<GpuFlightRecorder>,
    ) -> std::io::Result<Self> {
        let submitter = Arc::new(DriverQueue::new(device_health, flight_recorder));
        let errors = Arc::new(DriverErrorState::default());
        let worker_state = Arc::clone(&submitter);
        let errors_clone = Arc::clone(&errors);
        let handle = thread::Builder::new()
            .name("renderer-driver".to_string())
            .spawn(move || {
                worker::driver_loop(worker_state, queue, gpu_queue_access_gate, errors_clone);
            })?;

        Ok(Self {
            submitter,
            errors,
            handle: Some(handle),
        })
    }

    /// Returns a cloneable producer handle for background driver-thread submits.
    pub(crate) fn submitter(&self) -> DriverSubmitter {
        Arc::clone(&self.submitter)
    }

    /// Enqueues a batch for the driver thread to submit and present, returning its submit token.
    /// Blocks while the ring is full -- that block is the frame-pacing backpressure.
    ///
    /// When the batch carries a [`wgpu::SurfaceTexture`], the submitted counter is bumped
    /// so [`Self::wait_for_previous_present`] can gate the next acquire precisely on the
    /// previous present completing (rather than flushing the whole ring).
    ///
    /// Returns [`None`] if the driver has shut down, panicked or stopped making progress.
    pub fn submit(&self, batch: SubmitBatch) -> Option<SubmitToken> {
        self.submitter.submit(batch)
    }

    pub(in crate::gpu) fn last_present(&self) -> (u64, (u32, u32)) {
        self.submitter.surface_counters.last_present()
    }

    /// Nonblocking shutdown probe. The app owns the cooperative shutdown deadline.
    pub(in crate::gpu) fn present_pending(&self) -> bool {
        self.submitter.surface_counters.in_flight_count() != 0
    }

    /// Nonblocking frame-boundary check, including frames that skip all GPU work.
    pub(in crate::gpu) fn ready(&self) -> Result<(), DriverWaitError> {
        if self
            .handle
            .as_ref()
            .is_some_and(thread::JoinHandle::is_finished)
        {
            self.submitter
                .fail("submit/present worker exited unexpectedly");
        }
        self.submitter.ready_at(Instant::now())
    }

    /// Blocks until every previously-submitted surface-carrying batch has reached
    /// [`wgpu::SurfaceTexture::present`] on the driver thread.
    ///
    /// Use this right before [`wgpu::Surface::get_current_texture`] to uphold wgpu's
    /// single-outstanding-surface-texture invariant without draining the full driver ring.
    /// Unlike [`Self::flush`] this does not block on non-surface batches or on the driver's
    /// current non-present work -- only on the specific "previous present completed" event.
    /// Both a temporary stall and a permanent failure forbid another acquire.
    pub fn wait_for_previous_present(&self) -> Result<(), DriverWaitError> {
        self.wait_for_present(DRIVER_WAIT_TIMEOUT)
    }

    /// Bound the Wayland event-loop stall independently of the acquire deadline.
    pub(in crate::gpu) fn wait_for_dispatch_present(&self) -> Result<(), DriverWaitError> {
        self.wait_for_present(Duration::from_millis(250))
    }

    fn wait_for_present(&self, timeout: Duration) -> Result<(), DriverWaitError> {
        self.ready()?;
        let generation = self.submitter.device_health.progress_generation();
        match self
            .submitter
            .surface_counters
            .wait_for_present_catchup(0, timeout)
        {
            Ok(()) => Ok(()),
            Err(PresentWaitError::Closed) => {
                self.submitter.fail("present worker disconnected");
                Err(DriverWaitError::Failed)
            }
            Err(PresentWaitError::TimedOut) => {
                Err(self.submitter.timeout(DriverWait::Present, generation))
            }
        }
    }

    /// Drains and returns any pending driver-thread error, leaving the slot empty.
    ///
    /// The main thread checks this once per tick and routes the result through the
    /// existing device-recovery path.
    pub fn take_pending_error(&self) -> Option<DriverError> {
        self.errors.take()
    }

    /// Snapshot of the (pushed, done) submit counters, suitable for a Tracy backlog plot.
    /// The gap `pushed - done` is the number of batches the driver still owes the producer.
    pub fn submit_counter_snapshot(&self) -> (u64, u64) {
        self.submitter.submit_counters.snapshot()
    }

    /// Returns `true` once the driver has returned from `Queue::submit` for `token`.
    pub fn is_submit_done(&self, token: SubmitToken) -> bool {
        self.submitter.submit_counters.is_submit_done(token)
    }

    /// Blocks the caller until the driver thread has processed every batch currently in
    /// the ring.
    ///
    /// Implemented by pushing a zero-work [`SubmitBatch`] that carries a [`SubmitWait`]
    /// oneshot and waiting for the driver to signal it. Because the ring is FIFO and
    /// processed by one thread, observing the trailing batch's signal implies every
    /// earlier batch's `Queue::submit` (and present, if any) has already run. Used by
    /// the headless readback path to establish a happens-before edge with the render
    /// work before issuing the texture-to-buffer copy on the main thread.
    /// A timeout abandons only this readback. Its accepted barrier stays in FIFO order.
    pub fn flush(&self) -> Result<(), DriverWaitError> {
        self.flush_with_timeout(DRIVER_WAIT_TIMEOUT)
    }

    fn flush_with_timeout(&self, timeout: Duration) -> Result<(), DriverWaitError> {
        self.ready()?;
        let generation = self.submitter.device_health.progress_generation();
        let deadline = Instant::now() + timeout;
        let (wait, rx) = SubmitWait::new();
        if submit_to_driver_ring(&self.submitter, SubmitBatch::flush(wait), timeout).is_none() {
            self.ready()?;
            return Err(DriverWaitError::NotReady);
        }
        match rx.recv_timeout(deadline.saturating_duration_since(Instant::now())) {
            Ok(()) => Ok(()),
            Err(mpsc::RecvTimeoutError::Timeout) => {
                Err(self.submitter.timeout(DriverWait::Flush, generation))
            }
            Err(mpsc::RecvTimeoutError::Disconnected) => {
                self.submitter.fail("driver flush disconnected");
                Err(DriverWaitError::Failed)
            }
        }
    }
}

fn submit_to_driver_ring(
    submit_queue: &DriverQueue,
    batch: SubmitBatch,
    timeout: Duration,
) -> Option<SubmitToken> {
    let has_surface = batch.surface_texture.is_some();
    let has_xr_finalize = batch.xr_finalize.is_some();
    let submit_kind = batch.submit_kind;
    let command_buffers = batch.command_buffers.len();
    let frame_seq = batch.frame_seq;
    // Do not strand an acquired surface or an open XR frame behind backpressure.
    // There is at most one of each, and they still execute in the same FIFO.
    let completing_frame = has_surface || has_xr_finalize;
    match submit_queue.ready_at(Instant::now()) {
        Err(DriverWaitError::Failed) => submit_queue.ring.close(),
        Err(DriverWaitError::NotReady) if !completing_frame => return None,
        _ => {}
    }
    let reserved = if completing_frame {
        FRAME_COMPLETION_SLOTS
    } else {
        0
    };
    let generation = submit_queue.device_health.progress_generation();
    let enqueue_start = Instant::now();
    let pushed = submit_queue
        .ring
        .push_with(Box::new(batch), timeout, reserved, || {
            if has_surface {
                submit_queue.surface_counters.note_submitted();
            }
            submit_queue.submit_counters.note_pushed()
        });
    let token = match pushed {
        Ok(token) => token,
        Err(PushError::Closed(batch)) => {
            reject_batch(submit_queue, *batch);
            return None;
        }
        Err(PushError::TimedOut(_batch)) => {
            submit_queue.timeout(DriverWait::RingSpace, generation);
            return None;
        }
    };
    if has_surface {
        crate::profiling::plot_surface_in_flight_count(
            submit_queue.surface_counters.in_flight_count(),
        );
    }
    record_driver_event(
        submit_queue,
        GpuFlightDriverStage::Enqueued,
        frame_seq,
        command_buffers,
        has_surface,
        has_xr_finalize,
        GpuFlightCallResult::Ok,
    );
    let enqueue_elapsed = enqueue_start.elapsed();
    if enqueue_elapsed >= SLOW_DRIVER_ENQUEUE_THRESHOLD
        && let Some(occurrence) = SLOW_DRIVER_ENQUEUE_LOG.should_log(4, 64)
    {
        let (pushed, done) = submit_queue.submit_counters.snapshot();
        let surface_in_flight = submit_queue.surface_counters.in_flight_count();
        logger::warn!(
            "driver submit enqueue blocked for {:.3}ms occurrence={} kind={} ring_depth={} backlog={} pushed={} done={} has_surface={} surface_in_flight={}",
            enqueue_elapsed.as_secs_f64() * 1000.0,
            occurrence,
            submit_kind.label(),
            submit_queue.ring.depth(),
            pushed.saturating_sub(done),
            pushed,
            done,
            has_surface,
            surface_in_flight,
        );
    }
    // Tracy plot of how full the driver ring is right after the push so saturation
    // (depth equal to RING_CAPACITY = the main thread blocked) and steady-state pipelining
    // (depth typically 0-1) show up alongside the other gpu metrics. Cheap: one Mutex lock,
    // once per submit. Gated on the `tracy` feature so non-tracy builds compile without the
    // `tracy_client` dependency, matching every other plot call in this crate.
    #[cfg(feature = "tracy")]
    tracy_client::plot!("driver/ring_depth", submit_queue.ring.depth() as f64);
    Some(token)
}

fn reject_batch(driver: &DriverQueue, mut batch: SubmitBatch) {
    if let Some(occurrence) = REJECTED_SUBMIT_LOG.should_log(4, 64) {
        logger::warn!(
            "GPU driver closed or unresponsive, dropping {} batch (frame={} occurrence={occurrence})",
            batch.submit_kind.label(),
            batch.frame_seq
        );
    }
    record_driver_event(
        driver,
        GpuFlightDriverStage::DroppedAfterExit,
        batch.frame_seq,
        batch.command_buffers.len(),
        batch.surface_texture.is_some(),
        batch.xr_finalize.is_some(),
        GpuFlightCallResult::failed_static("driver_thread_exited"),
    );
    if (driver.device_health.driver_failed() || driver.device_health.is_lost())
        && let Some(surface) = batch.surface_texture.take()
    {
        // Neither present nor discard can safely re-enter a wedged GPU from
        // the producer. GpuContext abandons the parent surface at shutdown.
        let _abandoned = std::mem::ManuallyDrop::new(surface);
    }
}

fn record_driver_event(
    submit_queue: &DriverQueue,
    stage: GpuFlightDriverStage,
    frame_seq: u64,
    command_buffers: usize,
    has_surface: bool,
    has_xr_finalize: bool,
    result: GpuFlightCallResult,
) {
    let (pushed, done) = submit_queue.submit_counters.snapshot();
    crash_context::set_driver_stage(stage.crash_context_stage());
    submit_queue
        .flight_recorder
        .record(GpuFlightEventKind::Driver {
            stage,
            frame_seq,
            command_buffers,
            has_surface,
            has_xr_finalize,
            ring_depth: submit_queue.ring.depth(),
            backlog: pushed.saturating_sub(done),
            result,
        });
}

impl DriverThread {
    /// Called before surface teardown so a timed-out join can still trigger abandonment.
    pub(in crate::gpu) fn shutdown(&mut self) {
        let Some(handle) = self.handle.take() else {
            return;
        };
        self.submitter.ring.close();
        let (pushed, done) = self.submit_counter_snapshot();
        logger::info!(
            "driver thread shutdown requested: backlog={} pushed={} done={} ring_depth={}",
            pushed.saturating_sub(done),
            pushed,
            done,
            self.submitter.ring.depth(),
        );
        match join_with_timeout(handle, DRIVER_SHUTDOWN_TIMEOUT) {
            Ok(()) => logger::info!("driver thread joined"),
            Err(error) => {
                logger::error!("driver thread shutdown failed: {error}");
                self.submitter
                    .fail("driver thread did not shut down cleanly");
            }
        }
    }
}

impl Drop for DriverThread {
    fn drop(&mut self) {
        self.shutdown();
    }
}

/// Native thread cleanup can still block after `JoinHandle::is_finished` becomes true.
/// Keep the join itself off the app thread. On timeout the helper owns the worker until exit.
fn join_with_timeout(handle: thread::JoinHandle<()>, timeout: Duration) -> Result<(), String> {
    let (tx, rx) = mpsc::sync_channel(1);
    thread::Builder::new()
        .name("renderer-driver-join".to_owned())
        .spawn(move || {
            let _ = tx.send(handle.join().is_ok());
        })
        .map_err(|error| format!("could not start join thread: {error}"))?;
    match rx.recv_timeout(timeout) {
        Ok(true) => Ok(()),
        Ok(false) => Err("worker panicked".to_owned()),
        Err(mpsc::RecvTimeoutError::Timeout) => Err(format!("join timed out after {timeout:?}")),
        Err(mpsc::RecvTimeoutError::Disconnected) => Err("join thread disconnected".to_owned()),
    }
}
