//! Driver thread loop: drains [`super::ring::BoundedRing`] and runs one GPU frame per message.
//!
//! The loop is the only place in the renderer that calls [`wgpu::Queue::submit`] or
//! [`wgpu::Queue::present`] for the main render-graph path. Errors are captured
//! into [`super::DriverErrorState`] and surfaced to the main thread at the next
//! [`super::DriverThread::take_pending_error`] call.

use std::sync::Arc;

use super::error::{DriverError, DriverErrorKind, DriverErrorState};
use super::submit_batch::SubmitBatch;
use super::xr_finalize::run_xr_finalize;
use super::{DriverQueue, DriverSubmitter};
use crate::crash_context;
use crate::gpu::GpuQueueAccessGate;
use crate::gpu::flight_recorder::{GpuFlightCallResult, GpuFlightDriverStage, GpuFlightEventKind};
use crate::gpu::frame_cpu_gpu_timing::{
    FrameTimingTrack, make_gpu_done_callback, record_frame_bracket_gpu_ms, record_real_submit,
};

/// Closes every wait path, including when submit, XR finalize or present unwinds.
struct ConsumerLivenessGuard<'a> {
    driver: &'a DriverQueue,
    errors: &'a DriverErrorState,
    frame_seq: u64,
}

/// Shared handles used while processing one driver-thread batch.
#[derive(Clone, Copy)]
struct DriverLoopContext<'a> {
    /// Queue that receives command-buffer submits.
    queue: &'a wgpu::Queue,
    /// Gate used to serialize queue access with OpenXR and uploads.
    gpu_queue_access_gate: &'a GpuQueueAccessGate,
    /// Counters, stall monitor, and in-memory crash diagnostics shared with producers.
    driver: &'a DriverQueue,
}

/// Copyable summary of the batch being processed.
#[derive(Clone, Copy)]
struct DriverBatchSummary {
    /// Driver ring depth after the batch was popped.
    ring_depth: usize,
    /// Frame sequence assigned by frame timing, or zero when untracked.
    frame_seq: u64,
    /// Command buffers in the batch.
    command_buffers: usize,
    /// Whether this batch carries a surface texture.
    has_surface: bool,
    /// Whether this batch carries OpenXR finalize work.
    has_xr_finalize: bool,
}

impl Drop for ConsumerLivenessGuard<'_> {
    fn drop(&mut self) {
        if std::thread::panicking() {
            self.errors.record(DriverError {
                frame_seq: self.frame_seq,
                kind: DriverErrorKind::WorkerPanicked,
            });
            self.driver.fail("submit/present worker panicked");
        } else if !self.driver.ring.is_closed() {
            self.driver
                .fail("submit/present worker exited unexpectedly");
        }
        self.driver.surface_counters.close();
        self.driver.ring.mark_consumer_dead();
    }
}

/// Thread entry point spawned from [`super::DriverThread::new`].
///
/// Registers itself as `"renderer-driver"` in the active profiler so Tracy groups its
/// spans on a single thread row. Exits once the closed ring has drained.
pub(super) fn driver_loop(
    driver: DriverSubmitter,
    queue: Arc<wgpu::Queue>,
    gpu_queue_access_gate: GpuQueueAccessGate,
    errors: Arc<DriverErrorState>,
) {
    let mut liveness = ConsumerLivenessGuard {
        driver: &driver,
        errors: &errors,
        frame_seq: 0,
    };
    profiling::register_thread!("renderer-driver");
    logger::info!("driver thread started");

    // A normal close drains accepted work. After a terminal stall, do not start
    // another GPU operation if the blocked call eventually returns.
    while !driver.device_health.driver_failed() {
        let message = {
            profiling::scope!("driver::wait_for_batch");
            driver.ring.pop()
        };
        let Some(batch) = message else {
            break;
        };
        liveness.frame_seq = batch.frame_seq;
        let ring_depth = driver.ring.depth();
        let ctx = DriverLoopContext {
            queue: queue.as_ref(),
            gpu_queue_access_gate: &gpu_queue_access_gate,
            driver: &driver,
        };
        process_batch(ctx, ring_depth, *batch);
    }
    let (pushed, done) = driver.submit_counters.snapshot();
    logger::info!(
        "driver thread exiting: backlog={} pushed={} done={}",
        pushed.saturating_sub(done),
        pushed,
        done,
    );
}

/// Handles one batch end-to-end: submit, install frame-timing callback, present, signal
/// the oneshot. Each step is instrumented for Tracy.
fn process_batch(ctx: DriverLoopContext<'_>, ring_depth: usize, batch: SubmitBatch) {
    profiling::scope!("driver::frame");
    let SubmitBatch {
        submit_kind: _submit_kind,
        command_buffers,
        retained_resources: _retained_resources,
        surface_texture,
        on_submitted_work_done,
        frame_timing,
        frame_bracket_readback,
        wait,
        xr_finalize,
        frame_seq,
    } = batch;
    let summary = DriverBatchSummary {
        ring_depth,
        frame_seq,
        command_buffers: command_buffers.len(),
        has_surface: surface_texture.is_some(),
        has_xr_finalize: xr_finalize.is_some(),
    };

    submit_commands(ctx, summary, command_buffers);

    if let Some(track) = frame_timing {
        // Capture the post-submit instant on this thread for the `submit_latency_ms`
        // diagnostic. The HUD's CPU column is published synchronously from the runtime tick
        // epilogue via `record_main_thread_cpu_end` and does not depend on this instant.
        let real_submit_at = record_real_submit(&track);
        register_gpu_completion(ctx.queue, track, real_submit_at, frame_bracket_readback);
    }

    for cb in on_submitted_work_done {
        ctx.queue.on_submitted_work_done(cb);
    }

    finalize_xr_if_present(ctx, summary, xr_finalize);
    present_surface_if_present(ctx, summary, surface_texture);

    if let Some(wait) = wait {
        wait.signal();
        ctx.driver.device_health.note_driver_progress();
    }
}

/// Submits command buffers through wgpu while holding the queue gate.
fn submit_commands(
    ctx: DriverLoopContext<'_>,
    summary: DriverBatchSummary,
    command_buffers: Vec<wgpu::CommandBuffer>,
) {
    record_driver_event(
        ctx,
        summary,
        GpuFlightDriverStage::SubmitStart,
        GpuFlightCallResult::Ok,
    );
    {
        profiling::scope!("driver::submit");
        // Serialise against texture uploads and OpenXR queue-access calls via the shared gate.
        let _gate = {
            profiling::scope!("driver::submit::queue_gate_lock");
            ctx.gpu_queue_access_gate.lock()
        };
        {
            profiling::scope!("driver::submit::queue_submit");
            ctx.queue.submit(command_buffers)
        }
    };
    // Bumped immediately after the submit returns and the gate is dropped so the backlog
    // plot reflects "in-flight on driver" without waiting on `present` or `xr_finalize`.
    ctx.driver.note_submit_done();
    record_driver_event(
        ctx,
        summary,
        GpuFlightDriverStage::SubmitDone,
        GpuFlightCallResult::Ok,
    );
}

/// Runs deferred OpenXR finalize work when the batch carries it.
fn finalize_xr_if_present(
    ctx: DriverLoopContext<'_>,
    summary: DriverBatchSummary,
    xr_finalize: Option<super::XrFinalizeWork>,
) {
    let Some(finalize) = xr_finalize else {
        return;
    };
    // Deferred OpenXR `xrReleaseSwapchainImage` + `xrEndFrame` for the VR HMD path.
    // Running it here keeps the main thread out of `flush_driver` so frame N+1's CPU
    // work overlaps with frame N's compositor handoff. The next tick's `wait_frame`
    // gates on the matching finalize signal before issuing `xrBeginFrame`.
    record_driver_event(
        ctx,
        summary,
        GpuFlightDriverStage::XrFinalizeStart,
        GpuFlightCallResult::Ok,
    );
    let result = run_xr_finalize(
        ctx.gpu_queue_access_gate,
        finalize,
        Arc::clone(&ctx.driver.flight_recorder),
    );
    ctx.driver.device_health.note_driver_progress();
    let (failed, flight_result) = match result {
        Ok(()) => (false, GpuFlightCallResult::Ok),
        Err(err) => (true, GpuFlightCallResult::failed_debug(err)),
    };
    record_driver_event(
        ctx,
        summary,
        GpuFlightDriverStage::XrFinalizeDone,
        flight_result,
    );
    if failed {
        ctx.driver.flight_recorder.dump_once("xr-finalize-failed");
    }
}

/// Presents a surface texture when the batch carries one.
fn present_surface_if_present(
    ctx: DriverLoopContext<'_>,
    summary: DriverBatchSummary,
    surface_texture: Option<wgpu::SurfaceTexture>,
) {
    let Some(tex) = surface_texture else {
        return;
    };
    {
        profiling::scope!("driver::present");
        record_driver_event(
            ctx,
            summary,
            GpuFlightDriverStage::PresentStart,
            GpuFlightCallResult::Ok,
        );
        {
            profiling::scope!("driver::present::queue_gate_lock");
            let _gate = ctx.gpu_queue_access_gate.lock();
            {
                profiling::scope!("driver::present::surface_present");
                // `Queue::present` is infallible in the current wgpu API; if that
                // changes, route the error into `errors` with `DriverErrorKind::Present`.
                #[cfg(target_os = "linux")]
                let start = std::time::Instant::now();
                if cfg!(target_os = "linux") {
                    ctx.driver
                        .surface_counters
                        .record_linux_extent(tex.texture.width(), tex.texture.height());
                }
                ctx.queue.present(tex);
                #[cfg(target_os = "linux")]
                {
                    let wait = start.elapsed();
                    static FIRST: std::sync::Once = std::sync::Once::new();
                    FIRST.call_once(|| logger::info!("First wgpu 30 Queue::present completed in {wait:?} (surface color space Auto)"));
                    if wait >= std::time::Duration::from_millis(100) {
                        static SLOW: std::sync::Once = std::sync::Once::new();
                        SLOW.call_once(|| logger::warn!("Slow surface present: {wait:?}"));
                    }
                }
            }
        }
    };
    // Signal to the main thread that the previous surface texture is no longer
    // outstanding so its next `get_current_texture` call can proceed without a
    // full ring flush.
    ctx.driver.note_presented();
    crate::profiling::plot_surface_in_flight_count(ctx.driver.surface_counters.in_flight_count());
    record_driver_event(
        ctx,
        summary,
        GpuFlightDriverStage::PresentDone,
        GpuFlightCallResult::Ok,
    );
}

/// Records a driver event using the current submit backlog snapshot.
fn record_driver_event(
    ctx: DriverLoopContext<'_>,
    summary: DriverBatchSummary,
    stage: GpuFlightDriverStage,
    result: GpuFlightCallResult,
) {
    let (pushed, done) = ctx.driver.submit_counters.snapshot();
    crash_context::set_driver_stage(stage.crash_context_stage());
    ctx.driver
        .flight_recorder
        .record(GpuFlightEventKind::Driver {
            stage,
            frame_seq: summary.frame_seq,
            command_buffers: summary.command_buffers,
            has_surface: summary.has_surface,
            has_xr_finalize: summary.has_xr_finalize,
            ring_depth: summary.ring_depth,
            backlog: pushed.saturating_sub(done),
            result,
        });
}

/// Picks the GPU-completion path for a tracked submit.
///
/// When `bracket_readback` is `Some`, schedules a `map_async` on the timestamp readback buffer
/// and publishes the resulting `gpu_frame_ms` (real GPU time) into the timing accumulator.
/// Otherwise registers a `Queue::on_submitted_work_done` callback that completes the CPU/GPU
/// pairing without publishing GPU busy time.
fn register_gpu_completion(
    queue: &wgpu::Queue,
    track: FrameTimingTrack,
    real_submit_at: std::time::Instant,
    bracket_readback: Option<crate::gpu::frame_bracket::FrameBracketReadback>,
) {
    if let Some(readback) = bracket_readback {
        let handle = track.handle;
        let generation = track.generation;
        let seq = track.seq;
        readback.schedule_readback(move |gpu_ms| {
            if let Some(ms) = gpu_ms {
                record_frame_bracket_gpu_ms(&handle, generation, seq, ms);
            }
        });
        return;
    }
    let gpu_done =
        make_gpu_done_callback(track.handle, track.generation, track.seq, real_submit_at);
    queue.on_submitted_work_done(Box::new(gpu_done));
}

#[cfg(test)]
mod tests {
    use std::sync::mpsc::{self, RecvTimeoutError};
    use std::time::Duration;

    use super::*;
    use crate::gpu::driver_thread::SubmitWait;
    use crate::gpu::driver_thread::surface_counters::PresentWaitError;
    use crate::gpu::flight_recorder::GpuFlightRecorder;
    use crate::gpu::sync::device_health::GpuDeviceHealth;

    #[test]
    fn unexpected_worker_exit_fails_immediately_even_during_a_short_stall() {
        let driver = DriverQueue::new(Default::default(), Default::default());
        let errors = DriverErrorState::default();
        let generation = driver.device_health.progress_generation();
        driver.timeout(crate::gpu::driver_thread::DriverWait::Present, generation);
        assert!(!driver.device_health.driver_failed());
        drop(ConsumerLivenessGuard {
            driver: &driver,
            errors: &errors,
            frame_seq: 11,
        });
        assert!(driver.device_health.driver_failed());
        assert!(driver.ring.is_closed());
        assert_eq!(
            driver
                .surface_counters
                .wait_for_present_catchup(0, Duration::ZERO),
            Err(PresentWaitError::Closed)
        );
        let (wait, _rx) = SubmitWait::new();
        assert!(driver.submit(SubmitBatch::flush(wait)).is_none());
    }

    #[test]
    fn worker_panic_closes_all_waiters_and_rejects_background_submits() {
        let driver = Arc::new(DriverQueue::new(
            Arc::new(GpuDeviceHealth::new()),
            Arc::new(GpuFlightRecorder::new()),
        ));
        let errors = DriverErrorState::default();
        let background = driver.clone();
        driver.surface_counters.note_submitted();
        let (flush, rx) = SubmitWait::new();
        assert!(driver.submit(SubmitBatch::flush(flush)).is_some());
        let (started, waiting) = mpsc::channel();
        std::thread::scope(|scope| {
            let waiters = [0, 1].map(|_| {
                scope.spawn(|| {
                    started.send(()).unwrap();
                    driver
                        .surface_counters
                        .wait_for_present_catchup(0, Duration::from_secs(2))
                })
            });
            for _ in &waiters {
                waiting.recv_timeout(Duration::from_secs(2)).unwrap();
            }
            let worker = scope.spawn(|| {
                let _guard = ConsumerLivenessGuard {
                    driver: &driver,
                    errors: &errors,
                    frame_seq: 42,
                };
                panic!("simulated panic during present");
            });
            assert!(worker.join().is_err());
            for waiter in waiters {
                assert_eq!(waiter.join().unwrap(), Err(PresentWaitError::Closed));
            }
        });
        assert!(driver.device_health.driver_failed());
        assert_eq!(errors.take().unwrap().frame_seq, 42);
        assert_eq!(driver.surface_counters.in_flight_count(), 1);
        assert_eq!(
            rx.recv_timeout(Duration::ZERO),
            Err(RecvTimeoutError::Disconnected)
        );
        let (flush, _rx) = SubmitWait::new();
        assert!(background.submit(SubmitBatch::flush(flush)).is_none());
        assert_eq!(driver.ring.depth(), 0);
        // A rejection cannot advance the completed token of an earlier, unprocessed batch.
        assert_eq!(driver.submit_counters.snapshot(), (1, 0));
    }
}
