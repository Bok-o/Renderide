//! Headless offscreen driver loop.

use std::sync::atomic::Ordering;
use std::task::Poll;
use std::time::{Duration, Instant};

use crate::crash_context::{self, RenderMode, TargetMode, TickPhase};
use crate::diagnostics::Heartbeat;
use crate::gpu::GpuContext;
use crate::ipc::HeadlessParams;
use crate::log_throttle::LogThrottle;
use crate::run_error::RunError;
use crate::runtime::{RendererRuntime, TickOutcome};
use crate::shared::InputState;

use super::super::bootstrap::{
    ExternalShutdownCoordinator, GpuStartupConfig, wait_for_renderer_init_data,
};
use super::super::exit::{ExitReason, RunExit};
use super::readback::{HeadlessReadbackError, PendingPng};
use super::schedule::{CaptureDecision, HeadlessSchedule, HeadlessTickKind};

/// Sleep granularity inside the headless tick loop.
const HEADLESS_TICK_SLEEP: Duration = Duration::from_millis(5);
/// Maximum time headless mode waits for cooperative resource shutdown.
const HEADLESS_GRACEFUL_SHUTDOWN_TIMEOUT: Duration = Duration::from_secs(2);
static HEADLESS_READBACK_FAILURE_LOG: LogThrottle = LogThrottle::new();

/// Runs the renderer in headless offscreen mode until shutdown or fatal IPC.
pub(crate) fn run_headless(
    runtime: &mut RendererRuntime,
    params: HeadlessParams,
    external_shutdown: Option<ExternalShutdownCoordinator>,
    gpu_config: GpuStartupConfig,
    main_heartbeat: Option<&Heartbeat>,
) -> Result<RunExit, RunError> {
    let startup_pause = main_heartbeat.map(Heartbeat::pause);
    let mut driver = HeadlessDriver::new(runtime, params, external_shutdown, gpu_config)?;
    drop(startup_pause);
    let exit = driver.run(main_heartbeat);
    let _shutdown_pause = main_heartbeat.map(Heartbeat::pause);
    if exit == RunExit::Clean {
        driver.drain_graceful_shutdown();
    }
    drop(driver);
    Ok(exit)
}

struct HeadlessDriver<'a> {
    runtime: &'a mut RendererRuntime,
    params: HeadlessParams,
    external_shutdown: Option<ExternalShutdownCoordinator>,
    gpu: GpuContext,
    schedule: HeadlessSchedule,
    readback: Option<PendingPng>,
    frames_written: u64,
}

/// Even a long render interval still runs lockstep ticks that report progress.
fn begin_headless_tick(
    schedule: &HeadlessSchedule,
    now: Instant,
    readback_pending: bool,
    builds_completed: bool,
    main_heartbeat: Option<&Heartbeat>,
) -> HeadlessTickKind {
    if let Some(heartbeat) = main_heartbeat {
        heartbeat.pet();
    }
    if readback_pending {
        HeadlessTickKind::LockstepOnly
    } else {
        schedule.tick_kind(now, builds_completed)
    }
}

impl<'a> HeadlessDriver<'a> {
    fn new(
        runtime: &'a mut RendererRuntime,
        params: HeadlessParams,
        external_shutdown: Option<ExternalShutdownCoordinator>,
        gpu_config: GpuStartupConfig,
    ) -> Result<Self, RunError> {
        logger::info!(
            "Headless mode: output={} size={}x{} interval_ms={}",
            params.output_path.display(),
            params.width,
            params.height,
            params.interval_ms,
        );
        crash_context::set_target_mode(TargetMode::Headless);
        crash_context::set_render_mode(RenderMode::Headless);

        let gpu = pollster::block_on(GpuContext::new_headless(
            params.width,
            params.height,
            gpu_config.max_frame_latency,
            gpu_config.gpu_validation_layers,
            gpu_config.power_preference,
            gpu_config.graphics_api,
        ))
        .map_err(RunError::gpu)?;
        runtime.attach_gpu(&gpu);
        // The host starts its asset-ack clock as soon as we reply to init. Headless
        // setup needs no host window data, so finish cold GPU setup before that reply.
        if runtime.is_ipc_connected() {
            wait_for_renderer_init_data(runtime)?;
        }
        let schedule = HeadlessSchedule::new(params.interval_ms, Instant::now());

        Ok(Self {
            runtime,
            params,
            external_shutdown,
            gpu,
            schedule,
            readback: None,
            frames_written: 0,
        })
    }

    fn run(&mut self, main_heartbeat: Option<&Heartbeat>) -> RunExit {
        loop {
            if self.gpu.driver_failed() {
                logger::error!("Headless: GPU driver failed, shutting down renderer");
                self.gpu
                    .dump_gpu_flight_recorder_once("driver-thread-error");
                let _shutdown_pause = main_heartbeat.map(Heartbeat::pause);
                self.drain_graceful_shutdown();
                return ExitReason::GpuDriverFailed.run_exit();
            }
            if self.external_shutdown_requested() {
                logger::info!("Headless: external shutdown requested, exiting");
                return RunExit::Clean;
            }

            let now = Instant::now();
            let tick_kind = begin_headless_tick(
                &self.schedule,
                now,
                self.readback.is_some(),
                self.runtime.has_pipeline_build_completions(),
                main_heartbeat,
            );
            crash_context::set_tick_phase(TickPhase::Headless);
            self.runtime.tick_frame_wall_clock_begin(now);
            let outcome = self.run_tick(tick_kind);
            let render_skipped = outcome.render_skipped;
            if let Some(exit) = self.handle_tick_outcome(outcome) {
                return exit;
            }
            // PNG encoding, filesystem writes and the cadence sleep can block.
            let _pause = main_heartbeat.map(Heartbeat::pause);
            self.after_tick(tick_kind, render_skipped);
        }
    }

    fn external_shutdown_requested(&self) -> bool {
        self.external_shutdown
            .as_ref()
            .is_some_and(|coord| coord.requested.load(Ordering::Relaxed))
    }

    fn run_tick(&mut self, kind: HeadlessTickKind) -> TickOutcome {
        if self.gpu.driver_ready().is_err() {
            // Continue servicing host shutdown while the worker finishes the previous
            // frame. Even a lockstep-only tick would otherwise start GPU uploads.
            self.runtime.poll_ipc();
            return TickOutcome {
                shutdown_requested: self.runtime.shutdown_requested(),
                fatal_error: self.runtime.fatal_error(),
                render_skipped: true,
                ..Default::default()
            };
        }
        match kind {
            HeadlessTickKind::FullFrame => {
                profiling::scope!("headless::full_frame");
                self.runtime
                    .tick_one_frame(&mut self.gpu, InputState::default())
            }
            HeadlessTickKind::LockstepOnly => {
                profiling::scope!("headless::lockstep_tick");
                self.runtime
                    .tick_one_frame_lockstep_only(Some(&mut self.gpu), InputState::default())
            }
        }
    }

    fn handle_tick_outcome(&self, outcome: TickOutcome) -> Option<RunExit> {
        if outcome.shutdown_requested {
            logger::info!("Headless: host shutdown requested, exiting");
            self.runtime
                .log_compact_renderer_summary("headless-host-shutdown");
            return Some(RunExit::Clean);
        }
        if outcome.fatal_error {
            logger::error!("Headless: fatal IPC error, exiting");
            self.runtime
                .log_compact_renderer_summary("headless-fatal-ipc");
            crate::profiling::flush_resource_churn_plots();
            crate::profiling::emit_frame_mark();
            return Some(RunExit::Code(4));
        }
        if let Some(err) = outcome.graph_error {
            let kind = crate::render_graph::graph_error_kind(&err);
            crash_context::set_last_graph_error(kind);
            logger::warn!("Headless: render graph error this tick: {err:?}");
        }
        None
    }

    fn drain_graceful_shutdown(&mut self) {
        profiling::scope!("headless::graceful_shutdown");
        self.runtime.begin_graceful_shutdown();

        let deadline = Instant::now() + HEADLESS_GRACEFUL_SHUTDOWN_TIMEOUT;
        while !self.runtime.graceful_shutdown_complete() {
            if Instant::now() >= deadline {
                logger::warn!(
                    "Headless graceful shutdown timed out after {}ms; exiting",
                    HEADLESS_GRACEFUL_SHUTDOWN_TIMEOUT.as_millis()
                );
                break;
            }
            std::thread::sleep(HEADLESS_TICK_SLEEP);
        }
    }

    fn after_tick(&mut self, kind: HeadlessTickKind, render_skipped: bool) {
        if kind == HeadlessTickKind::FullFrame && !render_skipped && self.gpu.driver_ready().is_ok()
        {
            self.capture_rendered_frame();
        }
        if let Some(readback) = &self.readback
            && let Poll::Ready(result) =
                readback.poll_and_write(self.gpu.device(), &self.params.output_path)
        {
            self.readback = None;
            self.finish_capture(result);
        }
        self.runtime
            .tick_frame_render_time_end(self.gpu.last_completed_gpu_render_time_seconds());
        crate::profiling::flush_resource_churn_plots();
        crate::profiling::emit_frame_mark();
        std::thread::sleep(HEADLESS_TICK_SLEEP);
    }

    fn capture_rendered_frame(&mut self) {
        let pending = self.runtime.take_pending_draw_pipelines();
        match self
            .schedule
            .finish_render(Instant::now(), !pending.is_empty())
        {
            CaptureDecision::Defer => return,
            CaptureDecision::TimedOut => {
                logger::warn!(
                    "Headless capture deadline reached, writing frame with pending material pipelines: {pending:?}"
                );
            }
            CaptureDecision::Ready => {}
        }
        match PendingPng::start(&self.gpu) {
            Ok(readback) => self.readback = Some(readback),
            Err(error) => self.finish_capture(Err(error)),
        }
    }

    fn finish_capture(&mut self, result: Result<(), HeadlessReadbackError>) {
        self.runtime.note_frame_render_attempted();
        match result {
            Ok(()) => {
                self.frames_written = self.frames_written.saturating_add(1);
                logger::trace!("Headless wrote PNG #{}", self.frames_written);
            }
            Err(e) => {
                if let Some(occurrence) = HEADLESS_READBACK_FAILURE_LOG.should_log(8, 64) {
                    logger::warn!("Headless PNG write failed: {e} occurrence={occurrence}");
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn full_and_lockstep_only_ticks_both_refresh_the_main_heartbeat() {
        let now = Instant::now();
        let mut schedule = HeadlessSchedule::new(60_000, now);
        for expected in [HeadlessTickKind::FullFrame, HeadlessTickKind::LockstepOnly] {
            Heartbeat::assert_petted_during(|heartbeat| {
                assert_eq!(
                    begin_headless_tick(&schedule, now, false, false, Some(heartbeat)),
                    expected
                );
            });
            assert_eq!(
                begin_headless_tick(&schedule, now, false, false, None),
                expected
            );
            schedule.finish_render(now, false);
        }
    }

    #[test]
    fn a_slow_readback_keeps_servicing_ticks_without_submitting_another_copy() {
        let now = Instant::now();
        let schedule = HeadlessSchedule::new(1, now);
        Heartbeat::assert_petted_during(|heartbeat| {
            assert_eq!(
                begin_headless_tick(&schedule, now, true, true, Some(heartbeat)),
                HeadlessTickKind::LockstepOnly
            );
        });
        assert_eq!(
            begin_headless_tick(&schedule, now, false, false, None),
            HeadlessTickKind::FullFrame
        );
    }
}
