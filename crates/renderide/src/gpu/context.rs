//! [`GpuContext`]: instance, surface, device, and swapchain state.
//!
//! The struct lives here together with [`GpuError`] and the small core accessors
//! (`limits`, `device`, `queue`, `gpu_queue_access_gate`, `adapter_info`). All other
//! inherent methods are split across thematic submodules:
//!
//! - [`init`] -- three constructors (windowed, headless, OpenXR-bootstrap) + assemble helpers.
//! - [`surface`] -- present mode / max latency / resize / acquire-with-recovery.
//! - [`depth_attachment`] -- main forward depth target ensure/recreate.
//! - [`headless_targets`] -- [`headless_targets::PrimaryOffscreenTargets`] state and accessors.
//! - [`submission`] -- driver-thread submit / present facade.
//! - [`profiler`] -- frame-timing + GPU profiler facade and HUD-facing readouts.
//! - [`msaa`] -- [`GpuMsaa`] sub-handle for supported / effective MSAA tier state.
//! - [`mapped_buffer_recovery`] -- mapped staging/readback buffer recovery.

use std::sync::Arc;

/// Compile-time assertion that `wgpu::Queue` is `Send + Sync`; relied on by the submission path.
const _: fn() = || {
    fn assert_send_sync<T: Send + Sync>() {}
    assert_send_sync::<wgpu::Queue>();
};

use super::limits::{GpuLimits, GpuLimitsError};
use super::submission_state::GpuSubmissionState;
use super::sync::device_health::GpuDeviceHealth;
use super::sync::mapped_buffer_health::GpuMappedBufferHealth;
use crate::gpu::flight_recorder::{GpuFlightEventKind, GpuFlightRecorder};
use mapped_buffer_recovery::MappedBufferRecoveryFrame;
use thiserror::Error;

mod depth_attachment;
mod headless_targets;
mod init;
mod mapped_buffer_recovery;
mod msaa;
mod profiler;
mod submission;
mod surface;

pub use headless_targets::PrimaryOffscreenTargets;
pub(crate) use init::WindowDisplayHandle;
pub use msaa::GpuMsaa;
pub use submission::FrameSubmitKind;

/// GPU stack for presentation and future render passes.
pub struct GpuContext {
    /// Submission, frame timing, and GPU profiling state. All main-frame `Queue::submit` and
    /// `Queue::present` calls flow through this bundle; the main tick only records
    /// command buffers and hands a [`super::driver_thread::SubmitBatch`] to the driver.
    ///
    /// Declared **first** so it drops before `queue`, `surface`, and `device`. On drop the
    /// driver closes the queue and waits a bounded time for pending work to drain.
    submission: GpuSubmissionState,
    /// Adapter metadata from construction (for diagnostics).
    adapter_info: wgpu::AdapterInfo,
    /// Supported / effective MSAA tier state ([`GpuMsaa`]).
    msaa: GpuMsaa,
    /// Effective limits and derived caps for this device (shared across backend and uploads).
    limits: Arc<GpuLimits>,
    device: Arc<wgpu::Device>,
    queue: Arc<wgpu::Queue>,
    /// Gate that serialises operations that may access the Vulkan queue shared by wgpu and
    /// OpenXR. See [`super::GpuQueueAccessGate`] for details.
    gpu_queue_access_gate: super::GpuQueueAccessGate,
    /// Per-frame recovery policy for CPU-mapped GPU staging/readback buffers.
    mapped_buffer_recovery: mapped_buffer_recovery::GpuMappedBufferRecovery,
    /// Shared fatal device-loss state set by wgpu callbacks.
    device_health: Arc<GpuDeviceHealth>,
    /// Recent GPU/XR lifecycle events retained in memory for crash-path dumps.
    flight_recorder: Arc<GpuFlightRecorder>,
    /// Last device-loss generation observed by the app frame loop.
    seen_device_lost_generation: u64,
    /// Window and original GPU handles, retained even when surface recreation fails.
    /// Only headless contexts have no window.
    window: Option<surface::WindowSurface>,
    /// Surface configuration. In headless mode this is synthesized to describe the offscreen color
    /// format and target extent so [`Self::config_format`] / [`Self::surface_extent_px`] still
    /// return useful values.
    config: wgpu::SurfaceConfiguration,
    /// Depth target matching [`Self::config`] extent; recreated after resize.
    depth_attachment: Option<(wgpu::Texture, wgpu::TextureView)>,
    depth_extent_px: (u32, u32),
    /// Primary final color/depth target (lazy). Allocated on the first call to
    /// [`Self::primary_offscreen_targets`] so the main view can render to a persistent
    /// offscreen RT before desktop presentation blits the final color to the swapchain. The
    /// texture handles are cheap clones, which lets callers build view plans without keeping
    /// a borrow on [`GpuContext`] through render-graph execution.
    primary_offscreen: Option<PrimaryOffscreenTargets>,
}

/// What a player can do when no graphics card can draw the picture.
pub(crate) const DRIVER_ADVICE: &str = if cfg!(target_os = "linux") {
    "Install the Vulkan driver of your graphics card (AMD and Intel: mesa-vulkan-drivers, on Arch \
     vulkan-radeon or vulkan-intel; NVIDIA: the NVIDIA driver), then restart the computer."
} else {
    "Install or update the driver of your graphics card, then restart the computer."
};

/// GPU initialization or resize failure.
#[derive(Debug, Error)]
pub enum GpuError {
    /// No graphics card can draw to the window.
    #[error("no graphics card with a working driver was found. {advice} Details: {0}", advice = DRIVER_ADVICE)]
    NoDriver(String),
    /// No suitable adapter was found.
    #[error("request_adapter failed: {0}")]
    Adapter(String),
    /// Device creation failed.
    #[error("request_device failed: {0}")]
    Device(String),
    /// Surface could not be created from the window.
    #[error("create_surface failed: {0}")]
    Surface(String),
    /// Surface could not be configured for presentation.
    #[error("surface configure failed: {0}")]
    SurfaceConfigure(String),
    /// Dedicated renderer-driver thread could not be spawned.
    #[error("driver thread spawn failed: {0}")]
    DriverThreadSpawn(#[source] std::io::Error),
    /// No default surface configuration for this adapter.
    #[error("surface unsupported")]
    SurfaceUnsupported,
    /// Device reports limits below Renderide minimums.
    #[error("GPU limits: {0}")]
    Limits(#[from] GpuLimitsError),
}

impl GpuContext {
    /// Centralized device limits and derived caps ([`GpuLimits`]).
    #[inline]
    pub fn limits(&self) -> &Arc<GpuLimits> {
        &self.limits
    }

    /// WGPU device for buffer/texture/pipeline creation.
    #[inline]
    pub fn device(&self) -> &Arc<wgpu::Device> {
        &self.device
    }

    /// Shared handle also passed to [`crate::runtime::RendererRuntime`] for uploads.
    #[inline]
    pub fn queue(&self) -> &Arc<wgpu::Queue> {
        &self.queue
    }

    /// Gate acquired around short operations that may access the Vulkan queue shared by wgpu and
    /// OpenXR. The driver thread, texture upload path, and OpenXR frame submission all use this
    /// handle.
    #[inline]
    pub fn gpu_queue_access_gate(&self) -> &super::GpuQueueAccessGate {
        &self.gpu_queue_access_gate
    }

    /// WGPU adapter description captured at init ([`Self::new`]).
    #[inline]
    pub fn adapter_info(&self) -> &wgpu::AdapterInfo {
        &self.adapter_info
    }

    /// MSAA tier state ([`GpuMsaa`]).
    #[inline]
    pub fn msaa(&self) -> &GpuMsaa {
        &self.msaa
    }

    /// Mutable MSAA tier state for setting requested sample counts each frame.
    #[inline]
    pub fn msaa_mut(&mut self) -> &mut GpuMsaa {
        &mut self.msaa
    }

    /// Records that mapped staging/readback buffers should be discarded before reuse.
    #[inline]
    pub(crate) fn mark_mapped_buffers_invalid(&self, reason: impl AsRef<str>) {
        self.mapped_buffer_recovery
            .mark_mapped_buffers_invalid(reason);
    }

    /// Shared mapped-buffer invalidation generation used by async GPU owners.
    #[inline]
    pub(crate) fn mapped_buffer_health(&self) -> Arc<GpuMappedBufferHealth> {
        self.mapped_buffer_recovery.health()
    }

    /// Begins mapped-buffer recovery bookkeeping for a render frame.
    #[inline]
    pub(crate) fn begin_mapped_buffer_recovery_frame(&mut self) -> MappedBufferRecoveryFrame {
        self.mapped_buffer_recovery
            .begin_mapped_buffer_recovery_frame()
    }

    /// Observes invalidations reported by wgpu while the current frame is already running.
    #[inline]
    pub(crate) fn observe_mapped_buffer_invalidation_during_frame(&mut self) -> bool {
        self.mapped_buffer_recovery
            .observe_mapped_buffer_invalidation_during_frame()
    }

    /// Whether this frame should avoid CPU-mapped staging/readback buffers.
    #[inline]
    pub(crate) fn avoid_mapped_buffers_this_frame(&self) -> bool {
        self.mapped_buffer_recovery
            .avoid_mapped_buffers_this_frame()
    }

    /// Current mapped-buffer invalidation generation.
    #[inline]
    pub(crate) fn mapped_buffer_invalidation_generation(&self) -> u64 {
        self.mapped_buffer_recovery
            .mapped_buffer_invalidation_generation()
    }

    /// Whether the active `wgpu::Device` has been reported lost.
    #[inline]
    pub(crate) fn device_lost(&self) -> bool {
        self.device_health.is_lost()
    }

    /// Poll the worker without repeating a blocking wait during a known stall.
    pub(crate) fn driver_ready(&self) -> Result<(), super::driver_thread::DriverWaitError> {
        self.gpu_queue_access_gate.poll_recovery();
        self.submission.driver_thread.ready()
    }

    /// Whether the worker exited unexpectedly or exceeded the continuous stall limit.
    pub(crate) fn driver_failed(&self) -> bool {
        self.driver_ready() == Err(super::driver_thread::DriverWaitError::Failed)
    }

    /// Abandons the configured window surface after GPU failure so wgpu does not unconfigure it.
    ///
    /// wgpu's Vulkan backend validates that every swapchain semaphore has been released when
    /// `Surface::drop` unconfigures the swapchain. If the device is already lost,
    /// `Queue::present` can fail before wgpu clears the acquired texture record, leaving
    /// the surface impossible to tear down cleanly inside wgpu. The process is exiting on this
    /// path, so leaking the surface is preferable to a secondary panic that hides the device loss.
    pub(crate) fn abandon_surface_after_gpu_failure(&mut self) {
        // Normal shutdown also closes the ring. Only a latched failure makes
        // surface teardown unsafe after the worker has joined.
        if !self.device_lost() && !self.device_health.driver_failed() {
            return;
        }
        let Some(surface) = self
            .window
            .as_mut()
            .and_then(|window| window.surface.take())
        else {
            return;
        };
        logger::warn!(
            "GPU unavailable, abandoning configured wgpu surface during shutdown to avoid Vulkan swapchain unconfigure with a possibly outstanding SurfaceTexture"
        );
        let _surface = std::mem::ManuallyDrop::new(surface);
    }

    /// Records one GPU/XR diagnostic event in the in-memory flight recorder.
    pub(crate) fn record_gpu_flight_event(&self, kind: GpuFlightEventKind) {
        self.flight_recorder.record(kind);
    }

    /// Shared in-memory GPU/XR flight recorder.
    pub(crate) fn gpu_flight_recorder(&self) -> &Arc<GpuFlightRecorder> {
        &self.flight_recorder
    }

    /// Dumps recent GPU/XR events once on a crash path.
    pub(crate) fn dump_gpu_flight_recorder_once(&self, reason: &'static str) -> bool {
        self.flight_recorder.dump_once(reason)
    }

    /// Records that the app has observed a device-loss generation.
    pub(crate) fn record_device_loss_observed(&self, generation: u64) {
        self.record_gpu_flight_event(GpuFlightEventKind::DeviceLossObserved {
            generation,
            adapter_name: self.adapter_info.name.clone(),
            backend: self.adapter_info.backend,
        });
    }

    /// Returns a newly observed device-loss generation once.
    pub(crate) fn take_device_lost(&mut self) -> Option<u64> {
        let generation = self.device_health.lost_generation();
        if generation == 0 || generation == self.seen_device_lost_generation {
            return None;
        }
        self.seen_device_lost_generation = generation;
        Some(generation)
    }
}

impl Drop for GpuContext {
    fn drop(&mut self) {
        self.submission.driver_thread.shutdown();
        self.abandon_surface_after_gpu_failure();
    }
}
