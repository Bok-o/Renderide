//! Payload types flowing over the driver-thread ring.
//!
//! [`SubmitBatch`] carries the outputs of one frame's encoding phase: the finished
//! [`wgpu::CommandBuffer`]s, the optional swapchain [`wgpu::SurfaceTexture`] to present,
//! a completion-notification callback, and an optional [`SubmitWait`] oneshot for callers
//! (e.g. headless capture) that must block until the batch is processed.

use std::sync::mpsc::{Receiver, SyncSender, sync_channel};

use super::xr_finalize::XrFinalizeWork;
use crate::gpu::GpuRetainedResources;
use crate::gpu::frame_bracket::FrameBracketReadback;
use crate::gpu::frame_cpu_gpu_timing::FrameTimingTrack;

/// Coarse purpose of a submit batch as seen by the driver thread.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum DriverSubmitKind {
    /// Main render-graph work for the user-visible frame.
    PrimaryRender,
    /// Primary clear-only fallback when no normal render graph work is submitted.
    PrimaryClear,
    /// Offscreen, upload, probe, or cache work outside the primary visible frame timing.
    BackgroundGpuWork,
    /// Mirror, compositor handoff, or other presentation work after the primary render.
    Presentation,
    /// OpenXR finalize-only work associated with compositor frame handoff.
    XrFinalize,
    /// Zero-work synchronization batch used by callers that need to flush the driver ring.
    Flush,
}

impl DriverSubmitKind {
    /// Stable log label for slow enqueue and driver diagnostics.
    pub const fn label(self) -> &'static str {
        match self {
            Self::PrimaryRender => "primary_render",
            Self::PrimaryClear => "primary_clear",
            Self::BackgroundGpuWork => "background_gpu_work",
            Self::Presentation => "presentation",
            Self::XrFinalize => "xr_finalize",
            Self::Flush => "flush",
        }
    }
}

/// One frame's worth of GPU work queued for the driver thread.
///
/// Built by the main thread after all command encoders for the frame have been finished.
/// Ownership is moved into the ring; the main thread continues executing while the driver
/// thread processes the batch.
pub struct SubmitBatch {
    /// Coarse purpose of this batch for diagnostics and profiler interpretation.
    pub submit_kind: DriverSubmitKind,
    /// Ordered list of command buffers. Submitted in one `Queue::submit` call.
    pub command_buffers: Vec<wgpu::CommandBuffer>,
    /// GPU handles referenced by `command_buffers` that must stay alive until driver submit.
    pub retained_resources: GpuRetainedResources,
    /// Swapchain texture to present after submit. `None` when the frame targets an
    /// offscreen render target (e.g. headless rendering to a persistent offscreen image).
    pub surface_texture: Option<wgpu::SurfaceTexture>,
    /// Installed via repeated [`wgpu::Queue::on_submitted_work_done`] calls after submit.
    /// Callbacks fire on whichever thread next drains the device via [`wgpu::Device::poll`].
    ///
    /// Hi-Z staging-buffer `map_async` and other auxiliary completion work ride this channel
    /// so the main thread can react to submit completion without a full driver-ring flush.
    /// Frame-timing's GPU completion callback is **not** routed through here; it is registered
    /// on the driver thread immediately after submit using [`Self::frame_timing`] so its
    /// baseline instant is taken on the same thread as `Queue::submit`.
    pub on_submitted_work_done: Vec<Box<dyn FnOnce() + Send + 'static>>,
    /// Frame-timing track for this batch; the driver thread captures the post-submit instant
    /// and registers a [`wgpu::Queue::on_submitted_work_done`] callback against it.
    ///
    /// `None` for non-tracked submits (e.g. probe-bake one-shots that should not contribute to
    /// the per-frame HUD readouts).
    pub frame_timing: Option<FrameTimingTrack>,
    /// Real-GPU-timestamp readback for this batch. When `Some`, the driver thread schedules
    /// `map_async` on the readback buffer immediately after submit; the resulting
    /// `gpu_frame_ms` value is published into the same [`FrameTimingTrack`] handle as the
    /// callback completion path. `None` on adapters that lack the required timestamp features
    /// and on non-tracked submits.
    pub frame_bracket_readback: Option<FrameBracketReadback>,
    /// Optional oneshot fired after submit + present complete on the driver thread.
    ///
    /// Use this when the main thread must block until the frame is known to be on the
    /// wire -- e.g. headless tests that read back the presented image synchronously.
    pub wait: Option<SubmitWait>,
    /// Optional OpenXR finalize work to run on the driver thread immediately after this
    /// batch's `Queue::submit` returns. When attached the driver releases the swapchain
    /// image and calls `xrEndFrame` under the queue access gate, then signals the
    /// finalize oneshot so the next tick's `wait_frame` can proceed. Used by the VR HMD
    /// path to keep the main thread out of `xrReleaseSwapchainImage`/`xrEndFrame`.
    pub xr_finalize: Option<XrFinalizeWork>,
    /// Monotonic frame counter, surfaced in [`super::DriverError`] and Tracy zone labels.
    pub frame_seq: u64,
}

impl SubmitBatch {
    /// A FIFO barrier carrying only its completion signal.
    pub(super) fn flush(wait: SubmitWait) -> Self {
        Self {
            wait: Some(wait),
            ..Self::empty(DriverSubmitKind::Flush)
        }
    }

    /// Complete an already-acquired frame even if render graph execution returned early.
    pub(crate) fn present_only(surface: wgpu::SurfaceTexture) -> Self {
        Self {
            surface_texture: Some(surface),
            ..Self::empty(DriverSubmitKind::Presentation)
        }
    }

    fn empty(submit_kind: DriverSubmitKind) -> Self {
        Self {
            submit_kind,
            command_buffers: Vec::new(),
            retained_resources: GpuRetainedResources::new(),
            surface_texture: None,
            on_submitted_work_done: Vec::new(),
            frame_timing: None,
            frame_bracket_readback: None,
            wait: None,
            xr_finalize: None,
            frame_seq: 0,
        }
    }
}

/// Oneshot used by the driver thread to signal a specific batch has been processed.
///
/// Pair with [`SubmitWait::new`], which returns both the sender (moved into a
/// [`SubmitBatch`]) and a receiver the caller holds to wait on.
pub struct SubmitWait {
    sender: SyncSender<()>,
}

impl SubmitWait {
    /// Creates a new oneshot pair. The returned [`SubmitWait`] goes into a [`SubmitBatch`];
    /// the [`Receiver`] is held by the caller to block on batch completion.
    pub fn new() -> (Self, Receiver<()>) {
        let (tx, rx) = sync_channel::<()>(1);
        (Self { sender: tx }, rx)
    }

    /// Fires the oneshot. Errors are swallowed: the receiver is allowed to drop before the
    /// driver runs (e.g. when the caller timed out), in which case there is nothing to do.
    pub(super) fn signal(self) {
        let _ = self.sender.send(());
    }
}
