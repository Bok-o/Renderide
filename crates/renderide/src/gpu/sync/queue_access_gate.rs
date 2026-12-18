//! Mutex that serialises access to the Vulkan queue shared by wgpu and OpenXR.
//!
//! # wgpu-core lock ordering
//!
//! `Queue::write_texture` acquires the destination texture's `initialization_status`
//! `RwLock` (write) and then, with that guard still live, acquires `device.trackers`.
//! `Queue::submit` does the opposite: `trackers` first, then texture initialization takes
//! `initialization_status` write for every texture referenced by the baked command buffers.
//! With `write_texture` on the main thread and `submit` on the
//! [`super::driver_thread::DriverThread`], the two inner locks form an ABBA cycle -- observed as
//! a futex hang with the main thread parked in
//! `Queue::write_texture` and the driver parked in
//! `BakedCommands::initialize_texture_memory`.
//!
//! `Queue::write_buffer` (the asymmetric cousin) takes `trackers` first and
//! `initialization_status` second with no nesting, so it is not part of this cycle and is left
//! ungated.
//!
//! # OpenXR queue ownership
//!
//! OpenXR's Vulkan binding requires external synchronization for calls that may access the bound
//! `VkQueue`. Renderide binds OpenXR to the same Vulkan queue that backs [`wgpu::Queue`], so the
//! gate is also held around `xrBeginFrame`, `xrAcquireSwapchainImage`,
//! `xrReleaseSwapchainImage`, and `xrEndFrame`. Vulkan surface presentation also reaches the
//! queue via `vkQueuePresentKHR`, so [`wgpu::SurfaceTexture::present`] is serialized through the
//! same gate.
//!
//! # Scope
//!
//! The gate is held around `Queue::write_texture` call sites in the asset texture upload
//! path, decoded video texture callbacks, the driver thread's `Queue::submit`,
//! `SurfaceTexture::present`, and the narrow OpenXR calls listed above. Long waits such as `xrWaitFrame`,
//! `xrWaitSwapchainImage`, view location, and input sync stay outside the gate so
//! compositor stalls do not block unrelated GPU submissions.

use std::sync::Arc;
use std::time::Duration;

use parking_lot::Mutex;

use super::device_health::{DriverWait, GpuDeviceHealth};
use crate::gpu::driver_thread::DRIVER_WAIT_TIMEOUT;

/// Queue-gate acquisition policy for operations that can safely yield when the queue is busy.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum GpuQueueAccessMode {
    /// Wait for the shared queue gate up to the driver stall deadline.
    #[default]
    Blocking,
    /// Return immediately when another queue owner currently holds the gate.
    NonBlocking,
}

/// Shared mutex acquired before operations that may access the renderer's Vulkan queue.
///
/// Instantiated once by [`super::GpuContext`] and cloned into the
/// [`super::driver_thread::DriverThread`], the texture asset upload path, and OpenXR
/// frame submission.
#[derive(Clone, Default)]
pub struct GpuQueueAccessGate {
    inner: Arc<Mutex<()>>,
    pub(in crate::gpu) health: Arc<GpuDeviceHealth>,
}

impl GpuQueueAccessGate {
    /// Creates an uncontended gate.
    #[cfg(test)]
    pub fn new() -> Self {
        Self::default()
    }

    /// Reports a wedged queue owner through the same state as the submit/present worker.
    pub(in crate::gpu) fn with_device_health(health: Arc<GpuDeviceHealth>) -> Self {
        Self {
            inner: Arc::new(Mutex::new(())),
            health,
        }
    }

    /// Worker-side gate for submit, present and deferred OpenXR finalize.
    /// The app must use a bounded or nonblocking acquisition so it can shut down.
    pub fn lock(&self) -> parking_lot::MutexGuard<'_, ()> {
        self.inner.lock()
    }

    /// Attempts to lock the gate without waiting for the current owner.
    pub fn try_lock(&self) -> Option<parking_lot::MutexGuard<'_, ()>> {
        if self.health.driver_failed() {
            return None;
        }
        self.inner.try_lock()
    }

    /// App-side callers must be able to exit if a driver call stalls while holding the gate.
    pub(crate) fn lock_bounded(&self) -> Option<parking_lot::MutexGuard<'_, ()>> {
        self.lock_with_timeout(DRIVER_WAIT_TIMEOUT)
    }

    /// Observe a released upload gate even on frames that skip all GPU work.
    pub(in crate::gpu) fn poll_recovery(&self) {
        if !self.inner.is_locked() {
            self.health.note_gate_available();
        }
    }

    fn lock_with_timeout(&self, timeout: Duration) -> Option<parking_lot::MutexGuard<'_, ()>> {
        if self.health.driver_failed() {
            return None;
        }
        if self.health.driver_stall().is_some() {
            let guard = self.inner.try_lock()?;
            self.health.note_gate_available();
            return Some(guard);
        }
        let generation = self.health.progress_generation();
        let Some(guard) = self.inner.try_lock_for(timeout) else {
            self.health
                .note_driver_timeout(DriverWait::QueueGate, generation);
            return None;
        };
        // The worker can fail while this thread waits to take the gate.
        (!self.health.driver_failed()).then_some(guard)
    }

    /// Returns `None` if the queue is busy in non-blocking mode or the driver has failed.
    pub fn lock_for(&self, mode: GpuQueueAccessMode) -> Option<parking_lot::MutexGuard<'_, ()>> {
        match mode {
            GpuQueueAccessMode::Blocking => self.lock_bounded(),
            GpuQueueAccessMode::NonBlocking => self.try_lock(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::GpuQueueAccessGate;

    #[test]
    fn stalled_queue_owner_can_release_the_gate_and_recover() {
        let gate = GpuQueueAccessGate::new();
        let held = gate.lock();
        assert!(gate.lock_with_timeout(std::time::Duration::ZERO).is_none());
        assert!(!gate.health.driver_failed());
        assert!(gate.health.driver_stall().is_some());
        assert!(gate.clone().lock_bounded().is_none());
        drop(held);
        gate.poll_recovery();
        assert!(gate.health.driver_stall().is_none());
        assert!(gate.clone().lock_bounded().is_some());
    }

    #[test]
    fn try_lock_returns_none_when_gate_is_held() {
        let gate = GpuQueueAccessGate::new();
        let _held = gate.lock();

        assert!(gate.try_lock().is_none());
    }

    #[test]
    fn try_lock_succeeds_after_guard_drops() {
        let gate = GpuQueueAccessGate::new();
        {
            let _held = gate.lock();
        }

        assert!(gate.try_lock().is_some());
    }
}
