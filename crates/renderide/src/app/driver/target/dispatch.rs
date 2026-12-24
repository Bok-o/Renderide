//! Native Wayland may apply wl_surface buffer scale before notifying the app.

use std::time::{Duration, Instant};

use crate::gpu::GpuContext;

pub(super) struct Barrier {
    since: Instant,
    frames: u64,
    last_count: u64,
    waits: Vec<u64>,
    scale: Option<f64>,
}

impl Barrier {
    pub(super) fn for_backend(native_wayland: bool) -> Option<Self> {
        native_wayland.then(|| Self {
            since: Instant::now(),
            frames: 0,
            last_count: 0,
            waits: Vec::new(),
            scale: None,
        })
    }

    pub(super) fn scale_changed(&mut self, scale: f64, gpu: &GpuContext) {
        if let Some(previous) = self.scale.replace(scale) {
            logger::info!(
                "Wayland scale changed scale={previous} configured={:?} first_present_after_scale=superseded",
                gpu.surface_extent_px()
            );
        }
    }

    pub(super) fn finish(&mut self, gpu: &GpuContext) {
        // Only the worker takes the queue gate. A stalled driver is polled
        // by the existing frame loop until progress or terminal failure.
        if gpu.present_pending() && gpu.driver_ready().is_ok() {
            let start = Instant::now();
            let result = gpu.wait_for_dispatch_present();
            let elapsed = start.elapsed().as_micros() as u64;
            self.waits.push(elapsed);
            if let Err(error) = result {
                static WARN: std::sync::Once = std::sync::Once::new();
                WARN.call_once(|| {
                    logger::warn!(
                        "Wayland dispatch barrier incomplete: {error:?} wait_us={elapsed}"
                    );
                });
            }
        }

        if !gpu.present_pending() {
            let (count, extent) = gpu.last_present();
            if count != self.last_count {
                self.frames += count - self.last_count;
                self.last_count = count;
                if let Some(scale) = self.scale.take() {
                    logger::info!(
                        "Wayland scale changed scale={scale} configured={:?} first_present_after_scale={extent:?}",
                        gpu.surface_extent_px()
                    );
                }
            }
        }

        if self.since.elapsed() >= Duration::from_mins(1) {
            self.waits.sort_unstable();
            let waits = self.waits.len();
            let percentile = |p: usize| {
                self.waits
                    .get((waits * p).div_ceil(100).saturating_sub(1))
                    .copied()
                    .unwrap_or_default()
            };
            logger::info!(
                "Wayland dispatch barrier: frames={} waits={waits} wait_us p50={} p99={} max={}",
                self.frames,
                percentile(50),
                percentile(99),
                percentile(100)
            );
            self.waits.clear();
            self.frames = 0;
            self.since = Instant::now();
        }
    }
}

#[test]
fn only_native_wayland_synchronizes_dispatch() {
    assert!(Barrier::for_backend(true).is_some());
    assert!(Barrier::for_backend(false).is_none());
}
