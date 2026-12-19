//! Host-requested offscreen rendering with CPU readback.
//!
//! - [`camera`] -- host camera capture queue, offscreen render, GPU readback, IPC writeback.
//! - [`reflection_probe`] -- host reflection-probe cubemap bake tasks, IBL convolution, readback.
//! - [`readback`] -- GPU buffer-mapping plumbing shared by both task drains.

pub(in crate::runtime) mod camera;
pub(in crate::runtime) mod cube_capture;
pub(in crate::runtime) mod readback;
pub(in crate::runtime) mod reflection_probe;
pub(in crate::runtime) mod submit_completion;

/// Maximum shared-memory result window for one camera or probe task.
const MAX_CAPTURE_RESULT_BYTES: i32 = 256 * 1024 * 1024;

/// Per-camera limit, also shared across in-flight runtime probe captures.
const MAX_CAPTURE_BYTES: u64 = 1024 * 1024 * 1024;

/// Host probe bakes run serially. wgpu 29 reports allocator usage but does not
/// expose adapter memory capacity, so use the 2 GiB fallback for each bake.
const MAX_PROBE_BAKE_BYTES: u64 = 2 * 1024 * 1024 * 1024;

/// Budget for the larger depth/stencil storage layout, including padding. Combined
/// depth/stencil formats have no portable `block_copy_size(None)`.
const DEPTH_STENCIL_BYTES_PER_TEXEL: u64 = 8;

#[derive(Debug, thiserror::Error)]
#[error("capture requires {bytes} bytes, over the per-task budget of {limit}")]
pub(in crate::runtime) struct CaptureBudgetError {
    bytes: u64,
    limit: u64,
}

/// Keep the additional working storage and its applicable limit together through allocation.
#[derive(Clone, Copy)]
struct CaptureBudget {
    additional_bytes: u64,
    limit: u64,
}

impl CaptureBudget {
    fn standard(additional_bytes: u64) -> Self {
        Self {
            additional_bytes,
            limit: MAX_CAPTURE_BYTES,
        }
    }

    fn probe_bake(additional_bytes: u64) -> Self {
        Self {
            additional_bytes,
            limit: MAX_PROBE_BAKE_BYTES,
        }
    }

    fn check(self, target_bytes: u64) -> Result<(), CaptureBudgetError> {
        let bytes = target_bytes.saturating_add(self.additional_bytes);
        if bytes > self.limit {
            return Err(CaptureBudgetError {
                bytes,
                limit: self.limit,
            });
        }
        Ok(())
    }
}
