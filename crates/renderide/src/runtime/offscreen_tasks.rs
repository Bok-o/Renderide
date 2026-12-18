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

/// Bound the combined targets and readback copies owned by one capture. This allows
/// a 4K panorama or a 2048-pixel HDR probe with its full mip chain.
const MAX_CAPTURE_BYTES: u64 = 1024 * 1024 * 1024;

/// Budget for the larger depth/stencil storage layout, including padding. Combined
/// depth/stencil formats have no portable `block_copy_size(None)`.
const DEPTH_STENCIL_BYTES_PER_TEXEL: u64 = 8;

#[derive(Debug, thiserror::Error)]
#[error("capture requires {bytes} bytes, over the per-task budget of {MAX_CAPTURE_BYTES}")]
pub(in crate::runtime) struct CaptureBudgetError {
    bytes: u64,
}

fn check_capture_budget(bytes: u64) -> Result<(), CaptureBudgetError> {
    if bytes > MAX_CAPTURE_BYTES {
        return Err(CaptureBudgetError { bytes });
    }
    Ok(())
}
