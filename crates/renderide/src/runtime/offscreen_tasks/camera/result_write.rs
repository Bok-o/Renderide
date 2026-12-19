//! Host-format conversion and shared-memory writing for completed camera render tasks.

use crate::ipc::SharedMemoryAccessor;
use crate::log_throttle::LogThrottle;
use crate::shared::CameraRenderTask;
use crate::shared::buffer::SharedMemoryBufferDescriptor;

use super::super::MAX_CAPTURE_RESULT_BYTES;
use super::super::readback::par_fill_zeros;
use super::{CameraReadbackError, CameraTaskExtent, CameraTaskOutputFormat, RGBA8_BYTES_PER_PIXEL};

static ZERO_RESULT_LOG: LogThrottle = LogThrottle::new();

/// Validate the host window both at planning time and immediately before mapping it.
pub(super) fn validate_camera_result(
    extent: CameraTaskExtent,
    output_format: CameraTaskOutputFormat,
    descriptor_length: i32,
) -> Result<usize, CameraReadbackError> {
    let required = output_byte_count(extent, output_format)?;
    let actual = usize::try_from(descriptor_length).unwrap_or(0);
    let max = MAX_CAPTURE_RESULT_BYTES as usize;
    if required > max || actual > max {
        return Err(CameraReadbackError::ResultTooLarge {
            required,
            actual,
            max,
        });
    }
    if actual < required {
        return Err(CameraReadbackError::ResultDescriptorTooSmall { required, actual });
    }
    Ok(required)
}

pub(super) fn write_camera_task_result(
    shm: &mut SharedMemoryAccessor,
    task: &CameraRenderTask,
    output_format: CameraTaskOutputFormat,
    extent: CameraTaskExtent,
    rgba: &[u8],
) -> Result<(), CameraReadbackError> {
    profiling::scope!("camera_task::shared_memory_write");
    let required = validate_camera_result(extent, output_format, task.result_data.length)?;
    let mut result = Err(CameraReadbackError::SharedMemoryMapFailed);
    let mapped = shm.access_mut_bytes(&task.result_data, |bytes| {
        if bytes.len() < required {
            result = Err(CameraReadbackError::ResultDescriptorTooSmall {
                required,
                actual: bytes.len(),
            });
            return;
        }
        par_fill_zeros(&mut bytes[..required]);
        result = pack_rgba8_to_host_buffer(rgba, extent, output_format, &mut bytes[..required]);
    });
    if mapped {
        result
    } else {
        Err(CameraReadbackError::SharedMemoryMapFailed)
    }
}

pub(super) fn output_byte_count(
    extent: CameraTaskExtent,
    output_format: CameraTaskOutputFormat,
) -> Result<usize, CameraReadbackError> {
    (extent.width as usize)
        .checked_mul(extent.height as usize)
        .and_then(|pixels| pixels.checked_mul(output_format.bytes_per_pixel()))
        .ok_or(CameraReadbackError::OutputByteCountOverflow)
}

pub(super) fn pack_rgba8_to_host_buffer(
    rgba: &[u8],
    extent: CameraTaskExtent,
    output_format: CameraTaskOutputFormat,
    dst: &mut [u8],
) -> Result<(), CameraReadbackError> {
    let src_required = output_byte_count(extent, CameraTaskOutputFormat::Rgba32)?;
    let dst_required = output_byte_count(extent, output_format)?;
    if rgba.len() < src_required {
        return Err(CameraReadbackError::ResultDescriptorTooSmall {
            required: src_required,
            actual: rgba.len(),
        });
    }
    if dst.len() < dst_required {
        return Err(CameraReadbackError::ResultDescriptorTooSmall {
            required: dst_required,
            actual: dst.len(),
        });
    }

    let width = extent.width as usize;
    let height = extent.height as usize;
    let src_row_bytes = width * RGBA8_BYTES_PER_PIXEL;
    let dst_pixel_bytes = output_format.bytes_per_pixel();
    let dst_row_bytes = width * dst_pixel_bytes;
    for dst_row in 0..height {
        let src_row_start = dst_row * src_row_bytes;
        let dst_row_start = dst_row * dst_row_bytes;
        for x in 0..width {
            let src = src_row_start + x * RGBA8_BYTES_PER_PIXEL;
            let dst_i = dst_row_start + x * dst_pixel_bytes;
            let r = rgba[src];
            let g = rgba[src + 1];
            let b = rgba[src + 2];
            let a = rgba[src + 3];
            match output_format {
                CameraTaskOutputFormat::Argb32 => {
                    dst[dst_i] = a;
                    dst[dst_i + 1] = r;
                    dst[dst_i + 2] = g;
                    dst[dst_i + 3] = b;
                }
                CameraTaskOutputFormat::Rgba32 => {
                    dst[dst_i] = r;
                    dst[dst_i + 1] = g;
                    dst[dst_i + 2] = b;
                    dst[dst_i + 3] = a;
                }
                CameraTaskOutputFormat::Bgra32 => {
                    dst[dst_i] = b;
                    dst[dst_i + 1] = g;
                    dst[dst_i + 2] = r;
                    dst[dst_i + 3] = a;
                }
                CameraTaskOutputFormat::Rgb24 => {
                    dst[dst_i] = r;
                    dst[dst_i + 1] = g;
                    dst[dst_i + 2] = b;
                }
            }
        }
    }
    Ok(())
}

pub(in crate::runtime) fn zero_camera_render_task_results(
    shm: &mut SharedMemoryAccessor,
    tasks: &[CameraRenderTask],
) -> usize {
    profiling::scope!("camera_task::zero_results");
    tasks
        .iter()
        .filter(|task| !zero_task_result(shm, &task.result_data))
        .count()
}

pub(super) fn zero_task_result(
    shm: &mut SharedMemoryAccessor,
    result: &SharedMemoryBufferDescriptor,
) -> bool {
    profiling::scope!("camera_task::zero_result");
    let ok = (1..=MAX_CAPTURE_RESULT_BYTES).contains(&result.length)
        && shm.access_mut_bytes(result, par_fill_zeros);
    if !ok && ZERO_RESULT_LOG.should_log(4, 128).is_some() {
        logger::warn!(
            "Readback zero-fill failed for result buffer_id={} offset={} length={} cap={MAX_CAPTURE_RESULT_BYTES}",
            result.buffer_id,
            result.offset,
            result.length
        );
    }
    ok
}
