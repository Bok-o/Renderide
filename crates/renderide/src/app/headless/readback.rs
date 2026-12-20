//! Headless color-target readback and atomic PNG writing.

use std::path::Path;
use std::sync::mpsc::{self, TryRecvError};
use std::task::Poll;
use std::time::{Duration, Instant};

use crate::gpu::{FrameSubmitKind, GpuContext, GpuRetainedResources};

/// A cold software adapter can take several seconds to execute its first lit draw.
/// Keep one copy in flight instead of repeatedly abandoning it and submitting more work.
/// Together with the 120 s pipeline deadline this leaves 15 s of the harness's 180 s budget.
const READBACK_TIMEOUT: Duration = Duration::from_secs(45);

/// One ordered copy from the headless color target, polled between IPC ticks.
pub(super) struct PendingPng {
    buffer: wgpu::Buffer,
    layout: ReadbackLayout,
    mapped: mpsc::Receiver<Result<(), wgpu::BufferAsyncError>>,
    deadline: Instant,
}

impl PendingPng {
    /// Enqueue behind the rendered frame on the same driver FIFO. Mapping starts at
    /// submit, so neither the driver nor the GPU needs to be waited on here.
    pub(super) fn start(gpu: &GpuContext) -> Result<Self, HeadlessReadbackError> {
        let color = gpu
            .headless_color_texture()
            .ok_or(HeadlessReadbackError::NoOffscreenTexture)?;
        let layout = compute_readback_layout(color.size(), gpu.limits().max_buffer_size())?;
        let buffer = create_readback_buffer(gpu.device(), &layout);
        let mut encoder = gpu
            .device()
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("renderide-headless-readback"),
            });
        encode_texture_to_buffer_copy(&mut encoder, color, &layout, &buffer);
        let (tx, mapped) = mpsc::channel();
        encoder.map_buffer_on_submit(&buffer, wgpu::MapMode::Read, .., move |result| {
            let _ = tx.send(result);
        });
        let command = {
            profiling::scope!("CommandEncoder::finish::headless_readback");
            encoder.finish()
        };
        let mut retained = GpuRetainedResources::default();
        retained.retain_texture(color.clone());
        retained.retain_buffer(buffer.clone());
        gpu.submit_frame_batch_with_retained_resources(
            FrameSubmitKind::BackgroundGpuWork,
            vec![command],
            None,
            None,
            Vec::new(),
            retained,
        )
        .ok_or(HeadlessReadbackError::SubmitRejected)?;
        Ok(Self {
            buffer,
            layout,
            mapped,
            deadline: Instant::now() + READBACK_TIMEOUT,
        })
    }

    /// Pump callbacks without waiting. Only a successful map can replace the previous PNG.
    pub(super) fn poll_and_write(
        &self,
        device: &wgpu::Device,
        output_path: &Path,
    ) -> Poll<Result<(), HeadlessReadbackError>> {
        device.poll(wgpu::PollType::Poll)?;
        match self.mapped.try_recv() {
            Ok(Ok(())) => {}
            Ok(Err(error)) => {
                return Poll::Ready(Err(HeadlessReadbackError::Map(error.to_string())));
            }
            Err(TryRecvError::Empty) if Instant::now() < self.deadline => return Poll::Pending,
            Err(TryRecvError::Empty) => {
                return Poll::Ready(Err(HeadlessReadbackError::ReadbackTimeout));
            }
            Err(TryRecvError::Disconnected) => {
                return Poll::Ready(Err(HeadlessReadbackError::Map(
                    "map callback disconnected".into(),
                )));
            }
        }
        let tight = {
            let view = self
                .buffer
                .slice(..)
                .get_mapped_range()
                .map_err(|err| HeadlessReadbackError::Map(err.to_string()))?;
            copy_padded_rows_to_tight(&view, &self.layout)
        };
        self.buffer.unmap();
        Poll::Ready(write_png_atomically(
            tight,
            self.layout.width,
            self.layout.height,
            output_path,
        ))
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
struct ReadbackLayout {
    width: u32,
    height: u32,
    bytes_per_row_tight: u32,
    bytes_per_row_padded: u32,
    buffer_size: u64,
}

fn compute_readback_layout(
    extent: wgpu::Extent3d,
    max_buffer_size: u64,
) -> Result<ReadbackLayout, HeadlessReadbackError> {
    let width = extent.width;
    let height = extent.height;
    if width == 0 || height == 0 {
        return Err(HeadlessReadbackError::EmptyExtent);
    }

    let bytes_per_row_tight = width * 4;
    let alignment = wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
    let bytes_per_row_padded = bytes_per_row_tight.div_ceil(alignment) * alignment;
    let buffer_size = u64::from(bytes_per_row_padded) * u64::from(height);
    if buffer_size > max_buffer_size {
        return Err(HeadlessReadbackError::BufferSizeExceedsLimit {
            size: buffer_size,
            max: max_buffer_size,
        });
    }

    Ok(ReadbackLayout {
        width,
        height,
        bytes_per_row_tight,
        bytes_per_row_padded,
        buffer_size,
    })
}

fn create_readback_buffer(device: &wgpu::Device, layout: &ReadbackLayout) -> wgpu::Buffer {
    let buffer = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("renderide-headless-readback"),
        size: layout.buffer_size,
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    crate::profiling::note_resource_churn!(Buffer, "app::headless_readback_buffer");
    buffer
}

fn encode_texture_to_buffer_copy(
    encoder: &mut wgpu::CommandEncoder,
    color_texture: &wgpu::Texture,
    layout: &ReadbackLayout,
    readback: &wgpu::Buffer,
) {
    encoder.copy_texture_to_buffer(
        wgpu::TexelCopyTextureInfo {
            texture: color_texture,
            mip_level: 0,
            origin: wgpu::Origin3d::ZERO,
            aspect: wgpu::TextureAspect::All,
        },
        wgpu::TexelCopyBufferInfo {
            buffer: readback,
            layout: wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(layout.bytes_per_row_padded),
                rows_per_image: Some(layout.height),
            },
        },
        wgpu::Extent3d {
            width: layout.width,
            height: layout.height,
            depth_or_array_layers: 1,
        },
    );
}

fn copy_padded_rows_to_tight(bytes: &[u8], layout: &ReadbackLayout) -> Vec<u8> {
    let tight_len = (layout.bytes_per_row_tight as usize) * (layout.height as usize);
    let mut tight = vec![0u8; tight_len];
    for row in 0..(layout.height as usize) {
        let src_start = row * layout.bytes_per_row_padded as usize;
        let src_end = src_start + layout.bytes_per_row_tight as usize;
        let dst_start = row * layout.bytes_per_row_tight as usize;
        let dst_end = dst_start + layout.bytes_per_row_tight as usize;
        tight[dst_start..dst_end].copy_from_slice(&bytes[src_start..src_end]);
    }
    tight
}

fn write_png_atomically(
    rgba_bytes: Vec<u8>,
    width: u32,
    height: u32,
    output_path: &Path,
) -> Result<(), HeadlessReadbackError> {
    if let Some(parent) = output_path.parent()
        && !parent.as_os_str().is_empty()
    {
        std::fs::create_dir_all(parent).map_err(HeadlessReadbackError::Io)?;
    }
    let buffer = image::RgbaImage::from_raw(width, height, rgba_bytes)
        .ok_or(HeadlessReadbackError::EncodeBufferSize)?;
    let tmp_path = output_path.with_extension("png.tmp");
    buffer
        .save_with_format(&tmp_path, image::ImageFormat::Png)
        .map_err(|e| HeadlessReadbackError::Encode(format!("{e:?}")))?;
    std::fs::rename(&tmp_path, output_path).map_err(HeadlessReadbackError::Io)
}

/// Failures while copying the offscreen color texture back to CPU and writing the PNG.
#[derive(Debug, thiserror::Error)]
pub(super) enum HeadlessReadbackError {
    /// The headless offscreen color texture has not been allocated.
    #[error("no headless offscreen color texture allocated")]
    NoOffscreenTexture,
    /// The offscreen target had a zero-sized extent.
    #[error("headless offscreen target has empty extent")]
    EmptyExtent,
    /// The driver could not enqueue the copy.
    #[error("GPU driver rejected headless readback submission")]
    SubmitRejected,
    /// `device.poll` rejected the readback wait.
    #[error("readback poll failed: {0}")]
    Poll(#[from] wgpu::PollError),
    /// Polling or waiting for the map callback exhausted the readback deadline.
    #[error("buffer.map_async timed out")]
    ReadbackTimeout,
    /// `map_async` returned an error.
    #[error("map_async failed: {0}")]
    Map(String),
    /// The pixel buffer dimensions did not match the produced byte count.
    #[error("readback dimensions invalid for image::RgbaImage construction")]
    EncodeBufferSize,
    /// Encoding to PNG via the `image` crate failed.
    #[error("png encode: {0}")]
    Encode(String),
    /// Filesystem operation failed.
    #[error("io: {0}")]
    Io(#[source] std::io::Error),
    /// The readback buffer size would exceed the device max buffer size.
    #[error("readback buffer {size} bytes exceeds device max_buffer_size={max}")]
    BufferSizeExceedsLimit {
        /// Requested readback buffer size.
        size: u64,
        /// Device cap.
        max: u64,
    },
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn readback_publishes_only_after_the_queued_copy_is_mapped() {
        let (device, queue) = wgpu::Device::noop(&wgpu::DeviceDescriptor::default());
        let layout = compute_readback_layout(wgpu::Extent3d::default(), 1024).unwrap();
        let buffer = create_readback_buffer(&device, &layout);
        let (tx, mapped) = mpsc::channel();
        let encoder = device.create_command_encoder(&Default::default());
        encoder.map_buffer_on_submit(&buffer, wgpu::MapMode::Read, .., move |result| {
            tx.send(result).unwrap();
        });
        let readback = PendingPng {
            buffer,
            layout,
            mapped,
            deadline: Instant::now() + READBACK_TIMEOUT,
        };
        let dir = tempfile::tempdir_in(".").unwrap();
        let output = dir.path().join("actual.png");
        std::fs::write(&output, b"previous capture").unwrap();
        assert!(readback.poll_and_write(&device, &output).is_pending());
        assert_eq!(std::fs::read(&output).unwrap(), b"previous capture");

        let pixel = [10, 20, 30, 255];
        queue.write_buffer(&readback.buffer, 0, &pixel);
        queue.submit([encoder.finish()]);
        assert!(matches!(
            readback.poll_and_write(&device, &output),
            Poll::Ready(Ok(()))
        ));
        let image = image::open(&output).unwrap().to_rgba8();
        assert_eq!(image.dimensions(), (1, 1));
        assert_eq!(image.as_raw(), &pixel);
    }

    #[test]
    fn readback_timeout_does_not_replace_the_output() {
        let (device, _queue) = wgpu::Device::noop(&wgpu::DeviceDescriptor::default());
        let layout = compute_readback_layout(wgpu::Extent3d::default(), 1024).unwrap();
        let (_tx, mapped) = mpsc::channel();
        let readback = PendingPng {
            buffer: create_readback_buffer(&device, &layout),
            layout,
            mapped,
            deadline: Instant::now(),
        };
        let dir = tempfile::tempdir_in(".").unwrap();
        let output = dir.path().join("actual.png");
        assert!(matches!(
            readback.poll_and_write(&device, &output),
            Poll::Ready(Err(HeadlessReadbackError::ReadbackTimeout))
        ));
        assert!(!output.exists());
    }

    #[test]
    fn constant_variants_render_stable_messages() {
        assert_eq!(
            HeadlessReadbackError::NoOffscreenTexture.to_string(),
            "no headless offscreen color texture allocated"
        );
        assert_eq!(
            HeadlessReadbackError::EmptyExtent.to_string(),
            "headless offscreen target has empty extent"
        );
        assert_eq!(
            HeadlessReadbackError::ReadbackTimeout.to_string(),
            "buffer.map_async timed out"
        );
        assert_eq!(
            HeadlessReadbackError::EncodeBufferSize.to_string(),
            "readback dimensions invalid for image::RgbaImage construction"
        );
    }

    #[test]
    fn payload_variants_interpolate_inner_string() {
        let poll =
            HeadlessReadbackError::Poll(wgpu::PollError::WrongSubmissionIndex(2, 1)).to_string();
        assert!(poll.contains("submission index"), "got {poll:?}");

        let mapped = HeadlessReadbackError::Map("OOM".into()).to_string();
        assert!(mapped.contains("OOM"), "got {mapped:?}");

        let encoded = HeadlessReadbackError::Encode("IO(BrokenPipe)".into()).to_string();
        assert!(encoded.contains("IO(BrokenPipe)"), "got {encoded:?}");
    }

    #[test]
    fn layout_rejects_empty_extent() {
        let error = compute_readback_layout(
            wgpu::Extent3d {
                width: 0,
                height: 1,
                depth_or_array_layers: 1,
            },
            1024,
        )
        .expect_err("zero width must fail");
        assert!(matches!(error, HeadlessReadbackError::EmptyExtent));
    }

    #[test]
    fn layout_pads_rows_to_wgpu_alignment() {
        let layout = compute_readback_layout(
            wgpu::Extent3d {
                width: 17,
                height: 3,
                depth_or_array_layers: 1,
            },
            4096,
        )
        .expect("layout fits");
        assert_eq!(layout.bytes_per_row_tight, 68);
        assert_eq!(
            layout.bytes_per_row_padded,
            wgpu::COPY_BYTES_PER_ROW_ALIGNMENT
        );
        assert_eq!(
            layout.buffer_size,
            u64::from(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT) * 3
        );
    }

    #[test]
    fn layout_rejects_buffers_over_limit() {
        let error = compute_readback_layout(
            wgpu::Extent3d {
                width: 64,
                height: 4,
                depth_or_array_layers: 1,
            },
            512,
        )
        .expect_err("buffer exceeds limit");
        assert!(matches!(
            error,
            HeadlessReadbackError::BufferSizeExceedsLimit { .. }
        ));
    }

    #[test]
    fn copy_padded_rows_to_tight_drops_padding() {
        let layout = compute_readback_layout(
            wgpu::Extent3d {
                width: 1,
                height: 2,
                depth_or_array_layers: 1,
            },
            1024,
        )
        .expect("layout fits");
        let mut padded = vec![0u8; layout.buffer_size as usize];
        padded[0..4].copy_from_slice(&[1, 2, 3, 4]);
        let second_row = layout.bytes_per_row_padded as usize;
        padded[second_row..second_row + 4].copy_from_slice(&[5, 6, 7, 8]);
        assert_eq!(
            copy_padded_rows_to_tight(&padded, &layout),
            vec![1, 2, 3, 4, 5, 6, 7, 8]
        );
    }
}
