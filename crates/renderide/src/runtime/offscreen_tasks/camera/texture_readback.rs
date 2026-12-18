//! Read the requested render texture allocation before releasing the host frame.

use super::super::MAX_CAPTURE_RESULT_BYTES;
use super::super::submit_completion::QueuedTextureReadback;
use super::{
    CameraReadbackCommands, CameraTaskExtent, CameraTaskOutputFormat, GpuContext, RendererRuntime,
    output_byte_count, readback_texture, result_write::pack_rgba8_to_host_buffer, zero_task_result,
};
use crate::gpu_pools::RenderTexturePool;
use crate::ipc::SharedMemoryAccessor;
use crate::shared::{RendererCommand, TextureFormat, TextureReadbackResult};

impl RendererRuntime {
    pub(in crate::runtime) fn drain_texture_readbacks(&mut self, gpu: &mut GpuContext) {
        for queued in self
            .tick_state
            .submit_completion_work
            .take_texture_readbacks()
        {
            let result = complete_texture_readback(
                &queued,
                self.backend.render_texture_pool(),
                self.frontend.shared_memory_mut(),
                |texture| {
                    let commands = CameraReadbackCommands::new(gpu);
                    readback_texture(gpu, commands, texture, 8).ok()
                },
            );
            if let Some(ipc) = self.frontend.ipc_mut()
                && !ipc.send_background_reliable(RendererCommand::TextureReadbackResult(result))
            {
                logger::warn!(
                    "Failed to queue texture readback result {}",
                    queued.task.readback_task_id
                );
            }
        }
    }
}

fn complete_texture_readback(
    queued: &QueuedTextureReadback,
    textures: &RenderTexturePool,
    shm: Option<&mut SharedMemoryAccessor>,
    read_pixels: impl FnOnce(&wgpu::Texture) -> Option<Vec<u8>>,
) -> TextureReadbackResult {
    let task = &queued.task;
    let mut success = false;
    if let Some(shm) = shm {
        if let Some((texture, extent)) = readback_source(queued, textures)
            && let Some(pixels) = read_pixels(texture)
        {
            shm.access_mut_bytes(&task.result_data, |bytes| {
                success = pack_texture(&pixels, extent, task.readback_format, bytes).is_some();
            });
        }
        if !success {
            zero_task_result(shm, &task.result_data);
        }
    }
    TextureReadbackResult {
        asset_id: task.asset_id,
        readback_task_id: task.readback_task_id,
        success,
    }
}

fn readback_source<'a>(
    queued: &QueuedTextureReadback,
    textures: &'a RenderTexturePool,
) -> Option<(&'a wgpu::Texture, CameraTaskExtent)> {
    let task = &queued.task;
    let (target, extent) = queued.resolve(textures)?;
    if target.wgpu_color_format != wgpu::TextureFormat::Rgba16Float {
        return None;
    }
    let required = required_bytes(extent, task.readback_format)?;
    let length = usize::try_from(task.result_data.length).ok()?;
    if length < required || length > MAX_CAPTURE_RESULT_BYTES as usize {
        return None;
    }
    Some((&target.color_texture, extent))
}

fn required_bytes(extent: CameraTaskExtent, format: TextureFormat) -> Option<usize> {
    match format {
        TextureFormat::RGBAHalf | TextureFormat::RGBAFloat => {
            let size = if matches!(format, TextureFormat::RGBAHalf) {
                8
            } else {
                16
            };
            (extent.width as usize)
                .checked_mul(extent.height as usize)?
                .checked_mul(size)
        }
        _ => output_byte_count(extent, CameraTaskOutputFormat::from_texture_format(format)?).ok(),
    }
}

fn pack_texture(
    src: &[u8],
    extent: CameraTaskExtent,
    format: TextureFormat,
    dst: &mut [u8],
) -> Option<()> {
    let src = src.get(..required_bytes(extent, TextureFormat::RGBAHalf)?)?;
    let dst = dst.get_mut(..required_bytes(extent, format)?)?;
    let channels = src
        .chunks_exact(2)
        .map(|pair| half::f16::from_le_bytes([pair[0], pair[1]]).to_f32());
    match format {
        TextureFormat::RGBAHalf => dst.copy_from_slice(src),
        TextureFormat::RGBAFloat => {
            for (out, value) in dst.chunks_exact_mut(4).zip(channels) {
                out.copy_from_slice(&value.to_le_bytes());
            }
        }
        _ => {
            let output = CameraTaskOutputFormat::from_texture_format(format)?;
            let rgba: Vec<_> = channels
                .map(|value| (value.clamp(0.0, 1.0) * 255.0).round() as u8)
                .collect();
            pack_rgba8_to_host_buffer(&rgba, extent, output, dst).ok()?;
        }
    }
    Some(())
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use super::*;
    use crate::gpu::GpuLimits;
    use crate::gpu_pools::GpuRenderTexture;
    use crate::runtime::offscreen_tasks::submit_completion::SubmitCompletionWorkQueue;
    use crate::shared::buffer::SharedMemoryBufferDescriptor;
    use crate::shared::{
        SetRenderTextureFormat, TextureReadbackTask, TextureReadbackTaskTextureReadbackType,
    };
    use renderide_shared::{SharedMemoryWriter, SharedMemoryWriterConfig};

    const ASSET_ID: i32 = 17;

    fn render_texture(device: &wgpu::Device, edge: i32) -> GpuRenderTexture {
        let limits =
            GpuLimits::synthetic_for_tests(device.limits(), device.features(), Default::default());
        let format = SetRenderTextureFormat {
            asset_id: ASSET_ID,
            size: glam::IVec2::splat(edge),
            ..Default::default()
        };
        GpuRenderTexture::new_from_format(device, &limits, &format).expect("render texture")
    }

    fn readback_request() -> TextureReadbackTask {
        TextureReadbackTask {
            asset_id: ASSET_ID,
            result_data: SharedMemoryBufferDescriptor {
                length: 16 * 16 * 4,
                ..Default::default()
            },
            readback_format: TextureFormat::RGBA32,
            ..Default::default()
        }
    }

    #[test]
    fn resized_texture_fails_without_reading_the_replacement_and_clears_the_full_result() {
        const BYTES: i32 = 1024 * 1024 * 4;
        let prefix = format!("renderide_texture_readback_{}", std::process::id());
        let config = SharedMemoryWriterConfig {
            prefix: prefix.clone(),
            destroy_on_drop: true,
            ..Default::default()
        };
        let mut writer = SharedMemoryWriter::open(config, 1, BYTES as usize + 2).expect("writer");
        writer
            .write_at(0, &vec![0xAA; BYTES as usize + 2])
            .expect("prefill");
        writer.flush();
        let mut shm = SharedMemoryAccessor::new(prefix);
        let task = TextureReadbackTask {
            asset_id: ASSET_ID,
            readback_task_id: 42,
            result_data: writer.descriptor_for(1, BYTES),
            readback_format: TextureFormat::RGBA32,
            ..Default::default()
        };
        let (device, _queue) = wgpu::Device::noop(&Default::default());
        let mut textures = RenderTexturePool::new();
        let mut work = SubmitCompletionWorkQueue::new();
        textures.insert(render_texture(&device, 1024));
        work.queue_texture_readbacks(&textures, [task]);
        textures.insert(render_texture(&device, 512));

        let queued = work
            .take_texture_readbacks()
            .pop()
            .expect("pending readback");
        let result = complete_texture_readback(&queued, &textures, Some(&mut shm), |_| {
            panic!("must not issue a GPU read for the replacement")
        });
        assert!(!result.success);
        assert_eq!((result.asset_id, result.readback_task_id), (ASSET_ID, 42));
        shm.with_read_bytes(&writer.descriptor_for(0, BYTES + 2), |bytes| {
            assert_eq!(bytes[0], 0xAA);
            assert!(bytes[1..=BYTES as usize].iter().all(|&byte| byte == 0));
            assert_eq!(bytes[BYTES as usize + 1], 0xAA);
            Some(())
        })
        .expect("read result and guard bytes");
    }

    #[test]
    fn same_batch_create_then_readback_accepts_deferred_allocation() {
        let mut runtime = RendererRuntime::new(None, Default::default(), Default::default());
        for command in [
            RendererCommand::SetRenderTextureFormat(SetRenderTextureFormat {
                asset_id: ASSET_ID,
                size: glam::IVec2::splat(16),
                ..Default::default()
            }),
            RendererCommand::TextureReadbackTask(readback_request()),
        ] {
            let effect = crate::frontend::dispatch::commands::handle_running_command(command);
            runtime.apply_running_command_effect(effect);
        }
        let backend = &mut runtime.backend;
        assert!(backend.render_texture_pool().get(ASSET_ID).is_none());

        let (device, _queue) = wgpu::Device::noop(&Default::default());
        backend.asset_transfers.gpu.gpu_limits = Some(Arc::new(GpuLimits::synthetic_for_tests(
            device.limits(),
            device.features(),
            Default::default(),
        )));
        crate::backend::asset_transfers::attach_flush_pending_asset_uploads(
            &mut backend.asset_transfers,
            &mut backend.materials,
            &Arc::new(device),
            None,
            None,
        );
        let queued = runtime
            .tick_state
            .submit_completion_work
            .take_texture_readbacks()
            .pop()
            .expect("pending readback");
        let (_, extent) = readback_source(&queued, backend.render_texture_pool())
            .expect("texture allocated before readback");
        assert_eq!(extent.tuple(), (16, 16));
    }

    #[test]
    fn texture_readback_requires_original_generation_and_extent() {
        let (device, _queue) = wgpu::Device::noop(&Default::default());
        let mut textures = RenderTexturePool::new();
        let mut work = SubmitCompletionWorkQueue::new();
        work.queue_texture_readbacks(&textures, [readback_request()]);
        let missing = work
            .take_texture_readbacks()
            .pop()
            .expect("pending readback");
        assert!(readback_source(&missing, &textures).is_none());

        let video = TextureReadbackTask {
            texture_type: TextureReadbackTaskTextureReadbackType::VideoTexture,
            ..readback_request()
        };
        textures.insert(render_texture(&device, 16));
        work.queue_texture_readbacks(&textures, [video, readback_request()]);
        let queued = work.take_texture_readbacks();
        let source = |index: usize, textures: &RenderTexturePool| {
            readback_source(&queued[index], textures).map(|(_, extent)| extent.tuple())
        };
        assert_eq!(source(0, &textures), None, "video with the same asset ID");
        assert_eq!(source(1, &textures), Some((16, 16)), "unchanged allocation");

        let mut original = textures.take(ASSET_ID).expect("original");
        assert_eq!(source(1, &textures), None, "unloaded");
        original.height /= 2;
        textures.insert(original);
        assert_eq!(source(1, &textures), None, "extent changed");
        textures.insert(render_texture(&device, 16));
        assert_eq!(source(1, &textures), None, "same-size replacement");
    }

    #[test]
    fn readback_preserves_hdr_and_packs_byte_channels() {
        let extent = CameraTaskExtent {
            width: 1,
            height: 1,
        };
        let values = [2.0_f32, 0.5, -1.0, 1.0];
        let src = values
            .map(|v| half::f16::from_f32(v).to_le_bytes())
            .concat();
        let mut out = [0; 16];
        assert_eq!(
            pack_texture(&src, extent, TextureFormat::RGBAFloat, &mut out),
            Some(())
        );
        assert_eq!(out.as_slice(), values.map(f32::to_le_bytes).concat());
        assert_eq!(
            pack_texture(&src, extent, TextureFormat::BGRA32, &mut out),
            Some(())
        );
        assert_eq!(&out[..4], &[0, 128, 255, 255]);
        assert_eq!(
            pack_texture(&src, extent, TextureFormat::RGBAHalf, &mut out),
            Some(())
        );
        assert_eq!(&out[..8], src);
        assert!(pack_texture(&src, extent, TextureFormat::RGBA32, &mut out[..3]).is_none());
    }
}
