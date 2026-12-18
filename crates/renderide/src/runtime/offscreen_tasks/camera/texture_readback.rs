//! Read the latest completed render texture before releasing the host frame.

use super::{
    CameraTaskExtent, CameraTaskOutputFormat, GpuContext, RendererRuntime, output_byte_count,
    readback_texture, result_write::pack_rgba8_to_host_buffer,
};
use crate::shared::{
    RendererCommand, TextureFormat, TextureReadbackResult, TextureReadbackTask,
    TextureReadbackTaskTextureReadbackType,
};

impl RendererRuntime {
    pub(in crate::runtime) fn drain_texture_readbacks(&mut self, gpu: &mut GpuContext) {
        for task in self
            .tick_state
            .submit_completion_work
            .take_texture_readbacks()
        {
            let success = self.copy_render_texture(gpu, &task).is_some();
            let result = TextureReadbackResult {
                asset_id: task.asset_id,
                readback_task_id: task.readback_task_id,
                success,
            };
            if let Some(ipc) = self.frontend.ipc_mut()
                && !ipc.send_background_reliable(RendererCommand::TextureReadbackResult(result))
            {
                logger::warn!(
                    "Failed to queue texture readback result {}",
                    task.readback_task_id
                );
            }
        }
    }

    fn copy_render_texture(
        &mut self,
        gpu: &mut GpuContext,
        task: &TextureReadbackTask,
    ) -> Option<()> {
        if !matches!(
            task.texture_type,
            TextureReadbackTaskTextureReadbackType::RenderTexture
        ) {
            return None;
        }
        let target = self.backend.render_texture_pool().get(task.asset_id)?;
        if target.wgpu_color_format != wgpu::TextureFormat::Rgba16Float {
            return None;
        }
        let extent = CameraTaskExtent {
            width: target.width,
            height: target.height,
        };
        let required = required_bytes(extent, task.readback_format)?;
        let length = usize::try_from(task.result_data.length).ok()?;
        if length < required || length > 256 * 1024 * 1024 {
            return None;
        }
        let shm = self.frontend.shared_memory_mut()?;
        let pixels = readback_texture(gpu, &target.color_texture, 8).ok()?;
        let mut written = None;
        shm.access_mut_bytes(&task.result_data, |bytes| {
            written = pack_texture(&pixels, extent, task.readback_format, bytes);
        });
        written
    }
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
    use super::*;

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
