//! Exact camera attachment transfers. HDR color can differ in format from the host
//! texture, and WebGPU depth copies must cover an entire subresource.

use std::num::NonZeroUsize;
use std::sync::LazyLock;

use wgpu::util::DeviceExt;

use crate::embedded_shaders::embedded_wgsl;
use crate::gpu_resource::{RenderPipelineMap, ShardedLru};

/// With a color target, copy only color and leave prepass depth untouched.
/// Without one, write the sampled depth unconditionally.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) struct CameraTargetBlit {
    pub(crate) color_format: Option<wgpu::TextureFormat>,
    pub(crate) depth_format: wgpu::TextureFormat,
    pub(crate) sample_count: u32,
}

type OffsetBuffers = ShardedLru<(wgpu::Device, [i32; 2]), wgpu::Buffer>;

// Share immutable offsets across views. Keeping the bind groups here would
// also keep their full-sized render textures alive after an asset is released.
fn offset_buffer(device: &wgpu::Device, offset: [i32; 2]) -> wgpu::Buffer {
    static OFFSETS: LazyLock<OffsetBuffers> =
        LazyLock::new(|| ShardedLru::new(NonZeroUsize::new(32).unwrap_or(NonZeroUsize::MIN), 4));
    let key = (device.clone(), offset);
    if let Some(buffer) = OFFSETS.get_cloned(&key) {
        return buffer;
    }
    let buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("camera_target_offset"),
        contents: bytemuck::bytes_of(&offset),
        usage: wgpu::BufferUsages::UNIFORM,
    });
    crate::profiling::note_resource_churn!(Buffer, "gpu::camera_target_offset");
    OFFSETS.put(key, buffer.clone());
    buffer
}

impl CameraTargetBlit {
    /// Samples at the destination fragment coordinates plus `source_offset` in storage pixels.
    pub(crate) fn draw(
        self,
        device: &wgpu::Device,
        pass: &mut wgpu::RenderPass<'_>,
        source: &wgpu::Texture,
        source_offset: [i32; 2],
    ) {
        static PIPELINES: LazyLock<RenderPipelineMap<(wgpu::Device, CameraTargetBlit)>> =
            LazyLock::new(RenderPipelineMap::default);
        let pipeline = PIPELINES.get_or_create((device.clone(), self), |_| self.pipeline(device));
        let offset = offset_buffer(device, source_offset);
        let (binding, aspect) = if self.color_format.is_some() {
            (1, wgpu::TextureAspect::All)
        } else {
            (2, wgpu::TextureAspect::DepthOnly)
        };
        let view = source.create_view(&wgpu::TextureViewDescriptor {
            aspect,
            usage: Some(wgpu::TextureUsages::TEXTURE_BINDING),
            ..Default::default()
        });
        crate::profiling::note_resource_churn!(TextureView, "gpu::camera_target_source");
        let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("camera_target_blit"),
            layout: &pipeline.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: offset.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding,
                    resource: wgpu::BindingResource::TextureView(&view),
                },
            ],
        });
        crate::profiling::note_resource_churn!(BindGroup, "gpu::camera_target_blit");
        pass.set_pipeline(&pipeline);
        pass.set_bind_group(0, &group, &[]);
        pass.draw(0..3, 0..1);
    }

    fn pipeline(self, device: &wgpu::Device) -> wgpu::RenderPipeline {
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("camera_target_blit"),
            source: wgpu::ShaderSource::Wgsl(embedded_wgsl!("camera_target_blit").into()),
        });
        let color = self.color_format.map(wgpu::ColorTargetState::from);
        let depth_only = color.is_none();
        device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("camera_target_blit"),
            layout: None,
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_main"),
                buffers: &[],
                compilation_options: Default::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some(if depth_only { "fs_depth" } else { "fs_color" }),
                targets: if depth_only {
                    &[]
                } else {
                    std::slice::from_ref(&color)
                },
                compilation_options: Default::default(),
            }),
            primitive: Default::default(),
            depth_stencil: Some(wgpu::DepthStencilState {
                format: self.depth_format,
                depth_write_enabled: Some(depth_only),
                depth_compare: Some(wgpu::CompareFunction::Always),
                stencil: Default::default(),
                bias: Default::default(),
            }),
            multisample: wgpu::MultisampleState {
                count: self.sample_count,
                ..Default::default()
            },
            multiview_mask: None,
            cache: None,
        })
    }
}
