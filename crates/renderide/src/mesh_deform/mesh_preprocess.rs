//! Compute shaders for mesh skinning and blendshape deformation (frame-begin preprocess hook).
//!
//! Pipelines compile when [`crate::backend::RenderBackend::attach`] runs (via
//! [`crate::runtime::RendererRuntime::attach_gpu`]). Full vertex layout binding
//! to [`crate::assets::mesh::GpuMesh`] interleaved buffers is a follow-up; this module establishes
//! bind group contracts and valid WGSL entry points.

use std::num::NonZeroU64;

use crate::embedded_shaders::embedded_wgsl;

fn storage_buffer_entry(binding: u32, read_only: bool) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Storage { read_only },
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

fn skinning_entries() -> [wgpu::BindGroupLayoutEntry; 12] {
    [
        storage_buffer_entry(0, true),
        storage_buffer_entry(1, true),
        storage_buffer_entry(2, true),
        storage_buffer_entry(3, true),
        storage_buffer_entry(4, false),
        storage_buffer_entry(5, true),
        storage_buffer_entry(6, false),
        wgpu::BindGroupLayoutEntry {
            binding: 7,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Uniform,
                has_dynamic_offset: true,
                min_binding_size: NonZeroU64::new(48),
            },
            count: None,
        },
        storage_buffer_entry(8, true),
        storage_buffer_entry(9, false),
        storage_buffer_entry(10, true),
        storage_buffer_entry(11, true),
    ]
}

/// Check the effective device limits before creating even the first shader or layout.
fn validate_deform_limits(limits: &wgpu::Limits) -> Result<(), String> {
    let entries = skinning_entries();
    let storage = entries
        .iter()
        .filter(|entry| {
            matches!(
                entry.ty,
                wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage { .. },
                    ..
                }
            )
        })
        .count() as u32;
    if limits.max_storage_buffers_per_shader_stage < storage {
        return Err(format!(
            "skinning requires {storage} storage buffers, max_storage_buffers_per_shader_stage={}",
            limits.max_storage_buffers_per_shader_stage
        ));
    }
    if limits.max_bindings_per_bind_group < entries.len() as u32
        || limits.max_uniform_buffers_per_shader_stage == 0
        || limits.max_dynamic_uniform_buffers_per_pipeline_layout == 0
        || limits.max_uniform_buffer_binding_size < 48
        || !256u32.is_multiple_of(limits.min_uniform_buffer_offset_alignment.max(1))
    {
        return Err(
            "skinning requires 12 bindings including a 256-byte aligned dynamic uniform".into(),
        );
    }
    if limits
        .max_storage_buffer_binding_size
        .min(limits.max_buffer_size)
        < 256
    {
        return Err("skinning requires space for a 256-byte storage arena slot".into());
    }
    if limits.max_compute_invocations_per_workgroup < 64
        || limits.max_compute_workgroup_size_x < 64
        || limits.max_compute_workgroup_size_y == 0
        || limits.max_compute_workgroup_size_z == 0
        || limits.max_compute_workgroups_per_dimension == 0
    {
        return Err("mesh deformation requires 64-thread compute workgroups".into());
    }
    Ok(())
}

fn blendshape_bind_group_layout(device: &wgpu::Device) -> wgpu::BindGroupLayout {
    device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("mesh_blendshape_scatter"),
        entries: &[
            wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: true,
                    min_binding_size: NonZeroU64::new(32),
                },
                count: None,
            },
            storage_buffer_entry(1, true),
            storage_buffer_entry(2, false),
        ],
    })
}

/// Built compute pipelines for mesh deformation (skinning + blendshapes).
pub struct MeshPreprocessPipelines {
    /// [`Self::skinning_bind_group_layout`] for bind group 0.
    pub skinning_bind_group_layout: wgpu::BindGroupLayout,
    /// Skinning LBS compute dispatch pipeline.
    pub skinning_pipeline: wgpu::ComputePipeline,
    /// Bind group layout for blendshape compute (`@group(0)`).
    pub blendshape_bind_group_layout: wgpu::BindGroupLayout,
    /// Blendshape delta apply compute pipeline.
    pub blendshape_pipeline: wgpu::ComputePipeline,
}

impl MeshPreprocessPipelines {
    /// Compiles WGSL and creates compute pipelines when the device supports their bindings.
    pub fn new(device: &wgpu::Device, limits: &wgpu::Limits) -> Result<Self, String> {
        validate_deform_limits(limits)?;
        let skin_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("mesh_skinning"),
            source: wgpu::ShaderSource::Wgsl(embedded_wgsl!("mesh_skinning").into()),
        });
        let blend_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("mesh_blendshape"),
            source: wgpu::ShaderSource::Wgsl(embedded_wgsl!("mesh_blendshape").into()),
        });

        let skin_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("mesh_skinning"),
            entries: &skinning_entries(),
        });
        let skin_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("mesh_skinning_layout"),
            bind_group_layouts: &[Some(&skin_bgl)],
            immediate_size: 0,
        });
        let skinning_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("mesh_skinning_pipeline"),
            layout: Some(&skin_layout),
            module: &skin_shader,
            entry_point: Some("skin_main"),
            compilation_options: Default::default(),
            cache: None,
        });
        crate::profiling::note_resource_churn!(ComputePipeline, "mesh_deform::skinning_pipeline");

        let blend_bgl = blendshape_bind_group_layout(device);
        let blend_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("mesh_blendshape_layout"),
            bind_group_layouts: &[Some(&blend_bgl)],
            immediate_size: 0,
        });
        let blendshape_pipeline =
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("mesh_blendshape_scatter_pipeline"),
                layout: Some(&blend_layout),
                module: &blend_shader,
                entry_point: Some("blendshape_scatter_main"),
                compilation_options: Default::default(),
                cache: None,
            });
        crate::profiling::note_resource_churn!(
            ComputePipeline,
            "mesh_deform::blendshape_scatter_pipeline"
        );

        Ok(Self {
            skinning_bind_group_layout: skin_bgl,
            skinning_pipeline,
            blendshape_bind_group_layout: blend_bgl,
            blendshape_pipeline,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn skinning_requires_eleven_storage_bindings_and_one_uniform() {
        let mut limits = wgpu::Limits {
            max_storage_buffers_per_shader_stage: 10,
            max_bindings_per_bind_group: 12,
            ..Default::default()
        };
        assert!(validate_deform_limits(&limits).is_err());
        limits.max_storage_buffers_per_shader_stage = 11;
        assert!(validate_deform_limits(&limits).is_ok());
        limits.max_bindings_per_bind_group = 11;
        assert!(validate_deform_limits(&limits).is_err());
    }

    #[test]
    fn skinning_rejects_unusable_storage_and_dynamic_uniform_limits() {
        let mut limits = wgpu::Limits {
            max_storage_buffers_per_shader_stage: 11,
            max_storage_buffer_binding_size: 255,
            ..Default::default()
        };
        assert!(validate_deform_limits(&limits).is_err());
        limits.max_storage_buffer_binding_size = 256;
        assert!(validate_deform_limits(&limits).is_ok());
        limits.min_uniform_buffer_offset_alignment = 512;
        assert!(validate_deform_limits(&limits).is_err());
    }

    #[test]
    fn deformation_needs_dispatchable_64_thread_groups() {
        let mut limits = wgpu::Limits {
            max_storage_buffers_per_shader_stage: 11,
            max_compute_workgroup_size_x: 63,
            ..Default::default()
        };
        assert!(validate_deform_limits(&limits).is_err());
        limits.max_compute_workgroup_size_x = 64;
        assert!(validate_deform_limits(&limits).is_ok());
        limits.max_compute_workgroups_per_dimension = 0;
        assert!(validate_deform_limits(&limits).is_err());
    }
}
