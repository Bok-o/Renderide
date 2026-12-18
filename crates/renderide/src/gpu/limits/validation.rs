//! GPU limits validation policy.
//!
//! Pure policy: given a [`wgpu::Device`] and [`wgpu::Adapter`], either build a
//! [`GpuLimits`] snapshot or reject the device with a [`GpuLimitsError::Requirement`].
//! Callers go through [`GpuLimits::try_new`] in `super`, which forwards into [`try_new`]
//! here -- keeping the public entry point byte-identical with prior call sites in
//! [`crate::gpu::context::GpuContext`].

use std::sync::Arc;

use hashbrown::HashMap;

use super::{GpuLimits, GpuLimitsError};

/// Per-draw row size in bytes; must match [`crate::mesh_deform::PER_DRAW_UNIFORM_STRIDE`].
pub(super) const PER_DRAW_UNIFORM_STRIDE: usize = crate::mesh_deform::PER_DRAW_UNIFORM_STRIDE;
/// Initial slab row count; must match [`crate::mesh_deform::INITIAL_PER_DRAW_UNIFORM_SLOTS`].
pub(super) const INITIAL_PER_DRAW_UNIFORM_SLOTS: usize =
    crate::mesh_deform::INITIAL_PER_DRAW_UNIFORM_SLOTS;

/// Slab rows must fit the allocation, the binding, and the draw path's 32-bit addressing.
pub(super) fn per_draw_slab_slots(limits: &wgpu::Limits, supports_base_instance: bool) -> usize {
    let stride = PER_DRAW_UNIFORM_STRIDE as u64;
    let bytes = limits
        .max_storage_buffer_binding_size
        .min(limits.max_buffer_size)
        .min(isize::MAX as u64);
    let addressable_rows = if supports_base_instance {
        u64::from(u32::MAX)
    } else {
        // Only the starting byte of the last row must fit the dynamic offset.
        u64::from(u32::MAX) / stride + 1
    };
    (bytes / stride).min(addressable_rows) as usize
}

/// Builds a [`GpuLimits`] snapshot from a device and adapter (downlevel flags from `adapter`).
///
/// Fails when core WebGPU-style minimums for this codebase are not met (bind groups, storage
/// binding size for the per-draw slab, texture dimensions).
pub(super) fn try_new(
    device: &wgpu::Device,
    adapter: &wgpu::Adapter,
) -> Result<Arc<GpuLimits>, GpuLimitsError> {
    let wgpu_limits = device.limits();
    let features = device.features();
    let down = adapter.get_downlevel_capabilities();

    validate_wgpu_minimums(&wgpu_limits)?;

    // Non-WebGPU-compliant stacks (e.g. some GLES/WebGL paths) may not implement `first_instance`
    // for `draw_indexed` batching the same way; disable merged instance batches there.
    // wgpu 29 removed the dedicated BASE_INSTANCE DownlevelFlag; is_webgpu_compliant() is the
    // correct proxy.
    let supports_base_instance = down.is_webgpu_compliant();
    let supports_multiview = features.contains(wgpu::Features::MULTIVIEW);
    let supports_float32_filterable = features.contains(wgpu::Features::FLOAT32_FILTERABLE);
    let texture_compression_features = features
        & (wgpu::Features::TEXTURE_COMPRESSION_BC
            | wgpu::Features::TEXTURE_COMPRESSION_BC_SLICED_3D
            | wgpu::Features::TEXTURE_COMPRESSION_ETC2
            | wgpu::Features::TEXTURE_COMPRESSION_ASTC);

    let max_per_draw_slab_slots = per_draw_slab_slots(&wgpu_limits, supports_base_instance);

    let limits = GpuLimits {
        wgpu: wgpu_limits,
        supports_base_instance,
        supports_multiview,
        supports_float32_filterable,
        texture_compression_features,
        max_per_draw_slab_slots,
        features,
        texture_format_features: collect_texture_format_features(adapter, features, down.flags),
    };

    logger::info!(
        "GPU limits: max_texture_2d={} max_buffer={} max_storage_binding={} max_compute_wg_per_dim={} max_samplers_stage={} max_sampled_textures_stage={} base_instance={} multiview={}",
        limits.wgpu.max_texture_dimension_2d,
        limits.wgpu.max_buffer_size,
        limits.wgpu.max_storage_buffer_binding_size,
        limits.wgpu.max_compute_workgroups_per_dimension,
        limits.wgpu.max_samplers_per_shader_stage,
        limits.wgpu.max_sampled_textures_per_shader_stage,
        supports_base_instance,
        supports_multiview
    );

    Ok(Arc::new(limits))
}

fn collect_texture_format_features(
    adapter: &wgpu::Adapter,
    features: wgpu::Features,
    downlevel_flags: wgpu::DownlevelFlags,
) -> HashMap<wgpu::TextureFormat, wgpu::TextureFormatFeatures> {
    tracked_texture_formats()
        .into_iter()
        .map(|format| {
            (
                format,
                effective_texture_format_features(adapter, format, features, downlevel_flags),
            )
        })
        .collect()
}

fn effective_texture_format_features(
    adapter: &wgpu::Adapter,
    format: wgpu::TextureFormat,
    features: wgpu::Features,
    downlevel_flags: wgpu::DownlevelFlags,
) -> wgpu::TextureFormatFeatures {
    let use_adapter_features = features
        .contains(wgpu::Features::TEXTURE_ADAPTER_SPECIFIC_FORMAT_FEATURES)
        || !downlevel_flags.contains(wgpu::DownlevelFlags::WEBGPU_TEXTURE_FORMAT_SUPPORT);
    if !use_adapter_features {
        return format.guaranteed_format_features(features);
    }

    let mut format_features = adapter.get_texture_format_features(format);
    if matches!(
        format,
        wgpu::TextureFormat::R32Float
            | wgpu::TextureFormat::Rg32Float
            | wgpu::TextureFormat::Rgba32Float
    ) && !features.contains(wgpu::Features::FLOAT32_FILTERABLE)
    {
        format_features
            .flags
            .set(wgpu::TextureFormatFeatureFlags::FILTERABLE, false);
    }
    format_features
}

fn tracked_texture_formats() -> [wgpu::TextureFormat; 14] {
    [
        wgpu::TextureFormat::R8Unorm,
        wgpu::TextureFormat::R16Float,
        wgpu::TextureFormat::R32Float,
        wgpu::TextureFormat::Rgba8Unorm,
        wgpu::TextureFormat::Rgba8UnormSrgb,
        wgpu::TextureFormat::Bgra8Unorm,
        wgpu::TextureFormat::Bgra8UnormSrgb,
        wgpu::TextureFormat::Rgba16Float,
        wgpu::TextureFormat::Rg11b10Ufloat,
        wgpu::TextureFormat::Depth16Unorm,
        wgpu::TextureFormat::Depth24Plus,
        wgpu::TextureFormat::Depth24PlusStencil8,
        wgpu::TextureFormat::Depth32Float,
        wgpu::TextureFormat::Depth32FloatStencil8,
    ]
}

fn validate_wgpu_minimums(l: &wgpu::Limits) -> Result<(), GpuLimitsError> {
    if l.max_bind_groups < 4 {
        return Err(GpuLimitsError::Requirement(
            "max_bind_groups must be at least 4 (frame / material / per-draw / ...)",
        ));
    }
    if l.max_texture_dimension_2d < 1024 {
        return Err(GpuLimitsError::Requirement(
            "max_texture_dimension_2d must be at least 1024",
        ));
    }
    let min_slab = (INITIAL_PER_DRAW_UNIFORM_SLOTS * PER_DRAW_UNIFORM_STRIDE) as u64;
    if l.max_storage_buffer_binding_size.min(l.max_buffer_size) < min_slab {
        return Err(GpuLimitsError::Requirement(
            "buffer and storage binding limits must fit initial per-draw slab (131072 bytes)",
        ));
    }
    if l.min_storage_buffer_offset_alignment > PER_DRAW_UNIFORM_STRIDE as u32 {
        return Err(GpuLimitsError::Requirement(
            "min_storage_buffer_offset_alignment must be <= 512 (per-draw slab stride)",
        ));
    }
    if l.min_uniform_buffer_offset_alignment > PER_DRAW_UNIFORM_STRIDE as u32 {
        return Err(GpuLimitsError::Requirement(
            "min_uniform_buffer_offset_alignment must be <= 512 (per-draw slab stride)",
        ));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::{PER_DRAW_UNIFORM_STRIDE, per_draw_slab_slots, validate_wgpu_minimums};

    #[test]
    fn max_per_draw_slots_formula() {
        let mut limits = wgpu::Limits {
            max_storage_buffer_binding_size: 128 * 1024 * 1024,
            ..Default::default()
        };
        assert_eq!(per_draw_slab_slots(&limits, true), 262_144);
        limits.max_buffer_size = (3 * PER_DRAW_UNIFORM_STRIDE - 1) as u64;
        assert_eq!(per_draw_slab_slots(&limits, false), 2);
        assert!(validate_wgpu_minimums(&limits).is_err());
    }

    #[test]
    #[cfg(target_pointer_width = "64")]
    fn downlevel_slab_never_wraps_a_dynamic_offset() {
        let limits = wgpu::Limits {
            max_storage_buffer_binding_size: 1 << 33,
            max_buffer_size: 1 << 33,
            ..Default::default()
        };
        let rows = per_draw_slab_slots(&limits, false);
        assert_eq!(rows * PER_DRAW_UNIFORM_STRIDE, 1 << 32);
        assert_eq!(per_draw_slab_slots(&limits, true), rows * 2);
    }

    #[test]
    fn validate_minimums_rejects_insufficient_core_limits() {
        let mut l = wgpu::Limits {
            max_bind_groups: 3,
            max_texture_dimension_2d: 4096,
            max_storage_buffer_binding_size: 65_536,
            ..Default::default()
        };
        assert!(validate_wgpu_minimums(&l).is_err());

        l.max_bind_groups = 4;
        l.max_texture_dimension_2d = 1023;
        assert!(validate_wgpu_minimums(&l).is_err());

        l.max_texture_dimension_2d = 4096;
        l.max_storage_buffer_binding_size =
            (super::INITIAL_PER_DRAW_UNIFORM_SLOTS * PER_DRAW_UNIFORM_STRIDE - 1) as u64;
        assert!(validate_wgpu_minimums(&l).is_err());
    }

    #[test]
    fn validate_minimums_rejects_alignment_larger_than_per_draw_stride() {
        let mut l = wgpu::Limits {
            max_bind_groups: 4,
            max_texture_dimension_2d: 4096,
            max_storage_buffer_binding_size: (super::INITIAL_PER_DRAW_UNIFORM_SLOTS
                * PER_DRAW_UNIFORM_STRIDE) as u64,
            min_storage_buffer_offset_alignment: 1024,
            ..Default::default()
        };
        assert!(validate_wgpu_minimums(&l).is_err());

        l.min_storage_buffer_offset_alignment = 512;
        l.min_uniform_buffer_offset_alignment = 1024;
        assert!(validate_wgpu_minimums(&l).is_err());

        l.min_uniform_buffer_offset_alignment = 512;
        assert!(validate_wgpu_minimums(&l).is_ok());
    }
}
