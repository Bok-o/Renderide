//! Shadow-atlas allocation policy shared by planning and GPU resource synchronization.

use crate::gpu::GpuLimits;

/// Maximum resident realtime shadow atlas allocation in bytes.
pub(in crate::backend) const SHADOW_ATLAS_MAX_BYTES: u64 = 512 * 1024 * 1024;

const SHADOW_ATLAS_CONSERVATIVE_BYTES_PER_TEXEL: u64 = 4;

/// Wait for sustained demand before trading spare atlas layers for higher resolution.
pub(in crate::backend) const SHADOW_RESOLUTION_PROMOTION_FRAMES: u32 = 30;

/// Current allocation and any pending trade of spare layers for resolution.
pub(in crate::backend) struct ShadowAtlasCapacity {
    /// Edge length of each allocated layer.
    pub(in crate::backend) resolution: u32,
    /// Allocated layers, including spare capacity for intermittent lights.
    pub(in crate::backend) layers: u32,
    pending_promotion: Option<(u32, u32)>,
    stable_frames: u32,
}

impl ShadowAtlasCapacity {
    /// Starts with the one-layer fallback atlas.
    pub(in crate::backend) fn new(resolution: u32) -> Self {
        Self {
            resolution,
            layers: 1,
            pending_promotion: None,
            stable_frames: 0,
        }
    }

    /// Returns whether the backing texture needs to be replaced.
    pub(in crate::backend) fn update(
        &mut self,
        limits: &GpuLimits,
        requested_resolution: u32,
        layers: u32,
        format: wgpu::TextureFormat,
    ) -> bool {
        if requested_resolution <= self.resolution && layers <= self.layers {
            self.pending_promotion = None;
            self.stable_frames = 0;
            return false;
        }
        let resolution =
            clamp_shadow_atlas_resolution(limits, requested_resolution, layers, format);
        let grown_layers = self.layers.max(layers);
        let grown_resolution = clamp_shadow_atlas_resolution(
            limits,
            self.resolution.max(resolution),
            grown_layers,
            format,
        );

        // New layers are needed immediately. Only a resolution increase that would
        // evict spare layers must wait, e.g. when a point light leaves the frustum.
        let next = if grown_resolution < resolution {
            let target = (resolution, layers);
            if self.pending_promotion != Some(target) {
                self.pending_promotion = Some(target);
                self.stable_frames = 0;
            }
            self.stable_frames += 1;
            if self.stable_frames < SHADOW_RESOLUTION_PROMOTION_FRAMES {
                return false;
            }
            target
        } else {
            (grown_resolution, grown_layers)
        };
        self.pending_promotion = None;
        self.stable_frames = 0;
        let changed = next != (self.resolution, self.layers);
        (self.resolution, self.layers) = next;
        changed
    }
}

/// Clamps a shadow atlas edge to device dimensions and the internal atlas allocation budget.
#[must_use]
pub(in crate::backend) fn clamp_shadow_atlas_resolution(
    limits: &GpuLimits,
    requested_resolution: u32,
    layers: u32,
    format: wgpu::TextureFormat,
) -> u32 {
    clamp_shadow_atlas_resolution_for_texel_size(
        limits,
        requested_resolution,
        layers,
        shadow_atlas_format_bytes_per_texel(format),
    )
}

fn clamp_shadow_atlas_resolution_for_texel_size(
    limits: &GpuLimits,
    requested_resolution: u32,
    layers: u32,
    bytes_per_texel: u64,
) -> u32 {
    let device_cap = limits.max_texture_dimension_2d().max(1);
    let budget_cap = shadow_atlas_budget_resolution_cap(layers, bytes_per_texel);
    requested_resolution.max(1).min(device_cap).min(budget_cap)
}

const fn shadow_atlas_format_bytes_per_texel(format: wgpu::TextureFormat) -> u64 {
    match format {
        wgpu::TextureFormat::Depth16Unorm => 2,
        wgpu::TextureFormat::Depth24Plus | wgpu::TextureFormat::Depth32Float => 4,
        _ => SHADOW_ATLAS_CONSERVATIVE_BYTES_PER_TEXEL,
    }
}

fn shadow_atlas_budget_resolution_cap(layers: u32, bytes_per_texel: u64) -> u32 {
    let layer_count = u64::from(layers.max(1));
    let texel_bytes = bytes_per_texel.max(1);
    let texels_per_layer = SHADOW_ATLAS_MAX_BYTES / layer_count / texel_bytes;
    floor_sqrt_u64(texels_per_layer).max(1)
}

fn floor_sqrt_u64(value: u64) -> u32 {
    if value == 0 {
        return 0;
    }
    let mut root = (value as f64).sqrt() as u64;
    while root < u64::from(u32::MAX) {
        let next = root + 1;
        if next > value / next {
            break;
        }
        root = next;
    }
    while root > value / root {
        root -= 1;
    }
    root.min(u64::from(u32::MAX)) as u32
}

#[cfg(test)]
mod tests {
    use hashbrown::HashMap;

    use super::clamp_shadow_atlas_resolution;

    fn limits(max_texture_dimension_2d: u32) -> crate::gpu::GpuLimits {
        crate::gpu::GpuLimits::synthetic_for_tests(
            wgpu::Limits {
                max_texture_dimension_2d,
                ..Default::default()
            },
            wgpu::Features::empty(),
            HashMap::new(),
        )
    }

    #[test]
    fn shadow_atlas_budget_allows_four_ultra_depth32_layers() {
        let limits = limits(8192);

        assert_eq!(
            clamp_shadow_atlas_resolution(&limits, 4096, 4, wgpu::TextureFormat::Depth32Float),
            4096
        );
    }

    #[test]
    fn shadow_atlas_budget_clamps_many_depth32_layers() {
        let limits = limits(8192);

        assert_eq!(
            clamp_shadow_atlas_resolution(&limits, 4096, 16, wgpu::TextureFormat::Depth32Float),
            2896
        );
    }

    #[test]
    fn shadow_atlas_budget_accounts_for_depth16_texel_size() {
        let limits = limits(8192);

        assert_eq!(
            clamp_shadow_atlas_resolution(&limits, 4096, 16, wgpu::TextureFormat::Depth16Unorm),
            4096
        );
    }

    #[test]
    fn shadow_atlas_budget_respects_device_texture_limit() {
        let limits = limits(2048);

        assert_eq!(
            clamp_shadow_atlas_resolution(&limits, 4096, 1, wgpu::TextureFormat::Depth32Float),
            2048
        );
    }
}
