//! Budget for transient textures kept alive by cached GTAO bind groups.

use std::hash::Hash;
use std::num::NonZeroUsize;

use lru::LruCache;
use parking_lot::Mutex;

use crate::assets::texture::estimate_gpu_texture_bytes;

/// Bound small views as well as the total texture charge for each stage.
const MAX_ENTRIES: usize = 8;

pub(super) trait BindGroupKey: Eq + Hash {
    const MAX_BYTES: u64;
    fn texture_bytes(&self) -> u64;
}

/// Charge all layers of every input, even if another entry references the same allocation.
pub(super) fn texture_bytes(texture: &wgpu::Texture) -> u64 {
    let size = texture.size();
    estimate_gpu_texture_bytes(
        texture.format(),
        size.width,
        size.height,
        texture.mip_level_count(),
    ) * u64::from(size.depth_or_array_layers)
        * u64::from(texture.sample_count())
}

pub(super) struct BindGroups<K> {
    entries: Mutex<LruCache<K, (wgpu::BindGroup, u64)>>,
}

impl<K: BindGroupKey> Default for BindGroups<K> {
    fn default() -> Self {
        let capacity = NonZeroUsize::new(MAX_ENTRIES).unwrap_or(NonZeroUsize::MIN);
        Self {
            entries: Mutex::new(LruCache::new(capacity)),
        }
    }
}

impl<K: BindGroupKey> BindGroups<K> {
    pub(super) fn clear(&self) {
        self.entries.lock().clear();
    }

    pub(super) fn get_or_create(
        &self,
        key: K,
        build: impl FnOnce(&K) -> wgpu::BindGroup,
    ) -> wgpu::BindGroup {
        if let Some((group, _)) = self.entries.lock().get(&key) {
            return group.clone();
        }

        // Build outside the lock so other views can record concurrently.
        let group = build(&key);
        let bytes = key.texture_bytes();
        if bytes > K::MAX_BYTES {
            return group;
        }
        let mut entries = self.entries.lock();
        if let Some((existing, _)) = entries.get(&key) {
            return existing.clone();
        }

        // Only misses walk the small cache. Eviction drops both the key and the group's views.
        let mut used = entries.iter().map(|(_, (_, charge))| *charge).sum::<u64>();
        while used + bytes > K::MAX_BYTES {
            let Some((_, (_, charge))) = entries.pop_lru() else {
                break;
            };
            used -= charge;
        }
        entries.put(key, (group.clone(), bytes));
        drop(entries);
        group
    }
}

#[cfg(test)]
mod tests {
    use super::super::{
        AO_TERM_FORMAT, GtaoMainBindGroupResources, GtaoPipelines, VIEW_DEPTH_FORMAT,
        VIEW_DEPTH_MIP_COUNT,
    };
    use crate::config::GtaoSettings;
    use crate::passes::GTAO_VIEW_NORMAL_FORMAT;
    use crate::render_graph::gpu_cache::create_uniform_buffer;

    fn texture(
        device: &wgpu::Device,
        format: wgpu::TextureFormat,
        width: u32,
        height: u32,
        layers: u32,
    ) -> wgpu::Texture {
        device.create_texture(&wgpu::TextureDescriptor {
            label: None,
            size: wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: layers,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format,
            usage: wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        })
    }

    #[test]
    fn resizing_at_4k_keeps_only_the_latest_main_bind_group() {
        let (device, _queue) = wgpu::Device::noop(&Default::default());
        let pipelines = GtaoPipelines::default();
        let frame_uniforms = create_uniform_buffer(&device, "test-frame", 64);
        let params = pipelines.params.production(&device);
        for width in 3825..=3840 {
            let normals = texture(&device, GTAO_VIEW_NORMAL_FORMAT, width, 2160, 1);
            let levels = std::array::from_fn(|mip| {
                texture(&device, VIEW_DEPTH_FORMAT, width >> mip, 2160 >> mip, 1)
            });
            let bind = || {
                pipelines.main.bind_group(
                    &device,
                    GtaoMainBindGroupResources {
                        multiview_stereo: false,
                        view_depth_mips: levels.each_ref(),
                        view_depth_mip_count: VIEW_DEPTH_MIP_COUNT,
                        view_normals_texture: &normals,
                        frame_uniforms: &frame_uniforms,
                    },
                    params,
                )
            };
            assert_eq!(bind(), bind());
            let entries = pipelines.main.bind_groups.entries.lock();
            assert_eq!(entries.len(), 1);
            let (key, (_, bytes)) = entries.peek_lru().expect("current main group");
            assert_eq!(key.view_normals_texture, normals);
            let charge = *bytes;
            drop(entries);
            let depth_pixels = (0..VIEW_DEPTH_MIP_COUNT)
                .map(|mip| (width >> mip) * (2160 >> mip))
                .sum::<u32>();
            assert_eq!(charge, u64::from(width * 2160 * 8 + depth_pixels * 4));
        }
    }

    #[test]
    fn filter_budget_evicts_cold_inputs_and_skips_oversized_stereo_groups() {
        let (device, _queue) = wgpu::Device::noop(&Default::default());
        let pipelines = GtaoPipelines::default();
        let (params, _) = pipelines.params.denoise(&device, GtaoSettings::default());
        let mono = || texture(&device, AO_TERM_FORMAT, 3840, 2160, 1);
        let edges = mono();
        let bind = |ao: &wgpu::Texture| {
            pipelines
                .denoise
                .bind_group(&device, false, ao, &edges, params)
        };
        let (a, b) = (mono(), mono());
        let first = bind(&a);
        let second = bind(&b);
        assert_eq!(first, bind(&a));
        bind(&mono());
        assert_eq!(first, bind(&a));
        assert_ne!(second, bind(&b));

        let (params, _) = pipelines.params.apply(&device, GtaoSettings::default());
        let stereo = || texture(&device, AO_TERM_FORMAT, 4096, 2160, 2);
        let (ao, edges) = (stereo(), stereo());
        pipelines
            .apply
            .bind_group(&device, true, &ao, &edges, params);
        assert!(pipelines.apply.bind_groups.entries.lock().is_empty());
    }
}
