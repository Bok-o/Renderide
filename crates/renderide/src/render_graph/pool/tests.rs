//! Unit tests for [`super::TransientPool`] keying, free-list reuse, GC, and eviction.

use super::policy::TextureSlotValue;
use super::*;
use crate::render_graph::resources::{BufferSizePolicy, TransientExtent};
use hashbrown::HashMap;

fn tex_key(usage: wgpu::TextureUsages, width: u32, height: u32) -> TextureKey {
    TextureKey {
        format: wgpu::TextureFormat::Rgba8Unorm,
        extent: TransientExtent::Custom { width, height },
        mip_levels: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        array_layers: 1,
        usage_bits: u64::from(usage.bits()),
    }
}

fn buf_key(usage: wgpu::BufferUsages) -> BufferKey {
    BufferKey {
        size_policy: BufferSizePolicy::Fixed(256),
        usage_bits: u64::from(usage.bits()),
    }
}

fn synthetic_limits(max_tex_2d: u32) -> crate::gpu::GpuLimits {
    crate::gpu::GpuLimits::synthetic_for_tests(
        wgpu::Limits {
            max_texture_dimension_2d: max_tex_2d,
            max_texture_dimension_3d: max_tex_2d,
            max_texture_array_layers: 16,
            max_buffer_size: 1024,
            ..Default::default()
        },
        wgpu::Features::empty(),
        HashMap::new(),
    )
}

fn synthetic_limits_with_format(
    format: wgpu::TextureFormat,
    allowed_usages: wgpu::TextureUsages,
    flags: wgpu::TextureFormatFeatureFlags,
) -> crate::gpu::GpuLimits {
    let mut format_features = HashMap::new();
    format_features.insert(
        format,
        wgpu::TextureFormatFeatures {
            allowed_usages,
            flags,
        },
    );
    crate::gpu::GpuLimits::synthetic_for_tests(
        wgpu::Limits {
            max_texture_dimension_2d: 4096,
            max_texture_dimension_3d: 4096,
            max_texture_array_layers: 16,
            max_buffer_size: 1024,
            ..Default::default()
        },
        wgpu::Features::empty(),
        format_features,
    )
}

#[test]
fn matching_descriptor_reuses_physical_texture() {
    let mut pool = TransientPool::new();
    let key = tex_key(wgpu::TextureUsages::RENDER_ATTACHMENT, 64, 64);
    let first = pool.acquire_texture(key);
    pool.release_texture(first);
    let second = pool.acquire_texture(key);
    assert_eq!(first, second);
    assert_eq!(pool.metrics().texture_hits, 1);
}

#[test]
fn different_usages_produce_different_slots() {
    let mut pool = TransientPool::new();
    let a = pool.acquire_texture(tex_key(wgpu::TextureUsages::RENDER_ATTACHMENT, 64, 64));
    pool.release_texture(a);
    let b = pool.acquire_texture(tex_key(wgpu::TextureUsages::TEXTURE_BINDING, 64, 64));
    assert_ne!(a, b);
}

#[test]
fn gc_tick_releases_after_threshold_generations() {
    let mut pool = TransientPool::new();
    let key = tex_key(wgpu::TextureUsages::RENDER_ATTACHMENT, 64, 64);
    let id = pool.acquire_texture(key);
    pool.release_texture(id);
    pool.begin_generation();
    pool.begin_generation();
    pool.gc_tick(0);
    assert!(pool.textures.free.is_empty());
    let next = pool.acquire_texture(key);
    assert_eq!(id, next);
    assert_eq!(pool.metrics().texture_misses, 2);
    assert_eq!(pool.metrics().texture_cache.evictions, 1);
}

#[test]
fn continuous_resize_recycles_slots_and_prunes_obsolete_extents() {
    let mut pool = TransientPool::new();
    let fixed = tex_key(wgpu::TextureUsages::TEXTURE_BINDING, 128, 128);
    for width in 3840..3940 {
        pool.begin_generation();
        let a = pool.acquire_texture(fixed);
        let b = pool.acquire_texture(TextureKey {
            format: wgpu::TextureFormat::Rgba16Float,
            ..tex_key(wgpu::TextureUsages::RENDER_ATTACHMENT, width, 2160)
        });
        pool.release_texture(a);
        pool.release_texture(b);
        pool.gc_tick(120);
    }
    assert_eq!(pool.metrics().texture_hits, 99);
    // Obsolete widths are bounded by the extent age window and the free byte budget, and
    // retired slots are recycled instead of growing the entry table once per width.
    let free_bytes: u64 = pool
        .textures
        .entries
        .iter()
        .filter(|e| e.state == SlotState::Free)
        .map(|e| e.value.estimated_bytes)
        .sum();
    assert!(free_bytes <= FREE_TEXTURE_BUDGET_BYTES);
    assert!(pool.textures.entries.len() <= UNUSED_EXTENT_MAX_AGE as usize + 3);
    assert!(!pool.textures.vacant.is_empty());
}

#[test]
fn extent_tracking_includes_layers_and_recharges_recycled_slots() {
    let mut pool = TransientPool::new();
    let single = tex_key(wgpu::TextureUsages::RENDER_ATTACHMENT, 32, 32);
    let layered = TextureKey {
        array_layers: 4,
        ..single
    };
    let old = pool.acquire_texture(layered);
    pool.release_texture(old);
    for _ in 0..=UNUSED_EXTENT_MAX_AGE {
        pool.begin_generation();
        let id = pool.acquire_texture(single);
        pool.release_texture(id);
        pool.gc_tick(120);
    }
    assert_eq!(pool.textures.vacant, [old]);
    let replacement = tex_key(wgpu::TextureUsages::RENDER_ATTACHMENT, 16, 16);
    assert_eq!(pool.acquire_texture(replacement), old);
    assert_eq!(
        pool.textures.value(old).estimated_bytes,
        replacement.estimated_bytes()
    );
}

#[test]
fn texture_budget_prioritizes_recent_releases_and_protects_pending_submits() {
    let mut pool = TransientPool::new();
    let key = tex_key(wgpu::TextureUsages::RENDER_ATTACHMENT, 64, 64);
    let pending = pool.acquire_texture(key);
    let old = pool.acquire_texture(key);
    pool.release_texture(old);
    pool.begin_generation();
    let recent_key = tex_key(wgpu::TextureUsages::TEXTURE_BINDING, 64, 64);
    let recent = pool.acquire_texture(recent_key);
    pool.release_texture(recent);
    pool.gc_textures(120, key.estimated_bytes());
    assert!(!pool.textures.free.contains_key(&key));
    assert_eq!(pool.textures.vacant, [old]);
    assert_eq!(pool.acquire_texture(recent_key), recent);
    pool.gc_textures(0, 0);
    assert_eq!(pool.textures.entries[pending].state, SlotState::Leased);
    pool.release_texture(pending);
    assert_eq!(pool.acquire_texture(key), pending);
}

#[test]
fn oversized_texture_is_retired_even_when_just_released() {
    let mut pool = TransientPool::new();
    let key = TextureKey {
        format: wgpu::TextureFormat::Rgba16Float,
        sample_count: 4,
        array_layers: 2,
        ..tex_key(wgpu::TextureUsages::RENDER_ATTACHMENT, 4096, 2160)
    };
    assert_eq!(key.estimated_bytes(), 4096 * 2160 * 8 * 4 * 2);
    let id = pool.acquire_texture(key);
    pool.release_texture(id);
    pool.gc_tick(120);
    assert_eq!(pool.textures.vacant, [id]);
    assert!(pool.textures.free.is_empty());
}

#[test]
fn texture_budget_counts_mips_depth_and_compressed_blocks() {
    let mut key = tex_key(wgpu::TextureUsages::TEXTURE_BINDING, 8, 4);
    key.format = wgpu::TextureFormat::Depth24PlusStencil8;
    key.mip_levels = 3;
    key.array_layers = 4;
    assert_eq!(key.estimated_bytes(), (8 * 4 + 4 * 2 + 2) * 4 * 4);
    key.format = wgpu::TextureFormat::Rgba8Unorm;
    key.dimension = wgpu::TextureDimension::D3;
    assert_eq!(key.estimated_bytes(), (8 * 4 * 4 + 4 * 2 * 2 + 2) * 4);
    key.format = wgpu::TextureFormat::Bc1RgbaUnorm;
    key.dimension = wgpu::TextureDimension::D2;
    assert_eq!(key.estimated_bytes(), (2 + 1 + 1) * 8 * 4);
}

#[test]
fn aborted_generation_releases_only_its_own_leases() {
    let mut pool = TransientPool::new();
    let key = tex_key(wgpu::TextureUsages::RENDER_ATTACHMENT, 64, 64);
    let buffer = buf_key(wgpu::BufferUsages::COPY_DST);
    let pending = pool.acquire_texture(key);
    pool.begin_generation();
    let id = pool.acquire_texture(key);
    let buf = pool.acquire_buffer(buffer);
    pool.abort_generation();
    assert_eq!(pool.acquire_texture(key), id);
    assert_eq!(pool.acquire_buffer(buffer), buf);
    assert_eq!(pool.textures.entries[pending].state, SlotState::Leased);
}

#[test]
fn explicit_eviction_and_buffer_expiry_recycle_slots_once() {
    let mut pool = TransientPool::new();
    let key = tex_key(wgpu::TextureUsages::RENDER_ATTACHMENT, 64, 64);
    let id = pool.acquire_texture(key);
    pool.release_texture(id);
    pool.evict_texture_keys_where(|_| true);
    pool.evict_texture_keys_where(|_| true);
    assert_eq!(pool.textures.vacant, [id]);
    assert_eq!(pool.acquire_texture(key), id);
    assert_ne!(pool.acquire_texture(key), id);

    let buffer = pool.acquire_buffer(buf_key(wgpu::BufferUsages::COPY_DST));
    pool.release_buffer(buffer);
    pool.begin_generation();
    pool.gc_tick(0);
    assert!(pool.buffers.free.is_empty());
    assert_eq!(
        pool.acquire_buffer(buf_key(wgpu::BufferUsages::COPY_SRC)),
        buffer
    );
}

#[test]
fn viewport_resize_invalidates_backbuffer_sized_slots() {
    let mut pool = TransientPool::new();
    let a_key = tex_key(wgpu::TextureUsages::RENDER_ATTACHMENT, 64, 64);
    let b_key = tex_key(wgpu::TextureUsages::RENDER_ATTACHMENT, 128, 64);
    let a = pool.acquire_texture(a_key);
    pool.release_texture(a);
    let b = pool.acquire_texture(b_key);
    assert_ne!(a, b);
}

#[test]
fn pool_metrics_count_hits_and_misses() {
    let mut pool = TransientPool::new();
    let t_key = tex_key(wgpu::TextureUsages::RENDER_ATTACHMENT, 64, 64);
    let b_key = buf_key(wgpu::BufferUsages::COPY_DST);
    let t = pool.acquire_texture(t_key);
    pool.release_texture(t);
    let _ = pool.acquire_texture(t_key);
    let b = pool.acquire_buffer(b_key);
    pool.release_buffer(b);
    let _ = pool.acquire_buffer(b_key);
    let metrics = pool.metrics();
    assert_eq!(metrics.texture_misses, 1);
    assert_eq!(metrics.texture_hits, 1);
    assert_eq!(metrics.buffer_misses, 1);
    assert_eq!(metrics.buffer_hits, 1);
}

#[test]
fn texture_slot_clear_bumps_resource_generation_when_resources_were_attached() {
    let mut slot = TextureSlotValue::default();
    let initial = slot.resource_generation;

    slot.clear();
    assert_eq!(slot.resource_generation, initial);

    slot.resource_generation = 7;
    slot.resources_attached = true;
    slot.clear();

    assert_ne!(slot.resource_generation, 7);
    assert!(!slot.resources_attached);
}

#[test]
fn gc_drops_gpu_texture_slots_for_stale_msaa_keys() {
    let mut pool = TransientPool::new();
    let base = tex_key(wgpu::TextureUsages::RENDER_ATTACHMENT, 64, 64);
    let mut k1 = base;
    k1.sample_count = 1;
    let mut k4 = base;
    k4.sample_count = 4;
    let mut k8 = base;
    k8.sample_count = 8;

    let id1 = pool.acquire_texture(k1);
    let id4 = pool.acquire_texture(k4);
    let id8 = pool.acquire_texture(k8);
    pool.release_texture(id1);
    pool.release_texture(id4);
    pool.release_texture(id8);

    for _ in 0..4 {
        pool.begin_generation();
    }
    pool.gc_tick(0);

    let m = pool.metrics();
    assert_eq!(
        m.retained_textures, 0,
        "dead slots should not count as retained GPU textures"
    );

    assert!(pool.textures.free.is_empty());
    assert_eq!(pool.textures.vacant.len(), 3);
    let _ = pool.acquire_texture(k1);
    assert_eq!(pool.metrics().texture_misses, 4);
    assert_eq!(pool.textures.entries.len(), 3);
}

#[test]
fn texture_validation_rejects_mip_count_that_exceeds_extent() {
    let limits = synthetic_limits(4096);
    let mut key = tex_key(wgpu::TextureUsages::TEXTURE_BINDING, 8, 8);
    key.mip_levels = 5;
    assert!(matches!(
        validate_texture_key(
            &limits,
            key,
            "too-many-mips",
            wgpu::TextureUsages::TEXTURE_BINDING,
        ),
        Err(TransientPoolError::TextureExceedsLimits { .. })
    ));

    key.mip_levels = 4;
    assert!(
        validate_texture_key(
            &limits,
            key,
            "valid-mips",
            wgpu::TextureUsages::TEXTURE_BINDING
        )
        .is_ok()
    );
}

#[test]
fn texture_validation_rejects_unsupported_format_usage() {
    let limits = synthetic_limits_with_format(
        wgpu::TextureFormat::R32Float,
        wgpu::TextureUsages::TEXTURE_BINDING,
        wgpu::TextureFormatFeatureFlags::empty(),
    );
    let key = TextureKey {
        format: wgpu::TextureFormat::R32Float,
        ..tex_key(
            wgpu::TextureUsages::STORAGE_BINDING | wgpu::TextureUsages::TEXTURE_BINDING,
            64,
            64,
        )
    };

    assert!(matches!(
        validate_texture_key(
            &limits,
            key,
            "unsupported-storage",
            wgpu::TextureUsages::STORAGE_BINDING | wgpu::TextureUsages::TEXTURE_BINDING,
        ),
        Err(TransientPoolError::TextureUnsupportedUsage { .. })
    ));
}

#[test]
fn texture_validation_rejects_unsupported_sample_count() {
    let limits = synthetic_limits_with_format(
        wgpu::TextureFormat::Rgba8Unorm,
        wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
        wgpu::TextureFormatFeatureFlags::empty(),
    );
    let mut key = tex_key(wgpu::TextureUsages::RENDER_ATTACHMENT, 64, 64);
    key.sample_count = 4;

    assert!(matches!(
        validate_texture_key(
            &limits,
            key,
            "unsupported-msaa",
            wgpu::TextureUsages::RENDER_ATTACHMENT,
        ),
        Err(TransientPoolError::TextureUnsupportedSampleCount { .. })
    ));
}

#[test]
fn oom_discards_free_slots_and_retires_pending_slots_only_on_release() {
    let mut pool = TransientPool::new();
    let key = tex_key(wgpu::TextureUsages::RENDER_ATTACHMENT, 32, 32);
    let pending = pool.acquire_texture(key);
    let free = pool.acquire_texture(key);
    let buffer = pool.acquire_buffer(buf_key(wgpu::BufferUsages::STORAGE));
    pool.release_texture(free);
    pool.invalidate_after_oom();
    pool.invalidate_after_oom();
    assert_eq!(pool.textures.entries[free].state, SlotState::Vacant);
    assert_eq!(pool.acquire_texture(key), free);
    assert_ne!(pool.textures.entries[pending].value.estimated_bytes, 0);
    pool.release_texture(pending);
    pool.release_buffer(buffer);
    assert_eq!(pool.textures.entries[pending].state, SlotState::Vacant);
    assert_eq!(pool.textures.entries[pending].value.estimated_bytes, 0);
    assert_eq!(pool.buffers.entries[buffer].state, SlotState::Vacant);
    pool.release_texture(free);
    assert_eq!(pool.acquire_texture(key), free);
}
