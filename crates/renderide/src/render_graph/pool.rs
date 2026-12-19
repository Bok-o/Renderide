//! Transient resource pool: keying, hit/miss accounting, free-list reuse, and GC.
//!
//! [`TransientPool`] is the public face used by the executor. Internally it composes two
//! instances of the generic [`Pool`] -- one keyed by [`TextureKey`] (storing
//! [`policy::TextureSlotValue`]) and one keyed by [`BufferKey`] (storing
//! [`policy::BufferSlotValue`]). The shared LRU + free-list bookkeeping lives on [`Pool`]; the
//! GPU-resource construction, validation against device limits, and lease wrapping live on
//! [`TransientPool`] methods.

mod leases;
mod metrics;
mod policy;
mod validate;

pub use metrics::TransientPoolMetrics;
pub use policy::{BufferKey, TextureKey};

use leases::{buffer_lease_from_entry, saturating_usize, texture_lease_from_entry};
use validate::validate_texture_key;

use hashbrown::{HashMap, HashSet};

use crate::gpu_resource::{CacheCounters, CacheStats, TextureViewCache};
use std::sync::Arc;

use policy::{
    BufferKind, BufferSlotValue, PoolKind, TextureKind, TextureSlotValue, create_buffer,
    create_texture_and_view, texture_key_dims,
};

/// Only released textures count against this limit. Pending submits still own their leases.
const FREE_TEXTURE_BUDGET_BYTES: u64 = 512 * 1024 * 1024;
/// Allow a gap between renders of the same size (offscreen cameras and probes can run less often
/// than every graph execution) without retaining an entire resize history; the byte budget
/// bounds what a burst of resizes can keep alive inside this window.
const UNUSED_EXTENT_MAX_AGE: u64 = 30;

/// Failure to build a [`PooledTextureLease`] or [`PooledBufferLease`] from pool entries.
#[derive(Debug, thiserror::Error)]
pub enum TransientPoolError {
    /// GPU texture or view was not attached before leasing.
    #[error("transient pool texture entry {pool_id} missing GPU texture or view")]
    MissingTextureResources {
        /// Pool index.
        pool_id: usize,
    },
    /// GPU buffer was not attached before leasing.
    #[error("transient pool buffer entry {pool_id} missing GPU buffer")]
    MissingBuffer {
        /// Pool index.
        pool_id: usize,
    },
    /// Requested texture dimensions exceed device limits.
    #[error(
        "transient texture {label} {width}x{height}x{layers} mips={mip_levels} exceeds device limits"
    )]
    TextureExceedsLimits {
        /// Texture label.
        label: &'static str,
        /// Width in pixels.
        width: u32,
        /// Height in pixels.
        height: u32,
        /// Array layer count (or depth for 3D).
        layers: u32,
        /// Mip level count.
        mip_levels: u32,
    },
    /// Requested texture format/usage combination is unsupported by this device.
    #[error(
        "transient texture {label} format {format:?} usage {usage:?} is unsupported by this device"
    )]
    TextureUnsupportedUsage {
        /// Texture label.
        label: &'static str,
        /// Texture format.
        format: wgpu::TextureFormat,
        /// Requested usage bits.
        usage: wgpu::TextureUsages,
    },
    /// Requested texture sample count is unsupported by this device for the texture format.
    #[error(
        "transient texture {label} format {format:?} sample_count={sample_count} is unsupported by this device"
    )]
    TextureUnsupportedSampleCount {
        /// Texture label.
        label: &'static str,
        /// Texture format.
        format: wgpu::TextureFormat,
        /// Requested sample count.
        sample_count: u32,
    },
    /// Requested buffer size exceeds device limits.
    #[error("transient buffer {label} size={size} exceeds device limits (max_buffer_size={max})")]
    BufferExceedsLimits {
        /// Buffer label.
        label: &'static str,
        /// Requested size in bytes.
        size: u64,
        /// Device cap (`max_buffer_size`).
        max: u64,
    },
}

/// Runtime texture borrowed from the transient pool by handle clone.
#[derive(Debug)]
pub struct PooledTextureLease {
    /// Pool entry id to release after the frame.
    pub pool_id: usize,
    /// Texture handle.
    pub texture: wgpu::Texture,
    /// Default full-resource texture view.
    pub view: wgpu::TextureView,
    /// Compatible derived-view cache owned by the transient pool slot.
    pub view_cache: Arc<TextureViewCache>,
    /// Resource generation for the backing texture.
    pub resource_generation: u64,
}

/// Runtime buffer borrowed from the transient pool by handle clone.
#[derive(Debug)]
pub struct PooledBufferLease {
    /// Pool entry id to release after the frame.
    pub pool_id: usize,
    /// Buffer handle.
    pub buffer: wgpu::Buffer,
}

/// One pool slot: the alias key, the cached value, and the generation when it was last used.
#[derive(Debug)]
struct Entry<P: PoolKind> {
    key: P::Key,
    value: P::Value,
    last_used_generation: u64,
    state: SlotState,
}

#[derive(Debug, PartialEq, Eq)]
enum SlotState {
    Leased,
    DiscardOnRelease,
    Free,
    Vacant,
}

/// Generic LRU + free-list pool keyed by `P::Key` over values of type `P::Value`.
///
/// A free slot retains the resource for an exact-key hit. A vacant slot can be reassigned
/// to any key without moving entries that are still leased by pending submissions.
#[derive(Debug)]
struct Pool<P: PoolKind> {
    entries: Vec<Entry<P>>,
    free: HashMap<P::Key, Vec<usize>>,
    vacant: Vec<usize>,
    counters: CacheCounters,
}

impl<P: PoolKind> Default for Pool<P> {
    fn default() -> Self {
        Self {
            entries: Vec::new(),
            free: HashMap::new(),
            vacant: Vec::new(),
            counters: CacheCounters::default(),
        }
    }
}

impl<P: PoolKind> Pool<P> {
    /// Refreshing a cleared slot in place preserves its resource generation across reuse.
    fn acquire(
        &mut self,
        key: P::Key,
        generation: u64,
        refresh_if_stale: impl FnOnce(&mut P::Value),
    ) -> usize {
        let id = if let Some(id) = self.free.get_mut(&key).and_then(Vec::pop) {
            self.counters.note_hit();
            id
        } else {
            self.counters.note_miss();
            self.counters.note_insertion();
            self.vacant.pop().unwrap_or_else(|| {
                let id = self.entries.len();
                self.entries.push(Entry {
                    key,
                    value: P::Value::default(),
                    last_used_generation: generation,
                    state: SlotState::Vacant,
                });
                id
            })
        };
        let entry = &mut self.entries[id];
        entry.key = key;
        entry.state = SlotState::Leased;
        entry.last_used_generation = generation;
        refresh_if_stale(&mut entry.value);
        id
    }

    /// Acquires an id without touching the cached value (key-only acquisition for tests / dry runs).
    #[cfg(test)]
    fn acquire_key_only(&mut self, key: P::Key, generation: u64) -> usize {
        self.acquire(key, generation, |_| {})
    }

    /// Returns `id` to the matching-key free list.
    fn release(&mut self, id: usize) {
        let Some(entry) = self.entries.get_mut(id) else {
            return;
        };
        match entry.state {
            SlotState::Leased => {
                entry.state = SlotState::Free;
                self.free.entry(entry.key).or_default().push(id);
            }
            SlotState::DiscardOnRelease => {
                entry.state = SlotState::Free;
                self.retire(id);
            }
            SlotState::Free | SlotState::Vacant => {}
        }
    }

    fn invalidate_after_oom(&mut self) {
        self.free.clear();
        for id in 0..self.entries.len() {
            if self.entries[id].state == SlotState::Leased {
                self.entries[id].state = SlotState::DiscardOnRelease;
            } else {
                self.retire(id);
            }
        }
    }

    fn release_generation(&mut self, generation: u64) {
        for id in 0..self.entries.len() {
            if self.entries[id].last_used_generation == generation {
                self.release(id);
            }
        }
    }

    /// Retires only returned slots. Prune the free lists after the eviction batch.
    fn retire(&mut self, id: usize) {
        let entry = &mut self.entries[id];
        if entry.state == SlotState::Free {
            P::clear(&mut entry.value);
            entry.state = SlotState::Vacant;
            self.vacant.push(id);
            self.counters.note_eviction();
        }
    }

    fn prune_free_lists(&mut self) {
        self.free.retain(|_, ids| {
            ids.retain(|&id| self.entries[id].state == SlotState::Free);
            !ids.is_empty()
        });
    }

    /// Counts entries whose value satisfies `is_present`.
    fn retained_count(&self, is_present: impl Fn(&P::Value) -> bool) -> usize {
        self.entries.iter().filter(|e| is_present(&e.value)).count()
    }

    /// Returns the cached value at `id` for read-only access.
    fn value(&self, id: usize) -> &P::Value {
        &self.entries[id].value
    }
}

/// Transient pool metadata. Actual GPU allocation is layered on top of this key map.
#[derive(Debug, Default)]
pub struct TransientPool {
    textures: Pool<TextureKind>,
    buffers: Pool<BufferKind>,
    lru_gen: u64,
    /// Resolved width, height and layer count (or volume depth) across all views.
    requested_extents: HashSet<(u32, u32, u32)>,
    /// Reusable LRU candidates (generation, slot id, bytes).
    free_textures: Vec<(u64, usize, u64)>,
}

impl TransientPool {
    /// Creates an empty pool.
    pub fn new() -> Self {
        Self::default()
    }

    /// Never recycle a possibly invalid allocation, even if its submit is still pending.
    pub(crate) fn invalidate_after_oom(&mut self) {
        self.textures.invalidate_after_oom();
        self.buffers.invalidate_after_oom();
    }

    /// Marks a new frame/generation.
    pub fn begin_generation(&mut self) {
        self.lru_gen = self.lru_gen.saturating_add(1);
        self.requested_extents.clear();
    }

    /// A pre-submit error may leave only a partially resolved graph, with no release token.
    pub(super) fn abort_generation(&mut self) {
        self.textures.release_generation(self.lru_gen);
        self.buffers.release_generation(self.lru_gen);
        self.gc_tick(120);
    }

    /// Acquires a texture entry id for `key`, reusing a matching free entry when available.
    #[cfg(test)]
    pub fn acquire_texture(&mut self, key: TextureKey) -> usize {
        self.acquire_texture_slot(key, |_| {})
    }

    fn acquire_texture_slot(
        &mut self,
        key: TextureKey,
        attach: impl FnOnce(&mut TextureSlotValue),
    ) -> usize {
        self.requested_extents.insert(texture_key_dims(key));
        self.textures.acquire(key, self.lru_gen, |slot| {
            if slot.estimated_bytes == 0 {
                slot.estimated_bytes = key.estimated_bytes();
            }
            if slot.texture.is_none() {
                attach(slot);
            }
        })
    }

    /// Acquires a real GPU texture entry for `key`, allocating on a miss.
    pub fn acquire_texture_resource(
        &mut self,
        device: &wgpu::Device,
        limits: &crate::gpu::GpuLimits,
        key: TextureKey,
        label: &'static str,
        usage: wgpu::TextureUsages,
    ) -> Result<PooledTextureLease, TransientPoolError> {
        validate_texture_key(limits, key, label, usage)?;
        let id = self.acquire_texture_slot(key, |slot| {
            let (texture, view) = create_texture_and_view(device, key, label, usage);
            slot.attach(texture, view);
        });
        texture_lease_from_entry(id, self.textures.value(id))
    }

    /// Releases a texture entry back to the matching-key free list.
    pub fn release_texture(&mut self, id: usize) {
        self.textures.release(id);
    }

    /// Acquires a buffer entry id for `key`, reusing a matching free entry when available.
    #[cfg(test)]
    pub fn acquire_buffer(&mut self, key: BufferKey) -> usize {
        self.buffers.acquire_key_only(key, self.lru_gen)
    }

    /// Acquires a real GPU buffer entry for `key`, allocating on a miss.
    pub fn acquire_buffer_resource(
        &mut self,
        device: &wgpu::Device,
        limits: &crate::gpu::GpuLimits,
        key: BufferKey,
        label: &'static str,
        usage: wgpu::BufferUsages,
        size: u64,
    ) -> Result<PooledBufferLease, TransientPoolError> {
        if !limits.buffer_size_fits(size) {
            return Err(TransientPoolError::BufferExceedsLimits {
                label,
                size,
                max: limits.max_buffer_size(),
            });
        }
        let id = self.buffers.acquire(key, self.lru_gen, |slot| {
            if slot.buffer.is_none() || slot.size != size {
                slot.buffer = Some(create_buffer(device, label, usage, size));
                slot.size = size;
            }
        });
        buffer_lease_from_entry(id, self.buffers.value(id))
    }

    /// Releases a buffer entry back to the matching-key free list.
    pub fn release_buffer(&mut self, id: usize) {
        self.buffers.release(id);
    }

    /// Reclaims stale free resources, then enforces the byte budget on the remaining textures.
    pub fn gc_tick(&mut self, max_age: u64) {
        self.gc_textures(max_age, FREE_TEXTURE_BUDGET_BYTES);
        for id in 0..self.buffers.entries.len() {
            let entry = &self.buffers.entries[id];
            if self.lru_gen.saturating_sub(entry.last_used_generation) > max_age {
                self.buffers.retire(id);
            }
        }
        self.buffers.prune_free_lists();
    }

    fn gc_textures(&mut self, max_age: u64, budget: u64) {
        self.free_textures.clear();
        let mut total = 0u64;
        for id in 0..self.textures.entries.len() {
            let entry = &self.textures.entries[id];
            if entry.state != SlotState::Free {
                continue;
            }
            let age = self.lru_gen.saturating_sub(entry.last_used_generation);
            if age > max_age
                || (age > UNUSED_EXTENT_MAX_AGE
                    && !self
                        .requested_extents
                        .contains(&texture_key_dims(entry.key)))
            {
                self.textures.retire(id);
                continue;
            }
            let bytes = entry.value.estimated_bytes;
            total = total.saturating_add(bytes);
            self.free_textures
                .push((entry.last_used_generation, id, bytes));
        }
        if total > budget {
            self.free_textures.sort_unstable();
            let mut remaining = budget;
            for &(_, id, bytes) in self.free_textures.iter().rev() {
                if bytes <= remaining {
                    remaining -= bytes;
                } else {
                    self.textures.retire(id);
                }
            }
        }
        self.textures.prune_free_lists();
    }

    /// Drops GPU resources for free-list entries whose [`TextureKey`] matches `pred` (e.g. stale MSAA
    /// sample counts after [`crate::gpu::GpuContext::swapchain_msaa_effective`] changes).
    pub fn evict_texture_keys_where(&mut self, mut pred: impl FnMut(&TextureKey) -> bool) {
        for id in 0..self.textures.entries.len() {
            let entry = &self.textures.entries[id];
            if entry.state == SlotState::Free && pred(&entry.key) {
                self.textures.retire(id);
            }
        }
        self.textures.prune_free_lists();
    }

    /// Returns current metrics.
    pub fn metrics(&self) -> TransientPoolMetrics {
        let texture_stats = self.textures.counters.snapshot();
        let texture_view_cache = self.texture_view_cache_stats();
        let texture_view_cache_entries = self.texture_view_cache_entries();
        let buffer_stats = self.buffers.counters.snapshot();
        TransientPoolMetrics {
            texture_cache: texture_stats,
            texture_view_cache,
            texture_view_cache_entries,
            texture_hits: saturating_usize(texture_stats.hits),
            texture_misses: saturating_usize(texture_stats.misses),
            buffer_cache: buffer_stats,
            buffer_hits: saturating_usize(buffer_stats.hits),
            buffer_misses: saturating_usize(buffer_stats.misses),
            retained_textures: self.textures.retained_count(TextureSlotValue::is_present),
            retained_buffers: self.buffers.retained_count(BufferSlotValue::is_present),
        }
    }

    fn texture_view_cache_stats(&self) -> CacheStats {
        self.textures
            .entries
            .iter()
            .map(|entry| entry.value.view_cache.stats())
            .fold(CacheStats::default(), add_cache_stats)
    }

    fn texture_view_cache_entries(&self) -> usize {
        self.textures
            .entries
            .iter()
            .map(|entry| entry.value.view_cache.len())
            .sum()
    }
}

fn add_cache_stats(a: CacheStats, b: CacheStats) -> CacheStats {
    CacheStats {
        hits: a.hits.saturating_add(b.hits),
        misses: a.misses.saturating_add(b.misses),
        insertions: a.insertions.saturating_add(b.insertions),
        evictions: a.evictions.saturating_add(b.evictions),
    }
}

#[cfg(test)]
mod tests;
