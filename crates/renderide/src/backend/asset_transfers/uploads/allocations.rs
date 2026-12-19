//! Pending GPU texture allocation for format-table entries (attach and Texture2D data path).

use std::sync::Arc;

use crate::gpu_pools::{GpuCubemap, GpuRenderTexture, GpuTexture2d, GpuTexture3d};

use super::super::{AssetTransferQueue, pending::TextureRetry};

/// Ensures [`GpuTexture2d`](crate::gpu_pools::GpuTexture2d) instances exist for every format table entry on attach.
pub fn flush_pending_texture_allocations(
    queue: &mut AssetTransferQueue,
    device: &Arc<wgpu::Device>,
) {
    let ids: Vec<i32> = queue.catalogs.texture_formats.keys().copied().collect();
    for id in ids {
        ensure_texture_allocation(queue, device, id);
    }
}

pub(super) fn ensure_texture_allocation(
    queue: &mut AssetTransferQueue,
    device: &Arc<wgpu::Device>,
    id: i32,
) {
    if queue.pools.texture_pool.get(id).is_some() {
        return;
    }
    let Some(fmt) = queue.catalogs.texture_formats.get(&id).cloned() else {
        return;
    };
    if queue.current_texture_upload_generation(id).is_none() {
        queue.begin_texture_upload_generation(id);
    }
    let props = queue.catalogs.texture_properties.get(&id);
    let Some(limits) = queue.gpu.gpu_limits.as_ref() else {
        logger::warn!("texture {id}: gpu_limits missing; cannot allocate");
        return;
    };
    let Some(tex) = super::texture_common::allocate_sampled_texture(
        queue.gpu.mapped_buffer_health.as_deref(),
        &mut queue.pending.texture_retries,
        TextureRetry::D2(id),
        device.as_ref(),
        || GpuTexture2d::new_from_format(device.as_ref(), limits.as_ref(), &fmt, props),
    ) else {
        return;
    };
    let _ = queue.pools.texture_pool.insert(tex);
}

/// Allocates [`GpuRenderTexture`](crate::gpu_pools::GpuRenderTexture) targets for pending render-texture format entries.
pub fn flush_pending_render_texture_allocations(
    queue: &mut AssetTransferQueue,
    device: &Arc<wgpu::Device>,
) {
    let ids: Vec<i32> = queue
        .catalogs
        .render_texture_formats
        .keys()
        .copied()
        .collect();
    for id in ids {
        if queue.pools.render_texture_pool.get(id).is_some() {
            continue;
        }
        let Some(fmt) = queue.catalogs.render_texture_formats.get(&id).cloned() else {
            continue;
        };
        let Some(limits) = queue.gpu.gpu_limits.as_ref() else {
            logger::warn!("render texture {id}: gpu_limits missing; cannot allocate on attach");
            continue;
        };
        let Some(tex) = GpuRenderTexture::new_from_format(device.as_ref(), limits.as_ref(), &fmt)
        else {
            logger::warn!("render texture {id}: failed to allocate GPU targets on attach");
            continue;
        };
        let _ = queue.pools.render_texture_pool.insert(tex);
    }
}

/// Ensures [`GpuTexture3d`](crate::gpu_pools::GpuTexture3d) instances exist for pending format table entries.
pub fn flush_pending_texture3d_allocations(
    queue: &mut AssetTransferQueue,
    device: &Arc<wgpu::Device>,
) {
    let ids: Vec<i32> = queue.catalogs.texture3d_formats.keys().copied().collect();
    for id in ids {
        ensure_texture3d_allocation(queue, device, id);
    }
}

pub(super) fn ensure_texture3d_allocation(
    queue: &mut AssetTransferQueue,
    device: &Arc<wgpu::Device>,
    id: i32,
) {
    if queue.pools.texture3d_pool.get(id).is_some() {
        return;
    }
    let Some(fmt) = queue.catalogs.texture3d_formats.get(&id).cloned() else {
        return;
    };
    if queue.current_texture3d_upload_generation(id).is_none() {
        queue.begin_texture3d_upload_generation(id);
    }
    let props = queue.catalogs.texture3d_properties.get(&id);
    let Some(limits) = queue.gpu.gpu_limits.as_ref() else {
        logger::warn!("texture3d {id}: gpu_limits missing; cannot allocate");
        return;
    };
    let Some(tex) = super::texture_common::allocate_sampled_texture(
        queue.gpu.mapped_buffer_health.as_deref(),
        &mut queue.pending.texture_retries,
        TextureRetry::D3(id),
        device.as_ref(),
        || GpuTexture3d::new_from_format(device.as_ref(), limits.as_ref(), &fmt, props),
    ) else {
        return;
    };
    let _ = queue.pools.texture3d_pool.insert(tex);
}

/// Ensures [`GpuCubemap`](crate::gpu_pools::GpuCubemap) instances exist for pending format table entries.
pub fn flush_pending_cubemap_allocations(
    queue: &mut AssetTransferQueue,
    device: &Arc<wgpu::Device>,
) {
    let ids: Vec<i32> = queue.catalogs.cubemap_formats.keys().copied().collect();
    for id in ids {
        ensure_cubemap_allocation(queue, device, id);
    }
}

pub(super) fn ensure_cubemap_allocation(
    queue: &mut AssetTransferQueue,
    device: &Arc<wgpu::Device>,
    id: i32,
) {
    if queue.pools.cubemap_pool.get(id).is_some() {
        return;
    }
    let Some(fmt) = queue.catalogs.cubemap_formats.get(&id).cloned() else {
        return;
    };
    if queue.current_cubemap_upload_generation(id).is_none() {
        queue.begin_cubemap_upload_generation(id);
    }
    let props = queue.catalogs.cubemap_properties.get(&id);
    let Some(limits) = queue.gpu.gpu_limits.as_ref() else {
        logger::warn!("cubemap {id}: gpu_limits missing; cannot allocate");
        return;
    };
    let Some(tex) = super::texture_common::allocate_sampled_texture(
        queue.gpu.mapped_buffer_health.as_deref(),
        &mut queue.pending.texture_retries,
        TextureRetry::Cube(id),
        device.as_ref(),
        || GpuCubemap::new_from_format(device.as_ref(), limits.as_ref(), &fmt, props),
    ) else {
        return;
    };
    let _ = queue.pools.cubemap_pool.insert(tex);
}
