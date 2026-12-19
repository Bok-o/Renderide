//! Texture2D format/properties/data IPC and cooperative [`super::super::texture_task::TextureUploadTask`] integration.

use crate::assets::texture::resolve_texture2d_wgpu_format;
use crate::ipc::{DualQueueIpc, SharedMemoryAccessor};
use crate::shared::{
    RendererCommand, SetTexture2DData, SetTexture2DFormat, SetTexture2DProperties,
    SetTexture2DResult, TextureUpdateResultType, UnloadTexture2D,
};

use super::super::AssetTransferQueue;
use super::super::integrator::{AssetTask, RetiredAssetResource};
use super::super::pending::PendingTextureUpload;
use super::super::pending::TextureRetry;
use super::super::texture_task::TextureUploadTask;
use super::PENDING_TEXTURE_UPLOAD_WARN_THRESHOLD;
use super::allocations::ensure_texture_allocation;
use super::texture_common::{
    TextureUploadAdmission, admit_texture_upload_data, texture_storage_matches,
    warn_rejected_upload,
};

fn complete_texture_upload(ipc: Option<&mut DualQueueIpc>, asset_id: i32) {
    send_texture_2d_result(ipc, asset_id, TextureUpdateResultType::DATA_UPLOAD, false);
}

fn send_texture_2d_result(
    ipc: Option<&mut DualQueueIpc>,
    asset_id: i32,
    update: i32,
    instance_changed: bool,
) {
    let Some(ipc) = ipc else {
        return;
    };
    if !ipc.send_background_reliable(RendererCommand::SetTexture2DResult(SetTexture2DResult {
        asset_id,
        r#type: TextureUpdateResultType(update),
        instance_changed,
    })) {
        logger::warn!("texture {asset_id}: failed to enqueue reliable SetTexture2DResult");
    }
}

/// Handle [`SetTexture2DFormat`](crate::shared::SetTexture2DFormat).
pub fn on_set_texture_2d_format(
    queue: &mut AssetTransferQueue,
    f: SetTexture2DFormat,
    ipc: Option<&mut DualQueueIpc>,
) {
    let id = f.asset_id;
    let mut ipc = ipc;
    let format_generation_changed = queue.catalogs.texture_formats.get(&id).is_none_or(|old| {
        !texture_2d_format_shape_matches(old, &f, queue.gpu.gpu_device.as_deref())
    });
    if format_generation_changed {
        queue.begin_texture_upload_generation(id);
    }
    queue.catalogs.texture_formats.insert(id, f.clone());
    let props = queue.catalogs.texture_properties.get(&id).cloned();
    let Some(device) = queue.gpu.gpu_device.clone() else {
        send_texture_2d_result(
            ipc.as_deref_mut(),
            id,
            TextureUpdateResultType::FORMAT_SET,
            queue.pools.texture_pool.get(id).is_none(),
        );
        return;
    };
    let Some(limits) = queue.gpu.gpu_limits.as_ref() else {
        logger::warn!("texture {id}: gpu_limits missing; format deferred until attach");
        send_texture_2d_result(
            ipc.as_deref_mut(),
            id,
            TextureUpdateResultType::FORMAT_SET,
            queue.pools.texture_pool.get(id).is_none(),
        );
        return;
    };
    if let Some(texture) = queue.pools.texture_pool.get_mut(id)
        && texture.allocation_matches_format(device.as_ref(), limits.as_ref(), &f)
    {
        texture.apply_format_metadata(&f, props.as_ref());
        replay_pending_texture_uploads_for_asset(queue, id, ipc.as_deref_mut());
        send_texture_2d_result(
            ipc.as_deref_mut(),
            id,
            TextureUpdateResultType::FORMAT_SET,
            false,
        );
        logger::trace!(
            "texture {} format {:?} {}x{} mips={} reused resident allocation",
            id,
            f.format,
            f.width,
            f.height,
            f.mipmap_count
        );
        return;
    }
    let Some(tex) = super::texture_common::allocate_sampled_texture(
        queue.gpu.mapped_buffer_health.as_deref(),
        &mut queue.pending.texture_retries,
        TextureRetry::D2(id),
        device.as_ref(),
        || {
            crate::gpu_pools::GpuTexture2d::new_from_format(
                device.as_ref(),
                limits.as_ref(),
                &f,
                props.as_ref(),
            )
        },
    ) else {
        discard_texture_storage(queue, id, ipc.as_deref_mut());
        send_texture_2d_result(
            ipc.as_deref_mut(),
            id,
            TextureUpdateResultType::FORMAT_SET,
            false,
        );
        return;
    };
    let existed_before = queue.pools.texture_pool.insert(tex);
    if existed_before && !format_generation_changed {
        // The resident allocation differed even though the two catalog rows agreed.
        queue.begin_texture_upload_generation(id);
    }
    replay_pending_texture_uploads_for_asset(queue, id, ipc.as_deref_mut());
    send_texture_2d_result(
        ipc,
        id,
        TextureUpdateResultType::FORMAT_SET,
        !existed_before,
    );
    logger::trace!(
        "texture {} format {:?} {}x{} mips={} (resident_bytes~={})",
        id,
        f.format,
        f.width,
        f.height,
        f.mipmap_count,
        queue
            .pools
            .texture_pool
            .accounting()
            .texture_resident_bytes()
    );
}

/// Handle [`SetTexture2DProperties`](crate::shared::SetTexture2DProperties).
pub fn on_set_texture_2d_properties(
    queue: &mut AssetTransferQueue,
    p: SetTexture2DProperties,
    ipc: Option<&mut DualQueueIpc>,
) {
    let id = p.asset_id;
    queue.catalogs.texture_properties.insert(id, p.clone());
    if let Some(t) = queue.pools.texture_pool.get_mut(id) {
        t.apply_properties(&p);
    }
    send_texture_2d_result(ipc, id, TextureUpdateResultType::PROPERTIES_SET, false);
}

/// Enqueue [`SetTexture2DData`] for time-sliced GPU integration ([`super::super::integrator::drain_asset_tasks`]).
pub fn on_set_texture_2d_data(
    queue: &mut AssetTransferQueue,
    d: SetTexture2DData,
    _shm: Option<&mut SharedMemoryAccessor>,
    ipc: Option<&mut DualQueueIpc>,
) {
    submit_texture_upload(queue, d, ipc);
}

fn submit_texture_upload(
    queue: &mut AssetTransferQueue,
    d: SetTexture2DData,
    mut ipc: Option<&mut DualQueueIpc>,
) -> bool {
    let asset_id = d.asset_id;
    let admission = admit_texture_upload_data(TextureUploadAdmission {
        asset_id,
        payload_len: d.data.length,
        data: d,
        kind: "texture",
        retry: TextureRetry::D2(asset_id),
        format_command: "SetTexture2DData",
        pending_warn_threshold: PENDING_TEXTURE_UPLOAD_WARN_THRESHOLD,
        queue,
        has_format: |queue, id| queue.catalogs.texture_formats.contains_key(&id),
        pending_len: |queue| queue.pending.pending_texture_uploads.len(),
        push_pending: push_pending_texture_upload,
        has_resident: |queue, id| queue.pools.texture_pool.get(id).is_some(),
        flush_allocations: ensure_texture_allocation,
    });
    let Some(d) =
        admission.ready_or_acknowledge(|| complete_texture_upload(ipc.as_deref_mut(), asset_id))
    else {
        return false;
    };
    logger::trace!(
        "texture_upload enqueue asset_id={} payload_bytes={} high_priority={} has_region={} mip_count={} start_mip={}",
        asset_id,
        d.data.length.max(0),
        d.high_priority,
        d.hint.has_region != 0,
        d.mip_map_sizes.len(),
        d.start_mip_level,
    );

    if let Err(reason) = enqueue_texture_upload_task(queue, d) {
        warn_rejected_upload("texture", asset_id, reason);
        complete_texture_upload(ipc, asset_id);
        return false;
    }
    true
}

/// Replay pending texture data after GPU attach (enqueue only; caller runs [`super::super::integrator::drain_asset_tasks_unbounded`]).
pub fn try_texture_upload_with_device(
    queue: &mut AssetTransferQueue,
    pending: PendingTextureUpload<SetTexture2DData>,
    _shm: &mut SharedMemoryAccessor,
    ipc: Option<&mut DualQueueIpc>,
    _consume_texture_upload_budget: bool,
) {
    if pending_texture_upload_is_stale(queue, &pending) {
        warn_rejected_upload("texture", pending.data.asset_id, "stale upload generation");
        complete_texture_upload(ipc, pending.data.asset_id);
        return;
    }
    submit_texture_upload(queue, pending.data, ipc);
}

/// Remove a texture asset from CPU tables and the pool.
pub fn on_unload_texture_2d(
    queue: &mut AssetTransferQueue,
    u: UnloadTexture2D,
    ipc: Option<&mut DualQueueIpc>,
) {
    let id = u.asset_id;
    queue.catalogs.texture_formats.remove(&id);
    queue.catalogs.texture_properties.remove(&id);
    queue.pending.texture_retries.remove(&TextureRetry::D2(id));
    queue.invalidate_texture_upload_generation(id);
    discard_texture_storage(queue, id, ipc);
}

// A rejected replacement format cannot safely receive uploads into the old allocation.
fn discard_texture_storage(
    queue: &mut AssetTransferQueue,
    id: i32,
    ipc: Option<&mut DualQueueIpc>,
) {
    if let Some(texture) = queue.pools.texture_pool.take(id) {
        queue
            .integrator_mut()
            .enqueue_delayed_removal(RetiredAssetResource::Texture2d(texture));
    }
    if queue
        .pending
        .texture_retries
        .contains(&TextureRetry::D2(id))
    {
        // Bind pre-format data to this generation while it waits for recovery.
        replay_pending_texture_uploads_for_asset(queue, id, ipc);
    } else {
        if queue.catalogs.texture_formats.contains_key(&id) {
            logger::warn!("texture {id}: SetTexture2DFormat rejected (bad size or device)");
        }
        remove_pending_texture_uploads_for_asset(queue, id, ipc);
    }
}

fn enqueue_texture_upload_task(
    queue: &mut AssetTransferQueue,
    d: SetTexture2DData,
) -> Result<(), &'static str> {
    let id = d.asset_id;
    let Some(fmt) = queue.catalogs.texture_formats.get(&id).cloned() else {
        return Err("missing format");
    };
    let Some(wgpu_fmt) = queue.pools.texture_pool.get(id).map(|t| t.wgpu_format) else {
        return Err("missing GPU texture");
    };
    let Some(generation) = queue.current_texture_upload_generation(id) else {
        return Err("missing upload generation");
    };
    let high = d.high_priority;
    let task = AssetTask::Texture(TextureUploadTask::new(d, fmt, wgpu_fmt, generation));
    if queue.integrator_mut().enqueue(task, high) {
        Ok(())
    } else {
        Err("asset integrator full")
    }
}

pub(super) fn retry_allocation(
    queue: &mut AssetTransferQueue,
    device: &std::sync::Arc<wgpu::Device>,
    id: i32,
    ipc: Option<&mut DualQueueIpc>,
) -> bool {
    ensure_texture_allocation(queue, device, id);
    if queue.pools.texture_pool.get(id).is_some() {
        replay_pending_texture_uploads_for_asset(queue, id, ipc);
        true
    } else {
        warn_rejected_upload("texture", id, "allocation failed after OOM recovery");
        remove_pending_texture_uploads_for_asset(queue, id, ipc);
        false
    }
}

fn replay_pending_texture_uploads_for_asset(
    queue: &mut AssetTransferQueue,
    asset_id: i32,
    ipc: Option<&mut DualQueueIpc>,
) {
    let pending = std::mem::take(&mut queue.pending.pending_texture_uploads);
    let mut replayed = 0usize;
    let mut dropped_stale = 0usize;
    let mut ipc = ipc;
    for pending_upload in pending {
        if pending_upload.data.asset_id == asset_id {
            if pending_texture_upload_is_stale(queue, &pending_upload) {
                dropped_stale += 1;
                complete_texture_upload(ipc.as_deref_mut(), asset_id);
            } else if submit_texture_upload(queue, pending_upload.data, ipc.as_deref_mut()) {
                replayed += 1;
            }
        } else {
            queue
                .pending
                .pending_texture_uploads
                .push_back(pending_upload);
        }
    }
    if replayed > 0 {
        logger::debug!("texture {asset_id}: replayed {replayed} deferred data upload(s)");
    }
    if dropped_stale > 0 {
        warn_rejected_upload("texture", asset_id, "stale deferred uploads");
    }
}

fn remove_pending_texture_uploads_for_asset(
    queue: &mut AssetTransferQueue,
    asset_id: i32,
    mut ipc: Option<&mut DualQueueIpc>,
) {
    let pending_before = queue.pending.pending_texture_uploads.len();
    queue
        .pending
        .pending_texture_uploads
        .retain(|upload| upload.data.asset_id != asset_id);
    let removed = pending_before.saturating_sub(queue.pending.pending_texture_uploads.len());
    for _ in 0..removed {
        complete_texture_upload(ipc.as_deref_mut(), asset_id);
    }
    if removed > 0 {
        logger::debug!("texture {asset_id}: removed {removed} deferred upload(s)");
    }
}

fn push_pending_texture_upload(queue: &mut AssetTransferQueue, data: SetTexture2DData) {
    let generation = queue.current_texture_upload_generation(data.asset_id);
    queue
        .pending
        .pending_texture_uploads
        .push_back(PendingTextureUpload::new(data, generation));
}

fn pending_texture_upload_is_stale(
    queue: &AssetTransferQueue,
    pending: &PendingTextureUpload<SetTexture2DData>,
) -> bool {
    pending.generation.is_some_and(|generation| {
        !queue.texture_upload_generation_is_current(pending.data.asset_id, generation)
    })
}

fn texture_2d_format_shape_matches(
    a: &SetTexture2DFormat,
    b: &SetTexture2DFormat,
    device: Option<&wgpu::Device>,
) -> bool {
    a.width == b.width
        && a.height == b.height
        && a.mipmap_count == b.mipmap_count
        && a.format == b.format
        && (a.profile == b.profile
            || texture_storage_matches(device, a, b, resolve_texture2d_wgpu_format))
}

#[cfg(test)]
mod tests {
    use crate::shared::ColorProfile;
    use crate::shared::buffer::SharedMemoryBufferDescriptor;
    use crate::shared::{TextureFilterMode, TextureFormat, TextureWrapMode};

    use super::*;

    fn format(asset_id: i32) -> SetTexture2DFormat {
        SetTexture2DFormat {
            asset_id,
            width: 64,
            height: 32,
            mipmap_count: 1,
            format: TextureFormat::RGBA32,
            ..Default::default()
        }
    }

    fn data(asset_id: i32) -> SetTexture2DData {
        SetTexture2DData {
            asset_id,
            data: SharedMemoryBufferDescriptor {
                length: 16,
                ..Default::default()
            },
            ..Default::default()
        }
    }

    #[test]
    fn data_before_format_survives_oom_until_recovery_or_unload() {
        use std::{
            sync::Arc,
            time::{Duration, Instant},
        };
        let mut queue = AssetTransferQueue::new();
        let (device, gpu_queue) = wgpu::Device::noop(&Default::default());
        let gpu_queue = Arc::new(gpu_queue);
        let driver = crate::gpu::driver_thread::DriverThread::new(
            gpu_queue.clone(),
            crate::gpu::GpuQueueAccessGate::new(),
            Default::default(),
            Default::default(),
        )
        .expect("spawn driver");
        queue.gpu.driver_submitter = Some(driver.submitter());
        queue.gpu.gpu_queue = Some(gpu_queue);
        queue.gpu.gpu_limits = Some(Arc::new(crate::gpu::GpuLimits::synthetic_for_tests(
            device.limits(),
            device.features(),
            Default::default(),
        )));
        queue.gpu.gpu_device = Some(Arc::new(device));
        let health = Arc::new(crate::gpu::GpuMappedBufferHealth::default());
        queue.gpu.mapped_buffer_health = Some(health.clone());
        health.mark_out_of_memory();
        for id in [7, 8] {
            on_set_texture_2d_data(&mut queue, data(id), None, None);
            queue.pending.texture_retries.insert(TextureRetry::D2(id));
            on_set_texture_2d_format(&mut queue, format(id), None);
        }
        let drain = |queue: &mut AssetTransferQueue| {
            super::super::retry_texture_allocations(
                queue,
                None,
                Instant::now() + Duration::from_secs(2),
            );
        };
        drain(&mut queue);
        assert_eq!(queue.pending.pending_texture_uploads.len(), 2);
        assert!(queue.pools.texture_pool.get(7).is_none());
        on_unload_texture_2d(&mut queue, UnloadTexture2D { asset_id: 8 }, None);
        assert_eq!(queue.pending.pending_texture_uploads.len(), 1);
        health.finish_oom_recovery(health.oom_generation());
        drain(&mut queue);
        assert!(queue.pending.texture_retries.is_empty());
        assert!(queue.pending.pending_texture_uploads.is_empty());
        assert_eq!(queue.work_snapshot().queued_integration_tasks, 1);
        assert!(queue.pools.texture_pool.get(7).is_some());
        assert!(queue.pools.texture_pool.get(8).is_none());
    }

    #[test]
    fn retry_allocates_only_the_requested_missing_texture() {
        use std::sync::Arc;
        let mut queue = AssetTransferQueue::new();
        on_set_texture_2d_format(&mut queue, format(7), None);
        on_set_texture_2d_format(&mut queue, format(8), None);
        let generation = queue.current_texture_upload_generation(7);
        let (device, _gpu_queue) = wgpu::Device::noop(&Default::default());
        queue.gpu.gpu_limits = Some(Arc::new(crate::gpu::GpuLimits::synthetic_for_tests(
            device.limits(),
            device.features(),
            Default::default(),
        )));
        queue.gpu.mapped_buffer_health = Some(Arc::default());

        ensure_texture_allocation(&mut queue, &Arc::new(device), 7);

        assert!(queue.pools.texture_pool.get(7).is_some());
        assert!(queue.pools.texture_pool.get(8).is_none());
        assert_eq!(queue.current_texture_upload_generation(7), generation);
    }

    #[test]
    fn format_without_gpu_updates_catalog_but_not_resident_pool() {
        let mut queue = AssetTransferQueue::new();

        on_set_texture_2d_format(&mut queue, format(7), None);

        assert_eq!(
            queue.catalogs.texture_formats.get(&7).map(|fmt| fmt.width),
            Some(64)
        );
        assert!(queue.pools.texture_pool.get(7).is_none());
    }

    #[test]
    fn properties_without_resident_texture_update_catalog() {
        let mut queue = AssetTransferQueue::new();

        on_set_texture_2d_properties(
            &mut queue,
            SetTexture2DProperties {
                asset_id: 7,
                filter_mode: TextureFilterMode::Trilinear,
                wrap_u: TextureWrapMode::Mirror,
                wrap_v: TextureWrapMode::Clamp,
                ..Default::default()
            },
            None,
        );

        let props = queue
            .catalogs
            .texture_properties
            .get(&7)
            .expect("stored props");
        assert_eq!(props.filter_mode, TextureFilterMode::Trilinear);
        assert_eq!(props.wrap_u, TextureWrapMode::Mirror);
        assert_eq!(props.wrap_v, TextureWrapMode::Clamp);
    }

    #[test]
    fn data_without_format_is_deferred_until_format() {
        let mut queue = AssetTransferQueue::new();

        on_set_texture_2d_data(&mut queue, data(7), None, None);

        assert_eq!(queue.pending.pending_texture_uploads.len(), 1);
        assert_eq!(queue.pending.pending_texture_uploads[0].data.asset_id, 7);
    }

    #[test]
    fn data_with_format_but_no_gpu_is_deferred() {
        let mut queue = AssetTransferQueue::new();
        on_set_texture_2d_format(&mut queue, format(7), None);

        on_set_texture_2d_data(&mut queue, data(7), None, None);

        assert_eq!(queue.pending.pending_texture_uploads.len(), 1);
        assert_eq!(queue.pending.pending_texture_uploads[0].data.asset_id, 7);
    }

    #[test]
    fn data_with_format_but_no_gpu_is_capped_at_pending_threshold() {
        let mut queue = AssetTransferQueue::new();
        on_set_texture_2d_format(&mut queue, format(7), None);

        for _ in 0..=PENDING_TEXTURE_UPLOAD_WARN_THRESHOLD {
            on_set_texture_2d_data(&mut queue, data(7), None, None);
        }

        assert_eq!(
            queue.pending.pending_texture_uploads.len(),
            PENDING_TEXTURE_UPLOAD_WARN_THRESHOLD
        );
    }

    #[test]
    fn unload_removes_deferred_texture_uploads_for_asset() {
        let mut queue = AssetTransferQueue::new();
        on_set_texture_2d_data(&mut queue, data(7), None, None);
        on_set_texture_2d_data(&mut queue, data(8), None, None);

        on_unload_texture_2d(&mut queue, UnloadTexture2D { asset_id: 7 }, None);

        assert_eq!(queue.pending.pending_texture_uploads.len(), 1);
        assert_eq!(queue.pending.pending_texture_uploads[0].data.asset_id, 8);
    }

    #[test]
    fn profile_change_invalidates_only_uploads_for_different_storage() {
        let mut queue = AssetTransferQueue::new();
        let set_profile = |queue: &mut AssetTransferQueue, profile| {
            on_set_texture_2d_format(
                queue,
                SetTexture2DFormat {
                    profile,
                    ..format(7)
                },
                None,
            );
            queue
                .current_texture_upload_generation(7)
                .expect("generation")
        };
        let linear = set_profile(&mut queue, ColorProfile::Linear);
        on_set_texture_2d_data(&mut queue, data(7), None, None);

        let srgb = set_profile(&mut queue, ColorProfile::SRGB);
        assert!(!queue.texture_upload_generation_is_current(7, linear));
        replay_pending_texture_uploads_for_asset(&mut queue, 7, None);
        assert!(queue.pending.pending_texture_uploads.is_empty());

        assert_eq!(set_profile(&mut queue, ColorProfile::SRGBAlpha), srgb);
        assert_ne!(set_profile(&mut queue, ColorProfile::Linear), srgb);
    }

    #[test]
    fn pending_upload_with_replaced_format_generation_is_dropped() {
        let mut queue = AssetTransferQueue::new();
        on_set_texture_2d_format(&mut queue, format(7), None);
        on_set_texture_2d_data(&mut queue, data(7), None, None);
        let first_generation = queue.current_texture_upload_generation(7);

        on_set_texture_2d_format(
            &mut queue,
            SetTexture2DFormat {
                width: 128,
                ..format(7)
            },
            None,
        );
        replay_pending_texture_uploads_for_asset(&mut queue, 7, None);

        assert_ne!(queue.current_texture_upload_generation(7), first_generation);
        assert!(queue.pending.pending_texture_uploads.is_empty());
    }
}
