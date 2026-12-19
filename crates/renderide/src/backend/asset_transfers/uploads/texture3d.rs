//! Texture3D format/properties/data IPC and cooperative [`super::super::texture3d_task::Texture3dUploadTask`] integration.

use crate::assets::texture::resolve_texture3d_wgpu_format;
use crate::gpu_pools::GpuTexture3d;
use crate::ipc::{DualQueueIpc, SharedMemoryAccessor};
use crate::shared::{
    RendererCommand, SetTexture3DData, SetTexture3DFormat, SetTexture3DProperties,
    SetTexture3DResult, TextureUpdateResultType, UnloadTexture3D,
};

use super::super::AssetTransferQueue;
use super::super::integrator::{AssetTask, RetiredAssetResource};
use super::super::pending::PendingTextureUpload;
use super::super::pending::TextureRetry;
use super::super::texture3d_task::Texture3dUploadTask;
use super::PENDING_TEXTURE3D_UPLOAD_WARN_THRESHOLD;
use super::allocations::ensure_texture3d_allocation;
use super::texture_common::{
    TextureUploadAdmission, admit_texture_upload_data, texture_storage_matches,
    warn_rejected_upload,
};

fn complete_texture3d_upload(ipc: Option<&mut DualQueueIpc>, asset_id: i32) {
    send_texture_3d_result(ipc, asset_id, TextureUpdateResultType::DATA_UPLOAD, false);
}

fn send_texture_3d_result(
    ipc: Option<&mut DualQueueIpc>,
    asset_id: i32,
    update: i32,
    instance_changed: bool,
) {
    let Some(ipc) = ipc else {
        return;
    };
    if !ipc.send_background_reliable(RendererCommand::SetTexture3DResult(SetTexture3DResult {
        asset_id,
        r#type: TextureUpdateResultType(update),
        instance_changed,
    })) {
        logger::warn!("texture3d {asset_id}: failed to enqueue reliable SetTexture3DResult");
    }
}

/// Handle [`SetTexture3DFormat`](crate::shared::SetTexture3DFormat).
pub fn on_set_texture_3d_format(
    queue: &mut AssetTransferQueue,
    f: SetTexture3DFormat,
    ipc: Option<&mut DualQueueIpc>,
) {
    let id = f.asset_id;
    let mut ipc = ipc;
    let format_generation_changed = queue.catalogs.texture3d_formats.get(&id).is_none_or(|old| {
        !texture_3d_format_shape_matches(old, &f, queue.gpu.gpu_device.as_deref())
    });
    if format_generation_changed {
        queue.begin_texture3d_upload_generation(id);
    }
    queue.catalogs.texture3d_formats.insert(id, f.clone());
    let props = queue.catalogs.texture3d_properties.get(&id).cloned();
    let Some(device) = queue.gpu.gpu_device.clone() else {
        send_texture_3d_result(
            ipc.as_deref_mut(),
            id,
            TextureUpdateResultType::FORMAT_SET,
            queue.pools.texture3d_pool.get(id).is_none(),
        );
        return;
    };
    let Some(limits) = queue.gpu.gpu_limits.as_ref() else {
        logger::warn!("texture3d {id}: gpu_limits missing; format deferred until attach");
        send_texture_3d_result(
            ipc.as_deref_mut(),
            id,
            TextureUpdateResultType::FORMAT_SET,
            queue.pools.texture3d_pool.get(id).is_none(),
        );
        return;
    };
    if let Some(texture) = queue.pools.texture3d_pool.get_mut(id)
        && texture.allocation_matches_format(device.as_ref(), limits.as_ref(), &f)
    {
        texture.apply_format_metadata(&f, props.as_ref());
        replay_pending_texture3d_uploads_for_asset(queue, id, ipc.as_deref_mut());
        send_texture_3d_result(
            ipc.as_deref_mut(),
            id,
            TextureUpdateResultType::FORMAT_SET,
            false,
        );
        logger::trace!(
            "texture3d {} format {:?} {}x{}x{} mips={} reused resident allocation",
            id,
            f.format,
            f.width,
            f.height,
            f.depth,
            f.mipmap_count
        );
        return;
    }
    let Some(tex) = super::texture_common::allocate_sampled_texture(
        queue.gpu.mapped_buffer_health.as_deref(),
        &mut queue.pending.texture_retries,
        TextureRetry::D3(id),
        device.as_ref(),
        || GpuTexture3d::new_from_format(device.as_ref(), limits.as_ref(), &f, props.as_ref()),
    ) else {
        discard_texture3d_storage(queue, id, ipc.as_deref_mut());
        send_texture_3d_result(
            ipc.as_deref_mut(),
            id,
            TextureUpdateResultType::FORMAT_SET,
            false,
        );
        return;
    };
    let existed_before = queue.pools.texture3d_pool.insert(tex);
    if existed_before && !format_generation_changed {
        // The resident allocation differed even though the two catalog rows agreed.
        queue.begin_texture3d_upload_generation(id);
    }
    replay_pending_texture3d_uploads_for_asset(queue, id, ipc.as_deref_mut());
    send_texture_3d_result(
        ipc,
        id,
        TextureUpdateResultType::FORMAT_SET,
        !existed_before,
    );
    logger::trace!(
        "texture3d {} format {:?} {}x{}x{} mips={} (resident_bytes~={})",
        id,
        f.format,
        f.width,
        f.height,
        f.depth,
        f.mipmap_count,
        queue
            .pools
            .texture3d_pool
            .accounting()
            .texture_resident_bytes()
    );
}

/// Handle [`SetTexture3DProperties`](crate::shared::SetTexture3DProperties).
pub fn on_set_texture_3d_properties(
    queue: &mut AssetTransferQueue,
    p: SetTexture3DProperties,
    ipc: Option<&mut DualQueueIpc>,
) {
    let id = p.asset_id;
    queue.catalogs.texture3d_properties.insert(id, p.clone());
    if let Some(t) = queue.pools.texture3d_pool.get_mut(id) {
        t.apply_properties(&p);
    }
    send_texture_3d_result(ipc, id, TextureUpdateResultType::PROPERTIES_SET, false);
}

/// Enqueue [`SetTexture3DData`] for time-sliced GPU integration.
pub fn on_set_texture_3d_data(
    queue: &mut AssetTransferQueue,
    d: SetTexture3DData,
    _shm: Option<&mut SharedMemoryAccessor>,
    ipc: Option<&mut DualQueueIpc>,
) {
    submit_texture3d_upload(queue, d, ipc);
}

fn submit_texture3d_upload(
    queue: &mut AssetTransferQueue,
    d: SetTexture3DData,
    mut ipc: Option<&mut DualQueueIpc>,
) -> bool {
    let asset_id = d.asset_id;
    let admission = admit_texture_upload_data(TextureUploadAdmission {
        asset_id,
        payload_len: d.data.length,
        data: d,
        kind: "texture3d",
        retry: TextureRetry::D3(asset_id),
        format_command: "SetTexture3DData",
        pending_warn_threshold: PENDING_TEXTURE3D_UPLOAD_WARN_THRESHOLD,
        queue,
        has_format: |queue, id| queue.catalogs.texture3d_formats.contains_key(&id),
        pending_len: |queue| queue.pending.pending_texture3d_uploads.len(),
        push_pending: push_pending_texture3d_upload,
        has_resident: |queue, id| queue.pools.texture3d_pool.get(id).is_some(),
        flush_allocations: ensure_texture3d_allocation,
    });
    let Some(d) =
        admission.ready_or_acknowledge(|| complete_texture3d_upload(ipc.as_deref_mut(), asset_id))
    else {
        return false;
    };
    logger::trace!(
        "texture3d_upload enqueue asset_id={} payload_bytes={} high_priority={}",
        asset_id,
        d.data.length.max(0),
        d.high_priority,
    );

    if let Err(reason) = enqueue_texture3d_upload_task(queue, d) {
        warn_rejected_upload("texture3d", asset_id, reason);
        complete_texture3d_upload(ipc, asset_id);
        return false;
    }
    true
}

/// Replay pending Texture3D data after GPU attach.
pub fn try_texture3d_upload_with_device(
    queue: &mut AssetTransferQueue,
    pending: PendingTextureUpload<SetTexture3DData>,
    _shm: &mut SharedMemoryAccessor,
    ipc: Option<&mut DualQueueIpc>,
    _consume_texture_upload_budget: bool,
) {
    if pending_texture3d_upload_is_stale(queue, &pending) {
        warn_rejected_upload(
            "texture3d",
            pending.data.asset_id,
            "stale upload generation",
        );
        complete_texture3d_upload(ipc, pending.data.asset_id);
        return;
    }
    submit_texture3d_upload(queue, pending.data, ipc);
}

/// Remove a Texture3D asset from CPU tables and the pool.
pub fn on_unload_texture_3d(
    queue: &mut AssetTransferQueue,
    u: UnloadTexture3D,
    ipc: Option<&mut DualQueueIpc>,
) {
    let id = u.asset_id;
    queue.catalogs.texture3d_formats.remove(&id);
    queue.catalogs.texture3d_properties.remove(&id);
    queue.pending.texture_retries.remove(&TextureRetry::D3(id));
    queue.invalidate_texture3d_upload_generation(id);
    discard_texture3d_storage(queue, id, ipc);
}

// A rejected replacement format cannot safely receive uploads into the old allocation.
fn discard_texture3d_storage(
    queue: &mut AssetTransferQueue,
    id: i32,
    ipc: Option<&mut DualQueueIpc>,
) {
    if let Some(texture) = queue.pools.texture3d_pool.take(id) {
        queue
            .integrator_mut()
            .enqueue_delayed_removal(RetiredAssetResource::Texture3d(texture));
    }
    if queue
        .pending
        .texture_retries
        .contains(&TextureRetry::D3(id))
    {
        // Bind pre-format data to this generation while it waits for recovery.
        replay_pending_texture3d_uploads_for_asset(queue, id, ipc);
    } else {
        if queue.catalogs.texture3d_formats.contains_key(&id) {
            logger::warn!("texture3d {id}: SetTexture3DFormat rejected (bad size or device)");
        }
        remove_pending_texture3d_uploads_for_asset(queue, id, ipc);
    }
}

fn enqueue_texture3d_upload_task(
    queue: &mut AssetTransferQueue,
    d: SetTexture3DData,
) -> Result<(), &'static str> {
    let id = d.asset_id;
    let Some(fmt) = queue.catalogs.texture3d_formats.get(&id).cloned() else {
        return Err("missing format");
    };
    let Some(wgpu_fmt) = queue.pools.texture3d_pool.get(id).map(|t| t.wgpu_format) else {
        return Err("missing GPU texture");
    };
    let Some(generation) = queue.current_texture3d_upload_generation(id) else {
        return Err("missing upload generation");
    };
    let high = d.high_priority;
    let task = AssetTask::Texture3d(Texture3dUploadTask::new(d, fmt, wgpu_fmt, generation));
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
    ensure_texture3d_allocation(queue, device, id);
    if queue.pools.texture3d_pool.get(id).is_some() {
        replay_pending_texture3d_uploads_for_asset(queue, id, ipc);
        true
    } else {
        warn_rejected_upload("texture3d", id, "allocation failed after OOM recovery");
        remove_pending_texture3d_uploads_for_asset(queue, id, ipc);
        false
    }
}

fn replay_pending_texture3d_uploads_for_asset(
    queue: &mut AssetTransferQueue,
    asset_id: i32,
    ipc: Option<&mut DualQueueIpc>,
) {
    let pending = std::mem::take(&mut queue.pending.pending_texture3d_uploads);
    let mut replayed = 0usize;
    let mut dropped_stale = 0usize;
    let mut ipc = ipc;
    for pending_upload in pending {
        if pending_upload.data.asset_id == asset_id {
            if pending_texture3d_upload_is_stale(queue, &pending_upload) {
                dropped_stale += 1;
                complete_texture3d_upload(ipc.as_deref_mut(), asset_id);
            } else if submit_texture3d_upload(queue, pending_upload.data, ipc.as_deref_mut()) {
                replayed += 1;
            }
        } else {
            queue
                .pending
                .pending_texture3d_uploads
                .push_back(pending_upload);
        }
    }
    if replayed > 0 {
        logger::debug!("texture3d {asset_id}: replayed {replayed} deferred data upload(s)");
    }
    if dropped_stale > 0 {
        warn_rejected_upload("texture3d", asset_id, "stale deferred uploads");
    }
}

fn remove_pending_texture3d_uploads_for_asset(
    queue: &mut AssetTransferQueue,
    asset_id: i32,
    mut ipc: Option<&mut DualQueueIpc>,
) {
    let pending_before = queue.pending.pending_texture3d_uploads.len();
    queue
        .pending
        .pending_texture3d_uploads
        .retain(|upload| upload.data.asset_id != asset_id);
    let removed = pending_before.saturating_sub(queue.pending.pending_texture3d_uploads.len());
    for _ in 0..removed {
        complete_texture3d_upload(ipc.as_deref_mut(), asset_id);
    }
    if removed > 0 {
        logger::debug!("texture3d {asset_id}: removed {removed} deferred upload(s)");
    }
}

fn push_pending_texture3d_upload(queue: &mut AssetTransferQueue, data: SetTexture3DData) {
    let generation = queue.current_texture3d_upload_generation(data.asset_id);
    queue
        .pending
        .pending_texture3d_uploads
        .push_back(PendingTextureUpload::new(data, generation));
}

fn pending_texture3d_upload_is_stale(
    queue: &AssetTransferQueue,
    pending: &PendingTextureUpload<SetTexture3DData>,
) -> bool {
    pending.generation.is_some_and(|generation| {
        !queue.texture3d_upload_generation_is_current(pending.data.asset_id, generation)
    })
}

fn texture_3d_format_shape_matches(
    a: &SetTexture3DFormat,
    b: &SetTexture3DFormat,
    device: Option<&wgpu::Device>,
) -> bool {
    a.width == b.width
        && a.height == b.height
        && a.depth == b.depth
        && a.mipmap_count == b.mipmap_count
        && a.format == b.format
        && (a.profile == b.profile
            || texture_storage_matches(device, a, b, resolve_texture3d_wgpu_format))
}

#[cfg(test)]
mod tests {
    use crate::shared::ColorProfile;
    use crate::shared::buffer::SharedMemoryBufferDescriptor;
    use crate::shared::{TextureFilterMode, TextureFormat, TextureWrapMode};

    use super::*;

    fn format(asset_id: i32) -> SetTexture3DFormat {
        SetTexture3DFormat {
            asset_id,
            width: 16,
            height: 8,
            depth: 4,
            mipmap_count: 1,
            format: TextureFormat::RGBA32,
            ..Default::default()
        }
    }

    fn data(asset_id: i32) -> SetTexture3DData {
        SetTexture3DData {
            asset_id,
            data: SharedMemoryBufferDescriptor {
                length: 16,
                ..Default::default()
            },
            ..Default::default()
        }
    }

    #[test]
    fn format_without_gpu_updates_catalog_but_not_resident_pool() {
        let mut queue = AssetTransferQueue::new();

        on_set_texture_3d_format(&mut queue, format(9), None);

        assert_eq!(
            queue
                .catalogs
                .texture3d_formats
                .get(&9)
                .map(|fmt| fmt.depth),
            Some(4)
        );
        assert!(queue.pools.texture3d_pool.get(9).is_none());
    }

    #[test]
    fn properties_without_resident_texture_update_catalog() {
        let mut queue = AssetTransferQueue::new();

        on_set_texture_3d_properties(
            &mut queue,
            SetTexture3DProperties {
                asset_id: 9,
                filter_mode: TextureFilterMode::Bilinear,
                wrap_w: TextureWrapMode::Mirror,
                ..Default::default()
            },
            None,
        );

        let props = queue
            .catalogs
            .texture3d_properties
            .get(&9)
            .expect("stored props");
        assert_eq!(props.filter_mode, TextureFilterMode::Bilinear);
        assert_eq!(props.wrap_w, TextureWrapMode::Mirror);
    }

    #[test]
    fn data_without_format_is_deferred_until_format() {
        let mut queue = AssetTransferQueue::new();

        on_set_texture_3d_data(&mut queue, data(9), None, None);

        assert_eq!(queue.pending.pending_texture3d_uploads.len(), 1);
        assert_eq!(queue.pending.pending_texture3d_uploads[0].data.asset_id, 9);
    }

    #[test]
    fn data_with_format_but_no_gpu_is_deferred() {
        let mut queue = AssetTransferQueue::new();
        on_set_texture_3d_format(&mut queue, format(9), None);

        on_set_texture_3d_data(&mut queue, data(9), None, None);

        assert_eq!(queue.pending.pending_texture3d_uploads.len(), 1);
        assert_eq!(queue.pending.pending_texture3d_uploads[0].data.asset_id, 9);
    }

    #[test]
    fn profile_change_invalidates_only_uploads_for_different_storage() {
        let mut queue = AssetTransferQueue::new();
        let set_profile = |queue: &mut AssetTransferQueue, profile| {
            on_set_texture_3d_format(
                queue,
                SetTexture3DFormat {
                    profile,
                    ..format(9)
                },
                None,
            );
            queue
                .current_texture3d_upload_generation(9)
                .expect("generation")
        };
        let linear = set_profile(&mut queue, ColorProfile::Linear);
        on_set_texture_3d_data(&mut queue, data(9), None, None);

        let srgb = set_profile(&mut queue, ColorProfile::SRGB);
        assert!(!queue.texture3d_upload_generation_is_current(9, linear));
        replay_pending_texture3d_uploads_for_asset(&mut queue, 9, None);
        assert!(queue.pending.pending_texture3d_uploads.is_empty());

        assert_eq!(set_profile(&mut queue, ColorProfile::SRGBAlpha), srgb);
        assert_ne!(set_profile(&mut queue, ColorProfile::Linear), srgb);
    }

    #[test]
    fn pending_upload_with_replaced_format_generation_is_dropped() {
        let mut queue = AssetTransferQueue::new();
        on_set_texture_3d_format(&mut queue, format(9), None);
        on_set_texture_3d_data(&mut queue, data(9), None, None);
        let first_generation = queue.current_texture3d_upload_generation(9);

        on_set_texture_3d_format(
            &mut queue,
            SetTexture3DFormat {
                width: 32,
                ..format(9)
            },
            None,
        );
        replay_pending_texture3d_uploads_for_asset(&mut queue, 9, None);

        assert_ne!(
            queue.current_texture3d_upload_generation(9),
            first_generation
        );
        assert!(queue.pending.pending_texture3d_uploads.is_empty());
    }
}
