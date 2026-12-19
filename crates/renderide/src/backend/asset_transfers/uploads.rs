//! Shared-memory ingestion and queue draining for [`super::AssetTransferQueue`].
//!
//! Split into [`allocations`], [`attach`], [`texture2d`], [`mesh`], and [`render_texture`] for clarity.

mod allocations;
mod attach;
mod auxiliary;
mod cubemap;
mod mesh;
mod render_texture;
mod texture2d;
mod texture3d;
mod texture_common;
mod video_texture;

pub use attach::attach_flush_pending_asset_uploads;
pub use auxiliary::{
    on_desktop_texture_properties_update, on_gaussian_splat_config,
    on_gaussian_splat_upload_encoded, on_gaussian_splat_upload_raw, on_point_render_buffer_unload,
    on_point_render_buffer_upload, on_set_desktop_texture_properties,
    on_trail_render_buffer_unload, on_trail_render_buffer_upload, on_unload_desktop_texture,
    on_unload_gaussian_splat,
};
pub use cubemap::{
    on_set_cubemap_data, on_set_cubemap_format, on_set_cubemap_properties, on_unload_cubemap,
};
pub use mesh::{on_mesh_unload, try_process_mesh_upload};
pub use render_texture::{on_set_render_texture_format, on_unload_render_texture};
pub use texture2d::{
    on_set_texture_2d_data, on_set_texture_2d_format, on_set_texture_2d_properties,
    on_unload_texture_2d,
};
pub use texture3d::{
    on_set_texture_3d_data, on_set_texture_3d_format, on_set_texture_3d_properties,
    on_unload_texture_3d,
};
pub use video_texture::{
    on_unload_video_texture, on_video_texture_load, on_video_texture_properties,
    on_video_texture_start_audio_track, on_video_texture_update,
};

/// Deferred [`MeshUploadData`](crate::shared::MeshUploadData) count that emits queue-pressure diagnostics.
pub const PENDING_MESH_UPLOAD_WARN_THRESHOLD: usize = 256;

/// Deferred texture data command count that emits queue-pressure diagnostics.
pub const PENDING_TEXTURE_UPLOAD_WARN_THRESHOLD: usize = 256;

/// Deferred Texture3D data command count that emits queue-pressure diagnostics.
pub const PENDING_TEXTURE3D_UPLOAD_WARN_THRESHOLD: usize = 256;

/// Deferred cubemap data command count that emits queue-pressure diagnostics.
pub const PENDING_CUBEMAP_UPLOAD_WARN_THRESHOLD: usize = 256;

/// A failed second attempt releases outstanding host buffers, just like a permanent rejection.
pub(super) fn retry_texture_allocations(
    queue: &mut super::AssetTransferQueue,
    mut ipc: Option<&mut crate::ipc::DualQueueIpc>,
    deadline: std::time::Instant,
) {
    use super::pending::TextureRetry;
    if queue.pending.texture_retries.is_empty() {
        return;
    }
    let Some(device) = queue.gpu.gpu_device.clone() else {
        return;
    };
    while !queue.pending.texture_retries.is_empty()
        && std::time::Instant::now() < deadline
        && !queue
            .gpu
            .mapped_buffer_health
            .as_ref()
            .is_some_and(|health| health.oom_pending())
    {
        let Some(key) = queue.pending.texture_retries.pop_first() else {
            break;
        };
        static RETRY: std::sync::Once = std::sync::Once::new();
        RETRY.call_once(|| {
            logger::info!("Retrying texture allocation {key:?} after GPU OOM recovery");
        });
        let recovered = match key {
            TextureRetry::D2(id) => {
                texture2d::retry_allocation(queue, &device, id, ipc.as_deref_mut())
            }
            TextureRetry::D3(id) => {
                texture3d::retry_allocation(queue, &device, id, ipc.as_deref_mut())
            }
            TextureRetry::Cube(id) => {
                cubemap::retry_allocation(queue, &device, id, ipc.as_deref_mut())
            }
        };
        // A second scoped OOM also records a recovery request. Do not retry this command again.
        if !recovered {
            queue.pending.texture_retries.remove(&key);
        }
    }
}
