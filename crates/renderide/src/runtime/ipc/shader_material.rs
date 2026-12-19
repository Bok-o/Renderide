//! Shader routing and material batch IPC handlers.

use std::sync::OnceLock;

use crossbeam_channel::{Receiver, Sender, TryRecvError, bounded};

use crate::assets::shader::shader_variant_bits_log;
use crate::assets::{ResolvedShaderUpload, resolve_shader_upload};
use crate::backend::RenderBackend;
use crate::backend::asset_transfers::send_shader_upload_result;
use crate::frontend::RendererFrontend;
use crate::materials::{RasterPipelineKind, embedded_default_stem_for_shader_asset_name};
use crate::shared::{MaterialsUpdateBatch, ShaderUnload, ShaderUpload, ShaderUploadResult};

/// Reading a bundle can block on up to 32 MiB of disk I/O. Limit concurrent reads
/// without occupying the global frame workers or running saturated jobs in the IPC poll.
fn shader_resolver_pool() -> Option<&'static rayon::ThreadPool> {
    static POOL: OnceLock<Option<rayon::ThreadPool>> = OnceLock::new();
    POOL.get_or_init(|| {
        rayon::ThreadPoolBuilder::new()
            .num_threads(2)
            .thread_name(|index| format!("shader-resolver-{index}"))
            .build()
            .inspect_err(|err| {
                logger::warn!("shader resolver pool unavailable, using asset workers: {err}");
            })
            .ok()
    })
    .as_ref()
}

/// In-flight bundle resolution for one host upload.
pub(in crate::runtime) struct PendingShaderResolution {
    /// Host `asset_id` echoed back in the eventual `ShaderUploadResult`.
    asset_id: i32,
    /// Captured before dispatch so completion order cannot decide which route wins.
    generation: u64,
    /// Receives the resolved pipeline from the worker.
    rx: Receiver<ResolvedShaderUpload>,
}

impl PendingShaderResolution {
    fn channel(backend: &mut RenderBackend, asset_id: i32) -> (Sender<ResolvedShaderUpload>, Self) {
        let (tx, rx) = bounded(1);
        let pending = Self {
            asset_id,
            generation: backend.begin_shader_upload(asset_id),
            rx,
        };
        (tx, pending)
    }
}

/// Spawns disk-bound shader upload resolution on the dedicated resolver pool.
///
/// Current uploads are acknowledged after registration so the host can send dependent
/// materials. A replaced or unloaded upload completes with `instance_changed: false`.
pub(in crate::runtime) fn on_shader_upload(
    pending: &mut Vec<PendingShaderResolution>,
    backend: &mut RenderBackend,
    upload: ShaderUpload,
) {
    let asset_id = upload.asset_id;
    let (tx, resolution) = PendingShaderResolution::channel(backend, asset_id);
    logger::trace!(
        "shader_upload: queued async resolver asset_id={} file_present={}",
        asset_id,
        upload.file.is_some(),
    );
    let work = move || {
        let resolved = resolve_shader_upload(&upload, embedded_default_stem_for_shader_asset_name);
        let _ = tx.send(resolved);
    };
    if let Some(pool) = shader_resolver_pool() {
        pool.spawn(work);
    } else {
        crate::assets::worker::spawn_asset_job(work);
    }
    pending.push(resolution);
}

/// Queues completed [`resolve_shader_upload`] results that still own their host id.
///
/// Called at the top of [`crate::runtime::RendererRuntime::poll_ipc`] so resolutions landing
/// between ticks are applied before this tick's IPC batch (which may reference the routes) is
/// dispatched.
pub(in crate::runtime) fn drain_pending_shader_resolutions(
    pending: &mut Vec<PendingShaderResolution>,
    backend: &mut RenderBackend,
    frontend: &mut RendererFrontend,
) {
    profiling::scope!("ipc::drain_pending_shader_resolutions");
    drain_shader_uploads(pending, backend, |result| {
        send_shader_upload_result(frontend.ipc_mut(), result);
    });
}

fn drain_shader_uploads(
    pending: &mut Vec<PendingShaderResolution>,
    backend: &mut RenderBackend,
    mut acknowledge: impl FnMut(ShaderUploadResult),
) {
    pending.retain(|p| {
        let asset_id = p.asset_id;
        let unchanged = ShaderUploadResult {
            asset_id,
            instance_changed: false,
        };
        if !backend.shader_generation_is_current(asset_id, p.generation) {
            // Drop this receiver after completing the upload. A late worker cannot reply again.
            acknowledge(unchanged);
            return false;
        }
        let resolved = match p.rx.try_recv() {
            Ok(resolved) => resolved,
            Err(TryRecvError::Empty) => return true,
            Err(TryRecvError::Disconnected) => {
                logger::error!("shader_upload: resolver task disconnected for asset_id={asset_id}");
                acknowledge(unchanged);
                return false;
            }
        };
        if matches!(resolved.pipeline, RasterPipelineKind::Null) {
            match resolved.shader_asset_name.as_deref() {
                Some(name) => logger::warn!(
                    "shader_upload: asset_id={asset_id} resolved shader_asset_name={name:?} has no embedded raster route; using Null pipeline"
                ),
                None => logger::warn!(
                    "shader_upload: asset_id={asset_id} did not resolve a shader asset name; using Null pipeline"
                ),
            }
        }
        logger::info!(
            "shader_upload: asset_id={} shader_asset_name={:?} shader_variant_bits={} raster_pipeline={:?}",
            asset_id,
            resolved.shader_asset_name.as_deref(),
            shader_variant_bits_log(resolved.shader_variant_bits),
            resolved.pipeline,
        );
        if let Some(result) = backend.register_shader_route(asset_id, p.generation, resolved) {
            acknowledge(result);
        }
        false
    });
}

/// Applies a host shader-unload command to the backend shader route table.
pub(in crate::runtime) fn on_shader_unload(backend: &mut RenderBackend, unload: ShaderUnload) {
    let id = unload.asset_id;
    logger::debug!("shader_unload: asset_id={id}");
    backend.unregister_shader_route(id);
}

/// Applies or queues a host material batch depending on shared-memory availability.
pub(in crate::runtime) fn on_materials_update_batch(
    frontend: &mut RendererFrontend,
    backend: &mut RenderBackend,
    batch: MaterialsUpdateBatch,
) {
    if frontend.shared_memory().is_none() {
        logger::trace!(
            "materials update batch {} queued until shared memory is available (material_updates={} material_count={})",
            batch.update_batch_id,
            batch.material_updates.len(),
            batch.material_update_count,
        );
        backend.enqueue_materials_batch_no_shm(batch);
        return;
    }
    let (shm, ipc) = frontend.transport_pair_mut();
    let (Some(shm), Some(ipc)) = (shm, ipc) else {
        return;
    };
    backend.apply_materials_update_batch(batch, shm, ipc);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::backend::asset_transfers::drain_asset_tasks_unbounded;
    use crate::ipc::SharedMemoryAccessor;

    fn resolved(variant: u32) -> ResolvedShaderUpload {
        ResolvedShaderUpload {
            shader_asset_name: Some("unlit".into()),
            shader_variant_bits: Some(variant),
            pipeline: RasterPipelineKind::EmbeddedStem("unlit_default".into()),
        }
    }

    fn integrate(backend: &mut RenderBackend) {
        drain_asset_tasks_unbounded(
            &mut backend.asset_transfers,
            &mut backend.materials,
            &mut SharedMemoryAccessor::new(String::new()),
            &mut None,
        );
    }

    #[test]
    fn superseded_upload_completes_once_even_while_its_worker_is_busy() {
        let mut backend = RenderBackend::new();
        let (old_tx, old) = PendingShaderResolution::channel(&mut backend, 7);
        let (new_tx, new) = PendingShaderResolution::channel(&mut backend, 7);
        let mut pending = vec![old, new];
        let mut results = Vec::new();
        let mut acknowledge =
            |r: ShaderUploadResult| results.push((r.asset_id, r.instance_changed));

        drain_shader_uploads(&mut pending, &mut backend, &mut acknowledge);
        assert_eq!(pending.len(), 1);
        assert!(old_tx.send(resolved(1)).is_err());
        new_tx.send(resolved(2)).unwrap();
        drain_shader_uploads(&mut pending, &mut backend, &mut acknowledge);
        drain_shader_uploads(&mut pending, &mut backend, &mut acknowledge);

        // Only the cancelled upload has completed. The new route owns its ack until integration.
        assert!(pending.is_empty());
        assert_eq!(results, [(7, false)]);
        assert_eq!(
            backend.asset_transfer_diagnostics().integrator.main_queued,
            1
        );
    }

    #[test]
    fn late_resolution_cannot_replace_a_newer_upload() {
        let mut backend = RenderBackend::new();
        let mut frontend = RendererFrontend::new(None);
        let (old_tx, old) = PendingShaderResolution::channel(&mut backend, 7);
        let (new_tx, new) = PendingShaderResolution::channel(&mut backend, 7);
        new_tx.send(resolved(2)).unwrap();
        let mut pending = vec![new];
        drain_pending_shader_resolutions(&mut pending, &mut backend, &mut frontend);
        integrate(&mut backend);
        assert_eq!(
            backend.material_system_diagnostics().pending_shader_routes,
            1
        );

        old_tx.send(resolved(1)).unwrap();
        pending.push(old);
        drain_pending_shader_resolutions(&mut pending, &mut backend, &mut frontend);
        assert!(pending.is_empty());
        assert_eq!(
            backend.asset_transfer_diagnostics().integrator.main_queued,
            0
        );
    }

    #[test]
    fn unload_and_disconnected_workers_complete_without_enqueuing() {
        let mut backend = RenderBackend::new();
        let (tx, upload) = PendingShaderResolution::channel(&mut backend, 7);
        let (failed_tx, failed) = PendingShaderResolution::channel(&mut backend, 8);
        let mut pending = vec![upload, failed];
        on_shader_unload(&mut backend, ShaderUnload { asset_id: 7 });
        tx.send(resolved(1)).unwrap();
        drop(failed_tx);
        let mut results = Vec::new();
        drain_shader_uploads(&mut pending, &mut backend, |r| {
            results.push((r.asset_id, r.instance_changed));
        });
        assert_eq!(results, [(7, false), (8, false)]);
        assert!(pending.is_empty());
        assert_eq!(
            backend.asset_transfer_diagnostics().integrator.main_queued,
            0
        );
        assert_eq!(
            backend.material_system_diagnostics().pending_shader_routes,
            0
        );
    }

    #[test]
    fn queued_routes_recheck_generation_at_integration_per_asset() {
        let mut backend = RenderBackend::new();
        for id in [7, 8, 9] {
            let generation = backend.begin_shader_upload(id);
            assert!(
                backend
                    .register_shader_route(id, generation, resolved(1))
                    .is_none()
            );
        }
        on_shader_unload(&mut backend, ShaderUnload { asset_id: 7 });
        let replacement = backend.begin_shader_upload(8);
        integrate(&mut backend);
        assert_eq!(
            backend.material_system_diagnostics().pending_shader_routes,
            1
        );
        on_shader_unload(&mut backend, ShaderUnload { asset_id: 9 });
        assert_eq!(
            backend.material_system_diagnostics().pending_shader_routes,
            0
        );

        assert!(
            backend
                .register_shader_route(8, replacement, resolved(2))
                .is_none()
        );
        integrate(&mut backend);
        assert_eq!(
            backend.material_system_diagnostics().pending_shader_routes,
            1
        );
    }
}
