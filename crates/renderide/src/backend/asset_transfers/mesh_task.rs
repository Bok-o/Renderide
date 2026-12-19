//! Cooperative [`MeshUploadData`] integration: layout validation then GPU upload from shared memory.

use std::sync::Arc;

use crate::assets::mesh::{
    GpuMesh, MeshBufferLayout, MeshDerivedStreamDemand, MeshDerivedStreamMask,
    MeshGpuUploadContext, PreparedDerivedStreams, compute_and_validate_mesh_layout,
    mesh_upload_input_fingerprint, prepare_derived_stream_bytes, try_upload_mesh_from_raw,
};
use crate::gpu::{GpuLimits, GpuMappedBufferHealth};
use crate::ipc::{DualQueueIpc, SharedMemoryAccessor};
use crate::log_throttle::LogThrottle;
use crate::shared::{MeshUploadData, MeshUploadResult, RendererCommand};

use super::AssetTransferQueue;
use super::integrator::StepResult;
use super::mesh_upload_batch::{MeshUploadRecorder, MeshUploadStagingBatch};
use super::reliable_ack::send_background_reliable;

const MESH_PREPARE_BACKGROUND_MIN_BYTES: usize = 32 * 1024;
const MESH_PREPARE_BACKGROUND_MIN_VERTICES: i32 = 512;
static MESH_UPLOAD_FAILURE_LOG: LogThrottle = LogThrottle::new();

/// GPU handles needed by a mesh upload task.
pub(super) struct MeshTaskGpu<'a> {
    /// Logical device for mesh resource creation.
    pub(super) device: &'a Arc<wgpu::Device>,
    /// Effective GPU limits used by mesh upload validation.
    pub(super) gpu_limits: &'a Arc<GpuLimits>,
    /// Shared mapped-buffer invalidation generation from the active GPU context.
    pub(super) mapped_buffer_health: &'a Arc<GpuMappedBufferHealth>,
    /// Deferred mesh buffer upload batch for this drain.
    pub(super) mesh_upload_batch: &'a Arc<MeshUploadStagingBatch>,
    /// Whether wgpu validation scopes are enabled for mesh uploads.
    pub(super) mesh_validation_scopes_enabled: bool,
}

/// Completes a host mesh upload that carries no geometry payload.
pub(super) fn complete_empty_mesh_upload(
    queue: &mut AssetTransferQueue,
    data: &MeshUploadData,
    device: Option<&wgpu::Device>,
    ipc: &mut Option<&mut DualQueueIpc>,
) -> MeshUploadResult {
    profiling::scope!("asset::mesh_empty_upload_finalize");
    let asset_id = data.asset_id;
    let resident_replaced = if let Some(device) = device {
        let mesh = GpuMesh::empty(device, data);
        queue.pools.mesh_pool.insert(mesh)
    } else {
        queue.pools.mesh_pool.remove(asset_id)
    };
    let result = MeshUploadResult {
        asset_id,
        instance_changed: !resident_replaced,
    };
    send_mesh_upload_result(ipc, result.clone());
    result
}

/// Completes a host mesh upload with a negative result.
pub(super) fn complete_failed_mesh_upload(
    asset_id: i32,
    reason: &'static str,
    ipc: &mut Option<&mut DualQueueIpc>,
) -> MeshUploadResult {
    if let Some(occurrence) = MESH_UPLOAD_FAILURE_LOG.should_log(4, 128) {
        logger::warn!("mesh {asset_id}: upload failed: {reason} occurrence={occurrence}");
    }
    let result = MeshUploadResult {
        asset_id,
        instance_changed: false,
    };
    send_mesh_upload_result(ipc, result.clone());
    result
}

/// Sends a mesh upload completion result to the host when IPC is available.
pub(super) fn send_mesh_upload_result(
    ipc: &mut Option<&mut DualQueueIpc>,
    result: MeshUploadResult,
) -> bool {
    let asset_id = result.asset_id;
    let instance_changed = result.instance_changed;
    send_background_reliable(ipc, RendererCommand::MeshUploadResult(result), || {
        format!(
            "mesh {asset_id}: failed to enqueue reliable MeshUploadResult ack (instance_changed={instance_changed})"
        )
    })
}

fn retry_interrupted_upload(retried: bool, started: u64, current: u64) -> bool {
    !retried && started != current
}

/// Stage for a single mesh upload task.
#[derive(Debug)]
enum MeshStage {
    /// Compute and cache [`MeshBufferLayout`] (CPU only).
    PendingLayout,
    /// Derived stream bytes are being prepared on the asset worker pool.
    PreparingDerived {
        raw: Arc<[u8]>,
        layout: MeshBufferLayout,
        mapped_buffer_generation: u64,
        derived_stream_demand: MeshDerivedStreamDemand,
        rx: crossbeam_channel::Receiver<PreparedDerivedStreams>,
    },
    /// Host bytes are captured and ready for renderer-thread GPU upload.
    PendingGpuUpload {
        raw: Arc<[u8]>,
        layout: MeshBufferLayout,
        mapped_buffer_generation: u64,
        derived_stream_demand: MeshDerivedStreamDemand,
        prepared_derived_streams: Option<Arc<PreparedDerivedStreams>>,
    },
}

/// One in-flight mesh upload driven by [`super::integrator::drain_asset_tasks`].
#[derive(Debug)]
pub struct MeshUploadTask {
    data: MeshUploadData,
    generation: u64,
    stage: MeshStage,
    retried_gpu_upload: bool,
}

impl MeshUploadTask {
    /// Builds a task starting at layout validation.
    pub fn new(data: MeshUploadData, generation: u64) -> Self {
        Self {
            data,
            generation,
            stage: MeshStage::PendingLayout,
            retried_gpu_upload: false,
        }
    }

    /// Returns whether this upload came from a high-priority host command.
    #[cfg(test)]
    pub fn high_priority(&self) -> bool {
        self.data.high_priority
    }

    /// Runs at most one stage (layout, then GPU upload).
    pub(super) fn step(
        &mut self,
        queue: &mut AssetTransferQueue,
        gpu: MeshTaskGpu<'_>,
        shm: &mut SharedMemoryAccessor,
        ipc: &mut Option<&mut DualQueueIpc>,
    ) -> StepResult {
        if !self.is_current(queue) {
            return self.drop_stale_upload(queue, "step");
        }
        if matches!(self.stage, MeshStage::PendingLayout) {
            return self.start_pending_layout(queue, gpu, shm, ipc);
        }
        if matches!(self.stage, MeshStage::PreparingDerived { .. }) {
            return self.poll_preparing_derived(ipc);
        }
        if matches!(self.stage, MeshStage::PendingGpuUpload { .. }) {
            // YieldBackground alone can rotate back in this same drain.
            if self.retried_gpu_upload && gpu.mapped_buffer_health.oom_pending() {
                return StepResult::YieldBackground;
            }
            return self.run_pending_gpu_upload(queue, gpu, ipc);
        }
        StepResult::Done
    }

    /// Starts layout resolution and shared-memory capture before the GPU upload step.
    fn start_pending_layout(
        &mut self,
        queue: &mut AssetTransferQueue,
        gpu: MeshTaskGpu<'_>,
        shm: &mut SharedMemoryAccessor,
        ipc: &mut Option<&mut DualQueueIpc>,
    ) -> StepResult {
        profiling::scope!("asset::mesh_pending_layout");
        let asset_id = self.data.asset_id;
        if self.data.buffer.length <= 0 {
            complete_empty_mesh_upload(queue, &self.data, Some(gpu.device.as_ref()), ipc);
            return StepResult::Done;
        }
        let layout = match self.resolve_layout(queue) {
            Ok(layout) => layout,
            Err(reason) => {
                complete_failed_mesh_upload(asset_id, reason, ipc);
                return StepResult::Done;
            }
        };

        let data = self.data.clone();
        let derived_stream_demand = queue
            .pools
            .mesh_pool
            .derived_stream_demand_for_upload(asset_id, &data);
        let raw_len = data.buffer.length.max(0) as usize;
        let raw_arc = Self::copy_mesh_payload(shm, &data, raw_len);
        let Some(raw) = raw_arc else {
            complete_failed_mesh_upload(asset_id, "shared memory payload unavailable", ipc);
            return StepResult::Done;
        };

        let mapped_buffer_generation = gpu.mapped_buffer_health.generation();
        if should_prepare_derived_streams_on_worker(&data, raw.len(), derived_stream_demand) {
            let rx = spawn_prepare_derived_streams(
                Arc::clone(&raw),
                data,
                layout,
                derived_stream_demand,
            );
            self.stage = MeshStage::PreparingDerived {
                raw,
                layout,
                mapped_buffer_generation,
                derived_stream_demand,
                rx,
            };
        } else {
            let prepared =
                prepare_derived_stream_bytes(&raw, &data, &layout, derived_stream_demand);
            self.stage = MeshStage::PendingGpuUpload {
                raw,
                layout,
                mapped_buffer_generation,
                derived_stream_demand,
                prepared_derived_streams: Some(Arc::new(prepared)),
            };
        }
        StepResult::Continue
    }

    fn poll_preparing_derived(&mut self, ipc: &mut Option<&mut DualQueueIpc>) -> StepResult {
        profiling::scope!("asset::mesh_prepare_derived_poll");
        let stage = std::mem::replace(&mut self.stage, MeshStage::PendingLayout);
        let MeshStage::PreparingDerived {
            raw,
            layout,
            mapped_buffer_generation,
            derived_stream_demand,
            rx,
        } = stage
        else {
            return StepResult::Done;
        };
        match rx.try_recv() {
            Ok(prepared) => {
                self.stage = MeshStage::PendingGpuUpload {
                    raw,
                    layout,
                    mapped_buffer_generation,
                    derived_stream_demand,
                    prepared_derived_streams: Some(Arc::new(prepared)),
                };
                StepResult::Continue
            }
            Err(crossbeam_channel::TryRecvError::Empty) => {
                self.stage = MeshStage::PreparingDerived {
                    raw,
                    layout,
                    mapped_buffer_generation,
                    derived_stream_demand,
                    rx,
                };
                StepResult::YieldBackground
            }
            Err(crossbeam_channel::TryRecvError::Disconnected) => {
                complete_failed_mesh_upload(
                    self.data.asset_id,
                    "derived stream preparation failed",
                    ipc,
                );
                StepResult::Done
            }
        }
    }

    /// Checks the entire packed host payload before either derived-stream preparation path.
    fn resolve_layout(
        &self,
        queue: &mut AssetTransferQueue,
    ) -> Result<MeshBufferLayout, &'static str> {
        profiling::scope!("asset::mesh_layout");
        let asset_id = self.data.asset_id;
        let input_fp = mesh_upload_input_fingerprint(&self.data);
        let cached = queue
            .pools
            .mesh_pool
            .get_cached_mesh_layout(asset_id, input_fp);
        let layout = cached
            .or_else(|| compute_and_validate_mesh_layout(&self.data))
            .ok_or("invalid layout or buffer descriptor")?;

        // Payload length is independent of the layout fingerprint. The contiguous layout
        // includes the interleaved attributes, indices, skinning data and blendshape frames.
        if layout.total_buffer_length > self.data.buffer.length.max(0) as usize {
            return Err("payload shorter than the declared mesh layout");
        }
        if cached.is_none() {
            queue
                .pools
                .mesh_pool
                .set_cached_mesh_layout(asset_id, input_fp, layout);
        }
        Ok(layout)
    }

    /// Copies the shared-memory mesh payload into an owned slice for background upload.
    fn copy_mesh_payload(
        shm: &mut SharedMemoryAccessor,
        data: &MeshUploadData,
        raw_len: usize,
    ) -> Option<Arc<[u8]>> {
        profiling::scope!("asset::mesh_shared_memory_read");
        shm.with_read_bytes(&data.buffer, |raw| raw.get(..raw_len).map(Arc::from))
    }

    /// Uploads captured mesh data on the renderer's cooperative GPU integration path.
    fn run_pending_gpu_upload(
        &mut self,
        queue: &mut AssetTransferQueue,
        gpu: MeshTaskGpu<'_>,
        ipc: &mut Option<&mut DualQueueIpc>,
    ) -> StepResult {
        profiling::scope!("asset::mesh_gpu_upload_step");
        let stage = std::mem::replace(&mut self.stage, MeshStage::PendingLayout);
        let MeshStage::PendingGpuUpload {
            raw,
            layout,
            mapped_buffer_generation,
            derived_stream_demand,
            prepared_derived_streams,
        } = stage
        else {
            return StepResult::Done;
        };
        let asset_id = self.data.asset_id;
        // CPU preparation holds only owned bytes. Start the GPU transaction with
        // the current resident and generation, even if recovery ran during preparation.
        let existing = queue.pools.mesh_pool.get(asset_id).cloned();
        let current = gpu.mapped_buffer_health.generation();
        if current != mapped_buffer_generation {
            static RESUMED: std::sync::Once = std::sync::Once::new();
            RESUMED.call_once(|| { logger::info!("mesh {asset_id}: resuming prepared upload after GPU invalidation {mapped_buffer_generation} -> {current}"); });
        }
        let mapped_buffer_generation = current;
        let upload_result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let upload_recorder = MeshUploadRecorder::new(gpu.mesh_upload_batch.as_ref());
            let validation_scopes_enabled = gpu.mesh_validation_scopes_enabled;
            let ctx = MeshGpuUploadContext {
                device: gpu.device.as_ref(),
                upload_sink: &upload_recorder,
                prepared_derived_streams: prepared_derived_streams.as_deref(),
                gpu_limits: gpu.gpu_limits.as_ref(),
                mapped_buffer_health: gpu.mapped_buffer_health.as_ref(),
                mapped_buffer_generation,
                derived_stream_demand,
                validation_scopes_enabled,
            };
            crate::profiling::plot_mesh_derived_stream_masks(derived_stream_demand.mask.bits(), 0);
            let upload_result = if ctx.validation_scopes_enabled {
                crate::profiling::scope!("asset::mesh_validation_scope");
                let validation_scope = ctx.device.push_error_scope(wgpu::ErrorFilter::Validation);
                let upload_result =
                    try_upload_mesh_from_raw(ctx, &raw, &self.data, existing, &layout);
                if let Some(err) = pollster::block_on(validation_scope.pop()) {
                    logger::error!("mesh {asset_id}: GPU upload validation failed: {err}");
                    return None;
                }
                upload_result
            } else {
                try_upload_mesh_from_raw(ctx, &raw, &self.data, existing, &layout)
            };
            if upload_result.is_some() {
                upload_recorder.flush();
            }
            if validation_scopes_enabled {
                #[cfg(feature = "tracy")]
                tracy_client::plot!("mesh_upload::validation_scope_use", 1.0);
            } else {
                #[cfg(feature = "tracy")]
                tracy_client::plot!("mesh_upload::validation_scope_use", 0.0);
            }
            upload_result
        }));
        let Ok(upload_result) = upload_result else {
            if self.is_current(queue) {
                complete_failed_mesh_upload(asset_id, "GPU upload panicked", ipc);
            } else {
                Self::log_stale_upload(asset_id, self.generation, queue, "gpu-panic");
            }
            return StepResult::Done;
        };
        // Failed recorders never flush. Keep the payload until one more attempt,
        // subject to the usual unload/supersession check at the start of step().
        if upload_result.is_none()
            && retry_interrupted_upload(
                self.retried_gpu_upload,
                mapped_buffer_generation,
                gpu.mapped_buffer_health.generation(),
            )
        {
            static RETRY: std::sync::Once = std::sync::Once::new();
            RETRY.call_once(|| {
                logger::info!("mesh {asset_id}: retrying interrupted GPU upload once");
            });
            self.retried_gpu_upload = true;
            self.stage = MeshStage::PendingGpuUpload {
                raw,
                layout,
                mapped_buffer_generation,
                derived_stream_demand,
                prepared_derived_streams,
            };
            return StepResult::YieldBackground;
        }
        Self::finalize_gpu_upload(asset_id, self.generation, upload_result, queue, ipc)
    }

    /// Stores a completed GPU upload and sends the host result.
    fn finalize_gpu_upload(
        asset_id: i32,
        generation: u64,
        upload_result: Option<GpuMesh>,
        queue: &mut AssetTransferQueue,
        ipc: &mut Option<&mut DualQueueIpc>,
    ) -> StepResult {
        if !queue.mesh_upload_generation_is_current(asset_id, generation) {
            Self::log_stale_upload(asset_id, generation, queue, "finalize");
            return StepResult::Done;
        }
        let Some(mesh) = upload_result else {
            complete_failed_mesh_upload(asset_id, "GPU upload rejected", ipc);
            return StepResult::Done;
        };
        profiling::scope!("asset::mesh_upload_finalize");
        let existed_before = queue.pools.mesh_pool.insert(mesh);
        send_mesh_upload_result(
            ipc,
            MeshUploadResult {
                asset_id,
                instance_changed: !existed_before,
            },
        );
        StepResult::Done
    }

    fn is_current(&self, queue: &AssetTransferQueue) -> bool {
        queue.mesh_upload_generation_is_current(self.data.asset_id, self.generation)
    }

    fn drop_stale_upload(&self, queue: &AssetTransferQueue, stage: &'static str) -> StepResult {
        Self::log_stale_upload(self.data.asset_id, self.generation, queue, stage);
        StepResult::Done
    }

    fn log_stale_upload(
        asset_id: i32,
        generation: u64,
        queue: &AssetTransferQueue,
        stage: &'static str,
    ) {
        logger::trace!(
            "mesh {asset_id}: dropping stale upload generation {generation} at {stage} (current={:?})",
            queue.current_mesh_upload_generation(asset_id)
        );
    }
}

fn should_prepare_derived_streams_on_worker(
    data: &MeshUploadData,
    raw_len: usize,
    demand: MeshDerivedStreamDemand,
) -> bool {
    if demand.mask.is_empty() {
        return false;
    }
    raw_len >= MESH_PREPARE_BACKGROUND_MIN_BYTES
        || data.vertex_count >= MESH_PREPARE_BACKGROUND_MIN_VERTICES
        || demand
            .mask
            .intersects(MeshDerivedStreamMask::TANGENT | MeshDerivedStreamMask::RAW_TANGENT)
}

fn spawn_prepare_derived_streams(
    raw: Arc<[u8]>,
    data: MeshUploadData,
    layout: MeshBufferLayout,
    demand: MeshDerivedStreamDemand,
) -> crossbeam_channel::Receiver<PreparedDerivedStreams> {
    profiling::scope!("asset::mesh_prepare_derived_spawn");
    let (tx, rx) = crossbeam_channel::bounded(1);
    crate::assets::worker::spawn_asset_job(move || {
        profiling::scope!("asset::mesh_prepare_derived_worker");
        #[cfg(feature = "tracy")]
        tracy_client::plot!("mesh_upload::background_jobs", 1.0);
        let prepared = prepare_derived_stream_bytes(&raw, &data, &layout, demand);
        let _ = tx.send(prepared);
    });
    rx
}

#[cfg(test)]
mod tests {
    use crate::shared::buffer::SharedMemoryBufferDescriptor;
    use crate::shared::{
        BlendshapeBufferDescriptor, BlendshapeDataFlags, IndexBufferFormat,
        SubmeshBufferDescriptor, VertexAttributeDescriptor, VertexAttributeFormat,
        VertexAttributeType,
    };

    use super::*;

    #[test]
    fn retry_only_first_interrupted_gpu_attempt() {
        assert!(!retry_interrupted_upload(false, 1, 1));
        assert!(retry_interrupted_upload(false, 1, 4));
        assert!(!retry_interrupted_upload(true, 4, 5));
    }

    fn empty_upload(asset_id: i32) -> MeshUploadData {
        MeshUploadData {
            asset_id,
            buffer: SharedMemoryBufferDescriptor {
                length: 0,
                ..Default::default()
            },
            ..Default::default()
        }
    }

    fn upload(asset_id: i32) -> MeshUploadData {
        MeshUploadData {
            asset_id,
            buffer: SharedMemoryBufferDescriptor {
                length: 16,
                ..Default::default()
            },
            ..Default::default()
        }
    }

    fn position_upload(vertex_count: i32, length: i32) -> MeshUploadData {
        MeshUploadData {
            vertex_count,
            vertex_attributes: vec![VertexAttributeDescriptor {
                attribute: VertexAttributeType::Position,
                format: VertexAttributeFormat::Float32,
                dimensions: 3,
            }],
            buffer: SharedMemoryBufferDescriptor {
                length,
                ..Default::default()
            },
            ..upload(46)
        }
    }

    #[test]
    fn short_position_payload_fails_before_inline_or_worker_preparation() {
        let mut queue = AssetTransferQueue::new();
        for count in [3, MESH_PREPARE_BACKGROUND_MIN_VERTICES] {
            let task = MeshUploadTask::new(position_upload(count, 12), 1);
            assert!(task.resolve_layout(&mut queue).is_err());
        }
    }

    #[test]
    fn overflowing_mesh_metadata_fails_layout_resolution() {
        let mut queue = AssetTransferQueue::new();
        let mut data = position_upload(3, 39);
        data.vertex_attributes[0].dimensions = i32::MAX;
        assert!(
            MeshUploadTask::new(data, 1)
                .resolve_layout(&mut queue)
                .is_err()
        );

        let mut data = position_upload(3, 39);
        data.submeshes.push(SubmeshBufferDescriptor {
            index_start: i32::MAX,
            index_count: 1,
            ..Default::default()
        });
        assert!(
            MeshUploadTask::new(data, 1)
                .resolve_layout(&mut queue)
                .is_err()
        );

        let mut data = position_upload(0, 12);
        data.bone_count = 1 << 25; // Exactly 2 GiB of bind poses, beyond an i32 byte count.
        assert!(
            MeshUploadTask::new(data, 1)
                .resolve_layout(&mut queue)
                .is_err()
        );
    }

    #[test]
    fn cached_mesh_layout_still_requires_the_full_payload() {
        let mut queue = AssetTransferQueue::new();
        let mut task = MeshUploadTask::new(position_upload(3, 39), 1);
        let layout = task.resolve_layout(&mut queue).expect("complete payload");
        assert_eq!(layout.vertex_size, 36);
        assert_eq!(layout.total_buffer_length, 39);

        task.data.buffer.length = 12;
        assert!(task.resolve_layout(&mut queue).is_err());
        task.data.buffer.length = 36; // Missing the three per-vertex bone count bytes.
        assert!(task.resolve_layout(&mut queue).is_err());
        task.data.buffer.length = 40;
        assert_eq!(task.resolve_layout(&mut queue), Ok(layout));
    }

    #[test]
    fn mesh_layout_requires_all_attributes_indices_skinning_and_blendshapes() {
        let mut queue = AssetTransferQueue::new();
        let mut data = position_upload(3, 36);
        data.vertex_attributes.push(VertexAttributeDescriptor {
            attribute: VertexAttributeType::Normal,
            ..data.vertex_attributes[0]
        });
        data.index_buffer_format = IndexBufferFormat::UInt32;
        data.submeshes.push(SubmeshBufferDescriptor {
            index_count: 3,
            ..Default::default()
        });
        data.bone_weight_count = 3;
        data.bone_count = 1;
        data.blendshape_buffers.push(BlendshapeBufferDescriptor {
            data_flags: BlendshapeDataFlags(BlendshapeDataFlags::POSITIONS),
            ..Default::default()
        });
        let mut task = MeshUploadTask::new(data, 1);
        let required = 72 + 12 + 3 + 24 + 64 + 36;
        for length in [36, 72, 84, 87, 111, 175, required - 1] {
            task.data.buffer.length = length;
            assert!(task.resolve_layout(&mut queue).is_err(), "length={length}");
        }
        task.data.buffer.length = required;
        assert!(task.resolve_layout(&mut queue).is_ok());
    }

    #[test]
    fn empty_mesh_without_gpu_completes_host_callback_semantics() {
        let mut queue = AssetTransferQueue::new();
        let mut ipc = None;

        let result = complete_empty_mesh_upload(&mut queue, &empty_upload(42), None, &mut ipc);

        assert_eq!(result.asset_id, 42);
        assert!(result.instance_changed);
        assert!(queue.pools.mesh_pool.is_empty());
        assert_eq!(queue.integrator.total_queued(), 0);
        assert!(queue.pending.pending_mesh_uploads.is_empty());
    }

    #[test]
    fn rejected_gpu_upload_allows_same_asset_resubmission() {
        let mut queue = AssetTransferQueue::new();
        let generation = queue.begin_mesh_upload_generation(43);
        MeshUploadTask::finalize_gpu_upload(43, generation, None, &mut queue, &mut None);
        let mut shm = SharedMemoryAccessor::new(String::new());
        super::super::try_process_mesh_upload(&mut queue, upload(43), Some(&mut shm), None);
        assert!(!queue.mesh_upload_generation_is_current(43, generation));
        assert_eq!(queue.pending.pending_mesh_uploads[0].asset_id, 43);
    }

    #[test]
    fn failed_mesh_upload_completes_host_callback_semantics() {
        let mut ipc = None;

        let result = complete_failed_mesh_upload(43, "test failure", &mut ipc);

        assert_eq!(result.asset_id, 43);
        assert!(!result.instance_changed);
    }

    #[test]
    fn mesh_upload_result_without_ipc_reports_not_queued() {
        let mut ipc = None;

        let queued = send_mesh_upload_result(
            &mut ipc,
            MeshUploadResult {
                asset_id: 44,
                instance_changed: false,
            },
        );

        assert!(!queued);
    }

    #[test]
    fn missing_shared_memory_payload_is_rejected_before_gpu_upload() {
        let prefix = format!("renderide_test_missing_mesh_{}", std::process::id());
        let mut shm = SharedMemoryAccessor::new(prefix);
        let data = MeshUploadData {
            asset_id: 45,
            buffer: SharedMemoryBufferDescriptor {
                buffer_id: 45,
                buffer_capacity: 16,
                length: 16,
                ..Default::default()
            },
            ..Default::default()
        };

        let raw = MeshUploadTask::copy_mesh_payload(&mut shm, &data, 16);

        assert!(raw.is_none());
    }

    #[test]
    fn superseded_mesh_upload_task_is_not_current() {
        let mut queue = AssetTransferQueue::new();
        let first_generation = queue.begin_mesh_upload_generation(45);
        let task = MeshUploadTask::new(upload(45), first_generation);

        let second_generation = queue.begin_mesh_upload_generation(45);

        assert_ne!(first_generation, second_generation);
        assert!(!task.is_current(&queue));
        assert!(queue.mesh_upload_generation_is_current(45, second_generation));
    }
}
