//! Shared admission helpers for texture-family upload IPC handlers.

use std::sync::Arc;

use crate::log_throttle::LogThrottle;

use super::super::limits::admit_descriptor_payload_len;
use super::super::{AssetTransferQueue, pending::TextureRetry};

static DEFERRED_UPLOAD_LOG: LogThrottle = LogThrottle::new();
static REJECTED_UPLOAD_LOG: LogThrottle = LogThrottle::new();

/// wgpu returns a placeholder handle on allocation failure. Keep it out of
/// the resident pool so a later data command can allocate from the catalog.
pub(super) fn allocate_sampled_texture<T>(
    health: Option<&crate::gpu::GpuMappedBufferHealth>,
    retries: &mut std::collections::BTreeSet<TextureRetry>,
    key: TextureRetry,
    device: &wgpu::Device,
    allocate: impl FnOnce() -> Option<T>,
) -> Option<T> {
    if retries.contains(&key) {
        return None;
    }
    let Some(health) = health else {
        return allocate();
    };
    let scope = device.push_error_scope(wgpu::ErrorFilter::OutOfMemory);
    let texture = allocate();
    if let Some(error) = pollster::block_on(scope.pop()) {
        // The scope consumes the event normally handled by on_uncaptured_error.
        health.mark_out_of_memory();
        retries.insert(key);
        static OOM: std::sync::Once = std::sync::Once::new();
        OOM.call_once(|| {
            logger::warn!(
                "texture {key:?}: discarded OOM allocation, deferring data until recovery: {error}"
            );
        });
        return None;
    }
    texture
}

/// Before device attach, use the uncompressed fallback to detect profile changes that
/// can invalidate deferred data. Once attached, use the same features as the allocator.
pub(super) fn texture_storage_matches<F>(
    device: Option<&wgpu::Device>,
    old: &F,
    new: &F,
    resolve: fn(wgpu::Features, &F) -> wgpu::TextureFormat,
) -> bool {
    let features = device.map_or_else(wgpu::Features::empty, wgpu::Device::features);
    resolve(features, old) == resolve(features, new)
}

pub(super) fn warn_rejected_upload(kind: &str, asset_id: i32, reason: &str) {
    if let Some(occurrence) = REJECTED_UPLOAD_LOG.should_log(4, 128) {
        logger::warn!(
            "{kind} {asset_id}: rejected data upload ({reason}, occurrence {occurrence})"
        );
    }
}

/// Only a retained command can safely leave its host buffer outstanding.
#[must_use]
pub(super) enum TextureUploadAdmissionResult<D> {
    Ready(D),
    Deferred,
    Rejected,
}

impl<D> TextureUploadAdmissionResult<D> {
    /// A rejected upload has no integration task to release its host buffer.
    pub(super) fn ready_or_acknowledge(self, acknowledge: impl FnOnce()) -> Option<D> {
        match self {
            Self::Ready(data) => Some(data),
            Self::Deferred => None,
            Self::Rejected => {
                acknowledge();
                None
            }
        }
    }
}

/// Immutable facts used to classify one texture-family data upload.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct TextureUploadAdmissionFacts {
    /// Shared-memory descriptor payload length from the host command.
    pub(super) payload_len: i32,
    /// Whether the matching format command has been received.
    pub(super) has_format: bool,
    /// Whether the GPU device, queue, submitter and limits are available.
    pub(super) gpu_attached: bool,
    /// Whether the resident GPU texture already exists.
    pub(super) has_resident: bool,
}

/// Pure admission decision before any allocation side effects are attempted.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum TextureUploadAdmissionDecision {
    /// An empty or negative descriptor cannot produce an upload.
    RejectEmptyPayload,
    /// Data arrived before the format row; retain it until the format arrives.
    DeferMissingFormat,
    /// Retain the command until the GPU device/queue is attached.
    DeferUntilGpuAttached,
    /// A resident texture may be allocatable from the stored format row.
    TryAllocateResident,
    /// All prerequisites are ready and the upload can be enqueued.
    Ready,
}

/// Pure decision after a missing resident texture has had one allocation attempt.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum TextureUploadPostAllocationDecision {
    /// The allocation attempt created the resident texture.
    Ready,
    DeferUntilRecovery,
    /// The attached device rejected the stored format. There is no pending allocation.
    RejectMissingResident,
}

/// Classifies the first admission phase without mutating queues or pools.
pub(super) fn plan_texture_upload_admission(
    facts: TextureUploadAdmissionFacts,
) -> TextureUploadAdmissionDecision {
    if facts.payload_len <= 0 {
        return TextureUploadAdmissionDecision::RejectEmptyPayload;
    }
    if !facts.has_format {
        return TextureUploadAdmissionDecision::DeferMissingFormat;
    }
    if !facts.gpu_attached {
        return TextureUploadAdmissionDecision::DeferUntilGpuAttached;
    }
    if !facts.has_resident {
        return TextureUploadAdmissionDecision::TryAllocateResident;
    }
    TextureUploadAdmissionDecision::Ready
}

/// Classifies the post-allocation phase without mutating queues or pools.
pub(super) fn plan_texture_post_allocation(
    has_resident_after_allocation: bool,
    retry_pending: bool,
) -> TextureUploadPostAllocationDecision {
    if has_resident_after_allocation {
        return TextureUploadPostAllocationDecision::Ready;
    }
    if retry_pending {
        return TextureUploadPostAllocationDecision::DeferUntilRecovery;
    }
    TextureUploadPostAllocationDecision::RejectMissingResident
}

/// Configuration for [`admit_texture_upload_data`].
pub(super) struct TextureUploadAdmission<
    'a,
    D,
    HasFormat,
    PendingLen,
    PushPending,
    HasResident,
    Flush,
> where
    HasFormat: Fn(&AssetTransferQueue, i32) -> bool,
    PendingLen: Fn(&AssetTransferQueue) -> usize,
    PushPending: Fn(&mut AssetTransferQueue, D),
    HasResident: Fn(&AssetTransferQueue, i32) -> bool,
    Flush: Fn(&mut AssetTransferQueue, &Arc<wgpu::Device>, i32),
{
    /// Asset queue receiving the upload or deferral.
    pub(super) queue: &'a mut AssetTransferQueue,
    /// Upload command being admitted.
    pub(super) data: D,
    /// Host asset id from the upload command.
    pub(super) asset_id: i32,
    /// Payload length from the upload command's shared-memory descriptor.
    pub(super) payload_len: i32,
    /// Diagnostic asset family label.
    pub(super) kind: &'static str,
    pub(super) retry: TextureRetry,
    /// Upload command name for deferral diagnostics.
    pub(super) format_command: &'static str,
    /// Maximum deferred command count for this texture family.
    pub(super) pending_warn_threshold: usize,
    /// Whether a format row is known for `asset_id`.
    pub(super) has_format: HasFormat,
    /// Current deferred upload queue length.
    pub(super) pending_len: PendingLen,
    /// Pushes `data` into the deferred upload queue.
    pub(super) push_pending: PushPending,
    /// Whether the resident GPU texture already exists.
    pub(super) has_resident: HasResident,
    /// Retry only this asset. Retrying all missing allocations on every data
    /// command amplifies persistent OOM failures.
    pub(super) flush_allocations: Flush,
}

/// Retains only uploads waiting for prerequisites and distinguishes rejection from deferral.
pub(super) fn admit_texture_upload_data<D, HasFormat, PendingLen, PushPending, HasResident, Flush>(
    admission: TextureUploadAdmission<
        '_,
        D,
        HasFormat,
        PendingLen,
        PushPending,
        HasResident,
        Flush,
    >,
) -> TextureUploadAdmissionResult<D>
where
    HasFormat: Fn(&AssetTransferQueue, i32) -> bool,
    PendingLen: Fn(&AssetTransferQueue) -> usize,
    PushPending: Fn(&mut AssetTransferQueue, D),
    HasResident: Fn(&AssetTransferQueue, i32) -> bool,
    Flush: Fn(&mut AssetTransferQueue, &Arc<wgpu::Device>, i32),
{
    let TextureUploadAdmission {
        queue,
        data,
        asset_id,
        payload_len,
        kind,
        retry,
        format_command,
        pending_warn_threshold,
        has_format,
        pending_len,
        push_pending,
        has_resident,
        flush_allocations,
    } = admission;
    if !admit_descriptor_payload_len(kind, asset_id, payload_len) {
        return TextureUploadAdmissionResult::Rejected;
    }

    let decision = plan_texture_upload_admission(TextureUploadAdmissionFacts {
        payload_len,
        has_format: has_format(queue, asset_id),
        gpu_attached: queue.gpu.is_attached() && queue.gpu.gpu_limits.is_some(),
        has_resident: has_resident(queue, asset_id),
    });
    let reason = match decision {
        TextureUploadAdmissionDecision::RejectEmptyPayload => {
            warn_rejected_upload(kind, asset_id, "empty or negative payload length");
            return TextureUploadAdmissionResult::Rejected;
        }
        TextureUploadAdmissionDecision::DeferMissingFormat => "missing format",
        TextureUploadAdmissionDecision::DeferUntilGpuAttached => "GPU not attached",
        TextureUploadAdmissionDecision::Ready => return TextureUploadAdmissionResult::Ready(data),
        TextureUploadAdmissionDecision::TryAllocateResident => {
            if let Some(device) = queue.gpu.gpu_device.clone() {
                flush_allocations(queue, &device, asset_id);
            }
            match plan_texture_post_allocation(
                has_resident(queue, asset_id),
                queue.pending.texture_retries.contains(&retry),
            ) {
                TextureUploadPostAllocationDecision::Ready => {
                    return TextureUploadAdmissionResult::Ready(data);
                }
                TextureUploadPostAllocationDecision::DeferUntilRecovery => "awaiting OOM recovery",
                TextureUploadPostAllocationDecision::RejectMissingResident => {
                    warn_rejected_upload(kind, asset_id, "GPU allocation rejected");
                    return TextureUploadAdmissionResult::Rejected;
                }
            }
        }
    };
    if pending_len(queue) >= pending_warn_threshold {
        warn_rejected_upload(kind, asset_id, "pending queue full");
        return TextureUploadAdmissionResult::Rejected;
    }
    push_pending(queue, data);
    let pending = pending_len(queue);
    if (pending == pending_warn_threshold
        || decision == TextureUploadAdmissionDecision::DeferMissingFormat)
        && let Some(occurrence) = DEFERRED_UPLOAD_LOG.should_log(4, 128)
    {
        logger::warn!(
            "{kind} {asset_id}: deferred {format_command} ({reason}, pending={pending}, occurrence {occurrence})"
        );
    }
    TextureUploadAdmissionResult::Deferred
}

#[cfg(test)]
mod tests {
    use super::{
        AssetTransferQueue, TextureUploadAdmission, TextureUploadAdmissionDecision,
        TextureUploadAdmissionFacts, TextureUploadAdmissionResult,
        TextureUploadPostAllocationDecision, admit_texture_upload_data,
        plan_texture_post_allocation, plan_texture_upload_admission,
    };
    use crate::backend::asset_transfers::limits::MAX_UPLOAD_PAYLOAD_BYTES;

    fn facts() -> TextureUploadAdmissionFacts {
        TextureUploadAdmissionFacts {
            payload_len: 16,
            has_format: true,
            gpu_attached: true,
            has_resident: true,
        }
    }

    #[test]
    fn empty_payload_is_rejected() {
        let decision = plan_texture_upload_admission(TextureUploadAdmissionFacts {
            payload_len: 0,
            ..facts()
        });

        assert_eq!(decision, TextureUploadAdmissionDecision::RejectEmptyPayload);
    }

    #[test]
    fn missing_format_is_deferred_before_gpu_state() {
        let decision = plan_texture_upload_admission(TextureUploadAdmissionFacts {
            has_format: false,
            gpu_attached: false,
            ..facts()
        });

        assert_eq!(decision, TextureUploadAdmissionDecision::DeferMissingFormat);
    }

    #[test]
    fn gpu_unavailable_upload_is_deferred_when_queue_has_room() {
        let decision = plan_texture_upload_admission(TextureUploadAdmissionFacts {
            gpu_attached: false,
            ..facts()
        });

        assert_eq!(
            decision,
            TextureUploadAdmissionDecision::DeferUntilGpuAttached
        );
    }

    #[test]
    fn rejected_uploads_acknowledge_once_and_deferred_uploads_keep_the_buffer() {
        let mut queue = AssetTransferQueue::new();
        for has_format in [false, true] {
            for (payload_len, pending, rejected) in [
                (-1, 0, true),
                (0, 0, true),
                (MAX_UPLOAD_PAYLOAD_BYTES + 1, 0, true),
                (i32::MAX, 0, true),
                (MAX_UPLOAD_PAYLOAD_BYTES, 0, false),
                (16, 1, true),
            ] {
                let retained = std::cell::Cell::new(pending);
                let result = admit_texture_upload_data(TextureUploadAdmission {
                    queue: &mut queue,
                    data: (),
                    asset_id: 7,
                    payload_len,
                    kind: "texture",
                    retry: super::TextureRetry::D2(7),
                    format_command: "SetTexture2DData",
                    pending_warn_threshold: 1,
                    has_format: |_, _| has_format,
                    pending_len: |_| retained.get(),
                    push_pending: |_, ()| retained.set(retained.get() + 1),
                    has_resident: |_, _| false,
                    flush_allocations: |_, _, _| panic!("no GPU expected"),
                });
                let mut acks = 0;
                assert!(result.ready_or_acknowledge(|| acks += 1).is_none());
                assert_eq!(acks, i32::from(rejected));
                assert_eq!(retained.get(), pending + usize::from(!rejected));
            }
        }
        let ready = TextureUploadAdmissionResult::Ready(7);
        assert_eq!(
            ready.ready_or_acknowledge(|| panic!("premature ack")),
            Some(7)
        );
    }

    #[test]
    fn missing_resident_requests_allocation_attempt() {
        let decision = plan_texture_upload_admission(TextureUploadAdmissionFacts {
            has_resident: false,
            ..facts()
        });

        assert_eq!(
            decision,
            TextureUploadAdmissionDecision::TryAllocateResident
        );
    }

    #[test]
    fn only_pending_recovery_defers_a_failed_allocation() {
        assert_eq!(
            plan_texture_post_allocation(false, true),
            TextureUploadPostAllocationDecision::DeferUntilRecovery
        );
        assert_eq!(
            plan_texture_post_allocation(false, false),
            TextureUploadPostAllocationDecision::RejectMissingResident
        );
        assert_eq!(
            plan_texture_post_allocation(true, false),
            TextureUploadPostAllocationDecision::Ready
        );
    }
}
