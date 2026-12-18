//! Runtime reflection-probe cubemaps captured for OnChanges and realtime probes.

use std::sync::Arc;

use hashbrown::{HashMap, HashSet};

use crate::scene::{ReflectionProbeEntry, RenderSpaceId, reflection_probe_solid_color};
use crate::shared::ReflectionProbeType;

/// Stable identity for one host reflection probe capture slot.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub(crate) struct RuntimeReflectionProbeCaptureKey {
    /// Render space that owns the probe.
    pub(crate) space_id: RenderSpaceId,
    /// Renderer-local identity, independent of the host's dense renderable index.
    pub(crate) instance_id: u64,
    /// Changing the update mode invalidates the previous mode's source.
    pub(crate) realtime: bool,
}

impl RuntimeReflectionProbeCaptureKey {
    /// Identity of the current capture source, if this probe can contribute one.
    pub(crate) fn for_probe(space_id: RenderSpaceId, probe: &ReflectionProbeEntry) -> Option<Self> {
        let state = probe.state;
        if probe.transform_id < 0
            || state.r#type == ReflectionProbeType::Baked
            || reflection_probe_solid_color(state)
        {
            return None;
        }
        Some(Self {
            space_id,
            instance_id: probe.instance_id,
            realtime: state.r#type == ReflectionProbeType::Realtime,
        })
    }
}

/// Backend state for the exact generation awaiting a host completion or recapture.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum RuntimeCaptureStatus {
    /// The source was removed or replaced before filtering finished.
    Missing,
    /// The source is waiting for final IBL and optional SH2.
    Filtering,
    /// The filtered source is available.
    Ready,
}

/// Newly captured runtime cubemap for a dynamic reflection probe.
pub(crate) struct RuntimeReflectionProbeCapture {
    /// Capture slot identity.
    pub(crate) key: RuntimeReflectionProbeCaptureKey,
    /// Monotonic renderer-side capture generation.
    pub(crate) generation: u64,
    /// Cubemap face edge in texels.
    pub(crate) face_size: u32,
    /// Number of mips allocated on the captured texture.
    pub(crate) mip_levels: u32,
    /// Captured texture kept alive with the source view.
    pub(crate) texture: Arc<wgpu::Texture>,
    /// Cube-dimension view over the captured texture.
    pub(crate) view: Arc<wgpu::TextureView>,
    /// 2D-array view over the captured texture.
    pub(crate) array_view: Arc<wgpu::TextureView>,
}

/// Latest captured source for one dynamic reflection probe.
#[derive(Clone)]
pub(crate) struct RuntimeReflectionProbeCaptureSource {
    /// Capture slot identity.
    pub(crate) key: RuntimeReflectionProbeCaptureKey,
    /// Monotonic renderer-side capture generation.
    pub(crate) generation: u64,
    /// Cubemap face edge in texels.
    pub(crate) face_size: u32,
    /// Number of mips allocated on the captured texture.
    pub(crate) mip_levels: u32,
    /// Captured texture kept alive with the source view.
    pub(crate) texture: Arc<wgpu::Texture>,
    /// Cube-dimension view over the captured texture.
    pub(crate) view: Arc<wgpu::TextureView>,
    /// 2D-array view over the captured texture.
    pub(crate) array_view: Arc<wgpu::TextureView>,
}

/// Latest runtime cubemap captures keyed by host probe identity.
#[derive(Default)]
pub(crate) struct RuntimeReflectionProbeCaptureStore {
    captures: HashMap<RuntimeReflectionProbeCaptureKey, RuntimeReflectionProbeCaptureSource>,
    /// Superseded generations can still own textures through queued SH2 projections.
    retired: HashSet<u64>,
}

impl RuntimeReflectionProbeCaptureStore {
    /// Stores the latest capture for a probe, replacing any older generation.
    pub(crate) fn insert(&mut self, capture: RuntimeReflectionProbeCapture) {
        let previous = self.captures.insert(
            capture.key,
            RuntimeReflectionProbeCaptureSource {
                key: capture.key,
                generation: capture.generation,
                face_size: capture.face_size,
                mip_levels: capture.mip_levels,
                texture: capture.texture,
                view: capture.view,
                array_view: capture.array_view,
            },
        );
        if let Some(previous) = previous {
            self.retired.insert(previous.generation);
        }
    }

    /// Returns the latest captured source for a probe.
    pub(crate) fn get(
        &self,
        key: RuntimeReflectionProbeCaptureKey,
    ) -> Option<&RuntimeReflectionProbeCaptureSource> {
        self.captures.get(&key)
    }

    /// Returns retired generations from all spaces and both modes, which share a counter.
    pub(super) fn retain_active(
        &mut self,
        active: &HashSet<RuntimeReflectionProbeCaptureKey>,
    ) -> HashSet<u64> {
        self.captures.retain(|key, capture| {
            if active.contains(key) {
                return true;
            }
            self.retired.insert(capture.generation);
            false
        });
        std::mem::take(&mut self.retired)
    }

    /// Removes captures owned by closed render spaces.
    pub(crate) fn purge_spaces(&mut self, spaces: &HashSet<RenderSpaceId>) -> usize {
        let before = self.captures.len();
        self.captures
            .retain(|key, _capture| !spaces.contains(&key.space_id));
        before.saturating_sub(self.captures.len())
    }
}
