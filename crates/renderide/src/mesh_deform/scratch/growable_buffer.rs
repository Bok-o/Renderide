//! GPU buffer recipe with on-demand power-of-two growth for per-frame mesh deform scratch slabs.
//!
//! The pattern is shared by every [`super::MeshDeformScratch`] buffer: a static descriptor names
//! the buffer's label, usage flags, and minimum size; [`GrowableBuffer::create`] allocates it; and
//! [`GrowableBuffer::ensure`] replaces it with a larger buffer when a write exceeds capacity.

/// Static description of a growable scratch buffer: label, usage, and minimum size floor.
///
/// Centralises the per-buffer recipe so [`super::MeshDeformScratch::new`] and the [`Self::ensure`]
/// growth path share one buffer descriptor and one log message format.
pub(super) struct GrowableBuffer {
    pub(super) label: &'static str,
    pub(super) usage: wgpu::BufferUsages,
    /// Floor below which the buffer is never sized. Matches the `.max(N)` literals from the
    /// per-call buffer descriptors.
    pub(super) min_size: u64,
}

/// Grow geometrically up to the effective limit, including a final non-power-of-two step.
fn growth_size(need_bytes: u64, min_size: u64, limit: u64) -> Option<u64> {
    let need = need_bytes.max(min_size);
    (need <= limit).then(|| need.checked_next_power_of_two().unwrap_or(limit).min(limit))
}

impl GrowableBuffer {
    /// Creates a new GPU buffer sized to `max(requested, self.min_size)`.
    pub(super) fn create(&self, device: &wgpu::Device, requested: u64) -> wgpu::Buffer {
        let buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some(self.label),
            size: requested.max(self.min_size),
            usage: self.usage,
            mapped_at_creation: false,
        });
        crate::profiling::note_resource_churn!(Buffer, "mesh_deform::scratch_buffer");
        buffer
    }

    /// Ensures `buf` is at least `need_bytes` long, growing to the next power of two.
    ///
    /// Returns `false` (and logs a warning) when growth would exceed the effective limit. The buffer
    /// is left unchanged in that case so the caller can fall back to a smaller dispatch.
    pub(super) fn ensure(
        &self,
        device: &wgpu::Device,
        buf: &mut wgpu::Buffer,
        need_bytes: u64,
        limit: u64,
    ) -> bool {
        if need_bytes <= buf.size() {
            return true;
        }
        let Some(next) = growth_size(need_bytes, self.min_size, limit) else {
            static REJECTED: crate::log_throttle::LogThrottle =
                crate::log_throttle::LogThrottle::new();
            if REJECTED.should_log(1, 300).is_some() {
                logger::warn!(
                    "mesh deform scratch: skipping dispatch, {} needs {} bytes (device limit {})",
                    self.label,
                    need_bytes,
                    limit
                );
            }
            return false;
        };
        *buf = self.create(device, next);
        true
    }
}

/// Bytes per skinning palette matrix (column-major `mat4`).
pub(super) const BONE_MATRIX_BYTES: u64 = 64;

/// Bone palette: storage + copy-dst, sized to a single `mat4` minimum so an empty palette is still
/// addressable.
pub(super) const BONE_MATRICES: GrowableBuffer = GrowableBuffer {
    label: "mesh_deform_bone_palette",
    usage: wgpu::BufferUsages::STORAGE.union(wgpu::BufferUsages::COPY_DST),
    min_size: BONE_MATRIX_BYTES,
};

/// Blendshape scatter params: 32-byte dynamic-uniform slots packed back-to-back.
pub(super) const BLENDSHAPE_PARAMS: GrowableBuffer = GrowableBuffer {
    label: "mesh_deform_blendshape_params",
    usage: wgpu::BufferUsages::UNIFORM.union(wgpu::BufferUsages::COPY_DST),
    min_size: 32,
};

/// Skin dispatch params: 256-byte aligned dynamic-uniform slots, one per skinning dispatch.
pub(super) const SKIN_DISPATCH: GrowableBuffer = GrowableBuffer {
    label: "mesh_deform_skin_dispatch",
    usage: wgpu::BufferUsages::UNIFORM.union(wgpu::BufferUsages::COPY_DST),
    min_size: 256,
};

/// Dummy read-only storage used when an optional shader input attribute path is disabled.
pub(super) const DUMMY_VEC4_READ: GrowableBuffer = GrowableBuffer {
    label: "mesh_deform_dummy_vec4_read",
    usage: wgpu::BufferUsages::STORAGE,
    min_size: 16,
};

/// Dummy writable storage used when an optional shader output attribute path is disabled.
pub(super) const DUMMY_VEC4_WRITE: GrowableBuffer = GrowableBuffer {
    label: "mesh_deform_dummy_vec4_write",
    usage: wgpu::BufferUsages::STORAGE,
    min_size: 16,
};

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn palette_growth_honors_binding_cap_without_rejecting_legal_tail() {
        assert_eq!(growth_size(129, 64, 768), Some(256));
        assert_eq!(growth_size(640, 64, 768), Some(768));
        assert_eq!(growth_size(768, 64, 768), Some(768));
        assert_eq!(growth_size(769, 64, 768), None);
        assert_eq!(growth_size(u64::MAX, 64, 768), None);
    }
}
