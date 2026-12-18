//! Frame-scoped GPU services owned behind the backend facade.
//!
//! This groups the resources that are advanced or consumed once per frame: frame bind groups,
//! mesh deformation compute state, the skin cache, and optional MSAA depth resolve helpers.

use std::sync::Arc;

use crate::gpu::{GpuLimits, MsaaDepthResolveResources};
use crate::mesh_deform::{GpuSkinCache, MeshDeformScratch, MeshPreprocessPipelines};
use crate::scene::RenderSpaceId;

use super::super::{FrameGpuBindingsError, FrameResourceManager};

/// Frame-global GPU resources and per-frame preprocess services.
pub(super) struct BackendFrameServices {
    /// Per-frame bind groups, light staging, and debug draw slab.
    pub(super) frame_resources: FrameResourceManager,
    /// Optional mesh skinning / blendshape compute pipelines after attach.
    mesh_preprocess: Option<MeshPreprocessPipelines>,
    /// Scratch buffers for mesh deformation compute after attach.
    mesh_deform_scratch: Option<MeshDeformScratch>,
    /// Arena-backed deformed vertex streams after attach.
    skin_cache: Option<GpuSkinCache>,
    /// MSAA depth -> R32F -> single-sample depth resolve resources when supported.
    msaa_depth_resolve: Option<Arc<MsaaDepthResolveResources>>,
}

impl BackendFrameServices {
    /// Creates frame services with no GPU resources attached.
    pub(super) fn new() -> Self {
        Self {
            frame_resources: FrameResourceManager::new(),
            mesh_preprocess: None,
            mesh_deform_scratch: None,
            skin_cache: None,
            msaa_depth_resolve: None,
        }
    }

    /// Allocates frame services that depend on the device.
    pub(super) fn attach(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        gpu_limits: Arc<GpuLimits>,
    ) -> Result<(), FrameGpuBindingsError> {
        self.frame_resources
            .attach(device, queue, Arc::clone(&gpu_limits))?;
        match MeshPreprocessPipelines::new(device, &gpu_limits.wgpu) {
            Ok(pipelines) => {
                self.mesh_deform_scratch = Some(MeshDeformScratch::new(device, &gpu_limits.wgpu));
                self.skin_cache = Some(GpuSkinCache::new(device, &gpu_limits.wgpu));
                self.mesh_preprocess = Some(pipelines);
            }
            Err(error) => {
                logger::warn!("GPU mesh deformation disabled, drawing undeformed meshes: {error}");
                self.mesh_deform_scratch = None;
                self.skin_cache = None;
                self.mesh_preprocess = None;
            }
        }
        self.msaa_depth_resolve = MsaaDepthResolveResources::try_new(device).map(Arc::new);
        Ok(())
    }

    /// Resets per-tick coalescing and advances the skin-cache frame counter.
    pub(super) fn reset_for_tick(&mut self) {
        self.frame_resources.reset_light_prep_for_tick();
        if let Some(cache) = self.skin_cache.as_mut() {
            cache.advance_frame();
        }
    }

    /// Release compute bind groups as soon as a mesh upload or unload retires their inputs.
    pub(super) fn sync_deform_meshes(&mut self, pool: &crate::gpu_pools::MeshPool) {
        if let Some(scratch) = &mut self.mesh_deform_scratch {
            pool.sync_deform_bindings(scratch);
        }
    }

    /// Removes mesh-deform skin-cache entries for closed render spaces.
    pub(super) fn purge_skin_cache_spaces(&mut self, spaces: &[RenderSpaceId]) -> usize {
        let Some(cache) = self.skin_cache.as_mut() else {
            return 0;
        };
        let mut removed = 0usize;
        for &space_id in spaces {
            removed = removed.saturating_add(cache.remove_space(space_id));
        }
        removed
    }

    /// Optional MSAA depth resolve resources.
    pub(super) fn msaa_depth_resolve(&self) -> Option<Arc<MsaaDepthResolveResources>> {
        self.msaa_depth_resolve.clone()
    }

    /// Disjoint frame-service slices required while assembling graph access.
    pub(super) fn graph_access_slices(
        &mut self,
    ) -> (
        &mut FrameResourceManager,
        Option<&MeshPreprocessPipelines>,
        Option<&mut MeshDeformScratch>,
        Option<&mut GpuSkinCache>,
    ) {
        (
            &mut self.frame_resources,
            self.mesh_preprocess.as_ref(),
            self.mesh_deform_scratch.as_mut(),
            self.skin_cache.as_mut(),
        )
    }

    /// `true` when mesh preprocess compute pipelines are available.
    pub(super) fn mesh_preprocess_enabled(&self) -> bool {
        self.mesh_preprocess.is_some()
    }

    /// `true` when MSAA depth resolve resources are available.
    pub(super) fn msaa_depth_resolve_enabled(&self) -> bool {
        self.msaa_depth_resolve.is_some()
    }
}
