//! Backend-owned world-mesh forward frame planning.
//!
//! Boundary contract: the backend owns the **lifecycle** of retained prep state for the passes it
//! assembles -- the skybox renderer, instance-plan cache, and per-view prepare scratch held here
//! -- while the pass **topology** and the cache types themselves live in [`crate::passes`]. This
//! is deliberate layering: the backend is the concrete-graph assembly layer and is allowed to
//! name pass types. Adding a new pass with retained per-view state means adding one field here
//! plus retirement wiring through [`BackendWorldMeshFramePlanner::release_view_resources`], which
//! `facade::sync_active_views` / `facade::retire_one_shot_views` invoke; forgetting that wiring
//! leaks per-view state for retired render-texture and camera views.

use std::sync::Arc;

use hashbrown::HashMap;
use parking_lot::Mutex;

use crate::camera::ViewId;
use crate::frame_upload_batch::GraphUploadSink;
use crate::gpu::GpuLimits;
use crate::graph_inputs::{
    FrameSystemsShared, GraphPassFrame, GraphPassFrameView, PerViewFramePlan,
};
use crate::hud_contract::PerViewHudOutputs;
use crate::passes::{
    PreparedWorldMeshForwardFrame, WorldMeshForwardInstancePlanCache,
    WorldMeshForwardInstancePlanCacheStats, WorldMeshForwardPrepareCaches,
    WorldMeshForwardPrepareGpu, WorldMeshForwardPrepareInputs, WorldMeshForwardPrepareScratch,
    WorldMeshForwardPrepareView, WorldMeshForwardSkyboxRenderer, prepare_world_mesh_forward_frame,
};
use crate::render_graph::blackboard::{
    Blackboard, GraphCommandStats, GraphCommandStatsSlot, blackboard_slot,
};
use crate::world_mesh::{PrefetchedWorldMeshViewDraws, WorldMeshDrawPlan, WorldMeshHelperNeeds};

use super::per_draw_resources::warn_per_draw_slab_overflow;

blackboard_slot! {
    /// Blackboard slot carrying the world-mesh draw plan into backend graph preparation.
    pub WorldMeshDrawPlanSlot => WorldMeshDrawPlan,
}

blackboard_slot! {
    /// Blackboard slot carrying the desktop overlay draw plan into backend graph preparation.
    pub WorldMeshOverlayDrawPlanSlot => WorldMeshDrawPlan,
}

/// Backend-owned world-mesh forward preparation caches.
pub(crate) struct BackendWorldMeshFramePlanner {
    /// Skybox/background preparation cache shared across frame plans.
    skybox: WorldMeshForwardSkyboxRenderer,
    /// Retained forward instance plans keyed by draw and resolved material submission identity.
    instance_plan_cache: WorldMeshForwardInstancePlanCache,
    /// Per-view CPU scratch used while building forward draw packets.
    prepare_scratch: Mutex<HashMap<ViewId, Arc<Mutex<WorldMeshForwardPrepareScratch>>>>,
}

/// Per-view world-mesh packet prepared before graph pass recording.
pub(crate) struct WorldMeshPreparedView {
    /// Forward draw state consumed by graph raster and helper passes.
    pub(crate) prepared: Option<PreparedWorldMeshForwardFrame>,
    /// Optional HUD output produced while building this view's draw packet.
    pub(crate) hud_outputs: Option<PerViewHudOutputs>,
}

impl BackendWorldMeshFramePlanner {
    /// Creates an empty world-mesh frame planner.
    pub(crate) fn new() -> Self {
        Self {
            skybox: WorldMeshForwardSkyboxRenderer::default(),
            instance_plan_cache: WorldMeshForwardInstancePlanCache::default(),
            prepare_scratch: Mutex::new(HashMap::new()),
        }
    }

    /// Releases view-scoped cached planning resources.
    pub(crate) fn release_view_resources(&self, retired_views: &[ViewId]) {
        self.skybox.release_view_resources(retired_views);
        if retired_views.is_empty() {
            return;
        }
        let mut scratch = self.prepare_scratch.lock();
        for &view_id in retired_views {
            scratch.remove(&view_id);
        }
    }

    /// Retained forward instance-plan cache counters for diagnostics.
    pub(crate) fn instance_plan_cache_stats(&self) -> WorldMeshForwardInstancePlanCacheStats {
        self.instance_plan_cache.stats()
    }

    /// Builds one per-view world-mesh packet from an explicit draw plan.
    pub(crate) fn prepare_view(
        &self,
        device: &wgpu::Device,
        uploads: GraphUploadSink<'_>,
        gpu_limits: &GpuLimits,
        frame: &GraphPassFrame<'_>,
        frame_plan: &PerViewFramePlan,
        draw_plan: WorldMeshDrawPlan,
    ) -> WorldMeshPreparedView {
        let frame_plan = PerViewFramePlan {
            frame_bind_group: Arc::clone(&frame_plan.frame_bind_group),
            frame_uniform_buffer: frame_plan.frame_uniform_buffer.clone(),
            view_idx: frame_plan.view_idx,
        };
        let prefetched = forward_draws_for_slab(draw_plan, gpu_limits.max_per_draw_slab_slots);
        let scratch_slot = self.prepare_scratch_for_view(frame.view.view_id);
        let prepared = {
            let mut scratch = scratch_slot.lock();
            prepare_world_mesh_forward_frame(
                WorldMeshForwardPrepareInputs {
                    gpu: WorldMeshForwardPrepareGpu {
                        device,
                        uploads,
                        gpu_limits,
                    },
                    view: WorldMeshForwardPrepareView {
                        systems: &frame.shared,
                        view: &frame.view,
                        frame_plan: &frame_plan,
                    },
                    caches: WorldMeshForwardPrepareCaches {
                        skybox_renderer: &self.skybox,
                        instance_plan_cache: &self.instance_plan_cache,
                    },
                },
                prefetched,
                &mut scratch,
            )
        };
        WorldMeshPreparedView {
            prepared: prepared.prepared,
            hud_outputs: prepared.hud_outputs,
        }
    }

    fn prepare_scratch_for_view(
        &self,
        view_id: ViewId,
    ) -> Arc<Mutex<WorldMeshForwardPrepareScratch>> {
        self.prepare_scratch
            .lock()
            .entry(view_id)
            .or_insert_with(|| Arc::new(Mutex::new(WorldMeshForwardPrepareScratch::default())))
            .clone()
    }
}

impl Default for BackendWorldMeshFramePlanner {
    fn default() -> Self {
        Self::new()
    }
}

/// Consumes a world-mesh draw-plan slot and inserts the forward plan slots used by graph passes.
pub(crate) fn prepare_world_mesh_view_blackboard(
    planner: &BackendWorldMeshFramePlanner,
    device: &wgpu::Device,
    uploads: GraphUploadSink<'_>,
    gpu_limits: &GpuLimits,
    frame: &GraphPassFrame<'_>,
    frame_plan: &PerViewFramePlan,
    blackboard: &mut Blackboard,
) {
    let mut command_stats = GraphCommandStats::default();
    let mut command_stats_present = false;
    let draw_plan = take_world_mesh_draw_plan(blackboard);
    let prepared = planner.prepare_view(device, uploads, gpu_limits, frame, frame_plan, draw_plan);
    if let Some(forward) = prepared.prepared {
        command_stats.add(command_stats_from_prepared(&forward));
        command_stats_present = true;
        blackboard.insert::<crate::passes::WorldMeshForwardPlanSlot>(forward);
    }
    if let Some(hud_outputs) = prepared.hud_outputs {
        blackboard.insert::<crate::graph_inputs::PerViewHudOutputsSlot>(hud_outputs);
    }
    if let Some(overlay_draw_plan) = blackboard.take::<WorldMeshOverlayDrawPlanSlot>() {
        prepare_desktop_overlay_blackboard(
            DesktopOverlayBlackboardPrepareCtx {
                planner,
                device,
                uploads,
                gpu_limits,
                frame,
                frame_plan,
                blackboard,
                command_stats: &mut command_stats,
                command_stats_present: &mut command_stats_present,
            },
            overlay_draw_plan,
        );
    }
    if command_stats_present {
        blackboard.insert::<GraphCommandStatsSlot>(command_stats);
    }
}

struct DesktopOverlayBlackboardPrepareCtx<'a, 'uploads, 'frame> {
    planner: &'a BackendWorldMeshFramePlanner,
    device: &'a wgpu::Device,
    uploads: GraphUploadSink<'uploads>,
    gpu_limits: &'a GpuLimits,
    frame: &'a GraphPassFrame<'frame>,
    frame_plan: &'a PerViewFramePlan,
    blackboard: &'a mut Blackboard,
    command_stats: &'a mut GraphCommandStats,
    command_stats_present: &'a mut bool,
}

fn prepare_desktop_overlay_blackboard(
    ctx: DesktopOverlayBlackboardPrepareCtx<'_, '_, '_>,
    draw_plan: WorldMeshDrawPlan,
) {
    let Some((frame_bind_group, frame_uniform_buffer)) = ctx
        .frame
        .shared
        .frame_resources
        .per_view_frame_bind_group_and_buffer(ViewId::MainOverlay)
    else {
        logger::warn!(
            "desktop overlay frame planning skipped: missing MainOverlay frame resources"
        );
        return;
    };
    let overlay_frame_plan = PerViewFramePlan {
        frame_bind_group,
        frame_uniform_buffer,
        view_idx: ctx.frame_plan.view_idx,
    };
    let overlay_frame = desktop_overlay_graph_frame(ctx.frame);
    let prepared = ctx.planner.prepare_view(
        ctx.device,
        ctx.uploads,
        ctx.gpu_limits,
        &overlay_frame,
        &overlay_frame_plan,
        draw_plan,
    );
    if let Some(forward) = prepared.prepared {
        ctx.command_stats.add(command_stats_from_prepared(&forward));
        *ctx.command_stats_present = true;
        ctx.blackboard
            .insert::<crate::passes::WorldMeshOverlayForwardPlanSlot>(forward);
    }
}

fn desktop_overlay_graph_frame<'a>(frame: &GraphPassFrame<'a>) -> GraphPassFrame<'a> {
    GraphPassFrame {
        shared: FrameSystemsShared {
            scene: frame.shared.scene,
            occlusion: frame.shared.occlusion,
            frame_resources: frame.shared.frame_resources,
            materials: frame.shared.materials,
            asset_resources: frame.shared.asset_resources,
            mesh_preprocess: frame.shared.mesh_preprocess,
            mesh_deform_scratch: None,
            mesh_deform_skin_cache: None,
            skin_cache: frame.shared.skin_cache,
            skin_weight_mode: frame.shared.skin_weight_mode,
            debug_hud: frame.shared.debug_hud,
        },
        view: GraphPassFrameView {
            depth_texture: frame.view.depth_texture,
            depth_view: frame.view.depth_view,
            depth_sample_view: frame.view.depth_sample_view.clone(),
            surface_format: frame.view.surface_format,
            scene_color_format: frame.view.surface_format,
            viewport_px: frame.view.viewport_px,
            host_camera: frame.view.host_camera,
            render_context: frame.view.render_context,
            frame_time_seconds: frame.view.frame_time_seconds,
            multiview_stereo: false,
            offscreen_write_target: frame.view.offscreen_write_target,
            view_winding: frame.view.view_winding,
            view_id: ViewId::MainOverlay,
            hi_z_slot: frame
                .shared
                .occlusion
                .ensure_hi_z_state(ViewId::MainOverlay),
            sample_count: 1,
            gpu_limits: frame.view.gpu_limits.clone(),
            msaa_depth_resolve: frame.view.msaa_depth_resolve.clone(),
            clear: frame.view.clear,
            post_processing: frame.view.post_processing,
        },
    }
}

fn take_world_mesh_draw_plan(blackboard: &mut Blackboard) -> WorldMeshDrawPlan {
    blackboard
        .take::<WorldMeshDrawPlanSlot>()
        .unwrap_or(WorldMeshDrawPlan::Empty)
}

/// Limit the sorted list before material packets, instance groups and slab rows are derived.
fn forward_draws_for_slab(
    plan: WorldMeshDrawPlan,
    capacity: usize,
) -> PrefetchedWorldMeshViewDraws {
    let WorldMeshDrawPlan::Prefetched(mut draws) = plan else {
        return PrefetchedWorldMeshViewDraws::empty();
    };
    if draws.collection.items.len() > capacity {
        warn_per_draw_slab_overflow("forward", capacity);
        draws.collection.items.truncate(capacity);
        draws.helper_needs = WorldMeshHelperNeeds::from_collection(&draws.collection);
    }
    *draws
}

fn command_stats_from_prepared(prepared: &PreparedWorldMeshForwardFrame) -> GraphCommandStats {
    let group_pipeline_passes = |group: &crate::world_mesh::DrawGroup| {
        prepared
            .precomputed_batches
            .get(group.material_packet_idx)
            .and_then(|packet| packet.pipelines.as_ref())
            .map_or(0, |pipelines| pipelines.len())
    };
    let pipeline_passes: usize = prepared
        .plan
        .primary_forward_groups()
        .map(group_pipeline_passes)
        .sum();
    GraphCommandStats {
        draw_items: prepared.draws.len(),
        instance_batches: prepared.plan.primary_forward_group_count(),
        pipeline_pass_submits: pipeline_passes,
        ..Default::default()
    }
}

#[cfg(test)]
mod tests {
    use super::{WorldMeshDrawPlanSlot, forward_draws_for_slab, take_world_mesh_draw_plan};
    use crate::render_graph::blackboard::Blackboard;
    use crate::world_mesh::test_fixtures::{DummyDrawItemSpec, dummy_world_mesh_draw_item};
    use crate::world_mesh::{
        PrefetchedWorldMeshViewDraws, WorldMeshDrawCollection, WorldMeshDrawPlan,
    };

    #[test]
    fn forward_plan_and_slab_keep_the_same_sorted_prefix() {
        let draw = dummy_world_mesh_draw_item(DummyDrawItemSpec {
            material_asset_id: 1,
            property_block: None,
            skinned: false,
            sorting_order: 0,
            mesh_asset_id: 1,
            node_id: 1,
            slot_index: 0,
            collect_order: 0,
            alpha_blended: false,
        });
        let mut collection = WorldMeshDrawCollection::empty();
        collection.items = vec![draw; 3];
        collection.items[1].node_id = 2;
        collection.items[2]
            .batch_key
            .embedded_uses_scene_depth_snapshot = true;
        let prefetched = PrefetchedWorldMeshViewDraws::new(collection, None);
        assert!(prefetched.helper_needs.depth_snapshot);
        let kept = forward_draws_for_slab(WorldMeshDrawPlan::Prefetched(Box::new(prefetched)), 2);
        assert!(!kept.helper_needs.depth_snapshot);
        let draws = &kept.collection.items;
        assert_eq!(draws.len(), 2);
        assert_eq!([draws[0].node_id, draws[1].node_id], [1, 2]);
        for base_instance in [true, false] {
            let plan = crate::world_mesh::instances::build_plan(draws, base_instance);
            assert_eq!(plan.slab_layout, [0, 1]);
            assert!(
                plan.primary_forward_groups()
                    .all(|group| group.instance_range.end <= 2)
            );
        }
    }

    #[test]
    fn take_world_mesh_draw_plan_defaults_absent_slot_to_empty() {
        let mut blackboard = Blackboard::new();

        assert!(matches!(
            take_world_mesh_draw_plan(&mut blackboard),
            WorldMeshDrawPlan::Empty
        ));
    }

    #[test]
    fn take_world_mesh_draw_plan_consumes_empty_slot() {
        let mut blackboard = Blackboard::new();
        blackboard.insert::<WorldMeshDrawPlanSlot>(WorldMeshDrawPlan::Empty);

        assert!(matches!(
            take_world_mesh_draw_plan(&mut blackboard),
            WorldMeshDrawPlan::Empty
        ));
        assert!(!blackboard.contains::<WorldMeshDrawPlanSlot>());
    }

    #[test]
    fn take_world_mesh_draw_plan_consumes_prefetched_slot() {
        let mut blackboard = Blackboard::new();
        blackboard.insert::<WorldMeshDrawPlanSlot>(WorldMeshDrawPlan::Prefetched(Box::new(
            PrefetchedWorldMeshViewDraws::new(WorldMeshDrawCollection::empty(), None),
        )));

        let WorldMeshDrawPlan::Prefetched(draws) = take_world_mesh_draw_plan(&mut blackboard)
        else {
            panic!("expected prefetched draw plan");
        };

        assert!(draws.collection.items.is_empty());
        assert!(!blackboard.contains::<WorldMeshDrawPlanSlot>());
    }
}
