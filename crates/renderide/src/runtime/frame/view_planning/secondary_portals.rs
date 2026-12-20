//! Bounded mono portal producers for secondary render-texture cameras.
use super::{
    Arc, CameraPortalSourceView, CameraPortalSourceViewPlans, CameraPortalSurface,
    CameraPortalViewTask, FrameViewPlan, FrameViewPlanTarget, GpuContext, OffscreenWriteTarget,
    RendererRuntime, ResidentSecondaryRenderTexture, ViewId, Viewport, camera_portal_view_id,
    collect_camera_portal_view_tasks, secondary_camera_render_context,
};
use crate::camera::{CameraProjectionKind, SecondaryCameraId};
use crate::gpu_pools::GpuRenderTexture;
use hashbrown::HashMap;

type Pair = (SecondaryCameraId, ViewId);

#[derive(Clone, Copy, PartialEq)]
struct Stamp {
    generation: (u64, u64),
    extent: (u32, u32),
    viewport: (u32, u32),
    view: glam::Mat4,
    projection: glam::Mat4,
    surface: CameraPortalSurface,
    transform: glam::Mat4,
    plane: glam::Vec3,
    normal: glam::Vec3,
    mirror_normal: glam::Vec3,
    offset: f32,
    far: f32,
    flags: i32,
    clear: crate::render_graph::FrameViewClear,
}

#[derive(Default)]
struct Entry {
    age: u32,
    seen: bool,
    image: Option<(Stamp, Arc<GpuRenderTexture>)>,
}

/// Reuse allocations across motion, but only sample matching images.
#[derive(Default)]
pub(in crate::runtime) struct SecondaryPortals {
    entries: HashMap<Pair, Entry>,
}

pub(super) fn order<T>(
    enabled: bool,
    mut main: Vec<T>,
    mut cameras: Vec<T>,
    mut producers: Vec<(usize, T)>,
) -> Vec<T> {
    if !enabled {
        main.append(&mut cameras);
        return main;
    }
    producers.sort_by_key(|p| p.0);
    for (i, producer) in producers.into_iter().rev() {
        cameras.insert(i, producer);
    }
    main.append(&mut cameras);
    main
}

fn extent((w, h): (u32, u32)) -> (u32, u32) {
    let d = w.max(h).max(512);
    ((w * 512 / d).max(1), (h * 512 / d).max(1))
}

fn area(task: &CameraPortalViewTask, source: CameraPortalSourceView, (w, h): (u32, u32)) -> f32 {
    let m = source.proj * source.view * task.surface.world_matrix;
    let mut lo = glam::Vec2::ONE;
    let mut hi = -lo;
    let pixels = w as f32 * h as f32;
    for i in 0..8 {
        let sign = |bit| if i & bit == 0 { -1.0 } else { 1.0 };
        let p =
            task.bounds.center + task.bounds.extents * glam::Vec3::new(sign(1), sign(2), sign(4));
        let q = m * p.extend(1.);
        if q.w <= 0. {
            return pixels;
        }
        let xy = (q.truncate().truncate() / q.w).clamp(-glam::Vec2::ONE, glam::Vec2::ONE);
        lo = lo.min(xy);
        hi = hi.max(xy);
    }
    let size = hi - lo;
    size.x * size.y * 0.25 * pixels
}

fn eligible(view: ViewId, output: i32, portal: i32) -> Option<SecondaryCameraId> {
    match view {
        ViewId::SecondaryCamera(owner) if output != portal => Some(owner),
        _ => None,
    }
}

struct Candidate {
    index: usize,
    pair: Pair,
    task: CameraPortalViewTask,
    source: CameraPortalSourceView,
    stamp: Stamp,
}

fn select(mut priorities: Vec<(usize, SecondaryCameraId, u32, f32)>) -> Vec<usize> {
    // Four frames of waiting outrank even a full-screen newcomer.
    priorities.sort_by(|a, b| (b.2 / 4).cmp(&(a.2 / 4)).then_with(|| b.3.total_cmp(&a.3)));
    let mut owners = Vec::new();
    priorities
        .into_iter()
        .filter_map(|(i, owner, _, _)| {
            if owners.contains(&owner) {
                return None;
            }
            owners.push(owner);
            Some(i)
        })
        .take(2)
        .collect()
}

// Publication has only one slot per camera and host texture.
fn retain_unique_targets<T>(items: &mut Vec<T>, key: impl Fn(&T) -> (SecondaryCameraId, i32)) {
    let mut unique = HashMap::new();
    for item in items.iter() {
        unique
            .entry(key(item))
            .and_modify(|single| *single = false)
            .or_insert(true);
    }
    items.retain(|item| unique[&key(item)]);
}

#[test]
fn shared_target_skips_both_candidates_before_budgeting() {
    let a = SecondaryCameraId::new(crate::scene::RenderSpaceId(1), 1);
    let b = SecondaryCameraId::new(crate::scene::RenderSpaceId(1), 2);
    let mut items = vec![(a, 1), (b, 1), (a, 2), (a, 1)];
    retain_unique_targets(&mut items, |x| *x);
    assert_eq!(items, [(b, 1), (a, 2)]);
}

fn schedule(cache: &mut HashMap<Pair, Entry>, candidates: &[Candidate]) -> Vec<usize> {
    let mut priorities = Vec::new();
    for (i, c) in candidates.iter().enumerate() {
        let entry = cache.entry(c.pair).or_default();
        entry.seen = true;
        entry.age = entry.age.saturating_add(1);
        // Retain at most eight frames of allocations (two producers per frame).
        // Keep the waiting age even when we release the backing texture.
        if entry.age >= 8 {
            entry.image = None;
        }
        // Refresh stationary reflections every other frame for animated content.
        if entry.age >= 2
            || !entry
                .image
                .as_ref()
                .is_some_and(|(stamp, _)| *stamp == c.stamp)
        {
            priorities.push((
                i,
                c.pair.0,
                entry.age,
                area(&c.task, c.source, c.stamp.viewport),
            ));
        }
    }
    cache.retain(|_, e| std::mem::take(&mut e.seen));
    select(priorities)
}

fn allocate(gpu: &GpuContext, id: i32, (w, h): (u32, u32)) -> Option<Arc<GpuRenderTexture>> {
    let device = gpu.device();
    let scope = device.push_error_scope(wgpu::ErrorFilter::OutOfMemory);
    let internal = device.push_error_scope(wgpu::ErrorFilter::Internal);
    let result = GpuRenderTexture::new_from_format(
        device,
        gpu.limits(),
        &crate::shared::SetRenderTextureFormat {
            asset_id: id,
            size: glam::IVec2::new(w as i32, h as i32),
            depth: 24,
            ..Default::default()
        },
    );
    let failed = pollster::block_on(internal.pop()).is_some();
    if pollster::block_on(scope.pop()).is_some() || failed {
        return None;
    }
    result.map(Arc::new)
}

impl RendererRuntime {
    /// Preserve the portal-first prefix for shared fallback reads. Main stereo plans always retain their original targets.
    pub(super) fn collect_offscreen_scene_views<'a>(
        &mut self,
        gpu: &GpuContext,
        main_extent_px: (u32, u32),
    ) -> Vec<FrameViewPlan<'a>> {
        let portal_views = self.collect_camera_portal_views(gpu, main_extent_px);
        let mut secondary_views = self.collect_secondary_rt_views(gpu);
        let enabled = self
            .config
            .settings
            .read()
            .is_ok_and(|s| s.rendering.secondary_camera_portals);
        let producers = if enabled {
            self.plan_secondary_portals(gpu, &mut secondary_views)
        } else {
            self.tick_state.secondary_portals = SecondaryPortals::default();
            self.backend.render_texture_pool_mut().portals.clear();
            Vec::new()
        };
        order(enabled, portal_views, secondary_views, producers)
    }

    fn candidates(&self, cameras: &[FrameViewPlan<'_>]) -> Vec<Candidate> {
        let mut tasks = Vec::new();
        collect_camera_portal_view_tasks(&self.scene, &mut tasks);
        let mut result = Vec::new();
        let pool = self.backend.render_texture_pool();
        for (sid, row) in tasks {
            let Some(task) =
                self.camera_portal_view_task(sid, row, secondary_camera_render_context())
            else {
                continue;
            };
            let Some(rt) = pool.get(task.render_texture_id) else {
                continue;
            };
            let state = task.state;
            let portal = camera_portal_view_id(sid, task.renderable_index, row);
            for (index, c) in cameras.iter().enumerate() {
                let Some(output) = c.write_target().host_render_texture_asset_id() else {
                    continue;
                };
                let Some(owner) = eligible(c.view_id, output, task.render_texture_id) else {
                    continue;
                };
                if let Some(filter) = &c.draw_filter {
                    if owner.render_space_id != sid {
                        if filter.has_selective_roots() {
                            continue;
                        }
                    } else if let Some(space) = self.scene.space(sid) {
                        let node = space.static_mesh_renderers()
                            [state.mesh_renderer_index as usize]
                            .node_id;
                        if !filter.passes_scene_node(&self.scene, sid, node) {
                            continue;
                        }
                    }
                }
                let hc = &c.host_camera;
                let Some(eye) = hc.explicit_view else {
                    continue;
                };
                let source = match hc.projection_kind {
                    CameraProjectionKind::Perspective => {
                        CameraPortalSourceView::symmetric_perspective(
                            eye,
                            hc.clip,
                            Viewport::from_tuple(c.viewport_px),
                            hc.desktop_fov_degrees,
                        )
                    }
                    kind @ CameraProjectionKind::Orthographic => {
                        CameraPortalSourceView::new(eye, hc.clip, kind)
                    }
                };
                if !task.visible_from(source) {
                    continue;
                }
                let Some(camera_rt) = pool.get(output) else {
                    continue;
                };
                let stamp = Stamp {
                    generation: (camera_rt.color_view_generation, rt.color_view_generation),
                    extent: extent((rt.width, rt.height)),
                    viewport: c.viewport_px,
                    view: source.view,
                    projection: source.proj,
                    surface: task.surface,
                    transform: state.portal_transform,
                    plane: state.portal_plane_position,
                    normal: state.portal_plane_normal,
                    mirror_normal: state.plane_normal,
                    offset: state.plane_offset,
                    far: state.override_far_clip_value,
                    flags: state.flags,
                    clear: super::camera_portal_clear(
                        c.clear,
                        state.flags,
                        state.override_clear_flag_value,
                    ),
                };
                result.push(Candidate {
                    index,
                    pair: (owner, portal),
                    task,
                    source,
                    stamp,
                });
            }
        }
        let count = result.len();
        retain_unique_targets(&mut result, |c| (c.pair.0, c.task.render_texture_id));
        if result.len() != count {
            static SHARED: std::sync::Once = std::sync::Once::new();
            SHARED.call_once(|| {
                logger::info!(
                    "Secondary portals sharing a camera target use the main portal image"
                );
            });
        }
        result
    }

    fn plan_secondary_portals<'a>(
        &mut self,
        gpu: &GpuContext,
        cameras: &mut [FrameViewPlan<'a>],
    ) -> Vec<(usize, FrameViewPlan<'a>)> {
        let candidates = self.candidates(cameras);
        self.backend.render_texture_pool_mut().portals.clear();
        let mut cache = std::mem::take(&mut self.tick_state.secondary_portals.entries);
        let mut producers = Vec::new();
        for i in schedule(&mut cache, &candidates) {
            let c = &candidates[i];
            let Some(entry) = cache.get_mut(&c.pair) else {
                continue;
            };
            entry.age = 0;
            let id = c.task.render_texture_id;
            let texture = entry
                .image
                .as_ref()
                .filter(|(s, t)| s.extent == c.stamp.extent && t.asset_id == id)
                .map(|(_, t)| t.clone())
                .or_else(|| allocate(gpu, id, c.stamp.extent));
            let Some(t) = texture else {
                static WARN: std::sync::Once = std::sync::Once::new();
                WARN.call_once(|| {
                    logger::warn!(
                        "secondary camera portals: allocation failed, using host texture"
                    );
                });
                continue;
            };
            let (Some(depth), Some(depth_view)) = (&t.depth_texture, &t.depth_view) else {
                continue;
            };
            let rt = ResidentSecondaryRenderTexture {
                color_texture: t.color_texture.clone(),
                color_view: t.color_view.clone(),
                depth_format: depth.format(),
                depth_texture: depth.clone(),
                depth_view: depth_view.clone(),
                extent_px: c.stamp.extent,
                color_format: t.wgpu_color_format,
            };
            let Some(source) = CameraPortalSourceViewPlans::mono(c.source, c.stamp.extent)
                .and_then(|p| p.iter().next())
            else {
                continue;
            };
            if let Some(plan) = self.camera_portal_frame_view_plan(
                gpu,
                &c.task,
                rt,
                source,
                Some(&cameras[c.index]),
            ) {
                static INFO: std::sync::Once = std::sync::Once::new();
                INFO.call_once(|| {
                    logger::info!(
                        "secondary camera portals: owner={:?} portal={:?} target={} extent={:?} budget=2 main-first",
                        c.pair.0, c.pair.1, id, c.stamp.extent
                    );
                });
                entry.image = Some((c.stamp, t));
                producers.push((c.index, plan));
            }
        }
        for c in candidates {
            let Some((stamp, t)) = &cache[&c.pair].image else {
                continue;
            };
            if *stamp != c.stamp {
                continue;
            }
            if let FrameViewPlanTarget::Offscreen(handles) = &mut cameras[c.index].target
                && let OffscreenWriteTarget::HostRenderTexture { portal_owner, .. } =
                    &mut handles.write_target
            {
                *portal_owner = Some(c.pair.0);
                self.backend
                    .render_texture_pool_mut()
                    .portals
                    .insert((c.pair.0, c.task.render_texture_id), t.clone());
            }
        }
        self.tick_state.secondary_portals.entries = cache;
        producers
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::scene::RenderSpaceId;
    use glam::{Mat4, Vec3};

    #[test]
    fn disabled_preserves_full_stereo_prefix_and_depth_order() {
        let sid = RenderSpaceId(1);
        let main = vec![
            ViewId::camera_portal_eye(sid, 1, 0),
            ViewId::camera_portal_eye(sid, 1, 1),
        ];
        let cameras = vec![
            ViewId::secondary_camera(sid, 8),
            ViewId::secondary_camera(sid, 3),
        ];
        let legacy = [main.clone(), cameras.clone()].concat();
        assert_eq!(order(false, main.clone(), cameras.clone(), vec![]), legacy);
        assert_eq!(order(true, main, cameras, vec![]), legacy);
        assert_eq!(
            order(true, vec![5, 6], vec![2, 4], vec![(1, 3), (0, 1)]),
            [5, 6, 1, 2, 3, 4]
        );
    }

    #[test]
    fn area_age_and_limits() {
        let a = SecondaryCameraId::new(RenderSpaceId(1), 1);
        let b = SecondaryCameraId::new(RenderSpaceId(1), 2);
        let c = SecondaryCameraId::new(RenderSpaceId(1), 3);
        let schedule = |age| {
            select(vec![
                (0, a, 1, 20.),
                (1, a, 1, 30.),
                (2, b, 1, 10.),
                (3, c, age, 1.),
            ])
        };
        assert_eq!(schedule(1), [1, 2]);
        assert_eq!(schedule(4), [3, 1]);
        assert_eq!(extent((2048, 1024)), (512, 256));
        assert_eq!(extent((1, 4096)), (1, 512));
        assert_eq!(extent((256, 128)), (256, 128));
    }

    #[test]
    fn portal_producers_and_self_reads_are_ineligible() {
        let sid = RenderSpaceId(1);
        assert!(eligible(ViewId::camera_portal(sid, 0), 1, 2).is_none());
        assert!(eligible(ViewId::secondary_camera(sid, 1), 2, 2).is_none());
        assert!(eligible(ViewId::secondary_camera(sid, 1), 2, 3).is_some());
    }

    #[test]
    fn image_validity_tracks_storage_and_both_transforms() {
        let old = Stamp {
            generation: (1, 2),
            extent: (512, 512),
            viewport: (1024, 1024),
            view: Mat4::IDENTITY,
            projection: Mat4::IDENTITY,
            surface: CameraPortalSurface::new(Mat4::IDENTITY),
            transform: Mat4::IDENTITY,
            plane: Vec3::ZERO,
            normal: Vec3::Z,
            mirror_normal: Vec3::Z,
            offset: 0.,
            far: 10.,
            flags: 0,
            clear: crate::render_graph::FrameViewClear::skybox(),
        };
        let moved = Mat4::from_translation(Vec3::X);
        for changed in [
            Stamp {
                generation: (1, 3),
                ..old
            },
            Stamp {
                extent: (256, 512),
                ..old
            },
            Stamp { view: moved, ..old },
            Stamp {
                projection: moved,
                ..old
            },
            Stamp {
                surface: CameraPortalSurface::new(moved),
                ..old
            },
            Stamp {
                transform: moved,
                ..old
            },
        ] {
            assert!(changed != old);
        }
    }
}
