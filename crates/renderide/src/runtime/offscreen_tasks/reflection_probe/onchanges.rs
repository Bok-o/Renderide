//! Time-sliced runtime reflection-probe captures.

use std::collections::VecDeque;
use std::sync::Arc;

use hashbrown::{HashMap, HashSet};

use crate::assets::texture::estimate_gpu_cubemap_bytes;
use crate::camera::{HostCameraFrame, ViewId};
use crate::gpu::GpuContext;
use crate::reflection_probes::specular::{
    RuntimeCaptureStatus, RuntimeReflectionProbeCapture,
    RuntimeReflectionProbeCaptureKey as CaptureKey,
};
use crate::render_graph::RenderPathProfile;
use crate::scene::{
    ReflectionProbeEntry, ReflectionProbeOnChangesRenderRequest, RenderSpaceId, SceneCoordinator,
    changed_probe_completion, reflection_probe_solid_color,
};
use crate::shared::{
    ReflectionProbeChangeRenderResult, ReflectionProbeState, ReflectionProbeTimeSlicingMode,
    ReflectionProbeType, RenderingContext,
};

use super::super::{CaptureBudget, MAX_CAPTURE_BYTES};
use super::{
    CUBE_FACE_COUNT, FrameViewPlan, FrameViewPlanParams, FrameViewPlanTarget,
    PROBE_TASK_COLOR_FORMAT, ProbeCubeFace, ProbeTaskExtent, ProbeTaskTargets,
    ReflectionProbeBakeError, RendererRuntime, clear_from_reflection_probe_state,
    create_probe_task_targets, draw_filter_from_reflection_probe_state,
    host_camera_frame_for_probe_face, render_reflection_probe_faces_offscreen,
};

/// Current scene rows indexed by stable identity. A swap changes only the row we resolve.
#[derive(Default)]
struct LiveProbes<'a> {
    entries: HashMap<(RenderSpaceId, u64), &'a ReflectionProbeEntry>,
    realtime: Vec<CaptureKey>,
}

impl<'a> LiveProbes<'a> {
    fn collect(
        scene: &'a SceneCoordinator,
        sh2_needs_capture: impl Fn(CaptureKey) -> bool,
    ) -> Self {
        let mut live = Self::default();
        for space_id in scene.render_space_ids() {
            let Some(space) = scene.space(space_id).filter(|space| space.is_active()) else {
                continue;
            };
            for probe in space.reflection_probes() {
                if realtime_probe_state_needs_capture(probe.state)
                    && let Some(key) = CaptureKey::for_probe(space_id, probe)
                {
                    // With no specular consumer, capture only on demand for host SH2.
                    if probe.state.intensity <= 0.0 && !sh2_needs_capture(key) {
                        continue;
                    }
                    live.realtime.push(key);
                }
                live.entries.insert((space_id, probe.instance_id), probe);
            }
        }
        live
    }

    fn get(&self, key: CaptureKey) -> Option<&'a ReflectionProbeEntry> {
        self.entries.get(&(key.space_id, key.instance_id)).copied()
    }
}

/// Only a partially rendered probe owns targets. Filtering retains the color texture in the backend.
enum CaptureStage<T> {
    Waiting,
    Rendering {
        generation: u64,
        extent: ProbeTaskExtent,
        rendered_faces: u8,
        targets: T,
    },
    Filtering {
        generation: u64,
        extent: ProbeTaskExtent,
    },
}

impl<T> CaptureStage<T> {
    fn bytes(&self) -> u64 {
        match self {
            Self::Waiting => 0,
            Self::Rendering { extent, .. } => extent.cube().target_bytes(PROBE_TASK_COLOR_FORMAT),
            Self::Filtering { extent, .. } => {
                estimate_gpu_cubemap_bytes(PROBE_TASK_COLOR_FORMAT, extent.size, extent.mip_levels)
            }
        }
    }
}

struct CaptureJob<T> {
    key: CaptureKey,
    /// Only OnChanges requests have a host completion id.
    unique_id: Option<i32>,
    queued_unique_id: Option<i32>,
    stage: CaptureStage<T>,
}

impl<T> CaptureJob<T> {
    fn waiting(key: CaptureKey, unique_id: Option<i32>) -> Self {
        Self {
            key,
            unique_id,
            queued_unique_id: None,
            stage: CaptureStage::Waiting,
        }
    }

    fn finish(&self, results: &mut Vec<ReflectionProbeChangeRenderResult>, reset: bool) {
        for id in [self.unique_id, self.queued_unique_id]
            .into_iter()
            .flatten()
        {
            results.push(changed_probe_completion(self.key.space_id.0, id, reset));
        }
    }

    fn restart(&mut self, results: &mut Vec<ReflectionProbeChangeRenderResult>) {
        if let Some(id) = self.queued_unique_id.take() {
            self.finish(results, true);
            self.unique_id = Some(id);
        }
        self.stage = CaptureStage::Waiting;
    }

    fn record_step(
        &mut self,
        generation: u64,
        extent: ProbeTaskExtent,
        rendered_faces: u8,
        targets: T,
    ) -> Option<CompletedCapture<T>> {
        if rendered_faces == ProbeCubeFace::ALL_MASK {
            self.stage = CaptureStage::Filtering { generation, extent };
            Some(CompletedCapture {
                key: self.key,
                generation,
                extent,
                targets,
            })
        } else {
            self.stage = CaptureStage::Rendering {
                generation,
                extent,
                rendered_faces,
                targets,
            };
            None
        }
    }
}

/// A single shared round-robin queue. The target type allows testing admission without a GPU.
pub(in crate::runtime) struct RuntimeProbeCaptures<T = Box<ProbeTaskTargets>> {
    jobs: VecDeque<CaptureJob<T>>,
    next_generation: u64,
    advanced_this_tick: bool,
}

struct CaptureStep<'a> {
    key: CaptureKey,
    probe: &'a ReflectionProbeEntry,
    view_task_id: i32,
    extent: ProbeTaskExtent,
    faces: &'a [ProbeCubeFace],
}

struct CompletedCapture<T> {
    key: CaptureKey,
    generation: u64,
    extent: ProbeTaskExtent,
    targets: T,
}

impl<T> RuntimeProbeCaptures<T> {
    pub(in crate::runtime) fn new() -> Self {
        Self {
            jobs: VecDeque::new(),
            next_generation: 1,
            advanced_this_tick: false,
        }
    }

    pub(in crate::runtime) fn begin_tick(&mut self) {
        self.advanced_this_tick = false;
    }

    pub(super) fn queue_onchanges(&mut self, requests: Vec<ReflectionProbeOnChangesRenderRequest>) {
        for request in requests {
            let key = CaptureKey {
                space_id: RenderSpaceId(request.render_space_id),
                instance_id: request.instance_id,
                realtime: false,
            };
            if let Some(job) = self.jobs.iter_mut().find(|job| job.key == key) {
                if matches!(job.stage, CaptureStage::Waiting) {
                    job.unique_id = Some(request.unique_id);
                } else {
                    job.queued_unique_id = Some(request.unique_id);
                }
            } else {
                self.jobs
                    .push_back(CaptureJob::waiting(key, Some(request.unique_id)));
            }
        }
    }

    /// Invalidate removed or ineligible sources before consulting backend readiness. New
    /// requests and completed realtime cycles join the tail behind existing waiters.
    fn reconcile(
        &mut self,
        live: &LiveProbes<'_>,
        status: impl Fn(CaptureKey, u64) -> RuntimeCaptureStatus,
        results: &mut Vec<ReflectionProbeChangeRenderResult>,
    ) {
        let mut present = HashSet::new();
        let mut restart = Vec::new();
        self.jobs.retain_mut(|job| {
            let key = job.key;
            let Some(probe) = live.get(key) else {
                job.finish(results, true);
                return false;
            };
            if CaptureKey::for_probe(key.space_id, probe) != Some(key) {
                // The host considers solid colors complete without a GPU capture.
                job.finish(results, !reflection_probe_solid_color(probe.state));
                return false;
            }
            match job.stage {
                CaptureStage::Rendering { extent, .. } | CaptureStage::Filtering { extent, .. }
                    if i32::try_from(extent.size).ok() != Some(probe.state.resolution) =>
                {
                    job.restart(results);
                }
                CaptureStage::Filtering { generation, .. } => {
                    match status(key, generation) {
                        RuntimeCaptureStatus::Missing => {
                            // The backend may have seen an intervening solid-color submit.
                            // Recapture for the still-live request instead of awaiting a lost source.
                            job.restart(results);
                        }
                        RuntimeCaptureStatus::Filtering if probe.state.intensity > 0.0 => {}
                        // Nonpositive intensity suppresses specular filtering, so the raw
                        // capture is the final result for this request.
                        RuntimeCaptureStatus::Ready | RuntimeCaptureStatus::Filtering => {
                            if let Some(id) = job.queued_unique_id.take() {
                                restart.push(CaptureJob::waiting(key, Some(id)));
                            }
                            job.finish(results, false);
                            return false;
                        }
                    }
                }
                CaptureStage::Rendering { .. } | CaptureStage::Waiting => {}
            }
            present.insert(key);
            true
        });
        self.jobs.extend(restart);
        for &key in &live.realtime {
            if !present.contains(&key) {
                self.jobs.push_back(CaptureJob::waiting(key, None));
            }
        }
    }

    /// Run at most one cubemap's worth of work, even when the driver drains twice this tick.
    fn advance(
        &mut self,
        live: &LiveProbes<'_>,
        results: &mut Vec<ReflectionProbeChangeRenderResult>,
        mut render: impl FnMut(CaptureStep<'_>, Option<T>) -> Result<T, ReflectionProbeBakeError>,
    ) -> Vec<CompletedCapture<T>> {
        let mut completed = Vec::new();
        if self.advanced_this_tick || self.jobs.is_empty() {
            return completed;
        }
        self.advanced_this_tick = true;
        let mut bytes_left = self.jobs.iter().fold(MAX_CAPTURE_BYTES, |left, job| {
            left.saturating_sub(job.stage.bytes())
        });
        let mut faces_left = CUBE_FACE_COUNT;
        let mut admit_new = true;
        let mut serviced = Vec::new();
        // Visit each original entry once. Blocked jobs keep their relative order
        // and every probe that got a turn moves behind them.
        for _ in 0..self.jobs.len() {
            let Some(mut job) = self.jobs.pop_front() else {
                break;
            };
            if faces_left == 0
                || matches!(job.stage, CaptureStage::Filtering { .. })
                || (!admit_new && matches!(job.stage, CaptureStage::Waiting))
            {
                self.jobs.push_back(job);
                continue;
            }
            let Some(probe) = live.get(job.key) else {
                job.finish(results, true);
                continue;
            };
            let rendered_faces = match &job.stage {
                CaptureStage::Rendering { rendered_faces, .. } => *rendered_faces,
                _ => 0,
            };
            let faces = capture_faces_for_step(probe.state.time_slicing_mode, rendered_faces);
            if faces.len() > faces_left {
                // Keep all-at-once groups intact and first in line next tick.
                faces_left = 0;
                self.jobs.push_back(job);
                continue;
            }
            let (generation, extent, targets) =
                match std::mem::replace(&mut job.stage, CaptureStage::Waiting) {
                    CaptureStage::Waiting => {
                        let extent = match runtime_extent(probe.state.resolution) {
                            Ok(extent) => extent,
                            Err(error) => {
                                capture_failed(&job, probe, error, results);
                                continue;
                            }
                        };
                        let bytes = extent.cube().target_bytes(PROBE_TASK_COLOR_FORMAT);
                        if bytes > bytes_left {
                            // Do not let smaller new jobs starve this waiter. Existing captures
                            // behind it must still be allowed to finish and free their targets.
                            admit_new = false;
                            self.jobs.push_back(job);
                            continue;
                        }
                        bytes_left -= bytes;
                        let generation = self.next_generation;
                        self.next_generation = self.next_generation.saturating_add(1);
                        (generation, extent, None)
                    }
                    CaptureStage::Rendering {
                        generation,
                        extent,
                        targets,
                        ..
                    } => (generation, extent, Some(targets)),
                    CaptureStage::Filtering { .. } => continue,
                };
            faces_left -= faces.len();
            let step = CaptureStep {
                key: job.key,
                probe,
                view_task_id: job
                    .unique_id
                    .unwrap_or_else(|| runtime_capture_view_task_id(generation)),
                extent,
                faces: &faces,
            };
            match render(step, targets) {
                Ok(targets) => {
                    let mask = faces
                        .iter()
                        .fold(rendered_faces, |mask, face| mask | face.bit());
                    if let Some(capture) = job.record_step(generation, extent, mask, targets) {
                        completed.push(capture);
                    }
                    serviced.push(job);
                }
                Err(error) => capture_failed(&job, probe, error, results),
            }
        }
        self.jobs.extend(serviced);
        completed
    }
}

/// Runtime sources are sampled only at mip zero. IBL builds its own separate mip pyramid.
fn runtime_extent(size: i32) -> Result<ProbeTaskExtent, ReflectionProbeBakeError> {
    let mut extent = ProbeTaskExtent::from_size(size)?;
    extent.mip_levels = 1;
    CaptureBudget::standard(0).check(extent.cube().target_bytes(PROBE_TASK_COLOR_FORMAT))?;
    Ok(extent)
}

fn capture_failed<T>(
    job: &CaptureJob<T>,
    probe: &ReflectionProbeEntry,
    error: ReflectionProbeBakeError,
    results: &mut Vec<ReflectionProbeChangeRenderResult>,
) {
    if super::PROBE_FAILURE_LOG.should_log(4, 128).is_some() {
        logger::warn!(
            "Runtime reflection probe capture failed for render_space_id={} renderable_index={} instance_id={}: {error}",
            job.key.space_id.0,
            probe.renderable_index,
            job.key.instance_id
        );
    }
    job.finish(results, true);
}

impl RendererRuntime {
    /// Both dynamic update modes compete for the same memory and per-tick face budget.
    pub(super) fn drain_runtime_reflection_probe_captures(&mut self, gpu: &mut GpuContext) {
        profiling::scope!("reflection_probe_runtime::drain");
        let live = LiveProbes::collect(&self.scene, |key| {
            self.backend.reflection_probe_sh2_needs_capture(key)
        });
        let mut results = Vec::new();
        let frame_time_seconds = self.tick_state.frame_time_seconds();
        let captures = &mut self.tick_state.runtime_probe_captures;
        captures.reconcile(
            &live,
            |key, generation| {
                self.backend
                    .reflection_probe_capture_status(key, generation)
            },
            &mut results,
        );
        let completed = captures.advance(&live, &mut results, |step, targets| {
            let targets = match targets {
                Some(targets) => targets,
                None => Box::new(create_probe_task_targets(
                    gpu,
                    step.extent,
                    CaptureBudget::standard(0),
                )?),
            };
            let plans = plan_runtime_reflection_probe_faces(
                &self.scene,
                &self.host_camera,
                frame_time_seconds,
                &step,
                &targets,
            )?;
            render_reflection_probe_faces_offscreen(gpu, &mut self.backend, &self.scene, plans)?;
            Ok(targets)
        });
        for capture in completed {
            self.backend
                .register_runtime_reflection_probe_capture(capture.into_runtime_capture());
        }
        self.frontend.enqueue_rendered_reflection_probes(results);
    }
}

/// Returns the next set of cubemap faces for the requested time-slicing mode.
fn capture_faces_for_step(
    mode: ReflectionProbeTimeSlicingMode,
    rendered_faces: u8,
) -> Vec<ProbeCubeFace> {
    let remaining = ProbeCubeFace::ALL
        .into_iter()
        .filter(|face| rendered_faces & face.bit() == 0);
    if mode == ReflectionProbeTimeSlicingMode::IndividualFaces {
        remaining.take(1).collect()
    } else {
        remaining.collect()
    }
}

/// Returns whether a probe state should have a realtime cubemap capture in flight.
pub(in crate::runtime) fn realtime_probe_state_needs_capture(state: ReflectionProbeState) -> bool {
    state.r#type == ReflectionProbeType::Realtime && !reflection_probe_solid_color(state)
}

/// Builds face plans from the same live entry whose instance was validated by the scheduler.
fn plan_runtime_reflection_probe_faces(
    scene: &SceneCoordinator,
    base_camera: &HostCameraFrame,
    frame_time_seconds: f32,
    step: &CaptureStep<'_>,
    targets: &ProbeTaskTargets,
) -> Result<Vec<FrameViewPlan<'static>>, ReflectionProbeBakeError> {
    let space_id = step.key.space_id;
    let probe = step.probe;
    let state = probe.state;
    let extent = step.extent;
    let view_task_id = step.view_task_id;
    let faces = step.faces;
    let transform_index = usize::try_from(probe.transform_id)
        .map_err(|_err| ReflectionProbeBakeError::InvalidProbeTransform(probe.transform_id))?;
    let probe_world = scene
        .world_matrix_for_render_context(
            space_id,
            transform_index,
            RenderingContext::RenderToAsset,
            base_camera.head_output_transform,
        )
        .ok_or(ReflectionProbeBakeError::MissingProbeTransform(
            probe.transform_id,
        ))?;
    let filter = draw_filter_from_reflection_probe_state(&state);
    let probe_position = probe_world.col(3).truncate();
    Ok(faces
        .iter()
        .copied()
        .map(|face| {
            let host_camera = host_camera_frame_for_probe_face(
                base_camera,
                state,
                extent.tuple(),
                probe_position,
                face,
            );
            let mut plan = FrameViewPlan::new(
                &host_camera,
                FrameViewPlanParams {
                    render_context: RenderingContext::RenderToAsset,
                    frame_time_seconds,
                    view_id: ViewId::reflection_probe_render_task(
                        space_id,
                        view_task_id,
                        face.view_id_face_index(),
                    ),
                    viewport_px: extent.tuple(),
                    clear: clear_from_reflection_probe_state(state),
                    profile: RenderPathProfile::reflection_probe(),
                    target: FrameViewPlanTarget::offscreen(targets.to_offscreen_handles(face)),
                },
            );
            plan.transform_filter_space = Some(space_id);
            plan.render_space_scope = crate::world_mesh::ViewRenderSpaceScope::single(space_id);
            plan.draw_filter = Some(filter.clone());
            plan
        })
        .collect())
}

/// Returns the next faces for OnChanges scheduler tests.
#[cfg(test)]
pub(in crate::runtime) fn onchanges_faces_for_step(
    mode: ReflectionProbeTimeSlicingMode,
    rendered_faces: u8,
) -> Vec<ProbeCubeFace> {
    capture_faces_for_step(mode, rendered_faces)
}

/// Simulates a complete runtime capture and returns its tick count.
#[cfg(test)]
pub(in crate::runtime) fn runtime_capture_ticks_to_complete(
    mode: ReflectionProbeTimeSlicingMode,
) -> usize {
    let mut rendered_faces = 0;
    let mut ticks = 0;
    while rendered_faces != ProbeCubeFace::ALL_MASK {
        ticks += 1;
        for face in capture_faces_for_step(mode, rendered_faces) {
            rendered_faces |= face.bit();
        }
    }
    ticks
}

/// Maps an internal capture generation into the existing one-shot probe view id space.
fn runtime_capture_view_task_id(generation: u64) -> i32 {
    (generation & i32::MAX as u64) as i32
}

impl CompletedCapture<Box<ProbeTaskTargets>> {
    /// Converts a completed capture into the backend runtime-cubemap source.
    fn into_runtime_capture(self) -> RuntimeReflectionProbeCapture {
        RuntimeReflectionProbeCapture {
            key: self.key,
            generation: self.generation,
            face_size: self.extent.size,
            mip_levels: self.extent.mip_levels,
            texture: Arc::clone(&self.targets.cube_texture),
            view: self
                .targets
                .cube_sample_view("renderide-reflection-probe-runtime-cube-view"),
            array_view: self
                .targets
                .array_sample_view("renderide-reflection-probe-runtime-array-view"),
        }
    }
}

#[cfg(test)]
mod tests;
