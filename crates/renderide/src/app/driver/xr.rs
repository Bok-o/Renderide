//! OpenXR frame begin/end, HMD multiview submission, and IPC input cache for the app driver.

use glam::{Quat, Vec3};

use crate::frontend::input::{HeadsetMetadata, vr_inputs_for_session};
use crate::shared::{
    HandState, HeadOutputDevice, OutputState, TrackerState, VRControllerState, VRInputsState,
};
use crate::xr::OpenxrFrameTick;

use super::AppDriver;

/// Latest OpenXR input state sampled for host IPC.
#[derive(Debug, Default)]
pub(super) struct XrInputCache {
    head_pose: Option<(Vec3, Quat)>,
    controllers: Vec<VRControllerState>,
    trackers: Vec<TrackerState>,
    hand_states: Vec<HandState>,
}

impl XrInputCache {
    /// Keep sending explicit releases by device ID until fresh input replaces them.
    fn update(
        &mut self,
        sample: Option<Self>,
        release_controllers: impl FnOnce() -> Vec<VRControllerState>,
    ) {
        if let Some(sample) = sample {
            *self = sample;
            return;
        }
        self.head_pose = None;
        self.controllers = release_controllers();
        for tracker in &mut self.trackers {
            tracker.is_tracking = false;
            tracker.position = Vec3::ZERO;
            tracker.rotation = Quat::IDENTITY;
        }
        for hand in &mut self.hand_states {
            hand.is_device_active = false;
            hand.is_tracking = false;
            hand.confidence = 0.0;
            hand.wrist_position = Vec3::ZERO;
            hand.wrist_rotation = Quat::IDENTITY;
            hand.segment_positions.clear();
            hand.segment_rotations.clear();
        }
    }

    /// Builds host-facing VR input for the current session output device.
    pub(super) fn build_vr_input(
        &self,
        output_device: HeadOutputDevice,
        headset_metadata: Option<&HeadsetMetadata>,
    ) -> Option<VRInputsState> {
        vr_inputs_for_session(
            output_device,
            self.head_pose,
            headset_metadata,
            &self.controllers,
            &self.trackers,
            self.hand_states.clone(),
        )
    }
}

impl AppDriver {
    /// Runs OpenXR wait/locate and samples input for the next lock-step IPC exchange.
    pub(super) fn xr_begin_tick(&mut self) -> Option<OpenxrFrameTick> {
        profiling::scope!("tick::xr_begin_tick");
        super::tick_phase_trace("xr_begin_tick");
        let tick = self.begin_openxr_frame_tick();
        let sample = tick
            .as_ref()
            .and_then(|tick| self.sample_openxr_input(tick));
        self.xr_input_cache.update(sample, || {
            self.target
                .as_ref()
                .and_then(|target| target.xr_session())
                .and_then(|session| session.handles.openxr_input.as_ref())
                .map(crate::xr::OpenxrInput::inactive_controllers)
                .unwrap_or_default()
        });
        tick
    }

    fn begin_openxr_frame_tick(&mut self) -> Option<OpenxrFrameTick> {
        let (gpu, session) = self.target.as_mut()?.openxr_parts_mut()?;
        crate::xr::openxr_begin_frame_tick(
            &mut session.handles,
            &mut self.runtime,
            gpu.gpu_queue_access_gate(),
            gpu.gpu_flight_recorder(),
        )
    }

    fn sample_openxr_input(&mut self, tick: &OpenxrFrameTick) -> Option<XrInputCache> {
        let session = self.target.as_mut()?.xr_session_mut()?;
        let xr_session = &mut session.handles.xr_session;
        if !xr_session.session_running() {
            return None;
        }

        // The action manifest is optional. A headset-only session still supplies fresh views.
        let mut cache = XrInputCache::default();
        if let Some(input) = session.handles.openxr_input.as_ref() {
            let sample = match input.sync_and_sample(
                xr_session.xr_vulkan_session(),
                xr_session.stage_space(),
                tick.predicted_display_time,
            ) {
                Ok(sample) => sample,
                Err(error) => {
                    xr_session.observe_runtime_error(error);
                    logger::trace!("OpenXR input sync: {error:?}");
                    return None;
                }
            };
            cache.controllers = sample.controllers;
            cache.trackers = sample.trackers;
            cache.hand_states = sample.hands;
        }
        crate::xr::OpenxrInput::log_stereo_view_order_once(&tick.views);
        cache.head_pose = tick.tracked_head_pose;
        if let Some(head_pose) = cache.head_pose {
            trace_head_pose(tick, head_pose);
        }
        Some(cache)
    }

    /// Applies host-requested VR haptics to OpenXR when the current target owns an active session.
    pub(super) fn apply_host_vr_haptics(&mut self, output_state: &OutputState) {
        let Some(target) = self.target.as_ref() else {
            return;
        };
        let Some(session) = target.xr_session() else {
            return;
        };
        if !session.handles.xr_session.session_running() {
            return;
        }
        let Some(input) = session.handles.openxr_input.as_ref() else {
            return;
        };

        self.xr_haptics.apply_output_state(
            input,
            session.handles.xr_session.xr_vulkan_session(),
            output_state.vr.as_ref(),
        );
    }

    /// Renders the HMD stereo view when an OpenXR tick is active.
    pub(super) fn try_hmd_multiview_submit(
        &mut self,
        xr_tick: Option<&OpenxrFrameTick>,
    ) -> crate::xr::HmdSubmitOutcome {
        let Some(tick) = xr_tick else {
            return crate::xr::HmdSubmitOutcome::SkippedBeforeRender;
        };
        let Some(target) = self.target.as_mut() else {
            return crate::xr::HmdSubmitOutcome::SkippedBeforeRender;
        };
        let Some((gpu, session)) = target.openxr_parts_mut() else {
            return crate::xr::HmdSubmitOutcome::SkippedBeforeRender;
        };
        profiling::scope!("xr::hmd_multiview_submit");
        crate::xr::try_openxr_hmd_multiview_submit(gpu, session, &mut self.runtime, tick)
    }

    /// Ends the OpenXR frame with an empty projection layer when one is still open but the
    /// renderer did not submit HMD content this tick (e.g., shutdown, fatal IPC, or graph error).
    pub(super) fn queue_empty_openxr_frame_if_needed(&mut self, xr_tick: Option<OpenxrFrameTick>) {
        let Some(tick) = xr_tick else {
            return;
        };
        let Some(target) = self.target.as_mut() else {
            return;
        };
        let Some((gpu, session)) = target.openxr_parts_mut() else {
            return;
        };
        if !session.handles.xr_session.needs_empty_end() {
            return;
        }
        profiling::scope!("xr::end_frame_if_open");
        let (finalize, rx) = session
            .handles
            .xr_session
            .build_empty_finalize(tick.predicted_display_time);
        gpu.submit_finalize_only(finalize);
        session.handles.xr_session.set_pending_finalize(rx);
    }
}

fn trace_head_pose(tick: &OpenxrFrameTick, (ipc_p, ipc_q): (Vec3, Quat)) {
    let (Some(v0), Some(v1)) = (tick.views.first(), tick.views.get(1)) else {
        return;
    };
    let rp0 = &v0.pose.position;
    let rp1 = &v1.pose.position;
    let render_center_x = (rp0.x + rp1.x) * 0.5;
    let render_center_y = (rp0.y + rp1.y) * 0.5;
    let render_center_z = (rp0.z + rp1.z) * 0.5;
    logger::trace!(
        "HEAD POS | render(OpenXR RH): ({:.3},{:.3},{:.3}) | ipc->host(Unity LH): ({:.3},{:.3},{:.3}) | ipc_quat: ({:.4},{:.4},{:.4},{:.4})",
        render_center_x,
        render_center_y,
        render_center_z,
        ipc_p.x,
        ipc_p.y,
        ipc_p.z,
        ipc_q.x,
        ipc_q.y,
        ipc_q.z,
        ipc_q.w,
    );
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::shared::ViveControllerState;

    fn wand(active: bool) -> VRControllerState {
        VRControllerState::ViveControllerState(ViveControllerState {
            device_id: Some("OpenXR Left".into()),
            is_device_active: active,
            is_tracking: active,
            grip: active,
            ..Default::default()
        })
    }

    fn tracked_input() -> XrInputCache {
        let rotation = Quat::from_rotation_x(0.5);
        XrInputCache {
            head_pose: Some((Vec3::Y, rotation)),
            controllers: vec![wand(true)],
            trackers: vec![TrackerState {
                unique_id: Some("waist".into()),
                is_tracking: true,
                position: Vec3::Y,
                rotation,
                ..Default::default()
            }],
            hand_states: vec![HandState {
                unique_id: Some("hand".into()),
                is_device_active: true,
                is_tracking: true,
                confidence: 1.0,
                wrist_position: Vec3::X,
                wrist_rotation: rotation,
                segment_positions: vec![Vec3::X; 24],
                segment_rotations: vec![rotation; 24],
                ..Default::default()
            }],
        }
    }

    #[test]
    fn rotation_only_sample_clears_the_head_pose_without_releasing_other_devices() {
        let mut cache = tracked_input();
        let sample = XrInputCache {
            head_pose: None,
            ..tracked_input()
        };
        cache.update(Some(sample), || panic!("input sampling succeeded"));
        let vr = cache
            .build_vr_input(HeadOutputDevice::SteamVR, None)
            .unwrap();
        assert!(!vr.headset_state.unwrap().is_tracking);
        assert!(
            matches!(&vr.controllers[0], VRControllerState::ViveControllerState(w) if w.is_tracking && w.grip)
        );
        assert!(vr.trackers[0].is_tracking && vr.hands[0].is_tracking);
    }

    #[test]
    fn missed_samples_release_cached_devices_until_fresh_input_arrives() {
        let mut cache = tracked_input();
        for _ in 0..2 {
            cache.update(None, || vec![wand(false)]);
            let vr = cache
                .build_vr_input(HeadOutputDevice::SteamVR, None)
                .unwrap();
            let head = vr.headset_state.unwrap();
            assert!(!head.is_tracking);
            assert_eq!((head.position, head.rotation), (Vec3::ZERO, Quat::IDENTITY));
            let [VRControllerState::ViveControllerState(wand)] = vr.controllers.as_slice() else {
                panic!("missing controller release");
            };
            assert_eq!(wand.device_id.as_deref(), Some("OpenXR Left"));
            assert!(!wand.grip && !wand.is_tracking && !wand.is_device_active);
            let tracker = &vr.trackers[0];
            assert_eq!(tracker.unique_id.as_deref(), Some("waist"));
            assert!(!tracker.is_tracking);
            assert_eq!(
                (tracker.position, tracker.rotation),
                (Vec3::ZERO, Quat::IDENTITY)
            );
            let hand = &vr.hands[0];
            assert_eq!(hand.unique_id.as_deref(), Some("hand"));
            assert!(!hand.is_device_active && !hand.is_tracking);
            assert_eq!(hand.confidence, 0.0);
            assert_eq!(
                (hand.wrist_position, hand.wrist_rotation),
                (Vec3::ZERO, Quat::IDENTITY)
            );
            assert!(hand.segment_positions.is_empty() && hand.segment_rotations.is_empty());
        }

        cache.update(Some(tracked_input()), || {
            panic!("fresh input must not reset latches")
        });
        let vr = cache
            .build_vr_input(HeadOutputDevice::SteamVR, None)
            .unwrap();
        assert!(vr.headset_state.unwrap().is_tracking);
        assert!(vr.trackers[0].is_tracking && vr.hands[0].is_tracking);
        assert!(matches!(&vr.controllers[0], VRControllerState::ViveControllerState(w) if w.grip));
    }
}
