//! OpenXR action set, interaction profile bindings, and per-frame VR controller sampling.

use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU32, Ordering};

use parking_lot::Mutex;

use super::bindings::ProfileExtensionGates;
use super::frame::{ControllerFrame, resolve_controller_frame};
use super::latch::HostProfileLatch;
use super::manifest::Manifest;
use super::openxr_actions::{
    OpenxrInputActions, OpenxrInputParts, ResolvedProfilePaths, create_openxr_input_parts,
};
use super::pose::pose_from_location;
use super::profile::{
    ActiveControllerProfile, decode_profile_code, is_concrete_profile, log_profile_transition,
    profile_code,
};
use super::state::{
    OpenxrControllerRawInputs, OpenxrControllerThresholdState,
    build_controller_state_with_thresholds, inactive_controller_state,
};
use super::tracker::{TrackerCache, TrackerPoseSpace};
use crate::shared::{Chirality, HandState, TrackerState, VRControllerState};
use crate::xr::input::hand_tracking::{hand_from_openxr, inactive_openxr_hand};
use crate::xr::{XrSessionState, synthesize_hand_states};
use glam::{Quat, Vec2, Vec3};
use openxr as xr;

/// OpenXR [`xr::Action::state`] snapshot for one hand (all channels consumed by IPC mapping).
struct PolledHandStates {
    trigger: xr::ActionState<f32>,
    trigger_touch: xr::ActionState<bool>,
    trigger_click: xr::ActionState<bool>,
    squeeze: xr::ActionState<f32>,
    squeeze_click: xr::ActionState<bool>,
    thumbstick: xr::ActionState<xr::Vector2f>,
    thumbstick_touch: xr::ActionState<bool>,
    thumbstick_click: xr::ActionState<bool>,
    trackpad: xr::ActionState<xr::Vector2f>,
    trackpad_touch: xr::ActionState<bool>,
    trackpad_click: xr::ActionState<bool>,
    trackpad_force: xr::ActionState<f32>,
    primary: xr::ActionState<bool>,
    secondary: xr::ActionState<bool>,
    primary_touch: xr::ActionState<bool>,
    secondary_touch: xr::ActionState<bool>,
    menu: xr::ActionState<bool>,
    thumbrest_touch: xr::ActionState<bool>,
    select: xr::ActionState<bool>,
}

impl PolledHandStates {
    fn thumbstick_vec(&self) -> Vec2 {
        Vec2::new(
            self.thumbstick.current_state.x,
            self.thumbstick.current_state.y,
        )
    }

    fn trackpad_vec(&self) -> Vec2 {
        Vec2::new(self.trackpad.current_state.x, self.trackpad.current_state.y)
    }
}

/// Result of sampling an optional OpenXR hand tracker for one side.
enum OpenxrHandSample {
    /// No tracker exists for this side, so controller-synthesized hand input is the only source.
    NoTracker,
    /// A tracker exists, but it produced no usable joint pose for the current frame.
    Inactive,
    /// A tracker produced a host-facing hand for the current frame.
    Active(HandState),
}

/// Locates and converts one OpenXR hand tracker without failing the whole input tick.
fn sample_openxr_hand(
    tracker: Option<&xr::HandTracker>,
    stage: &xr::Space,
    predicted_time: xr::Time,
    chirality: Chirality,
) -> OpenxrHandSample {
    let Some(tracker) = tracker else {
        return OpenxrHandSample::NoTracker;
    };
    let joints = match stage.locate_hand_joints(tracker, predicted_time) {
        Ok(Some(joints)) => joints,
        Ok(None) => return OpenxrHandSample::Inactive,
        Err(error) => {
            logger::trace!("OpenXR {chirality:?} hand tracking locate failed: {error:?}");
            return OpenxrHandSample::Inactive;
        }
    };
    hand_from_openxr(&joints, chirality)
        .map_or(OpenxrHandSample::Inactive, OpenxrHandSample::Active)
}

/// Appends the host-facing hand state for one side using OpenXR state when available.
fn append_hand_for_side(
    hands: &mut Vec<HandState>,
    synthetic_hands: &[HandState],
    chirality: Chirality,
    openxr_sample: OpenxrHandSample,
) {
    match openxr_sample {
        OpenxrHandSample::Active(hand) => hands.push(hand),
        OpenxrHandSample::Inactive => {
            hands.push(inactive_openxr_hand(chirality));
            append_synthetic_hand_for_side(hands, synthetic_hands, chirality);
        }
        OpenxrHandSample::NoTracker => {
            append_synthetic_hand_for_side(hands, synthetic_hands, chirality);
        }
    }
}

/// Appends synthesized controller-driven hand state for one side.
fn append_synthetic_hand_for_side(
    hands: &mut Vec<HandState>,
    synthetic_hands: &[HandState],
    chirality: Chirality,
) {
    hands.extend(
        synthetic_hands
            .iter()
            .filter(|hand| hand.chirality == chirality)
            .cloned(),
    );
}

/// Builds the ordered hand list sent over IPC for a pair of OpenXR tracker samples.
fn hand_states_from_samples(
    controllers: &[VRControllerState],
    left_openxr: OpenxrHandSample,
    right_openxr: OpenxrHandSample,
) -> Vec<HandState> {
    let synthetic_hands = synthesize_hand_states(controllers);
    let mut hands = Vec::with_capacity(synthetic_hands.len() + 2);
    append_hand_for_side(&mut hands, &synthetic_hands, Chirality::Left, left_openxr);
    append_hand_for_side(&mut hands, &synthetic_hands, Chirality::Right, right_openxr);
    hands
}

/// A failed lookup only invalidates its own device or pose, unless the session itself failed.
fn device_sample<T>(side: Chirality, source: &str, result: xr::Result<T>) -> xr::Result<Option<T>> {
    match result {
        Ok(value) => Ok(Some(value)),
        Err(error)
            if XrSessionState::is_loss_error(error)
                || error == xr::sys::Result::ERROR_SESSION_NOT_RUNNING =>
        {
            Err(error)
        }
        Err(error) => {
            logger::trace!("OpenXR {side:?} {source} failed: {error:?}");
            Ok(None)
        }
    }
}

/// Preserve the positive XR_SESSION_NOT_FOCUSED status that the unit-returning
/// `Session::sync_actions` wrapper would otherwise discard.
fn sync_input_actions(
    session: &xr::Session<xr::Vulkan>,
    action_set: &xr::ActionSet,
) -> xr::Result<()> {
    let active = xr::sys::ActiveActionSet {
        action_set: action_set.as_raw(),
        subaction_path: xr::Path::NULL,
    };
    let info = xr::sys::ActionsSyncInfo {
        ty: xr::sys::ActionsSyncInfo::TYPE,
        next: std::ptr::null(),
        count_active_action_sets: 1,
        active_action_sets: &raw const active,
    };
    // SAFETY: The action set is attached to this live session. Both the sync info and its
    // single active action set stay valid for the duration of the call.
    let result =
        unsafe { (session.instance().fp().sync_actions)(session.as_raw(), &raw const info) };
    input_sync_result(result)
}

fn input_sync_result(result: xr::sys::Result) -> xr::Result<()> {
    if result == xr::sys::Result::SUCCESS {
        Ok(())
    } else {
        Err(result)
    }
}

/// Per-side state that outlives individual samples, including gaps in input focus.
#[derive(Default)]
struct ControllerState {
    pose_profile_cache: AtomicU8,
    host_profile: HostProfileLatch,
    thresholds: Mutex<OpenxrControllerThresholdState>,
}

impl ControllerState {
    /// Only use the last known concrete profile for pose offsets. Registration needs live samples.
    fn pose_profile(&self, live: ActiveControllerProfile) -> ActiveControllerProfile {
        if is_concrete_profile(live) {
            self.pose_profile_cache
                .store(profile_code(live), Ordering::Relaxed);
            return live;
        }
        decode_profile_code(self.pose_profile_cache.load(Ordering::Relaxed))
            .filter(|cached| is_concrete_profile(*cached))
            .unwrap_or(live)
    }

    fn inactive(&self, side: Chirality) -> Option<VRControllerState> {
        self.pose_profile_cache.store(0, Ordering::Relaxed);
        *self.thresholds.lock() = OpenxrControllerThresholdState::default();
        let profile = self.host_profile.profile_for_sample(side, None)?;
        Some(inactive_controller_state(profile, side))
    }

    fn sample(
        &self,
        side: Chirality,
        live: ActiveControllerProfile,
        frame: Option<ControllerFrame>,
        polled: &PolledHandStates,
    ) -> Option<VRControllerState> {
        let profile = self.host_profile.profile_for_sample(side, Some(live))?;
        Some(ipc_vr_controller_from_polled(
            profile,
            side,
            frame,
            polled,
            &mut self.thresholds.lock(),
        ))
    }
}

/// Maps a resolved pose frame (if any) plus analog/digital samples into a host-facing [`VRControllerState`].
fn ipc_vr_controller_from_polled(
    profile: ActiveControllerProfile,
    side: Chirality,
    resolved_frame: Option<ControllerFrame>,
    polled: &PolledHandStates,
    threshold_state: &mut OpenxrControllerThresholdState,
) -> VRControllerState {
    let tracking_valid = resolved_frame.is_some();
    let frame = resolved_frame.unwrap_or_default();
    build_controller_state_with_thresholds(
        OpenxrControllerRawInputs {
            profile,
            side,
            is_tracking: tracking_valid,
            frame,
            trigger: polled.trigger.current_state,
            trigger_active: polled.trigger.is_active,
            trigger_touch: polled.trigger_touch.current_state,
            trigger_click: polled.trigger_click.current_state,
            squeeze: polled.squeeze.current_state,
            squeeze_active: polled.squeeze.is_active,
            squeeze_click: polled.squeeze_click.current_state,
            thumbstick: polled.thumbstick_vec(),
            thumbstick_touch: polled.thumbstick_touch.current_state,
            thumbstick_click: polled.thumbstick_click.current_state,
            trackpad: polled.trackpad_vec(),
            trackpad_touch: polled.trackpad_touch.current_state,
            trackpad_click: polled.trackpad_click.current_state,
            trackpad_force: polled.trackpad_force.current_state,
            primary: polled.primary.current_state,
            secondary: polled.secondary.current_state,
            primary_touch: polled.primary_touch.current_state,
            secondary_touch: polled.secondary_touch.current_state,
            menu: polled.menu.current_state,
            thumbrest_touch: polled.thumbrest_touch.current_state,
            select: polled.select.current_state,
        },
        threshold_state,
    )
}

/// Host-facing OpenXR input sample for one predicted display tick.
pub struct OpenxrInputSample {
    /// Registered controller states, including releases for disconnected devices.
    pub controllers: Vec<VRControllerState>,
    /// Active and previously seen body tracker states to forward over IPC.
    pub trackers: Vec<TrackerState>,
    /// Hand skeleton states from OpenXR hand tracking or controller synthesis.
    pub hands: Vec<HandState>,
}

/// OpenXR actions and derived spaces for headset/controller input used by the renderer IPC path.
pub struct OpenxrInput {
    instance: xr::Instance,
    action_set: xr::ActionSet,
    left_user_path: xr::Path,
    right_user_path: xr::Path,
    profile_paths: ResolvedProfilePaths,
    left_controller: ControllerState,
    right_controller: ControllerState,
    actions: OpenxrInputActions,
    left_space: xr::Space,
    right_space: xr::Space,
    left_palm_ext_space: xr::Space,
    right_palm_ext_space: xr::Space,
    tracker_spaces: Vec<TrackerPoseSpace>,
    left_hand_tracker: Option<xr::HandTracker>,
    right_hand_tracker: Option<xr::HandTracker>,
    tracker_cache: Mutex<TrackerCache>,
}

impl OpenxrInput {
    /// Loads the XR action manifest, creates the action set, suggests bindings, and builds spaces.
    ///
    /// `gates` must reflect which OpenXR extensions were enabled on the instance; binding
    /// suggestions for profiles whose extension is disabled are skipped so runtimes that do not
    /// recognise those paths do not emit errors.
    pub fn new(
        instance: &xr::Instance,
        session: &xr::Session<xr::Vulkan>,
        gates: &ProfileExtensionGates,
        manifest: &Manifest,
    ) -> Result<Self, xr::sys::Result> {
        let parts = create_openxr_input_parts(instance, session, gates, manifest)?;
        Ok(Self::from_parts(instance.clone(), parts))
    }

    fn from_parts(instance: xr::Instance, parts: OpenxrInputParts) -> Self {
        Self {
            instance,
            action_set: parts.action_set,
            left_user_path: parts.left_user_path,
            right_user_path: parts.right_user_path,
            profile_paths: parts.profile_paths,
            left_controller: ControllerState {
                pose_profile_cache: parts.left_profile_cache,
                ..Default::default()
            },
            right_controller: ControllerState {
                pose_profile_cache: parts.right_profile_cache,
                ..Default::default()
            },
            actions: parts.actions,
            left_space: parts.left_space,
            right_space: parts.right_space,
            left_palm_ext_space: parts.left_palm_ext_space,
            right_palm_ext_space: parts.right_palm_ext_space,
            tracker_spaces: parts.tracker_spaces,
            left_hand_tracker: parts.left_hand_tracker,
            right_hand_tracker: parts.right_hand_tracker,
            tracker_cache: Mutex::new(TrackerCache::default()),
        }
    }

    fn detect_profile(
        paths: &ResolvedProfilePaths,
        side: Chirality,
        query: xr::Result<xr::Path>,
    ) -> xr::Result<Option<ActiveControllerProfile>> {
        let Some(profile) = device_sample(side, "interaction profile", query)? else {
            return Ok(None);
        };
        // Missing manifest paths are also NULL, so check before comparing against any of them.
        if profile == xr::Path::NULL {
            return Ok(None);
        }
        let live = if profile == paths.oculus_touch
            || profile == paths.meta_touch_pro
            || profile == paths.meta_touch_plus
        {
            ActiveControllerProfile::Touch
        } else if profile == paths.pico4_controller {
            ActiveControllerProfile::Pico4
        } else if profile == paths.pico_neo3_controller {
            ActiveControllerProfile::PicoNeo3
        } else if profile == paths.valve_index {
            ActiveControllerProfile::Index
        } else if profile == paths.htc_vive {
            ActiveControllerProfile::Vive
        } else if profile == paths.htc_vive_cosmos {
            ActiveControllerProfile::ViveCosmos
        } else if profile == paths.htc_vive_focus3 {
            ActiveControllerProfile::ViveFocus3
        } else if profile == paths.hp_reverb_g2 {
            ActiveControllerProfile::HpReverbG2
        } else if profile == paths.microsoft_motion || profile == paths.samsung_odyssey {
            ActiveControllerProfile::WindowsMr
        } else if profile == paths.generic_controller {
            ActiveControllerProfile::Generic
        } else if profile == paths.simple_controller {
            ActiveControllerProfile::Simple
        } else {
            ActiveControllerProfile::Generic
        };
        Ok(Some(live))
    }

    /// Samples every bound action for the given hand after [`xr::Session::sync_actions`].
    fn poll_hand_action_states(
        &self,
        session: &xr::Session<xr::Vulkan>,
        side: Chirality,
    ) -> Result<PolledHandStates, xr::sys::Result> {
        let a = &self.actions;
        match side {
            Chirality::Left => Ok(PolledHandStates {
                trigger: a.left_trigger.state(session, xr::Path::NULL)?,
                trigger_touch: a.left_trigger_touch.state(session, xr::Path::NULL)?,
                trigger_click: a.left_trigger_click.state(session, xr::Path::NULL)?,
                squeeze: a.left_squeeze.state(session, xr::Path::NULL)?,
                squeeze_click: a.left_squeeze_click.state(session, xr::Path::NULL)?,
                thumbstick: a.left_thumbstick.state(session, xr::Path::NULL)?,
                thumbstick_touch: a.left_thumbstick_touch.state(session, xr::Path::NULL)?,
                thumbstick_click: a.left_thumbstick_click.state(session, xr::Path::NULL)?,
                trackpad: a.left_trackpad.state(session, xr::Path::NULL)?,
                trackpad_touch: a.left_trackpad_touch.state(session, xr::Path::NULL)?,
                trackpad_click: a.left_trackpad_click.state(session, xr::Path::NULL)?,
                trackpad_force: a.left_trackpad_force.state(session, xr::Path::NULL)?,
                primary: a.left_primary.state(session, xr::Path::NULL)?,
                secondary: a.left_secondary.state(session, xr::Path::NULL)?,
                primary_touch: a.left_primary_touch.state(session, xr::Path::NULL)?,
                secondary_touch: a.left_secondary_touch.state(session, xr::Path::NULL)?,
                menu: a.left_menu.state(session, xr::Path::NULL)?,
                thumbrest_touch: a.left_thumbrest_touch.state(session, xr::Path::NULL)?,
                select: a.left_select.state(session, xr::Path::NULL)?,
            }),
            Chirality::Right => Ok(PolledHandStates {
                trigger: a.right_trigger.state(session, xr::Path::NULL)?,
                trigger_touch: a.right_trigger_touch.state(session, xr::Path::NULL)?,
                trigger_click: a.right_trigger_click.state(session, xr::Path::NULL)?,
                squeeze: a.right_squeeze.state(session, xr::Path::NULL)?,
                squeeze_click: a.right_squeeze_click.state(session, xr::Path::NULL)?,
                thumbstick: a.right_thumbstick.state(session, xr::Path::NULL)?,
                thumbstick_touch: a.right_thumbstick_touch.state(session, xr::Path::NULL)?,
                thumbstick_click: a.right_thumbstick_click.state(session, xr::Path::NULL)?,
                trackpad: a.right_trackpad.state(session, xr::Path::NULL)?,
                trackpad_touch: a.right_trackpad_touch.state(session, xr::Path::NULL)?,
                trackpad_click: a.right_trackpad_click.state(session, xr::Path::NULL)?,
                trackpad_force: a.right_trackpad_force.state(session, xr::Path::NULL)?,
                primary: a.right_primary.state(session, xr::Path::NULL)?,
                secondary: a.right_secondary.state(session, xr::Path::NULL)?,
                primary_touch: a.right_primary_touch.state(session, xr::Path::NULL)?,
                secondary_touch: a.right_secondary_touch.state(session, xr::Path::NULL)?,
                menu: a.right_menu.state(session, xr::Path::NULL)?,
                thumbrest_touch: a.right_thumbrest_touch.state(session, xr::Path::NULL)?,
                select: a.right_select.state(session, xr::Path::NULL)?,
            }),
        }
    }

    /// Applies a haptic vibration event to the hand-specific OpenXR haptic action.
    pub(in crate::xr::input) fn apply_haptic_feedback(
        &self,
        session: &xr::Session<xr::Vulkan>,
        side: Chirality,
        duration: xr::Duration,
        frequency_hz: f32,
        amplitude: f32,
    ) -> Result<(), xr::sys::Result> {
        let action = match side {
            Chirality::Left => &self.actions.left_haptic,
            Chirality::Right => &self.actions.right_haptic,
        };
        let event = xr::HapticVibration::new()
            .duration(duration)
            .frequency(frequency_hz)
            .amplitude(amplitude);
        action.apply_feedback(session, xr::Path::NULL, &event)
    }

    /// Release registered devices and reset transient button and startup latches on a missed tick.
    pub(crate) fn inactive_controllers(&self) -> Vec<VRControllerState> {
        [
            self.left_controller.inactive(Chirality::Left),
            self.right_controller.inactive(Chirality::Right),
        ]
        .into_iter()
        .flatten()
        .collect()
    }

    fn sample_controller(
        &self,
        session: &xr::Session<xr::Vulkan>,
        stage: &xr::Space,
        predicted_time: xr::Time,
        side: Chirality,
    ) -> xr::Result<Option<VRControllerState>> {
        let (controller, path, grip, palm) = match side {
            Chirality::Left => (
                &self.left_controller,
                self.left_user_path,
                &self.left_space,
                &self.left_palm_ext_space,
            ),
            Chirality::Right => (
                &self.right_controller,
                self.right_user_path,
                &self.right_space,
                &self.right_palm_ext_space,
            ),
        };
        let Some(live) = Self::detect_profile(
            &self.profile_paths,
            side,
            session.current_interaction_profile(path),
        )?
        else {
            return Ok(controller.inactive(side));
        };
        let Some(polled) =
            device_sample(side, "actions", self.poll_hand_action_states(session, side))?
        else {
            return Ok(controller.inactive(side));
        };
        log_profile_transition(side, live);
        let frame = Self::controller_frame(
            controller.pose_profile(live),
            side,
            grip.locate(stage, predicted_time),
            palm.locate(stage, predicted_time),
        )?;
        Ok(controller.sample(side, live, frame, &polled))
    }

    fn controller_frame(
        profile: ActiveControllerProfile,
        side: Chirality,
        grip: xr::Result<xr::SpaceLocation>,
        palm: xr::Result<xr::SpaceLocation>,
    ) -> xr::Result<Option<ControllerFrame>> {
        let grip = device_sample(side, "grip pose", grip)?
            .as_ref()
            .and_then(pose_from_location);
        let palm = device_sample(side, "palm pose", palm)?
            .as_ref()
            .and_then(pose_from_location);
        Self::log_palm_ext_pose_missing_with_fallback_throttled(side, palm, grip);
        Ok(resolve_controller_frame(profile, side, grip, palm))
    }

    /// Syncs actions, samples poses and digital/analog state, and returns host-facing input.
    pub fn sync_and_sample(
        &self,
        session: &xr::Session<xr::Vulkan>,
        stage: &xr::Space,
        predicted_time: xr::Time,
    ) -> Result<OpenxrInputSample, xr::sys::Result> {
        profiling::scope!("xr::input_sync_and_sample");
        sync_input_actions(session, &self.action_set)?;
        let mut controllers = Vec::with_capacity(2);
        for side in [Chirality::Left, Chirality::Right] {
            if let Some(controller) =
                self.sample_controller(session, stage, predicted_time, side)?
            {
                controllers.push(controller);
            }
        }

        let left_openxr_hand = sample_openxr_hand(
            self.left_hand_tracker.as_ref(),
            stage,
            predicted_time,
            Chirality::Left,
        );
        let right_openxr_hand = sample_openxr_hand(
            self.right_hand_tracker.as_ref(),
            stage,
            predicted_time,
            Chirality::Right,
        );

        let hand_states =
            hand_states_from_samples(&controllers, left_openxr_hand, right_openxr_hand);
        let trackers = self.tracker_cache.lock().sample(
            &self.instance,
            stage,
            predicted_time,
            &self.tracker_spaces,
        );

        Ok(OpenxrInputSample {
            controllers,
            trackers,
            hands: hand_states,
        })
    }

    /// Logs at most once every 300 frames per hand when `palm_ext` is unavailable but grip is valid.
    fn log_palm_ext_pose_missing_with_fallback_throttled(
        side: Chirality,
        palm_ext_pose: Option<(Vec3, Quat)>,
        grip_pose: Option<(Vec3, Quat)>,
    ) {
        if palm_ext_pose.is_some() || grip_pose.is_none() {
            return;
        }
        static LEFT: AtomicU32 = AtomicU32::new(0);
        static RIGHT: AtomicU32 = AtomicU32::new(0);
        let slot = match side {
            Chirality::Left => &LEFT,
            Chirality::Right => &RIGHT,
        };
        let n = slot.fetch_add(1, Ordering::Relaxed);
        if n % 300 == 0 {
            logger::debug!(
                "OpenXR {side:?}: palm_ext pose invalid or untracked; resolving controller frame from grip fallback for IPC"
            );
        }
    }

    /// Logs once (at trace level) if stereo view array order may not match left-then-right pose ordering.
    pub fn log_stereo_view_order_once(views: &[xr::View]) {
        static ONCE: AtomicBool = AtomicBool::new(false);
        if views.len() < 2 || ONCE.swap(true, Ordering::Relaxed) {
            return;
        }
        let x0 = views[0].pose.position.x;
        let x1 = views[1].pose.position.x;
        if x0 > x1 + 0.02 {
            logger::trace!(
                "OpenXR stereo: views[0].pose.x ({x0}) > views[1].pose.x ({x1}); runtime may use right-then-left ordering - verify eye mapping."
            );
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use openxr::sys::Result as XrResult;

    fn action<T: xr::ActionInput>(current_state: T) -> xr::ActionState<T> {
        xr::ActionState {
            current_state,
            changed_since_last_sync: false,
            last_change_time: xr::Time::from_nanos(0),
            is_active: true,
        }
    }

    fn polled_hand() -> PolledHandStates {
        PolledHandStates {
            trigger: action(0.9),
            trigger_touch: action(true),
            trigger_click: action(true),
            squeeze: action(0.9),
            squeeze_click: action(true),
            thumbstick: action(xr::Vector2f { x: 0.2, y: -0.3 }),
            thumbstick_touch: action(true),
            thumbstick_click: action(true),
            trackpad: action(xr::Vector2f { x: 0.4, y: -0.6 }),
            trackpad_touch: action(true),
            trackpad_click: action(true),
            trackpad_force: action(0.6),
            primary: action(true),
            secondary: action(true),
            primary_touch: action(true),
            secondary_touch: action(true),
            menu: action(true),
            thumbrest_touch: action(true),
            select: action(false),
        }
    }

    /// Builds a tracked Touch controller state that can synthesize one fallback hand.
    fn touch_controller(side: Chirality) -> VRControllerState {
        ipc_vr_controller_from_polled(
            ActiveControllerProfile::Touch,
            side,
            Some(ControllerFrame::default()),
            &polled_hand(),
            &mut OpenxrControllerThresholdState::default(),
        )
    }

    #[test]
    fn null_and_failed_queries_leave_room_for_a_vive_wand() {
        let side = Chirality::Left;
        let paths = ResolvedProfilePaths {
            htc_vive: xr::Path::from_raw(1),
            simple_controller: xr::Path::from_raw(2),
            ..Default::default()
        };
        let controller = ControllerState::default();
        let sample = |query| match OpenxrInput::detect_profile(&paths, side, query).unwrap() {
            Some(profile) => controller.sample(
                side,
                profile,
                Some(ControllerFrame::default()),
                &polled_hand(),
            ),
            None => controller.inactive(side),
        };
        for query in [Ok(xr::Path::NULL), Err(XrResult::ERROR_RUNTIME_FAILURE)] {
            for _ in 0..4 {
                assert!(sample(query).is_none());
            }
        }
        assert!(sample(Ok(paths.htc_vive)).is_none());
        assert!(sample(Ok(paths.htc_vive)).is_none());
        let Some(VRControllerState::ViveControllerState(wand)) = sample(Ok(paths.htc_vive)) else {
            panic!("the first registered controller should be a Vive wand");
        };
        assert!(wand.is_device_active && wand.is_tracking && wand.grip);
        assert_eq!(wand.touchpad, Vec2::new(0.4, -0.6));
        assert!(wand.touchpad_click);

        for query in [Ok(xr::Path::NULL), Err(XrResult::ERROR_RUNTIME_FAILURE)] {
            let Some(VRControllerState::ViveControllerState(released)) = sample(query) else {
                panic!("a missing wand must release the registered device");
            };
            assert_eq!(released.device_id, wand.device_id);
            assert_eq!(released.device_model, wand.device_model);
            assert!(
                !released.is_device_active && !released.is_tracking && !released.has_bound_hand
            );
            assert!(
                !released.grip
                    && !released.app
                    && !released.trigger_click
                    && !released.touchpad_click
            );
            assert_eq!(released.trigger, 0.0);
            assert_eq!(released.touchpad, Vec2::ZERO);
        }
        assert!(
            matches!(sample(Ok(paths.simple_controller)), Some(VRControllerState::ViveControllerState(v)) if v.is_device_active)
        );
    }

    #[test]
    fn non_null_simple_and_unknown_profiles_are_real_devices() {
        let paths = ResolvedProfilePaths {
            simple_controller: xr::Path::from_raw(1),
            ..Default::default()
        };
        let detect =
            |path| OpenxrInput::detect_profile(&paths, Chirality::Right, Ok(path)).unwrap();
        assert_eq!(
            detect(paths.simple_controller),
            Some(ActiveControllerProfile::Simple)
        );
        assert_eq!(
            detect(xr::Path::from_raw(2)),
            Some(ActiveControllerProfile::Generic)
        );
    }

    #[test]
    fn input_gap_releases_thresholds_without_requiring_a_new_registration() {
        let controller = ControllerState::default();
        let side = Chirality::Right;
        let sample = |actions: &PolledHandStates| {
            controller.sample(side, ActiveControllerProfile::Touch, None, actions)
        };
        let mut actions = polled_hand();
        assert!(sample(&actions).is_none());
        assert!(sample(&actions).is_none());
        let Some(VRControllerState::TouchControllerState(pressed)) = sample(&actions) else {
            panic!("expected registered controller");
        };
        assert!(
            pressed.is_device_active
                && !pressed.is_tracking
                && pressed.grip_click
                && pressed.trigger_click
        );
        let Some(VRControllerState::TouchControllerState(released)) = controller.inactive(side)
        else {
            panic!("expected controller release");
        };
        assert_eq!(released.device_id, pressed.device_id);
        assert!(!released.is_device_active && !released.grip_click && !released.trigger_click);
        assert_eq!(released.grip, 0.0);
        assert_eq!(released.joystick_raw, Vec2::ZERO);
        actions.trigger = action(0.75);
        actions.squeeze = action(0.75);
        let Some(VRControllerState::TouchControllerState(resumed)) = sample(&actions) else {
            panic!("expected immediate recovery");
        };
        assert!(resumed.is_device_active && !resumed.grip_click && !resumed.trigger_click);
    }

    #[test]
    fn releasing_index_and_windows_mr_is_independent_per_hand() {
        let left = ControllerState::default();
        let right = ControllerState::default();
        let frame = Some(ControllerFrame::default());
        let actions = polled_hand();
        let index = || {
            left.sample(
                Chirality::Left,
                ActiveControllerProfile::Index,
                frame,
                &actions,
            )
        };
        let wmr = || {
            right.sample(
                Chirality::Right,
                ActiveControllerProfile::WindowsMr,
                frame,
                &actions,
            )
        };
        for _ in 0..2 {
            assert!(index().is_none() && wmr().is_none());
        }
        assert!(
            matches!(index(), Some(VRControllerState::IndexControllerState(v)) if v.grip_click && v.touchpad_press)
        );
        assert!(
            matches!(wmr(), Some(VRControllerState::WindowsMRControllerState(v)) if v.grip && v.joystick_click)
        );

        let Some(VRControllerState::IndexControllerState(released)) =
            left.inactive(Chirality::Left)
        else {
            panic!("missing Index release");
        };
        assert!(!released.is_device_active && !released.is_tracking);
        assert!(!released.grip_click && !released.touchpad_press && !released.button_a);
        assert_eq!((released.grip, released.touchpad_force), (0.0, 0.0));
        assert!(
            matches!(wmr(), Some(VRControllerState::WindowsMRControllerState(v)) if v.is_tracking && v.grip)
        );
        let Some(VRControllerState::WindowsMRControllerState(released)) =
            right.inactive(Chirality::Right)
        else {
            panic!("missing Windows MR release");
        };
        assert!(!released.is_device_active && !released.is_tracking);
        assert!(!released.grip && !released.joystick_click && !released.touchpad_click);
        assert_eq!(
            (released.joystick_raw, released.touchpad),
            (Vec2::ZERO, Vec2::ZERO)
        );
    }

    #[test]
    fn pose_lookup_errors_are_local_and_preserve_the_other_pose() {
        let profile = ActiveControllerProfile::Touch;
        let location = xr::SpaceLocation {
            location_flags: xr::SpaceLocationFlags::POSITION_VALID
                | xr::SpaceLocationFlags::ORIENTATION_VALID,
            pose: xr::Posef::IDENTITY,
        };
        let failed = Err(XrResult::ERROR_RUNTIME_FAILURE);
        let left = OpenxrInput::controller_frame(profile, Chirality::Left, Ok(location), failed)
            .unwrap()
            .expect("grip fallback");
        let expected = resolve_controller_frame(
            profile,
            Chirality::Left,
            Some((Vec3::ZERO, Quat::IDENTITY)),
            None,
        )
        .unwrap();
        assert_eq!(left.position, expected.position);
        assert_eq!(left.rotation, expected.rotation);
        let right = OpenxrInput::controller_frame(profile, Chirality::Right, failed, Ok(location))
            .unwrap()
            .expect("valid palm");
        assert_eq!(right.position, Vec3::ZERO);
        assert!(
            OpenxrInput::controller_frame(profile, Chirality::Left, failed, failed)
                .unwrap()
                .is_none()
        );
        assert!(matches!(
            OpenxrInput::controller_frame(
                profile,
                Chirality::Left,
                Ok(location),
                Err(XrResult::ERROR_SESSION_LOST)
            ),
            Err(XrResult::ERROR_SESSION_LOST)
        ));
    }

    #[test]
    fn only_a_focused_successful_sync_allows_sampling() {
        assert_eq!(input_sync_result(XrResult::SUCCESS), Ok(()));
        for status in [
            XrResult::SESSION_NOT_FOCUSED,
            XrResult::ERROR_RUNTIME_FAILURE,
            XrResult::ERROR_INSTANCE_LOST,
        ] {
            assert_eq!(input_sync_result(status), Err(status));
        }
    }

    /// Builds a minimal active OpenXR hand state for selection tests.
    fn tracked_openxr_hand(chirality: Chirality) -> HandState {
        HandState {
            unique_id: Some(format!("test_openxr_{chirality:?}")),
            priority: 1,
            chirality,
            is_device_active: true,
            is_tracking: true,
            tracks_metacarpals: true,
            confidence: 1.0,
            wrist_position: Vec3::ZERO,
            wrist_rotation: Quat::IDENTITY,
            segment_positions: vec![Vec3::ZERO; 24],
            segment_rotations: vec![Quat::IDENTITY; 24],
        }
    }

    /// Filters a hand list down to one chirality.
    fn hands_for_side(hands: &[HandState], chirality: Chirality) -> Vec<&HandState> {
        hands
            .iter()
            .filter(|hand| hand.chirality == chirality)
            .collect()
    }

    #[test]
    fn active_openxr_hand_suppresses_same_side_synthetic_fallback() {
        let controllers = vec![
            touch_controller(Chirality::Left),
            touch_controller(Chirality::Right),
        ];
        let hands = hand_states_from_samples(
            &controllers,
            OpenxrHandSample::Active(tracked_openxr_hand(Chirality::Left)),
            OpenxrHandSample::NoTracker,
        );

        let left_hands = hands_for_side(&hands, Chirality::Left);
        let right_hands = hands_for_side(&hands, Chirality::Right);
        assert_eq!(left_hands.len(), 1);
        assert_eq!(left_hands[0].priority, 1);
        assert!(left_hands[0].is_tracking);
        assert_eq!(right_hands.len(), 1);
        assert_eq!(right_hands[0].priority, 0);
    }

    #[test]
    fn inactive_openxr_tracker_clears_device_then_keeps_synthetic_fallback() {
        let controllers = vec![
            touch_controller(Chirality::Left),
            touch_controller(Chirality::Right),
        ];
        let hands = hand_states_from_samples(
            &controllers,
            OpenxrHandSample::Inactive,
            OpenxrHandSample::NoTracker,
        );

        let left_hands = hands_for_side(&hands, Chirality::Left);
        assert_eq!(left_hands.len(), 2);
        assert_eq!(left_hands[0].priority, 1);
        assert!(!left_hands[0].is_tracking);
        assert_eq!(left_hands[1].priority, 0);
        assert!(left_hands[1].is_tracking);
    }

    #[test]
    fn missing_openxr_trackers_preserve_synthetic_only_behavior() {
        let controllers = vec![
            touch_controller(Chirality::Left),
            touch_controller(Chirality::Right),
        ];
        let hands = hand_states_from_samples(
            &controllers,
            OpenxrHandSample::NoTracker,
            OpenxrHandSample::NoTracker,
        );

        assert_eq!(hands.len(), 2);
        assert!(hands.iter().all(|hand| hand.priority == 0));
        assert_eq!(hands_for_side(&hands, Chirality::Left).len(), 1);
        assert_eq!(hands_for_side(&hands, Chirality::Right).len(), 1);
    }
}
