//! Platform-neutral input accumulation for [`FrameStartData`](crate::shared::FrameStartData).
//!
//! The accumulator holds raw deltas and held-key state between winit events; the per-frame
//! [`InputState`](crate::shared::InputState) snapshot lives in [`state_snapshot`] so the mutators
//! and the consumption path stay textually separated.

mod contacts;
mod held;
mod state_snapshot;

pub use state_snapshot::UnsentInput;

use glam::{IVec2, Vec2};
use winit::dpi::{LogicalPosition, LogicalSize, PhysicalPosition};
use winit::keyboard::ModifiersState;
use winit::window::Window;

use super::winit::MouseButtonSlot;
use crate::shared::Key;

/// Single-seat only. winit Wayland reports no keyboard device ID to separate seats.
/// Holds window / pointer / keyboard state between winit events and host lock-step [`InputState`] snapshots.
///
/// Mouse and scroll deltas accumulate until [`Self::take_input_state`] (called when sending
/// `frame_start_data`), matching the historical Unity renderer begin-frame timing.
///
/// **Coordinate contract:** [`Self::window_position`] and [`Self::window_resolution`] are both in
/// **logical** pixels (DPI-aware). The host computes normalized window position as position divided
/// by resolution; both must use the same space.
pub struct WindowInputAccumulator {
    /// Accumulated relative motion (including [`DeviceEvent::PointerMotion`](winit::event::DeviceEvent::PointerMotion)).
    pub mouse_delta: Vec2,
    /// Accumulated scroll wheel / trackpad scroll since the last [`Self::take_input_state`].
    pub scroll_delta: Vec2,
    /// Accumulated ImGui wheel units since the last HUD input snapshot.
    hud_scroll_delta: Vec2,
    /// Pointer position in window space (logical pixels) for [`crate::shared::MouseState`].
    pub window_position: Vec2,
    /// Inner drawable size in **logical** pixels (matches [`Self::window_position`] for host UVs).
    pub window_resolution: (u32, u32),
    /// Left mouse button held.
    pub left_held: bool,
    pub(super) pen_contact: bool,
    pub(super) pen_hover: bool,
    pub(super) pending_x11: Option<(PhysicalPosition<f64>, f64)>,
    pub(super) contacts: contacts::Contacts,
    /// Right mouse button held.
    pub right_held: bool,
    /// Middle mouse button held.
    pub middle_held: bool,
    /// Fourth mouse button (back) held.
    pub button4_held: bool,
    /// Fifth mouse button (forward) held.
    pub button5_held: bool,
    /// Whether the cursor is inside the client area.
    pub mouse_active: bool,
    // Wayland pointer focus survives keyboard focus changes and is independent of software anchoring.
    pub(crate) pointer_inside: bool,
    pub(crate) awaiting_relative: bool,
    pub(crate) cursor_captured: bool,
    pub(crate) absolute_fallback: bool,
    pub(crate) relative_seen: bool,
    pub(crate) fallback_delta: Vec2,
    pub(crate) preedit: Option<String>,
    /// Whether winit reports keyboard focus for the renderer window.
    pub window_focused: bool,
    /// Keys currently held, in host [`Key`] form.
    pub held_keys: Vec<Key>,
    /// Buttons and keys as the host saw them, so that short presses are not lost.
    samples: held::HostSamples,
    /// State of [`Self::samples`] before the last snapshot, in case that was never sent.
    unsent_samples: held::HostSamples,
    /// Key text and IME commits in event order since the last host snapshot.
    host_text_buffer: String,
    /// Text committed since the last HUD input snapshot.
    hud_text_buffer: String,
    pending_drops: std::collections::VecDeque<crate::shared::DragAndDropEvent>,
    pub(super) drags:
        std::collections::HashMap<winit::data_transfer::DataTransferId, super::winit::FileDrag>,
    /// Last cursor position in physical pixels (for drop-point reporting).
    pub(super) last_cursor_pixel: IVec2,
    keyboard_modifiers: ModifiersState,
    fullscreen: bool,
}

impl Default for WindowInputAccumulator {
    fn default() -> Self {
        Self {
            mouse_delta: Vec2::ZERO,
            scroll_delta: Vec2::ZERO,
            hud_scroll_delta: Vec2::ZERO,
            window_position: Vec2::ZERO,
            window_resolution: (0, 0),
            left_held: false,
            pen_contact: false,
            pen_hover: false,
            pending_x11: None,
            contacts: Default::default(),
            right_held: false,
            middle_held: false,
            button4_held: false,
            button5_held: false,
            mouse_active: false,
            pointer_inside: false,
            awaiting_relative: false,
            cursor_captured: false,
            absolute_fallback: false,
            relative_seen: false,
            fallback_delta: Vec2::ZERO,
            preedit: None,
            window_focused: false,
            held_keys: Vec::new(),
            samples: Default::default(),
            unsent_samples: Default::default(),
            host_text_buffer: String::new(),
            hud_text_buffer: String::new(),
            pending_drops: Default::default(),
            drags: Default::default(),
            last_cursor_pixel: IVec2::ZERO,
            keyboard_modifiers: ModifiersState::empty(),
            fullscreen: false,
        }
    }
}

impl WindowInputAccumulator {
    /// Records IME-composed text committed by the platform.
    pub fn push_ime_commit(&mut self, text: &str) {
        self.preedit = None;
        if !self.host_text_buffer.is_empty() {
            static INFO: std::sync::Once = std::sync::Once::new();
            INFO.call_once(|| {
                logger::info!("Appending IME commit after queued host text in event order");
            });
        }
        self.push_key_text(text);
    }

    /// Records printable text associated with a key press (not repeats).
    pub fn push_key_text(&mut self, text: &str) {
        self.host_text_buffer.push_str(text);
        self.hud_text_buffer.push_str(text);
    }

    /// The wire format carries one complete transfer per frame.
    pub(super) fn queue_drop(&mut self, paths: Vec<Option<String>>, point: IVec2) {
        if paths.is_empty() {
            return;
        }
        if !self.pending_drops.is_empty() {
            static INFO: std::sync::Once = std::sync::Once::new();
            INFO.call_once(|| logger::info!("Multiple file drops queued for separate frames"));
        }
        self.pending_drops
            .push_back(crate::shared::DragAndDropEvent {
                paths,
                drop_point: point,
            });
    }

    /// Records the current winit keyboard modifier state.
    pub fn set_keyboard_modifiers(&mut self, modifiers: ModifiersState) {
        self.keyboard_modifiers = modifiers;
    }

    /// Returns the current winit keyboard modifier state.
    pub fn keyboard_modifiers(&self) -> ModifiersState {
        self.keyboard_modifiers
    }

    /// Records whether the renderer window is currently fullscreen.
    pub fn set_fullscreen(&mut self, fullscreen: bool) {
        self.fullscreen = fullscreen;
    }

    /// Records whether winit reports keyboard focus for the renderer window.
    pub fn set_window_focused(&mut self, focused: bool) {
        self.window_focused = focused;
        if !focused {
            self.clear_stuck_keyboard_on_focus_lost();
            self.preedit = None;
            self.relative_seen = false;
            self.end_pointer_input();
            self.samples.forget_changes();
        }
    }

    /// Records that a mouse button was pressed or released.
    pub(super) const fn set_button(&mut self, slot: MouseButtonSlot, pressed: bool) {
        let held = match slot {
            MouseButtonSlot::Left => &mut self.left_held,
            MouseButtonSlot::Right => &mut self.right_held,
            MouseButtonSlot::Middle => &mut self.middle_held,
            MouseButtonSlot::Button4 => &mut self.button4_held,
            MouseButtonSlot::Button5 => &mut self.button5_held,
        };
        if *held != pressed {
            *held = pressed;
            self.samples.button_changed(slot);
        }
    }

    /// Records whether a pen touches the tablet, which the host sees as the left mouse button.
    pub(super) const fn set_pen_contact(&mut self, contact: bool) {
        if self.pen_contact != contact {
            self.pen_contact = contact;
            self.samples.button_changed(MouseButtonSlot::Left);
        }
    }

    /// Records a pressed key. Returns whether it was not held already.
    pub(super) fn press_key(&mut self, key: Key) -> bool {
        let pressed = !self.held_keys.contains(&key);
        if pressed {
            self.samples.key_pressed(key, &self.held_keys);
            self.held_keys.push(key);
        }
        pressed
    }

    /// Records a released key.
    pub(super) fn release_key(&mut self, key: Key) {
        if self.held_keys.contains(&key) {
            self.held_keys.retain(|held| *held != key);
            self.samples.key_released(key);
        }
    }

    pub(crate) fn left_pressed(&self) -> bool {
        self.left_held || self.pen_contact
    }

    pub(crate) fn dragging(&self) -> bool {
        self.left_pressed()
            || self.right_held
            || self.middle_held
            || self.button4_held
            || self.button5_held
    }

    fn end_pointer_input(&mut self) {
        self.mouse_active = false;
        self.left_held = false;
        self.pen_contact = false;
        self.pen_hover = false;
        self.contacts.cancel_all();
        self.right_held = false;
        self.middle_held = false;
        self.button4_held = false;
        self.button5_held = false;
        self.mouse_delta = Vec2::ZERO;
        self.fallback_delta = Vec2::ZERO;
        self.scroll_delta = Vec2::ZERO;
        self.hud_scroll_delta = Vec2::ZERO;
    }

    pub(crate) fn pointer_moved(&mut self, position: PhysicalPosition<f64>, scale: f64) {
        let previous = self.window_position;
        self.set_cursor_from_physical(position, scale);
        if self.absolute_fallback && self.mouse_active && self.window_focused {
            let delta = self.window_position - previous;
            self.fallback_delta += Vec2::new(delta.x, -delta.y);
        }
    }

    /// Updates cursor position from winit [`WindowEvent::PointerMoved`](winit::event::WindowEvent::PointerMoved).
    ///
    /// `position` is in **physical** pixels; `window_position` stores **logical** pixels for host
    /// [`MouseState`]. `last_cursor_pixel` keeps the last **physical** position for drag/drop.
    pub fn set_cursor_from_physical(&mut self, position: PhysicalPosition<f64>, scale_factor: f64) {
        let logical: LogicalPosition<f64> = position.to_logical(scale_factor);
        self.window_position.x = logical.x as f32;
        self.window_position.y = logical.y as f32;
        self.last_cursor_pixel.x = position.x.round() as i32;
        self.last_cursor_pixel.y = position.y.round() as i32;
    }

    /// Refreshes [`Self::window_resolution`] from [`Window::surface_size`] in **logical** pixels.
    pub fn sync_window_resolution_logical(&mut self, window: &dyn Window) {
        let physical = window.surface_size();
        let logical: LogicalSize<f64> = physical.to_logical(window.scale_factor());
        self.window_resolution = (logical.width.round() as u32, logical.height.round() as u32);
    }

    /// Sets [`Self::window_position`] from **logical** coordinates and updates [`Self::last_cursor_pixel`]
    /// to the corresponding physical point (for drag/drop parity).
    pub fn set_window_position_from_logical(&mut self, logical: Vec2, scale_factor: f64) {
        self.window_position = logical;
        let logical_pos = LogicalPosition::new(f64::from(logical.x), f64::from(logical.y));
        let physical = logical_pos.to_physical::<f64>(scale_factor);
        self.last_cursor_pixel.x = physical.x.round() as i32;
        self.last_cursor_pixel.y = physical.y.round() as i32;
    }

    /// Clears [`Self::held_keys`] and modifier state when the window loses keyboard focus.
    ///
    /// After Alt+Tab or similar, the platform may not deliver key release events to this window,
    /// which would otherwise leave keys stuck in [`Self::held_keys`].
    pub fn clear_stuck_keyboard_on_focus_lost(&mut self) {
        self.held_keys.clear();
        self.keyboard_modifiers = ModifiersState::empty();
    }

    /// Accumulates a scroll event for both the host wire contract and the ImGui overlay.
    ///
    /// The two accumulators deliberately use different units: `host_delta` matches the IPC
    /// `MouseState` contract, while `hud_delta` is already in Dear ImGui wheel units.
    pub(in crate::frontend::input) fn push_scroll_delta(
        &mut self,
        host_delta: Vec2,
        hud_delta: Vec2,
    ) {
        self.scroll_delta += host_delta;
        self.hud_scroll_delta += hud_delta;
    }

    /// Returns the ImGui wheel delta observed since the HUD last read it.
    ///
    /// This is independent from [`Self::scroll_delta`] so lock-step host snapshots can drain their
    /// scroll payload before the render/HUD phase without losing scroll events for ImGui.
    pub fn take_hud_scroll_delta(&mut self) -> Vec2 {
        std::mem::take(&mut self.hud_scroll_delta)
    }

    /// Returns text committed since the HUD last read it.
    pub fn take_hud_text(&mut self) -> String {
        std::mem::take(&mut self.hud_text_buffer)
    }
}

#[cfg(test)]
mod tests {
    use super::WindowInputAccumulator;
    use crate::shared::Key;
    use glam::Vec2;
    use winit::keyboard::ModifiersState;

    #[test]
    fn mouse_delta_accumulates_until_take_input_state() {
        let mut w = WindowInputAccumulator::default();
        w.mouse_delta += Vec2::new(1.0, 2.0);
        w.mouse_delta += Vec2::new(3.0, 4.0);
        let first = w.take_input_state();
        let mouse = first.mouse.expect("mouse state");
        assert_eq!(mouse.direct_delta.x, 4.0);
        assert_eq!(mouse.direct_delta.y, 6.0);
        let second = w.take_input_state();
        let mouse2 = second.mouse.expect("mouse state");
        assert_eq!(mouse2.direct_delta.x, 0.0);
        assert_eq!(mouse2.direct_delta.y, 0.0);
    }

    #[test]
    fn scroll_delta_accumulates_until_take_input_state() {
        let mut w = WindowInputAccumulator::default();
        w.scroll_delta += Vec2::new(0.0, 120.0);
        w.scroll_delta += Vec2::new(0.0, 60.0);
        let taken = w.take_input_state();
        let mouse = taken.mouse.expect("mouse state");
        assert_eq!(mouse.scroll_wheel_delta.y, 180.0);
    }

    #[test]
    fn hud_scroll_delta_survives_host_snapshot_drain() {
        let mut w = WindowInputAccumulator::default();
        w.push_scroll_delta(Vec2::new(0.0, 120.0), Vec2::new(0.0, 1.0));

        let taken = w.take_input_state();
        let mouse = taken.mouse.expect("mouse state");
        assert_eq!(mouse.scroll_wheel_delta, Vec2::new(0.0, 120.0));

        assert_eq!(w.take_hud_scroll_delta(), Vec2::new(0.0, 1.0));
        assert_eq!(w.take_hud_scroll_delta(), Vec2::ZERO);
    }

    #[test]
    fn focused_capture_merges_into_mouse_active() {
        let mut w = WindowInputAccumulator {
            window_focused: true,
            cursor_captured: true,
            mouse_active: false,
            ..Default::default()
        };
        let s = w.take_input_state();
        assert!(s.mouse.expect("mouse").is_active);
    }

    #[test]
    fn focus_loss_clears_keys_buttons_and_motion() {
        let mut w = WindowInputAccumulator::default();
        w.held_keys.push(Key::W);
        w.held_keys.push(Key::A);
        w.set_keyboard_modifiers(ModifiersState::ALT);
        w.left_held = true;
        w.right_held = true;
        w.mouse_delta = Vec2::ONE;
        w.scroll_delta = Vec2::ONE;
        w.set_window_focused(false);
        let mouse = w.take_input_state().mouse.unwrap();
        assert!(!mouse.is_active);
        assert_eq!(mouse.direct_delta, Vec2::ZERO);
        assert_eq!(mouse.scroll_wheel_delta, Vec2::ZERO);
        assert!(w.held_keys.is_empty());
        assert_eq!(w.keyboard_modifiers(), ModifiersState::empty());
        assert!(!w.left_held);
        assert!(!w.right_held);
    }

    #[test]
    fn set_window_focused_tracks_winit_keyboard_focus_and_clears_keys_on_loss() {
        let mut w = WindowInputAccumulator::default();
        assert!(!w.window_focused);

        w.set_window_focused(true);
        w.held_keys.push(Key::W);
        w.set_keyboard_modifiers(ModifiersState::SHIFT);
        assert!(w.window_focused);

        w.set_window_focused(false);

        assert!(!w.window_focused);
        assert!(w.held_keys.is_empty());
        assert_eq!(w.keyboard_modifiers(), ModifiersState::empty());
    }

    #[test]
    fn fullscreen_state_flows_to_window_state() {
        let mut w = WindowInputAccumulator::default();

        w.set_fullscreen(true);
        let s = w.take_input_state();

        assert!(s.window.expect("window").is_fullscreen);
    }

    #[test]
    fn preedit_persists_until_commit() {
        let mut w = WindowInputAccumulator {
            preedit: Some("\u{3042}".into()),
            ..Default::default()
        };
        for _ in 0..2 {
            let kb = w.take_input_state().keyboard.unwrap();
            assert!(kb.composition_active);
            assert_eq!(kb.composition_text.as_deref(), Some("\u{3042}"));
            assert!(kb.type_delta.is_none());
        }
        w.push_ime_commit("\u{3042}");
        let kb = w.take_input_state().keyboard.unwrap();
        assert!(!kb.composition_active);
        assert_eq!(kb.type_delta.as_deref(), Some("\u{3042}"));
    }

    #[test]
    fn key_commit_key_preserves_event_order() {
        let mut w = WindowInputAccumulator::default();
        w.push_key_text("a");
        w.push_ime_commit("hello");
        w.push_key_text("!");
        let s = w.take_input_state();
        assert_eq!(
            s.keyboard.expect("kb").type_delta.as_deref(),
            Some("ahello!")
        );
        let s2 = w.take_input_state();
        assert!(s2.keyboard.expect("kb").type_delta.is_none());
    }

    #[test]
    fn hud_text_survives_host_snapshot_drain() {
        let mut w = WindowInputAccumulator::default();
        w.push_ime_commit("12");
        w.push_key_text(".");

        let s = w.take_input_state();
        assert_eq!(s.keyboard.expect("kb").type_delta.as_deref(), Some("12."));
        assert_eq!(w.take_hud_text(), "12.");
        assert!(w.take_hud_text().is_empty());
    }

    /// Normalized UV at logical center when resolution and position share logical space.
    #[test]
    fn normalized_center_at_logical_half_resolution() {
        let mut w = WindowInputAccumulator {
            window_resolution: (800, 600),
            window_position: Vec2::new(400.0, 300.0),
            ..Default::default()
        };
        let inp = w.take_input_state();
        let mouse = inp.mouse.expect("mouse");
        let win = inp.window.expect("window");
        let nx = mouse.window_position.x / win.window_resolution.x as f32;
        let ny = mouse.window_position.y / win.window_resolution.y as f32;
        assert!((nx - 0.5).abs() < 1e-5);
        assert!((ny - 0.5).abs() < 1e-5);
    }

    #[test]
    fn set_window_position_from_logical_updates_physical_pixel() {
        let mut w = WindowInputAccumulator::default();
        w.set_window_position_from_logical(Vec2::new(100.0, 200.0), 2.0);
        assert_eq!(w.last_cursor_pixel.x, 200);
        assert_eq!(w.last_cursor_pixel.y, 400);
    }

    #[test]
    fn physical_inner_matches_logical_resolution_at_scale_factor() {
        use winit::dpi::{LogicalSize, PhysicalSize};

        let physical = PhysicalSize::new(1920u32, 1080u32);
        let logical: LogicalSize<f64> = physical.to_logical(2.0);
        assert_eq!(logical.width.round() as u32, 960);
        assert_eq!(logical.height.round() as u32, 540);
    }

    #[test]
    fn requeue_unsent_restores_drop_text_and_deltas_ahead_of_new_input() {
        let mut w = WindowInputAccumulator::default();
        w.queue_drop(vec![Some("first.png".into())], w.last_cursor_pixel);
        w.push_key_text("a");
        w.mouse_delta = Vec2::new(1.0, 2.0);
        w.scroll_delta = Vec2::new(0.0, 3.0);
        let taken = w.take_input_state();
        let unsent = super::UnsentInput::capture(&taken);
        assert_eq!(unsent.dropped_path_count(), 1);

        w.queue_drop(vec![Some("second.png".into())], w.last_cursor_pixel);
        w.push_ime_commit("b");
        w.requeue_unsent(unsent);

        let next = w.take_input_state();
        let drop = next
            .window
            .and_then(|window| window.drag_and_drop_event)
            .expect("drop requeued");
        assert_eq!(drop.paths, [Some("first.png".into())]);
        let second = w
            .take_input_state()
            .window
            .unwrap()
            .drag_and_drop_event
            .unwrap();
        assert_eq!(second.paths, [Some("second.png".into())]);
        assert_eq!(
            next.keyboard.and_then(|k| k.type_delta).as_deref(),
            Some("ab")
        );
        let mouse = next.mouse.expect("mouse");
        assert_eq!(mouse.direct_delta, Vec2::new(1.0, 2.0));
        assert_eq!(mouse.scroll_wheel_delta, Vec2::new(0.0, 3.0));
    }
}
