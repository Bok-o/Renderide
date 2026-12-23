//! Per-frame [`InputState`] snapshot construction for [`WindowInputAccumulator`].
//!
//! The snapshot is built lazily when the lock-step send needs it; deltas are
//! drained here so they don't double-count across consecutive frame starts.

use glam::{IVec2, Vec2};

use crate::shared::{
    DragAndDropEvent, InputState, KeyboardState, MouseState, TouchState, WindowState,
};

use super::WindowInputAccumulator;

impl WindowInputAccumulator {
    /// Consumes accumulated deltas and returns an [`InputState`] for the host.
    ///
    /// Pointer presses and scroll may arrive before keyboard focus.
    pub fn take_input_state(&mut self) -> InputState {
        profiling::scope!("frontend::build_input_state");
        self.flush_x11_motion();
        let type_delta =
            (!self.host_text_buffer.is_empty()).then(|| std::mem::take(&mut self.host_text_buffer));
        let drag_and_drop_event = self.pending_drops.pop_front();

        self.unsent_samples.clone_from(&self.samples);
        // The host skips the buttons of an inactive mouse, so it stays active for the release.
        let button_sent = self.samples.button_sent();
        let buttons = self.samples.next_buttons([
            self.left_pressed(),
            self.right_held,
            self.middle_held,
            self.button4_held,
            self.button5_held,
        ]);
        let [left, right, middle, button4, button5] = buttons;
        let held_keys = self.samples.next_keys(&self.held_keys);

        let mouse = MouseState {
            is_active: button_sent
                || buttons.contains(&true)
                || self.scroll_delta != Vec2::ZERO
                || (self.window_focused
                    && (self.mouse_active || self.pen_hover || self.cursor_captured)),
            left_button_state: left,
            right_button_state: right,
            middle_button_state: middle,
            button4_state: button4,
            button5_state: button5,
            desktop_position: self.window_position,
            window_position: self.window_position,
            direct_delta: std::mem::take(&mut self.mouse_delta)
                + std::mem::take(&mut self.fallback_delta),
            scroll_wheel_delta: std::mem::take(&mut self.scroll_delta),
        };

        let window = WindowState {
            is_window_focused: self.window_focused,
            is_fullscreen: self.fullscreen,
            window_resolution: IVec2::new(
                self.window_resolution.0 as i32,
                self.window_resolution.1 as i32,
            ),
            resolution_settings_applied: std::mem::take(&mut self.resolution_applied),
            drag_and_drop_event,
        };
        let keyboard = Some(KeyboardState {
            type_delta,
            held_keys,
            composition_active: self.preedit.is_some(),
            composition_text: self.preedit.clone(),
        });
        InputState {
            mouse: Some(mouse),
            keyboard,
            window: Some(window),
            vr: None,
            gamepads: Vec::new(),
            touches: self.contacts.snapshot(),
            displays: Vec::new(),
        }
    }

    /// Puts one-shot input from a snapshot that never reached the host back into the queue.
    ///
    /// [`Self::take_input_state`] drains releases, deltas, typed text and dropped files. When the
    /// begin-frame send is then skipped (lock-step gate closed, IPC queue full), those would
    /// otherwise be lost; held-button and held-key state is re-sent every frame and only needs to
    /// forget that the host saw it. Requeued data goes in front of anything that arrived since the
    /// take.
    pub fn requeue_unsent(&mut self, unsent: UnsentInput) {
        self.samples.clone_from(&self.unsent_samples);
        self.contacts.restore(unsent.releases);
        self.mouse_delta += unsent.mouse_delta;
        self.scroll_delta += unsent.scroll_delta;
        if let Some(text) = unsent.type_delta {
            self.host_text_buffer.insert_str(0, &text);
        }
        if let Some(drop) = unsent.drag_and_drop_event {
            self.pending_drops.push_front(drop);
        }
        self.resolution_applied |= unsent.resolution_applied;
    }
}

/// One-shot parts of an [`InputState`] that must not be lost if its frame-start is never sent.
#[derive(Debug, Default)]
pub struct UnsentInput {
    releases: Vec<TouchState>,
    mouse_delta: Vec2,
    scroll_delta: Vec2,
    type_delta: Option<String>,
    drag_and_drop_event: Option<DragAndDropEvent>,
    resolution_applied: bool,
}

impl UnsentInput {
    /// Copies the one-shot fields of `input` (cheap: dropped files and typed text are rare).
    pub fn capture(input: &InputState) -> Self {
        let mouse = input.mouse.as_ref();
        Self {
            releases: input
                .touches
                .iter()
                .filter(|t| !t.is_pressing)
                .cloned()
                .collect(),
            mouse_delta: mouse.map_or(Vec2::ZERO, |m| m.direct_delta),
            scroll_delta: mouse.map_or(Vec2::ZERO, |m| m.scroll_wheel_delta),
            type_delta: input.keyboard.as_ref().and_then(|k| k.type_delta.clone()),
            drag_and_drop_event: input
                .window
                .as_ref()
                .and_then(|w| w.drag_and_drop_event.clone()),
            resolution_applied: input
                .window
                .as_ref()
                .is_some_and(|w| w.resolution_settings_applied),
        }
    }

    /// Number of dropped file paths carried (for logging).
    pub fn dropped_path_count(&self) -> usize {
        self.drag_and_drop_event
            .as_ref()
            .map_or(0, |d| d.paths.len())
    }
}
