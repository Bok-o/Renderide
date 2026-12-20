//! Pure input event transitions used by the winit adapter.

use glam::Vec2;
use winit::event::{ElementState, KeyEvent, MouseButton, MouseScrollDelta};
use winit::keyboard::PhysicalKey;

use super::key_map::winit_key_to_renderite_key;
use crate::shared::Key;

const HOST_SCROLL_LINE_UNIT: f32 = 120.0;
const PIXELS_PER_IMGUI_WHEEL_UNIT: f32 = 70.0;

/// Mouse button storage slot in [`super::WindowInputAccumulator`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum MouseButtonSlot {
    /// Primary button.
    Left,
    /// Secondary button.
    Right,
    /// Middle button.
    Middle,
    /// Back button.
    Button4,
    /// Forward button.
    Button5,
}

/// Pure mouse-button state transition.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct MouseButtonTransition {
    /// Accumulator slot to update.
    pub(crate) slot: MouseButtonSlot,
    /// New held state.
    pub(crate) pressed: bool,
}

/// Held-key list transition.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) enum HeldKeyTransition {
    /// Add key to held list if absent.
    Press(Key),
    /// Remove key from held list if present.
    Release(Key),
}

/// Pure keyboard event transition.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct KeyboardEventTransition {
    /// Held-key mutation, if the physical key maps to the host key enum.
    pub(crate) held_key: Option<HeldKeyTransition>,
    /// Printable text to append to the text buffer.
    pub(crate) text: Option<String>,
}

/// Converts a winit mouse button event into an accumulator transition.
pub(crate) fn mouse_button_transition(
    state: ElementState,
    button: MouseButton,
) -> Option<MouseButtonTransition> {
    let slot = match button {
        MouseButton::Left => MouseButtonSlot::Left,
        MouseButton::Right => MouseButtonSlot::Right,
        MouseButton::Middle => MouseButtonSlot::Middle,
        MouseButton::Back => MouseButtonSlot::Button4,
        MouseButton::Forward => MouseButtonSlot::Button5,
        _ => return None,
    };
    Some(MouseButtonTransition {
        slot,
        pressed: state == ElementState::Pressed,
    })
}

/// Return host and Dear ImGui units from the same logical scroll distance.
pub(crate) fn scroll_deltas(delta: &MouseScrollDelta, scale: f64) -> (Vec2, Vec2) {
    match delta {
        MouseScrollDelta::LineDelta(x, y) => {
            let lines = Vec2::new(*x, *y);
            (lines * HOST_SCROLL_LINE_UNIT, lines)
        }
        MouseScrollDelta::PixelDelta(p) => {
            let logical = p.to_logical::<f32>(scale);
            let pixels = Vec2::new(logical.x, logical.y);
            (pixels, pixels / PIXELS_PER_IMGUI_WHEEL_UNIT)
        }
        _ => (Vec2::ZERO, Vec2::ZERO),
    }
}

/// Converts a non-synthetic key event into held-key/text transitions.
pub(crate) fn keyboard_event_transition(event: &KeyEvent) -> KeyboardEventTransition {
    keyboard_transition_from_parts(
        event.physical_key,
        event.state,
        event.repeat,
        event.text.as_deref(),
    )
}

/// Converts key event fields into held-key/text transitions.
pub(crate) fn keyboard_transition_from_parts(
    physical_key: PhysicalKey,
    state: ElementState,
    repeat: bool,
    text: Option<&str>,
) -> KeyboardEventTransition {
    if repeat {
        return KeyboardEventTransition {
            held_key: None,
            text: None,
        };
    }
    let text = (state == ElementState::Pressed)
        .then_some(text)
        .flatten()
        .filter(|text| !text.is_empty())
        .map(|text| text.to_string());
    let held_key = winit_key_to_renderite_key(physical_key).map(|key| match state {
        ElementState::Pressed => HeldKeyTransition::Press(key),
        ElementState::Released => HeldKeyTransition::Release(key),
    });
    KeyboardEventTransition { held_key, text }
}

#[cfg(test)]
mod tests {
    use super::*;
    use winit::keyboard::{KeyCode, PhysicalKey};

    #[test]
    fn mouse_buttons_map_to_slots() {
        let transition =
            mouse_button_transition(ElementState::Pressed, MouseButton::Back).expect("mapped");
        assert_eq!(transition.slot, MouseButtonSlot::Button4);
        assert!(transition.pressed);
        assert!(mouse_button_transition(ElementState::Pressed, MouseButton::Button9).is_none());
    }

    #[test]
    fn scroll_uses_logical_pixels_and_unscaled_lines() {
        for scale in [1., 1.5, 2.] {
            assert_eq!(
                scroll_deltas(&MouseScrollDelta::LineDelta(1., -2.), scale),
                (Vec2::new(120., -240.), Vec2::new(1., -2.))
            );
            let physical = winit::dpi::PhysicalPosition::new(35. * scale, -70. * scale);
            assert_eq!(
                scroll_deltas(&MouseScrollDelta::PixelDelta(physical), scale),
                (Vec2::new(35., -70.), Vec2::new(0.5, -1.))
            );
        }
    }

    #[test]
    fn keyboard_transition_maps_held_key_and_text() {
        let transition = keyboard_transition_from_parts(
            PhysicalKey::Code(KeyCode::KeyA),
            ElementState::Pressed,
            false,
            Some("a"),
        );
        assert_eq!(transition.held_key, Some(HeldKeyTransition::Press(Key::A)));
        assert_eq!(transition.text.as_deref(), Some("a"));
    }
}
