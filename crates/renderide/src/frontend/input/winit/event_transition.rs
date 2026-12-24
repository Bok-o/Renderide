//! Pure input event transitions used by the winit adapter.

use glam::Vec2;
use winit::event::{ElementState, KeyEvent, MouseButton, MouseScrollDelta};
use winit::keyboard::{Key as LogicalKey, KeyLocation, ModifiersState, NamedKey};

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

/// Converts a key event into held-key/text transitions while `modifiers` are active.
pub(crate) fn keyboard_event_transition(
    event: &KeyEvent,
    modifiers: ModifiersState,
) -> KeyboardEventTransition {
    let key = reassigned_key(&event.key_without_modifiers, event.location)
        .or_else(|| winit_key_to_renderite_key(event.physical_key));
    keyboard_transition_from_parts(
        key,
        event.state,
        event.repeat,
        event.text.as_deref(),
        modifiers,
    )
}

/// Converts key event fields into held-key/text transitions.
///
/// The host repeats held keys itself, but takes repeated characters, Backspace included, from the
/// text. Key combinations type nothing: only control characters such as Backspace and Enter pass.
pub(crate) fn keyboard_transition_from_parts(
    key: Option<Key>,
    state: ElementState,
    repeat: bool,
    text: Option<&str>,
    modifiers: ModifiersState,
) -> KeyboardEventTransition {
    let text = (state == ElementState::Pressed)
        .then_some(text)
        .flatten()
        .filter(|text| !text.is_empty())
        .filter(|text| !is_key_combination(modifiers) || text.chars().all(char::is_control))
        .map(|text| text.to_string());
    let held_key = key.filter(|_| !repeat).map(|key| match state {
        ElementState::Pressed => HeldKeyTransition::Press(key),
        ElementState::Released => HeldKeyTransition::Release(key),
    });
    KeyboardEventTransition { held_key, text }
}

/// Whether a key pressed with `modifiers` is a command. AltGr, its Windows equivalent Ctrl+Alt and
/// the macOS Option key type characters.
fn is_key_combination(modifiers: ModifiersState) -> bool {
    let (control, alt) = (modifiers.control_key(), modifiers.alt_key());
    if cfg!(windows) && control && alt {
        return false;
    }
    control || modifiers.meta_key() || (alt && !cfg!(target_os = "macos"))
}

/// Host key for a key that the player gave another meaning in the Linux desktop settings.
///
/// Other keys are reported by position, like the original renderer does. The layout decides about
/// modifiers, Escape, Caps Lock and Backspace, which XKB options such as `ctrl:nocaps` and
/// `caps:escape` move around.
fn reassigned_key(key: &LogicalKey, location: KeyLocation) -> Option<Key> {
    let LogicalKey::Named(named) = key else {
        return None;
    };
    if !cfg!(target_os = "linux") {
        return None;
    }
    let side = |left, right| {
        if location == KeyLocation::Right {
            right
        } else {
            left
        }
    };
    Some(match named {
        NamedKey::Control => side(Key::LeftControl, Key::RightControl),
        NamedKey::Shift => side(Key::LeftShift, Key::RightShift),
        NamedKey::Alt => side(Key::LeftAlt, Key::RightAlt),
        NamedKey::Meta => side(Key::LeftWindows, Key::RightWindows),
        NamedKey::CapsLock => Key::CapsLock,
        NamedKey::Escape => Key::Escape,
        NamedKey::Backspace => Key::Backspace,
        _ => return None,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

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
        let transition = press(Key::A, false, "a", ModifiersState::empty());
        assert_eq!(transition.held_key, Some(HeldKeyTransition::Press(Key::A)));
        assert_eq!(transition.text.as_deref(), Some("a"));
    }

    fn press(
        key: Key,
        repeat: bool,
        text: &str,
        modifiers: ModifiersState,
    ) -> KeyboardEventTransition {
        keyboard_transition_from_parts(
            Some(key),
            ElementState::Pressed,
            repeat,
            Some(text),
            modifiers,
        )
    }

    #[test]
    fn repeated_keys_repeat_their_text_only() {
        for (key, text) in [(Key::A, "a"), (Key::Backspace, "\u{8}")] {
            let repeated = press(key, true, text, ModifiersState::empty());
            assert_eq!(repeated.held_key, None);
            assert_eq!(repeated.text.as_deref(), Some(text));
        }
    }

    #[test]
    fn key_combinations_type_no_characters() {
        for modifiers in [ModifiersState::CONTROL, ModifiersState::META] {
            let combination = press(Key::Z, false, "z", modifiers);
            assert_eq!(combination.held_key, Some(HeldKeyTransition::Press(Key::Z)));
            assert_eq!(combination.text, None);
            let backspace = press(Key::Backspace, false, "\u{8}", modifiers);
            assert_eq!(backspace.text.as_deref(), Some("\u{8}"));
        }
        let shifted = press(Key::Z, false, "Z", ModifiersState::SHIFT);
        assert_eq!(shifted.text.as_deref(), Some("Z"));
        let alt = press(Key::Z, false, "z", ModifiersState::ALT);
        assert_eq!(alt.text.is_some(), cfg!(target_os = "macos"));
        // On a German keyboard, Windows sends this character only where the layout has one.
        let both = ModifiersState::CONTROL | ModifiersState::ALT;
        let at_sign = press(Key::Q, false, "@", both);
        assert_eq!(at_sign.text.is_some(), cfg!(windows));
    }

    #[test]
    fn released_keys_type_nothing() {
        let released = keyboard_transition_from_parts(
            Some(Key::A),
            ElementState::Released,
            false,
            Some("a"),
            ModifiersState::empty(),
        );
        assert_eq!(released.held_key, Some(HeldKeyTransition::Release(Key::A)));
        assert_eq!(released.text, None);
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn desktop_settings_can_move_modifiers_and_escape() {
        let named = |key, location| reassigned_key(&LogicalKey::Named(key), location);
        assert_eq!(
            named(NamedKey::Control, KeyLocation::Left),
            Some(Key::LeftControl)
        );
        assert_eq!(
            named(NamedKey::Alt, KeyLocation::Right),
            Some(Key::RightAlt)
        );
        assert_eq!(
            named(NamedKey::Escape, KeyLocation::Standard),
            Some(Key::Escape)
        );
        assert_eq!(named(NamedKey::AltGraph, KeyLocation::Right), None);
        assert_eq!(named(NamedKey::End, KeyLocation::Numpad), None);
        assert_eq!(
            reassigned_key(&LogicalKey::Character("a".into()), KeyLocation::Standard),
            None
        );
    }
}
