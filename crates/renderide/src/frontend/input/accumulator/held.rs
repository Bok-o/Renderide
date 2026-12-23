//! Shows the host every press and release, however short.
//!
//! The host reads held buttons and keys once per frame. A press that ends before the next frame
//! start would never reach it: touchpad taps and input tools send press and release together, and
//! at a low frame rate an ordinary click is shorter than a frame.

use crate::frontend::input::winit::MouseButtonSlot;
use crate::shared::Key;

/// What the host last saw of one button or key.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct Sample {
    /// State in the last snapshot.
    sent: bool,
    /// Whether the input changed since the last snapshot.
    changed: bool,
    /// Whether another key was pressed while this one was held, since the last snapshot.
    combined: bool,
}

impl Sample {
    /// Returns the state for the next snapshot of an input that is `held` or released now.
    const fn next(&mut self, held: bool) -> bool {
        // Changed and yet the same: the input went back before the host could see it. Send the
        // state in between now, the next snapshot then follows with the current one.
        let missed = self.changed && held == self.sent;
        // A modifier that is already up again still belongs to the key pressed with it.
        self.sent = (held != missed) || (self.combined && !held);
        self.changed = false;
        self.combined = false;
        self.sent
    }
}

/// Mouse buttons in the order of [`MouseButtonSlot`].
pub(super) type Buttons = [bool; 5];

/// Buttons and keys as the host saw them.
#[derive(Clone, Debug, Default)]
pub(super) struct HostSamples {
    buttons: [Sample; 5],
    keys: Vec<(Key, Sample)>,
}

impl HostSamples {
    /// Notes that a mouse button was pressed or released.
    pub(super) const fn button_changed(&mut self, slot: MouseButtonSlot) {
        self.buttons[slot as usize].changed = true;
    }

    /// Notes that a key was pressed while the keys `held` were down.
    pub(super) fn key_pressed(&mut self, key: Key, held: &[Key]) {
        for modifier in held.iter().filter(|key| is_modifier(**key)) {
            self.key_mut(*modifier).combined = true;
        }
        self.key_mut(key).changed = true;
    }

    /// Notes that a key was released.
    pub(super) fn key_released(&mut self, key: Key) {
        self.key_mut(key).changed = true;
    }

    /// Drops changes that the host has not seen, for example when the window loses the focus.
    pub(super) fn forget_changes(&mut self) {
        let keys = self.keys.iter_mut().map(|(_, sample)| sample);
        for sample in self.buttons.iter_mut().chain(keys) {
            sample.changed = false;
            sample.combined = false;
        }
    }

    /// Whether the last snapshot had a mouse button down.
    pub(super) fn button_sent(&self) -> bool {
        self.buttons.iter().any(|sample| sample.sent)
    }

    /// Returns the buttons for the next snapshot.
    pub(super) fn next_buttons(&mut self, held: Buttons) -> Buttons {
        let mut next = held;
        for (sample, state) in self.buttons.iter_mut().zip(&mut next) {
            *state = sample.next(*state);
        }
        next
    }

    /// Returns the keys for the next snapshot.
    pub(super) fn next_keys(&mut self, held: &[Key]) -> Vec<Key> {
        for key in held {
            self.key_mut(*key);
        }
        self.keys
            .retain_mut(|(key, sample)| sample.next(held.contains(key)) || held.contains(key));
        self.keys
            .iter()
            .filter(|(_, sample)| sample.sent)
            .map(|(key, _)| *key)
            .collect()
    }

    fn key_mut(&mut self, key: Key) -> &mut Sample {
        let index = self
            .keys
            .iter()
            .position(|(known, _)| *known == key)
            .unwrap_or_else(|| {
                self.keys.push((key, Sample::default()));
                self.keys.len() - 1
            });
        &mut self.keys[index].1
    }
}

const fn is_modifier(key: Key) -> bool {
    matches!(
        key,
        Key::LeftControl
            | Key::RightControl
            | Key::LeftShift
            | Key::RightShift
            | Key::LeftAlt
            | Key::RightAlt
            | Key::LeftWindows
            | Key::RightWindows
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    const NONE: Buttons = [false; 5];
    const LEFT: Buttons = [true, false, false, false, false];

    #[test]
    fn held_input_passes_unchanged() {
        let mut samples = HostSamples::default();
        samples.button_changed(MouseButtonSlot::Left);
        samples.key_pressed(Key::W, &[]);
        for _ in 0..3 {
            assert_eq!(samples.next_buttons(LEFT), LEFT);
            assert_eq!(samples.next_keys(&[Key::W]), [Key::W]);
        }
        samples.button_changed(MouseButtonSlot::Left);
        samples.key_released(Key::W);
        for _ in 0..2 {
            assert_eq!(samples.next_buttons(NONE), NONE);
            assert!(samples.next_keys(&[]).is_empty());
        }
    }

    #[test]
    fn short_press_is_seen_for_one_snapshot() {
        let mut samples = HostSamples::default();
        samples.button_changed(MouseButtonSlot::Left);
        samples.button_changed(MouseButtonSlot::Left);
        samples.key_pressed(Key::Delete, &[]);
        samples.key_released(Key::Delete);
        assert_eq!(samples.next_buttons(NONE), LEFT);
        assert_eq!(samples.next_keys(&[]), [Key::Delete]);
        assert_eq!(samples.next_buttons(NONE), NONE);
        assert!(samples.next_keys(&[]).is_empty());
    }

    #[test]
    fn quick_second_click_stays_separate() {
        let mut samples = HostSamples::default();
        samples.button_changed(MouseButtonSlot::Left);
        assert_eq!(samples.next_buttons(LEFT), LEFT);
        // Released and pressed again before the next snapshot, then released.
        samples.button_changed(MouseButtonSlot::Left);
        samples.button_changed(MouseButtonSlot::Left);
        assert_eq!(samples.next_buttons(LEFT), NONE);
        samples.button_changed(MouseButtonSlot::Left);
        assert_eq!(samples.next_buttons(NONE), LEFT);
        assert_eq!(samples.next_buttons(NONE), NONE);
    }

    #[test]
    fn key_combinations_arrive_together() {
        let mut samples = HostSamples::default();
        samples.key_pressed(Key::LeftControl, &[]);
        assert_eq!(samples.next_keys(&[Key::LeftControl]), [Key::LeftControl]);
        // The rest of Ctrl+C happens before the next snapshot.
        samples.key_pressed(Key::C, &[Key::LeftControl]);
        samples.key_released(Key::C);
        samples.key_released(Key::LeftControl);
        assert_eq!(samples.next_keys(&[]), [Key::LeftControl, Key::C]);
        assert!(samples.next_keys(&[]).is_empty());
    }

    #[test]
    fn modifier_released_before_a_key_does_not_change_it() {
        let mut samples = HostSamples::default();
        samples.key_pressed(Key::LeftShift, &[]);
        assert_eq!(samples.next_keys(&[Key::LeftShift]), [Key::LeftShift]);
        samples.key_released(Key::LeftShift);
        samples.key_pressed(Key::A, &[]);
        assert_eq!(samples.next_keys(&[Key::A]), [Key::A]);
    }

    #[test]
    fn forgotten_changes_are_not_sent_late() {
        let mut samples = HostSamples::default();
        samples.button_changed(MouseButtonSlot::Left);
        samples.key_pressed(Key::W, &[]);
        samples.forget_changes();
        assert_eq!(samples.next_buttons(NONE), NONE);
        assert!(samples.next_keys(&[]).is_empty());
    }
}
