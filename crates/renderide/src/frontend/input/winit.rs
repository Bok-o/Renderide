//! Adapts winit window events into [`WindowInputAccumulator`](super::WindowInputAccumulator).
//!
//! Submodules:
//! - [`event_transition`] -- pure mapping from winit events to host-shaped transitions.
//! - [`key_map`] -- platform-key to host [`crate::shared::Key`] table consumed by `event_transition`.

mod event_transition;
mod key_map;

use std::path::{Path, PathBuf};

use winit::data_transfer::TypeHint;
use winit::dpi::{LogicalSize, PhysicalPosition};
use winit::event::{
    ButtonSource, DeviceEvent, ElementState, Ime, MouseButton, MouseScrollDelta, PointerKind,
    PointerSource, WindowEvent,
};
use winit::event_loop::{ActiveEventLoop, AsyncRequestSerial, DndAction};
use winit::window::Window;

use self::event_transition::{
    HeldKeyTransition, KeyboardEventTransition, MouseButtonSlot, keyboard_event_transition,
    mouse_button_transition, scroll_deltas,
};
use super::accumulator::WindowInputAccumulator;

/// Applies a [`WindowEvent`] from winit to the accumulator.
///
/// [`WindowEvent::SurfaceResized`], [`WindowEvent::ScaleFactorChanged`], and pointer move use the same
/// **logical** pixel space as [`WindowInputAccumulator::window_position`].
pub fn apply_window_event(
    acc: &mut WindowInputAccumulator,
    event_loop: &dyn ActiveEventLoop,
    window: &dyn Window,
    event: &WindowEvent,
) {
    match event {
        WindowEvent::SurfaceResized(size) => {
            profiling::scope!("frontend::window_event", "resize");
            let logical: LogicalSize<f64> = size.to_logical(window.scale_factor());
            acc.window_resolution = (logical.width.round() as u32, logical.height.round() as u32);
        }
        WindowEvent::ScaleFactorChanged { .. } => {
            profiling::scope!("frontend::window_event", "scale_factor");
            acc.sync_window_resolution_logical(window);
        }
        WindowEvent::PointerMoved { .. } => {
            profiling::scope!("frontend::window_event", "cursor_moved");
            let _ = apply_mouse_pointer_move(acc, window.scale_factor(), event);
        }
        WindowEvent::PointerEntered { .. } => {
            profiling::scope!("frontend::window_event", "cursor_entered");
            let _ = apply_mouse_pointer_enter(acc, window.scale_factor(), event);
        }
        WindowEvent::PointerLeft { .. } => {
            profiling::scope!("frontend::window_event", "cursor_left");
            let _ = apply_mouse_pointer_left(acc, window.scale_factor(), event);
        }
        WindowEvent::Focused(focused) => {
            profiling::scope!("frontend::window_event", "focus");
            acc.set_window_focused(*focused);
        }
        WindowEvent::ModifiersChanged(modifiers) => {
            profiling::scope!("frontend::window_event", "modifiers");
            acc.set_keyboard_modifiers(modifiers.state());
        }
        WindowEvent::PointerButton {
            state,
            button: ButtonSource::Mouse(mouse_button),
            ..
        } => {
            profiling::scope!("frontend::window_event", "mouse_button");
            apply_mouse_button(acc, window.scale_factor(), event, *state, *mouse_button);
        }
        WindowEvent::MouseWheel { delta, source, .. } => {
            profiling::scope!("frontend::window_event", "scroll");
            static FIRST: std::sync::Once = std::sync::Once::new();
            FIRST.call_once(|| logger::info!("Scroll source={source:?} delta={delta:?}"));
            apply_mouse_wheel(acc, delta, window.scale_factor());
        }
        WindowEvent::KeyboardInput {
            event,
            is_synthetic,
            ..
        } => {
            profiling::scope!("frontend::window_event", "key");
            // X11 and Win32 replay held keys on focus changes. Wayland beta.5
            // ignores wl_keyboard.enter keys, so those need a fresh press.
            apply_keyboard_transition(acc, keyboard_event_transition(event), *is_synthetic);
        }
        WindowEvent::Ime(Ime::Preedit(text, _)) => {
            acc.preedit = (!text.is_empty()).then(|| text.clone());
        }
        WindowEvent::Ime(Ime::Disabled) => acc.preedit = None,
        WindowEvent::Ime(Ime::Commit(s)) => {
            profiling::scope!("frontend::window_event", "ime");
            acc.push_ime_commit(s.as_str());
        }
        _ => apply_file_drag(acc, event_loop, window, event),
    }
}

fn apply_file_drag(
    acc: &mut WindowInputAccumulator,
    event_loop: &dyn ActiveEventLoop,
    window: &dyn Window,
    event: &WindowEvent,
) {
    match event {
        WindowEvent::DragEntered { id, position } => {
            // winit rejects offers by default. Never ask the source to move/delete files.
            if event_loop
                .data_transfer(*id)
                .is_ok_and(|data| data.has_type(&TypeHint::UriList))
            {
                if let Err(error) = event_loop.set_valid_dnd_actions(*id, &[DndAction::Copy]) {
                    static FAILED: std::sync::Once = std::sync::Once::new();
                    FAILED.call_once(|| logger::warn!("Cannot accept file drag: {error}"));
                    return;
                }
                acc.drags.insert(*id, FileDrag::Hover(*position));
                static FIRST: std::sync::Once = std::sync::Once::new();
                FIRST.call_once(|| logger::info!("File drag offered, requested copy"));
            }
        }
        WindowEvent::DragPosition { id, position, .. } => {
            if let Some(FileDrag::Hover(point)) = acc.drags.get_mut(id) {
                *point = Some(*position);
            }
        }
        WindowEvent::DragLeft { id } => {
            acc.drags.remove(id);
        }
        WindowEvent::DragDropped { id, .. } => {
            let Some(FileDrag::Hover(position)) = acc.drags.remove(id) else {
                return;
            };
            match event_loop.fetch_data_transfer(*id, &TypeHint::UriList) {
                Ok(serial) => {
                    if let Some(point) = position {
                        acc.set_cursor_from_physical(point, window.scale_factor());
                    }
                    acc.drags
                        .insert(*id, FileDrag::Fetching(serial, acc.last_cursor_pixel));
                }
                Err(error) => {
                    static FAILED: std::sync::Once = std::sync::Once::new();
                    FAILED.call_once(|| logger::warn!("Cannot request file drop: {error}"));
                }
            }
        }
        WindowEvent::DataTransferReceived { id, serial, value } => {
            let Some(&FileDrag::Fetching(expected, position)) = acc.drags.get(id) else {
                return;
            };
            if *serial != expected {
                return;
            }
            acc.drags.remove(id);
            let paths: Vec<_> = value
                .try_as_uris()
                .unwrap_or_default()
                .iter()
                .filter_map(|uri| file_path(uri))
                .collect();
            if paths.is_empty() {
                static FAILED: std::sync::Once = std::sync::Once::new();
                FAILED.call_once(|| logger::warn!("File drop contained no readable file URIs"));
                return;
            }
            static FIRST: std::sync::Once = std::sync::Once::new();
            FIRST.call_once(|| logger::info!("Files dropped on window: {} path(s)", paths.len()));
            apply_drag_dropped_paths(acc, &paths, position);
        }
        _ => {}
    }
}

fn apply_mouse_pointer_move(
    acc: &mut WindowInputAccumulator,
    scale_factor: f64,
    event: &WindowEvent,
) -> bool {
    let WindowEvent::PointerMoved {
        position, source, ..
    } = event
    else {
        return false;
    };
    if !matches!(source, PointerSource::Mouse) {
        return false;
    }
    acc.pointer_moved(*position, scale_factor);
    acc.mouse_active = true;
    true
}

fn apply_mouse_pointer_enter(
    acc: &mut WindowInputAccumulator,
    scale_factor: f64,
    event: &WindowEvent,
) -> bool {
    match event {
        WindowEvent::PointerEntered {
            position,
            kind: PointerKind::Mouse,
            ..
        } => {
            acc.pointer_inside = true;
            acc.set_cursor_from_physical(*position, scale_factor);
            acc.mouse_active = true;
            true
        }
        _ => false,
    }
}

fn apply_mouse_pointer_left(
    acc: &mut WindowInputAccumulator,
    scale_factor: f64,
    event: &WindowEvent,
) -> bool {
    match event {
        WindowEvent::PointerLeft {
            position,
            kind: PointerKind::Mouse,
            ..
        } => {
            if let Some(position) = position {
                acc.set_cursor_from_physical(*position, scale_factor);
            }
            // Native drag capture can outlive the pointer crossing the edge.
            acc.pointer_inside = false;
            acc.mouse_active = false;
            if acc.dragging() {
                static DRAG: std::sync::Once = std::sync::Once::new();
                DRAG.call_once(|| {
                    logger::info!("Pointer left during drag, retaining held buttons");
                });
            }
            true
        }
        _ => false,
    }
}

pub(super) enum FileDrag {
    Hover(Option<PhysicalPosition<f64>>),
    Fetching(AsyncRequestSerial, glam::IVec2),
}

fn file_path(uri: &str) -> Option<PathBuf> {
    let url = url::Url::parse(uri).ok()?;
    (url.scheme() == "file")
        .then(|| url.to_file_path().ok())
        .flatten()
}

fn apply_drag_dropped_paths(
    acc: &mut WindowInputAccumulator,
    paths: &[PathBuf],
    point: glam::IVec2,
) {
    // A delayed transfer must not move the pointer back to the drop site.
    acc.queue_drop(
        paths
            .iter()
            .map(|p| Some(path_to_string_lossy(p)))
            .collect(),
        point,
    );
}

/// Updates per-button held flags for a [`WindowEvent::PointerButton`].
fn apply_mouse_button(
    acc: &mut WindowInputAccumulator,
    scale_factor: f64,
    event: &WindowEvent,
    state: ElementState,
    button: MouseButton,
) {
    if !acc.window_focused && state == ElementState::Pressed {
        static INFO: std::sync::Once = std::sync::Once::new();
        INFO.call_once(|| logger::info!("Pointer press received before keyboard focus"));
    }
    if let WindowEvent::PointerButton { position, .. } = event {
        acc.set_cursor_from_physical(*position, scale_factor);
        acc.mouse_active = true;
    }
    let Some(transition) = mouse_button_transition(state, button) else {
        return;
    };
    match transition.slot {
        MouseButtonSlot::Left => acc.left_held = transition.pressed,
        MouseButtonSlot::Right => acc.right_held = transition.pressed,
        MouseButtonSlot::Middle => acc.middle_held = transition.pressed,
        MouseButtonSlot::Button4 => acc.button4_held = transition.pressed,
        MouseButtonSlot::Button5 => acc.button5_held = transition.pressed,
    }
}

/// Accumulates scroll delta for a [`WindowEvent::MouseWheel`] in host and HUD units.
fn apply_mouse_wheel(acc: &mut WindowInputAccumulator, delta: &MouseScrollDelta, scale: f64) {
    if matches!(delta, MouseScrollDelta::PixelDelta(_)) {
        static INFO: std::sync::Once = std::sync::Once::new();
        INFO.call_once(|| {
            logger::info!("Pixel scroll normalized to logical units at scale {scale}");
        });
    }
    let (host, hud) = scroll_deltas(delta, scale);
    acc.push_scroll_delta(host, hud);
}

fn apply_keyboard_transition(
    acc: &mut WindowInputAccumulator,
    transition: KeyboardEventTransition,
    synthetic: bool,
) {
    match transition.held_key {
        Some(HeldKeyTransition::Press(key)) if !acc.held_keys.contains(&key) => {
            acc.held_keys.push(key);
            if synthetic {
                static INFO: std::sync::Once = std::sync::Once::new();
                INFO.call_once(|| logger::info!("Restored held key from synthetic focus event"));
            }
        }
        Some(HeldKeyTransition::Release(key)) => {
            acc.held_keys.retain(|held| *held != key);
        }
        Some(HeldKeyTransition::Press(_)) | None => {}
    }
    if !synthetic && let Some(text) = transition.text {
        acc.push_key_text(text.as_str());
    }
}

fn path_to_string_lossy(path: &Path) -> String {
    path.to_string_lossy().into_owned()
}

/// Applies relative pointer motion when the cursor is captured (locked / confined).
pub fn apply_device_event(acc: &mut WindowInputAccumulator, event: &DeviceEvent) {
    if acc.window_focused
        && (!acc.absolute_fallback || acc.awaiting_relative)
        && let DeviceEvent::PointerMotion { delta } = event
    {
        profiling::scope!("frontend::device_event", "mouse_motion");
        if *delta != (0., 0.) {
            acc.relative_seen = true;
            if acc.absolute_fallback {
                // Absolute and relative events may describe the same motion.
                acc.fallback_delta = glam::Vec2::ZERO;
                acc.absolute_fallback = false;
                static RELATIVE: std::sync::Once = std::sync::Once::new();
                RELATIVE.call_once(|| logger::info!("Wayland relative pointer motion confirmed"));
            }
        }
        acc.mouse_delta.x += delta.0 as f32;
        acc.mouse_delta.y -= delta.1 as f32;
    }
}

#[cfg(test)]
mod tests {
    use std::path::PathBuf;

    use glam::{IVec2, Vec2};
    use winit::dpi::PhysicalPosition;
    use winit::event::{
        ButtonSource, DeviceId, ElementState, FingerId, MouseButton, PointerKind, PointerSource,
        TabletToolData, TabletToolKind, WindowEvent,
    };

    use super::{
        apply_drag_dropped_paths, apply_mouse_button, apply_mouse_pointer_enter,
        apply_mouse_pointer_left, apply_mouse_pointer_move,
    };
    use crate::frontend::input::WindowInputAccumulator;

    fn pointer_moved(source: PointerSource) -> WindowEvent {
        WindowEvent::PointerMoved {
            device_id: Some(DeviceId::from_raw(7)),
            position: PhysicalPosition::new(20.0, 10.0),
            primary: true,
            source,
        }
    }

    fn pointer_entered() -> WindowEvent {
        WindowEvent::PointerEntered {
            device_id: Some(DeviceId::from_raw(7)),
            position: PhysicalPosition::new(24.0, 12.0),
            primary: true,
            kind: PointerKind::Mouse,
        }
    }

    fn pointer_left(position: Option<PhysicalPosition<f64>>) -> WindowEvent {
        WindowEvent::PointerLeft {
            device_id: Some(DeviceId::from_raw(7)),
            position,
            primary: true,
            kind: PointerKind::Mouse,
        }
    }

    fn pointer_button(state: ElementState, button: MouseButton) -> WindowEvent {
        WindowEvent::PointerButton {
            device_id: Some(DeviceId::from_raw(7)),
            state,
            position: PhysicalPosition::new(28.0, 14.0),
            primary: true,
            is_macos_activation_click: false,
            button: ButtonSource::Mouse(button),
        }
    }

    #[test]
    fn mouse_pointer_move_updates_cursor_position_and_activates_mouse() {
        let mut acc = WindowInputAccumulator::default();
        let event = pointer_moved(PointerSource::Mouse);

        assert!(apply_mouse_pointer_move(&mut acc, 2.0, &event));
        assert_eq!(acc.window_position, Vec2::new(10.0, 5.0));
        assert!(acc.mouse_active);
    }

    #[test]
    fn non_mouse_pointer_move_does_not_update_cursor_position_or_activate_mouse() {
        for source in [
            PointerSource::Touch {
                finger_id: FingerId::from_raw(1),
                force: None,
            },
            PointerSource::TabletTool {
                kind: TabletToolKind::Pen,
                data: TabletToolData::default(),
            },
        ] {
            let mut acc = WindowInputAccumulator::default();
            acc.window_position = Vec2::new(3.0, 4.0);
            let event = pointer_moved(source);

            assert!(!apply_mouse_pointer_move(&mut acc, 2.0, &event));
            assert_eq!(acc.window_position, Vec2::new(3.0, 4.0));
            assert!(!acc.mouse_active);
        }
    }

    #[test]
    fn mouse_pointer_enter_updates_cursor_position_and_activates_mouse() {
        let mut acc = WindowInputAccumulator::default();
        let event = pointer_entered();

        assert!(apply_mouse_pointer_enter(&mut acc, 2.0, &event));
        assert_eq!(acc.window_position, Vec2::new(12.0, 6.0));
        assert!(acc.mouse_active);
    }

    #[test]
    fn mouse_button_updates_cursor_position_activates_mouse_and_sets_button_state() {
        let mut acc = WindowInputAccumulator::default();
        let event = pointer_button(ElementState::Pressed, MouseButton::Left);

        apply_mouse_button(
            &mut acc,
            2.0,
            &event,
            ElementState::Pressed,
            MouseButton::Left,
        );

        assert_eq!(acc.window_position, Vec2::new(14.0, 7.0));
        assert!(acc.mouse_active);
        assert!(acc.left_held);
    }

    #[test]
    fn activation_press_and_wheel_survive_delayed_focus() {
        let mut acc = WindowInputAccumulator::default();
        let button = MouseButton::Left;
        let press = ElementState::Pressed;
        apply_mouse_button(&mut acc, 1., &pointer_button(press, button), press, button);
        super::apply_mouse_wheel(&mut acc, &super::MouseScrollDelta::LineDelta(0., 1.), 2.);
        let mouse = acc.take_input_state().mouse.unwrap();
        assert!(mouse.is_active && mouse.left_button_state);
        assert_eq!(mouse.scroll_wheel_delta.y, 120.);
        acc.set_window_focused(true);
        assert!(acc.take_input_state().mouse.unwrap().left_button_state);
        acc.set_window_focused(false);
        let release = ElementState::Released;
        apply_mouse_button(
            &mut acc,
            1.,
            &pointer_button(release, button),
            release,
            button,
        );
        let mouse = acc.take_input_state().mouse.unwrap();
        assert!(!mouse.is_active && !mouse.left_button_state);
    }

    #[test]
    fn pointer_leave_preserves_native_and_explicit_drags() {
        for captured in [false, true] {
            let mut acc = WindowInputAccumulator::default();
            acc.cursor_captured = captured;
            acc.left_held = true;
            acc.mouse_delta = Vec2::ONE;
            apply_mouse_pointer_left(&mut acc, 1., &pointer_left(None));
            assert!(acc.left_held);
            assert_eq!(acc.mouse_delta, Vec2::ONE);
            apply_mouse_pointer_move(&mut acc, 1., &pointer_moved(PointerSource::Mouse));
            assert!(acc.left_held);
            apply_mouse_button(
                &mut acc,
                1.,
                &pointer_button(ElementState::Released, MouseButton::Left),
                ElementState::Released,
                MouseButton::Left,
            );
            assert!(!acc.left_held);
        }
    }

    #[test]
    fn mouse_pointer_left_updates_last_position_and_deactivates_mouse() {
        let mut acc = WindowInputAccumulator::default();
        acc.mouse_active = true;
        acc.window_position = Vec2::new(1.0, 2.0);
        let event = pointer_left(Some(PhysicalPosition::new(30.0, 16.0)));

        assert!(apply_mouse_pointer_left(&mut acc, 2.0, &event));
        assert_eq!(acc.window_position, Vec2::new(15.0, 8.0));
        assert!(!acc.mouse_active);
    }

    #[test]
    fn file_drop_decodes_file_uris_only() {
        let uri = if cfg!(windows) {
            "file:///C:/a%20b%23.txt"
        } else {
            "file:///tmp/a%20b%23.txt"
        };
        assert_eq!(
            super::file_path(uri).unwrap().file_name().unwrap(),
            "a b#.txt"
        );
        assert!(super::file_path("https://example.org/a").is_none());
        assert!(super::file_path("relative.txt").is_none());
    }

    #[test]
    fn synthetic_focus_replay_is_idempotent_and_silent() {
        use super::{HeldKeyTransition, KeyboardEventTransition, apply_keyboard_transition};
        use crate::shared::Key;
        let mut acc = WindowInputAccumulator::default();
        for _ in 0..2 {
            apply_keyboard_transition(
                &mut acc,
                KeyboardEventTransition {
                    held_key: Some(HeldKeyTransition::Press(Key::A)),
                    text: Some("a".into()),
                },
                true,
            );
        }
        assert_eq!(acc.held_keys, [Key::A]);
        assert!(
            acc.take_input_state()
                .keyboard
                .unwrap()
                .type_delta
                .is_none()
        );
    }

    #[test]
    fn completed_transfers_keep_their_own_points() {
        let mut acc = WindowInputAccumulator::default();
        for x in [1, 2] {
            apply_drag_dropped_paths(&mut acc, &[x.to_string().into()], IVec2::new(x, 0));
        }
        for x in [1, 2] {
            let drop = acc
                .take_input_state()
                .window
                .unwrap()
                .drag_and_drop_event
                .unwrap();
            assert_eq!(drop.paths, [Some(x.to_string())]);
            assert_eq!(drop.drop_point, IVec2::new(x, 0));
        }
    }

    #[test]
    fn drag_dropped_records_all_paths_and_event_position() {
        let mut acc = WindowInputAccumulator::default();
        let paths = vec![PathBuf::from("first.txt"), PathBuf::from("second.txt")];

        acc.set_cursor_from_physical(PhysicalPosition::new(40., 60.), 2.);
        apply_drag_dropped_paths(&mut acc, &paths, IVec2::new(21, 43));

        let input = acc.take_input_state();
        let drag = input
            .window
            .and_then(|window| window.drag_and_drop_event)
            .expect("drag event");
        assert_eq!(
            drag.paths,
            vec![
                Some("first.txt".to_string()),
                Some("second.txt".to_string())
            ]
        );
        assert_eq!(drag.drop_point, IVec2::new(21, 43));
        assert_eq!(
            input.mouse.expect("mouse state").window_position,
            Vec2::new(20., 30.)
        );
    }
}
