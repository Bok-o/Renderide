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
    PointerSource, TabletToolButton, WindowEvent,
};
use winit::event_loop::{ActiveEventLoop, AsyncRequestSerial, DndAction};
use winit::window::Window;

use self::event_transition::{
    HeldKeyTransition, KeyboardEventTransition, keyboard_event_transition, mouse_button_transition,
    scroll_deltas,
};
use super::accumulator::WindowInputAccumulator;

pub(in crate::frontend::input) use self::event_transition::MouseButtonSlot;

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
    #[cfg(target_os = "linux")]
    {
        use winit::platform::x11::ActiveEventLoopExtX11;
        if event_loop.is_x11() && acc.coalesce_x11(event, window.scale_factor()) {
            return;
        }
    }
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
        WindowEvent::PointerMoved { .. }
        | WindowEvent::PointerEntered { .. }
        | WindowEvent::PointerLeft { .. }
        | WindowEvent::PointerButton { .. } => {
            profiling::scope!("frontend::window_event", "pointer");
            apply_pointer(acc, window.scale_factor(), event, cfg!(target_os = "linux"));
        }
        WindowEvent::Focused(focused) => {
            profiling::scope!("frontend::window_event", "focus");
            acc.set_window_focused(*focused);
        }
        WindowEvent::ModifiersChanged(modifiers) => {
            profiling::scope!("frontend::window_event", "modifiers");
            acc.set_keyboard_modifiers(modifiers.state());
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
            let transition = keyboard_event_transition(event, acc.keyboard_modifiers());
            apply_keyboard_transition(acc, transition, *is_synthetic);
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

// XI2 filters emulated clicks and Wayland delivers separate sources.
// Preserve Win32 mouse promotion and AppKit's existing mouse-only path.
fn apply_pointer(acc: &mut WindowInputAccumulator, scale: f64, event: &WindowEvent, native: bool) {
    let handled = match event {
        WindowEvent::PointerMoved { .. } => apply_mouse_pointer_move(acc, scale, event),
        WindowEvent::PointerEntered { .. } => apply_mouse_pointer_enter(acc, scale, event),
        WindowEvent::PointerLeft { .. } => apply_mouse_pointer_left(acc, scale, event),
        WindowEvent::PointerButton {
            state,
            button: ButtonSource::Mouse(button),
            ..
        } => {
            apply_mouse_button(acc, scale, event, *state, *button);
            true
        }
        _ => false,
    };
    if native && !handled {
        apply_native_pointer(acc, scale, event);
    }
}

fn apply_native_pointer(acc: &mut WindowInputAccumulator, scale: f64, event: &WindowEvent) {
    match event {
        WindowEvent::PointerButton {
            button: ButtonSource::Touch { finger_id, force },
            state,
            position,
            ..
        } => acc
            .contacts
            .update(*finger_id, Some(*state), Some(*position), scale, *force),
        WindowEvent::PointerMoved {
            source: PointerSource::Touch { finger_id, force },
            position,
            ..
        } => acc
            .contacts
            .update(*finger_id, None, Some(*position), scale, *force),
        WindowEvent::PointerLeft {
            kind: PointerKind::Touch(id),
            position,
            ..
        } => acc
            .contacts
            .update(*id, Some(ElementState::Released), *position, scale, None),
        WindowEvent::PointerMoved {
            source: PointerSource::TabletTool { .. },
            position,
            ..
        }
        | WindowEvent::PointerEntered {
            kind: PointerKind::TabletTool(_),
            position,
            ..
        } => {
            acc.set_cursor_from_physical(*position, scale);
            acc.pen_hover = true;
        }
        WindowEvent::PointerButton {
            button:
                ButtonSource::TabletTool {
                    button: TabletToolButton::Contact,
                    ..
                },
            state,
            position,
            ..
        } => {
            acc.set_cursor_from_physical(*position, scale);
            acc.pen_hover = true;
            acc.set_pen_contact(state.is_pressed());
            static FIRST: std::sync::Once = std::sync::Once::new();
            FIRST.call_once(|| {
                logger::info!(
                    "Input source=tablet contact={} synthetic_left={}",
                    acc.pen_contact,
                    acc.pen_contact
                );
            });
        }
        WindowEvent::PointerLeft {
            kind: PointerKind::TabletTool(_),
            ..
        } => {
            acc.pen_hover = false;
            acc.set_pen_contact(false);
        }
        _ => {}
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

impl WindowInputAccumulator {
    pub(super) fn flush_x11_motion(&mut self) {
        if let Some((position, scale)) = self.pending_x11.take() {
            self.pointer_moved(position, scale);
            self.mouse_active = true;
        }
    }

    // XI2 synthesizes a device-less move immediately before primary touch.
    #[cfg(any(target_os = "linux", test))]
    fn coalesce_x11(&mut self, event: &WindowEvent, scale: f64) -> bool {
        let touch = match event {
            WindowEvent::PointerEntered {
                kind: PointerKind::Touch(_),
                primary: true,
                position,
                ..
            }
            | WindowEvent::PointerMoved {
                source: PointerSource::Touch { .. },
                primary: true,
                position,
                ..
            }
            | WindowEvent::PointerButton {
                button: ButtonSource::Touch { .. },
                primary: true,
                position,
                ..
            } => Some(*position),
            _ => None,
        };
        if self.pending_x11.is_some_and(|(p, _)| Some(p) == touch) {
            self.pending_x11 = None;
            static FIRST: std::sync::Once = std::sync::Once::new();
            FIRST.call_once(|| logger::info!("X11 coalesced synthetic touch mouse motion"));
        } else {
            self.flush_x11_motion();
        }
        if let WindowEvent::PointerMoved {
            source: PointerSource::Mouse,
            primary: true,
            device_id: None,
            position,
        } = event
        {
            self.pending_x11 = Some((*position, scale));
            return true;
        }
        false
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
    acc.set_button(transition.slot, transition.pressed);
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
        Some(HeldKeyTransition::Press(key)) => {
            if acc.press_key(key) && synthetic {
                static INFO: std::sync::Once = std::sync::Once::new();
                INFO.call_once(|| logger::info!("Restored held key from synthetic focus event"));
            }
        }
        Some(HeldKeyTransition::Release(key)) => acc.release_key(key),
        None => {}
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
#[path = "../../../../../vendor/winit-x11/src/raw_motion.rs"]
mod raw_motion;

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

    fn native_button(acc: &mut WindowInputAccumulator, state: ElementState, source: ButtonSource) {
        let mut event = pointer_button(state, MouseButton::Left);
        if let WindowEvent::PointerButton {
            button, primary, ..
        } = &mut event
        {
            *primary = !matches!(&source, ButtonSource::Touch { finger_id, .. } if *finger_id == FingerId::from_raw(2));
            *button = source;
        }
        super::apply_pointer(acc, 2.0, &event, true);
    }

    #[test]
    fn multitouch_cancel_reuse_and_focus_loss_survive_unsent_snapshot() {
        use crate::frontend::input::UnsentInput;
        use winit::event::{ElementState::*, Force};
        let mut acc = WindowInputAccumulator::default();
        acc.set_window_focused(true);
        let finger_id = FingerId::from_raw(1);
        let touch = |id| ButtonSource::Touch {
            finger_id: FingerId::from_raw(id),
            force: None,
        };
        native_button(&mut acc, Pressed, touch(1));
        native_button(&mut acc, Pressed, touch(2));
        let first = acc.take_input_state();
        assert_eq!(first.touches.len(), 2);
        assert!(!first.mouse.unwrap().left_button_state);
        let id = first.touches[0].touch_id;
        assert_ne!(id, first.touches[1].touch_id);
        let motion = pointer_moved(PointerSource::Touch {
            finger_id,
            force: Some(Force::Normalized(0.25)),
        });
        super::apply_pointer(&mut acc, 2., &motion, true);
        let moved = acc.take_input_state();
        let t = &moved.touches[0];
        assert_eq!(t.touch_id, id);
        assert_eq!(t.position, Vec2::new(10., 5.));
        assert_eq!(t.pressure, 0.25);
        assert!(t.is_pressing);
        round_trip_touch(t.clone());
        let cancel = WindowEvent::PointerLeft {
            device_id: None,
            primary: true,
            position: None,
            kind: PointerKind::Touch(finger_id),
        };
        super::apply_pointer(&mut acc, 2., &cancel, true);
        let unsent = UnsentInput::capture(&acc.take_input_state());
        native_button(&mut acc, Pressed, touch(1));
        native_button(&mut acc, Released, touch(2));
        acc.requeue_unsent(unsent);
        let retry = acc.take_input_state().touches;
        assert_eq!(retry.len(), 3);
        assert_eq!(retry[0].touch_id, id);
        assert_eq!(retry[1].touch_id, first.touches[1].touch_id);
        assert!(
            retry[..2]
                .iter()
                .all(|t| !t.is_pressing && t.pressure == 0.)
        );
        assert!(retry[2].is_pressing);
        assert_ne!(retry[2].touch_id, id);
        acc.set_window_focused(false);
        super::apply_pointer(&mut acc, 2., &motion, true);
        let lost = acc.take_input_state().touches;
        assert_eq!(lost.len(), 1);
        assert_eq!(lost[0].touch_id, retry[2].touch_id);
        assert!(!lost[0].is_pressing);
        assert!(acc.take_input_state().touches.is_empty());
    }

    #[test]
    fn x11_touch_motion_preserves_unmatched_mouse() {
        let mut acc = WindowInputAccumulator::default();
        acc.set_window_focused(true);
        let mut mouse = pointer_moved(PointerSource::Mouse);
        if let WindowEvent::PointerMoved { device_id, .. } = &mut mouse {
            *device_id = None;
        }
        let touch = pointer_moved(PointerSource::Touch {
            finger_id: FingerId::from_raw(1),
            force: None,
        });
        assert!(acc.coalesce_x11(&mouse, 1.));
        assert!(!acc.coalesce_x11(&touch, 1.));
        assert!(!acc.take_input_state().mouse.unwrap().is_active);
        assert!(acc.coalesce_x11(&mouse, 1.));
        assert!(acc.take_input_state().mouse.unwrap().is_active);
        assert_eq!(acc.window_position, Vec2::new(20., 10.));
    }

    #[test]
    fn short_taps_survive_stalls_in_order() {
        use crate::frontend::input::UnsentInput;
        let mut acc = WindowInputAccumulator::default();
        for _ in 0..100 {
            for state in [ElementState::Pressed, ElementState::Released] {
                native_button(
                    &mut acc,
                    state,
                    ButtonSource::Touch {
                        finger_id: FingerId::from_raw(1),
                        force: None,
                    },
                );
            }
            let frame = acc.take_input_state();
            acc.requeue_unsent(UnsentInput::capture(&frame));
        }
        let presses = acc.take_input_state().touches;
        assert_eq!(presses.len(), 64);
        let releases = acc.take_input_state().touches;
        assert_eq!(releases.len(), 64);
        for (p, r) in presses.iter().zip(releases) {
            assert!(p.is_pressing && !r.is_pressing && p.touch_id == r.touch_id);
        }
        assert!(acc.take_input_state().touches.is_empty());
    }

    fn round_trip_touch(mut touch: crate::shared::TouchState) {
        use crate::shared::packing::{
            default_entity_pool::DefaultEntityPool, memory_packable::MemoryPackable,
            memory_packer::MemoryPacker, memory_unpacker::MemoryUnpacker,
        };
        let mut bytes = [0; 64];
        touch.pack(&mut MemoryPacker::new(&mut bytes));
        let mut decoded = crate::shared::TouchState::default();
        decoded
            .unpack(&mut MemoryUnpacker::new(&bytes, &mut DefaultEntityPool))
            .unwrap();
        assert_eq!(decoded.touch_id, touch.touch_id);
        assert_eq!(decoded.position, touch.position);
        assert_eq!(decoded.pressure, touch.pressure);
        assert_eq!(decoded.is_pressing, touch.is_pressing);
    }

    #[test]
    fn pen_hover_contact_and_mouse_are_independent() {
        use winit::event::{ElementState::*, TabletToolButton};
        let mut acc = WindowInputAccumulator::default();
        acc.set_window_focused(true);
        let kind = TabletToolKind::Pen;
        let hover = pointer_moved(PointerSource::TabletTool {
            kind,
            data: Default::default(),
        });
        super::apply_pointer(&mut acc, 2., &hover, true);
        let mouse = acc.take_input_state().mouse.unwrap();
        assert!(mouse.is_active && !mouse.left_button_state);
        assert_eq!(mouse.window_position, Vec2::new(10., 5.));
        let pen = || ButtonSource::TabletTool {
            kind,
            data: Default::default(),
            button: TabletToolButton::Contact,
        };
        let left = ButtonSource::Mouse(MouseButton::Left);
        native_button(&mut acc, Pressed, pen());
        assert!(acc.take_input_state().mouse.unwrap().left_button_state);
        native_button(&mut acc, Pressed, left.clone());
        native_button(&mut acc, Released, pen());
        assert!(acc.left_pressed());
        native_button(&mut acc, Pressed, pen());
        native_button(&mut acc, Released, left);
        assert!(acc.left_pressed());
        let leave = WindowEvent::PointerLeft {
            device_id: None,
            primary: true,
            position: None,
            kind: PointerKind::TabletTool(kind),
        };
        super::apply_pointer(&mut acc, 2., &leave, true);
        assert!(!acc.left_pressed());
        native_button(&mut acc, Pressed, pen());
        acc.set_window_focused(false);
        assert!(!acc.left_pressed());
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
    fn mouse_handler_leaves_native_sources_to_their_own_handler() {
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
        // The host only takes the release from an active mouse.
        let mouse = acc.take_input_state().mouse.unwrap();
        assert!(mouse.is_active && !mouse.left_button_state);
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
    fn short_clicks_and_key_taps_reach_the_host() {
        use super::{HeldKeyTransition, KeyboardEventTransition, apply_keyboard_transition};
        use crate::frontend::input::UnsentInput;
        use crate::shared::Key;
        let mut acc = WindowInputAccumulator::default();
        let button = MouseButton::Right;
        for state in [ElementState::Pressed, ElementState::Released] {
            apply_mouse_button(&mut acc, 1., &pointer_button(state, button), state, button);
        }
        for held_key in [
            HeldKeyTransition::Press(Key::Delete),
            HeldKeyTransition::Release(Key::Delete),
        ] {
            let transition = KeyboardEventTransition {
                held_key: Some(held_key),
                text: None,
            };
            apply_keyboard_transition(&mut acc, transition, false);
        }
        // The first frame start is not sent, so the next one repeats the press.
        for _ in 0..2 {
            let input = acc.take_input_state();
            acc.requeue_unsent(UnsentInput::capture(&input));
            let mouse = input.mouse.unwrap();
            assert!(mouse.is_active && mouse.right_button_state);
            assert_eq!(input.keyboard.unwrap().held_keys, [Key::Delete]);
        }
        acc.take_input_state();
        let input = acc.take_input_state();
        let mouse = input.mouse.unwrap();
        assert!(mouse.is_active && !mouse.right_button_state);
        assert!(input.keyboard.unwrap().held_keys.is_empty());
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
    fn confined_x11_motion_counts_once() {
        use super::raw_motion::{RawMotion, RawMotionFilter};
        let motion = |time, x| RawMotion {
            time,
            source: 4,
            motion: (x, 0.),
            scroll: (0., 0.),
        };
        let mut filter = RawMotionFilter::default();
        // The server repeats every event while the cursor is confined.
        for (time, x) in [(1, 7.), (2, 7.), (2, 7.), (3, -1.)] {
            assert!(filter.accept(motion(time, x), true));
            assert!(!filter.accept(motion(time, x), true));
        }
        // Otherwise equal motion within the same millisecond is real.
        for _ in 0..2 {
            assert!(filter.accept(motion(4, 1.), false));
        }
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
