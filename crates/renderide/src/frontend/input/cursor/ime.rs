//! IME enable request construction for the renderer window.

use crate::shared::OutputState;
use glam::Vec2;
use winit::dpi::{LogicalPosition, LogicalSize, PhysicalPosition};
use winit::window::{
    ImeCapabilities, ImeEnableRequest, ImeHint, ImePurpose, ImeRequest, ImeRequestData, Window,
};

/// Enables IME text input with the renderer's default hint and cursor-area capabilities.
pub fn enable_ime_on_window(window: &dyn Window) {
    let Some(request) = default_ime_enable_request() else {
        logger::warn!("IME enable request could not be built from default request data");
        return;
    };
    request_ime(window, ImeRequest::Enable(request));
}

fn request_ime(window: &dyn Window, request: ImeRequest) -> bool {
    if let Err(error) = window.request_ime_update(request) {
        static WARN: std::sync::Once = std::sync::Once::new();
        WARN.call_once(|| logger::warn!("IME request failed: {error:?}"));
        return false;
    }
    true
}

pub(super) fn sync_ime(window: &dyn Window, state: &OutputState, last: &mut Option<Vec2>) {
    if !state.keyboard_input_active {
        *last = None;
        if window.ime_capabilities().is_some() {
            request_ime(window, ImeRequest::Disable);
        }
        return;
    }
    if window.ime_capabilities().is_none() {
        *last = None;
        enable_ime_on_window(window);
    }
    let Some(pos) = state.composition_cursor_position.filter(|p| p.is_finite()) else {
        return;
    };
    if *last == Some(pos)
        || !window
            .ime_capabilities()
            .is_some_and(|caps| caps.cursor_area())
    {
        return;
    }
    // The host works in the pixels it gets for the cursor position.
    let data = ImeRequestData::default().with_cursor_area(
        PhysicalPosition::new(pos.x, pos.y).into(),
        LogicalSize::new(1, 1).into(),
    );
    if request_ime(window, ImeRequest::Update(data)) {
        *last = Some(pos);
        static INFO: std::sync::Once = std::sync::Once::new();
        INFO.call_once(|| logger::info!("IME host caret update accepted"));
    }
}

pub(super) fn default_ime_enable_request() -> Option<ImeEnableRequest> {
    let position = LogicalPosition::new(0, 0);
    let size = LogicalSize::new(1, 1);
    let ime_caps = ImeCapabilities::new()
        .with_hint_and_purpose()
        .with_cursor_area();
    let request_data = ImeRequestData::default()
        .with_hint_and_purpose(ImeHint::NONE, ImePurpose::Normal)
        .with_cursor_area(position.into(), size.into());
    ImeEnableRequest::new(ime_caps, request_data)
}

#[cfg(test)]
mod tests {
    use super::default_ime_enable_request;

    #[test]
    fn default_ime_enable_request_matches_capabilities() {
        let request = default_ime_enable_request().expect("request data matches capabilities");
        assert!(request.capabilities().hint_and_purpose());
        assert!(request.capabilities().cursor_area());
        assert!(!request.capabilities().surrounding_text());
        assert!(request.request_data().hint_and_purpose.is_some());
        assert!(request.request_data().cursor_area.is_some());
        assert!(request.request_data().surrounding_text.is_none());
    }
}
