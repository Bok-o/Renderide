//! Linux window backend preference (`[rendering] window_backend`).

use crate::labeled_enum;

labeled_enum! {
    /// Startup-only window system choice, overridden by `RENDERIDE_WINDOW_BACKEND`.
    pub enum WindowBackendSetting: "window backend (`auto` / `x11` / `wayland`)" {
        default => Auto;

        /// Let winit choose, preferring X11 for OpenGL when DISPLAY is available.
        Auto => { persist: "auto", label: "Auto", },
        /// Use X11 (including XWayland) for file drag-and-drop.
        X11 => { persist: "x11", label: "X11", },
        /// Request native Wayland even for OpenGL.
        Wayland => { persist: "wayland", label: "Wayland", },
    }
}

#[cfg(test)]
mod tests {
    use super::WindowBackendSetting;
    use crate::config::RendererSettings;

    #[test]
    fn window_backend_defaults_to_auto_and_roundtrips() {
        let mut settings: RendererSettings = toml::from_str("[rendering]").unwrap();
        assert_eq!(
            settings.rendering.window_backend,
            WindowBackendSetting::Auto
        );
        for &backend in WindowBackendSetting::ALL {
            settings.rendering.window_backend = backend;
            let saved = toml::to_string(&settings).unwrap();
            let loaded: RendererSettings = toml::from_str(&saved).unwrap();
            assert_eq!(loaded.rendering.window_backend, backend);
        }
    }
}
