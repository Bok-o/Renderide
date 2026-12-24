//! Process bootstrap before choosing the windowed or headless app driver.

mod config;
mod logging;
mod panic;
mod runtime;
pub(crate) mod services;
mod signals;

use std::cell::RefCell;
use std::rc::Rc;

use winit::event_loop::EventLoop;
#[cfg(target_os = "linux")]
use winit::platform::x11::EventLoopBuilderExtX11;

use crate::config::{GraphicsApiSetting, WindowBackendSetting};
use crate::ipc::get_headless_params;
use crate::run_error::RunError;
use crate::{app::exit::ExitState, connection::try_claim_renderer_singleton};

use self::services::AppServices;
use super::driver::AppDriver;
use super::exit::RunExit;
use super::headless::run_headless;

pub(crate) use config::{GpuStartupConfig, effective_renderer_log_level};
pub(crate) use runtime::wait_for_renderer_init_data;
pub(crate) use services::ExternalShutdownCoordinator;

/// Runs the renderer process until the selected app driver exits normally.
pub fn run() -> Result<RunExit, RunError> {
    try_claim_renderer_singleton().map_err(RunError::connection)?;

    let logging = logging::init_logging()?;
    let app_config = config::load_app_config(logging.log_level_cli);
    let headless_params = get_headless_params();
    // Without shaders the window would stay black.
    crate::materials::shader_package::ensure_loaded().map_err(RunError::shaders)?;
    let mut runtime = runtime::build_runtime(&app_config.load, headless_params.is_some())?;
    if runtime.shutdown_requested() {
        logger::info!("Host requested shutdown during IPC initialization");
        return Ok(RunExit::Clean);
    }
    let services = services::install_app_services(app_config.load.settings.watchdog);

    if let Some(headless_params) = headless_params {
        let AppServices {
            external_shutdown,
            watchdog,
            main_heartbeat,
        } = services;
        let result = run_headless(
            &mut runtime,
            headless_params,
            external_shutdown,
            app_config.gpu,
            main_heartbeat.as_ref(),
        );
        drop(main_heartbeat);
        drop(watchdog);
        return result;
    }

    let event_loop = create_window_event_loop(
        app_config.gpu.graphics_api,
        app_config.load.settings.rendering.window_backend,
    )?;
    let display_handle = event_loop.owned_display_handle();

    let exit_state = Rc::new(RefCell::new(ExitState::default()));

    let AppServices {
        external_shutdown,
        watchdog,
        main_heartbeat,
    } = services;
    let app = AppDriver::new(
        runtime,
        app_config.gpu,
        logging.log_level_cli,
        external_shutdown,
        main_heartbeat,
        display_handle,
        exit_state.clone(),
    );

    #[cfg(target_os = "linux")]
    let wayland = {
        use winit::platform::wayland::EventLoopExtWayland;
        event_loop.is_wayland()
    };
    let result = event_loop.run_app(Box::new(app));
    drop(watchdog);
    let exit = exit_state.borrow().run_exit();
    if let Err(error) = result {
        logger::error!("winit run_app failed: {error}");
        // Dispatch failures surface as an errno or 1. Neither proves display loss.
        #[cfg(target_os = "linux")]
        if wayland && matches!(error, winit::error::EventLoopError::ExitFailure(_)) {
            logger::error!(
                "Wayland connection may have been lost. Relaunch Resonite once the compositor is available."
            );
        }
        return Ok(exit.on_event_loop_failure());
    }
    Ok(exit)
}

fn window_backend_setting(
    configured: WindowBackendSetting,
    env: Option<&str>,
) -> (WindowBackendSetting, &'static str) {
    match env.and_then(WindowBackendSetting::parse_persist) {
        Some(setting) => (setting, "env"),
        None => (configured, "config"),
    }
}

#[cfg(any(target_os = "linux", test))]
fn linux_window_backend_preference(
    setting: WindowBackendSetting,
    graphics_api: GraphicsApiSetting,
    display: Option<&str>,
    wayland_display: Option<&str>,
    wayland_socket: Option<&str>,
) -> (WindowBackendSetting, bool) {
    let present = |value: &str| !value.is_empty();
    let x11 = display.is_some_and(present);
    let wayland = wayland_display.is_some_and(present) || wayland_socket.is_some_and(present);
    let unavailable = match setting {
        WindowBackendSetting::Auto => false,
        WindowBackendSetting::X11 => !x11,
        WindowBackendSetting::Wayland => !wayland,
    };
    // Preserve the OpenGL preference only for Auto (including fallback).
    let preference = if setting != WindowBackendSetting::Auto && !unavailable {
        setting
    } else if graphics_api == GraphicsApiSetting::Gl && x11 {
        WindowBackendSetting::X11
    } else {
        WindowBackendSetting::Auto
    };
    (preference, unavailable)
}

#[cfg(any(target_os = "linux", test))]
#[derive(Debug, PartialEq)]
enum AutoFallback {
    None,
    RetryX11,
    ProbeAndRetryX11,
}

#[cfg(any(target_os = "linux", test))]
fn auto_fallback(
    setting: WindowBackendSetting,
    preference: WindowBackendSetting,
    x11: bool,
    named: bool,
    inherited: bool,
) -> AutoFallback {
    // With only DISPLAY, winit already attempts X11 and cannot create it twice.
    if setting != WindowBackendSetting::Auto || preference != WindowBackendSetting::Auto || !x11 {
        AutoFallback::None
    } else if inherited {
        AutoFallback::RetryX11
    } else if named {
        AutoFallback::ProbeAndRetryX11
    } else {
        AutoFallback::None
    }
}

#[cfg(target_os = "linux")]
fn probe_wayland(name: &str) -> std::io::Result<()> {
    use std::path::PathBuf;
    let mut path = PathBuf::from(name);
    if !path.is_absolute() {
        let runtime = std::env::var_os("XDG_RUNTIME_DIR")
            .map(PathBuf::from)
            .filter(|p| p.is_absolute())
            .ok_or_else(|| std::io::Error::other("missing or relative XDG_RUNTIME_DIR"))?;
        path = runtime.join(path);
    }
    std::os::unix::net::UnixStream::connect(path).map(drop)
}

#[cfg(target_os = "linux")]
fn build_linux_loop(
    preference: WindowBackendSetting,
    fallback: AutoFallback,
    named: &str,
) -> Result<EventLoop, RunError> {
    use winit::platform::wayland::EventLoopBuilderExtWayland;
    let mut builder = EventLoop::builder();
    let mut retry = fallback != AutoFallback::None;
    match preference {
        WindowBackendSetting::Auto if fallback == AutoFallback::ProbeAndRetryX11 => {
            match probe_wayland(named) {
                Ok(()) => logger::info!("Auto Wayland display probe succeeded"),
                Err(error) => {
                    logger::warn!("Auto Wayland display probe failed ({error}), using X11");
                    retry = false;
                    builder.with_x11();
                }
            }
        }
        WindowBackendSetting::Auto => {}
        WindowBackendSetting::X11 => {
            builder.with_x11();
        }
        WindowBackendSetting::Wayland => {
            builder.with_wayland();
        }
    }
    match builder.build() {
        Err(error) if retry => {
            logger::warn!("Auto Wayland initialization failed ({error}), retrying once with X11");
            EventLoop::builder().with_x11().build()
        }
        result => result,
    }
    .map_err(map_event_loop_create_error)
}

fn create_window_event_loop(
    graphics_api: GraphicsApiSetting,
    configured: WindowBackendSetting,
) -> Result<EventLoop, RunError> {
    let env = std::env::var("RENDERIDE_WINDOW_BACKEND").ok();
    let (setting, source) = window_backend_setting(configured, env.as_deref());
    #[cfg(target_os = "linux")]
    let (event_loop, backend, x11_for_opengl) = {
        use winit::platform::wayland::EventLoopExtWayland;
        use winit::platform::x11::EventLoopExtX11;

        if env.is_some() && source == "config" {
            logger::warn!(
                "Invalid RENDERIDE_WINDOW_BACKEND (expected auto, x11 or wayland), using config"
            );
        }
        let display = std::env::var("DISPLAY").unwrap_or_default();
        let named = std::env::var("WAYLAND_DISPLAY").unwrap_or_default();
        let socket = std::env::var("WAYLAND_SOCKET").unwrap_or_default();
        let (preference, unavailable) = linux_window_backend_preference(
            setting,
            graphics_api,
            Some(&display),
            Some(&named),
            Some(&socket),
        );
        let fallback = auto_fallback(
            setting,
            preference,
            !display.is_empty(),
            !named.is_empty(),
            !socket.is_empty(),
        );
        if unavailable {
            let missing = if setting == WindowBackendSetting::X11 {
                "DISPLAY"
            } else {
                "WAYLAND_DISPLAY or WAYLAND_SOCKET"
            };
            logger::warn!(
                "window_backend={} requires {missing}, falling back to auto",
                setting.persist_str()
            );
        }
        let event_loop = build_linux_loop(preference, fallback, &named)?;
        let backend = if event_loop.is_x11() {
            "x11"
        } else if event_loop.is_wayland() {
            "wayland"
        } else {
            "unknown"
        };
        (
            event_loop,
            backend,
            preference == WindowBackendSetting::X11 && setting != WindowBackendSetting::X11,
        )
    };
    #[cfg(not(target_os = "linux"))]
    let (event_loop, backend, x11_for_opengl) = {
        logger::debug!(
            "Ignoring Linux-only window_backend={} source={source}",
            setting.persist_str()
        );
        (
            EventLoop::new().map_err(map_event_loop_create_error)?,
            "platform-default",
            false,
        )
    };
    logger::info!(
        "Window backend selected: backend={backend} graphics_api={} window_backend={} source={source} x11_for_opengl={x11_for_opengl} display_handle=event-loop-owned",
        graphics_api.as_persist_str(),
        setting.persist_str(),
    );
    if backend == "wayland" {
        logger::debug!("Wayland input seat_policy=single keyboard_device_id=none");
        logger::info!("Wayland file drops enabled (text/uri-list, copy)");
    }
    Ok(event_loop)
}

fn map_event_loop_create_error(error: winit::error::EventLoopError) -> RunError {
    logger::error!("EventLoop creation failed: {error}");
    RunError::event_loop_create(error)
}

#[cfg(test)]
mod tests {
    use super::*;
    use WindowBackendSetting::{Auto, Wayland, X11};

    #[test]
    fn auto_probe_requires_named_display_without_inherited_fd() {
        use AutoFallback::*;
        assert_eq!(
            auto_fallback(Auto, Auto, true, true, false),
            ProbeAndRetryX11
        );
        for named in [true, false] {
            assert_eq!(auto_fallback(Auto, Auto, true, named, true), RetryX11);
        }
        assert_eq!(auto_fallback(Auto, Auto, true, false, false), None);
        assert_eq!(auto_fallback(Auto, Auto, false, true, false), None);
        assert_eq!(auto_fallback(Auto, X11, true, true, false), None);
        assert_eq!(auto_fallback(Wayland, Wayland, true, true, false), None);
        assert_eq!(auto_fallback(X11, X11, true, true, false), None);
    }

    #[test]
    fn window_backend_decision_table() {
        for &configured in WindowBackendSetting::ALL {
            for (env, expected, source) in [
                (None, configured, "config"),
                (Some("invalid"), configured, "config"),
                (Some("auto"), Auto, "env"),
                (Some("x11"), X11, "env"),
                (Some("wayland"), Wayland, "env"),
            ] {
                let (setting, actual_source) = window_backend_setting(configured, env);
                assert_eq!((setting, actual_source), (expected, source));
                for &api in GraphicsApiSetting::ALL {
                    for display in [None, Some(""), Some(":0")] {
                        let x11 = display == Some(":0");
                        let default = if x11 && api == GraphicsApiSetting::Gl {
                            X11
                        } else {
                            Auto
                        };
                        for (wd, socket, wayland) in [
                            (None, None, false),
                            (Some(""), Some(""), false),
                            (Some("wayland-0"), None, true),
                            (None, Some("3"), true),
                            (Some(""), Some("3"), true),
                        ] {
                            let decision = match expected {
                                Auto => (default, false),
                                X11 if x11 => (X11, false),
                                Wayland if wayland => (Wayland, false),
                                _ => (default, true),
                            };
                            assert_eq!(
                                linux_window_backend_preference(setting, api, display, wd, socket),
                                decision,
                                "{configured:?} {env:?} {api:?} {display:?} {wd:?} {socket:?}"
                            );
                        }
                    }
                }
            }
        }
    }
}
