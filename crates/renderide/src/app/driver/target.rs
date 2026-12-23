//! Window, GPU, and OpenXR target creation for the winit driver.

mod dispatch;
mod window_memory;

use std::num::NonZeroU32;
use std::sync::Arc;
use std::time::{Duration, Instant};

use thiserror::Error;
use winit::dpi::{LogicalSize, PhysicalSize};
use winit::event_loop::{ActiveEventLoop, OwnedDisplayHandle};
use winit::monitor::Fullscreen;
#[cfg(target_os = "windows")]
use winit::platform::windows::WindowAttributesWindows;
use winit::window::{Window, WindowAttributes};

use crate::crash_context::{self, TargetMode};
use crate::frontend::input::enable_ime_on_window;
use crate::frontend::output_device::head_output_device_wants_openxr;
use crate::gpu::{GpuContext, GpuError, WindowDisplayHandle};
use crate::runtime::RendererRuntime;
use crate::shared::{HeadOutputDevice, RendererInitData};
use crate::xr::XrSessionBundle;

use self::window_memory::{WindowMemory, WindowShape};
use super::super::bootstrap::GpuStartupConfig;
use super::super::exit::ExitReason;
use super::shutdown::GracefulShutdown;

/// Upper bound on the device-wide GPU drain performed before tearing down the OpenXR
/// swapchain. Bounded so a stuck driver does not block the rest of the shutdown
/// sequence; on timeout we proceed and rely on the wgpu drop-callback (which now skips
/// `vkDestroyImage` for runtime-owned images) to keep teardown safe.
const GPU_SHUTDOWN_POLL_TIMEOUT: Duration = Duration::from_secs(1);

/// Fully initialized windowed render target.
pub(super) struct RenderTarget {
    window: Arc<dyn Window>,
    wayland: bool,
    barrier: Option<dispatch::Barrier>,
    pending_fullscreen: Option<FullscreenRequest>,
    pending_size: Option<PhysicalSize<u32>>,
    memory: WindowMemory,
    monitor_refresh: MonitorRefresh,
    gpu: GpuContext,
    output_device: HeadOutputDevice,
    mode: RenderTargetMode,
}

// A configure may still reflect an earlier request. A compositor can also
// coalesce opposite requests without emitting a resize at all.
#[derive(Clone, Copy)]
struct FullscreenRequest {
    desired: bool,
    deadline: Instant,
}

impl FullscreenRequest {
    fn desired_or_configured(request: Option<Self>, configured: impl FnOnce() -> bool) -> bool {
        request.map_or_else(configured, |request| request.desired)
    }

    fn pending(self, configured: bool, now: Instant) -> bool {
        configured != self.desired && now < self.deadline
    }
}

#[test]
fn opposite_requests_ignore_stale_configures_and_expire() {
    let now = Instant::now();
    let deadline = now + Duration::from_secs(2);
    let enter = FullscreenRequest {
        desired: true,
        deadline,
    };
    assert!(enter.pending(false, now));
    let exit = FullscreenRequest {
        desired: !FullscreenRequest::desired_or_configured(Some(enter), || false),
        deadline,
    };
    assert!(!FullscreenRequest::desired_or_configured(
        Some(exit),
        || true
    ));
    assert!(exit.pending(true, now));
    assert!(!exit.pending(false, now));
    assert!(!exit.pending(true, deadline));
}

/// Keep the last valid rate across minimization or a monitor disconnect.
/// Querying the current video mode can call into the display driver.
#[derive(Default)]
struct MonitorRefresh {
    millihertz: Option<NonZeroU32>,
    next_check: Option<Instant>,
    window_moved: bool,
}

impl MonitorRefresh {
    fn sample(
        &mut self,
        now: Instant,
        periodic: bool,
        read: impl FnOnce() -> Option<NonZeroU32>,
    ) -> Option<NonZeroU32> {
        // Wayland has no Moved event. Elsewhere coalesce moves during a drag.
        if self
            .next_check
            .is_none_or(|deadline| (periodic || self.window_moved) && now >= deadline)
        {
            self.millihertz = read().or(self.millihertz);
            self.next_check = Some(now + Duration::from_secs(1));
            self.window_moved = false;
        }
        self.millihertz
    }
}

/// Device mode for the windowed render target.
pub(super) enum RenderTargetMode {
    /// Ordinary desktop swapchain rendering.
    Desktop,
    /// OpenXR headset rendering plus desktop mirror surface.
    Openxr { session: Box<XrSessionBundle> },
}

/// Target creation failure before the app can enter its redraw loop.
#[derive(Debug, Error)]
pub(super) enum TargetInitError {
    /// Winit rejected main-window creation.
    #[error("create_window failed: {0}")]
    WindowCreate(String),
    /// Desktop GPU initialization failed.
    #[error("GPU init failed: {0}")]
    DesktopGpu(#[source] GpuError),
    /// OpenXR bootstrap failed.
    #[error("OpenXR init failed: {0}. Renderer aborting because VR was requested")]
    OpenxrInit(String),
    /// OpenXR GPU was created but could not present to the mirror surface.
    #[error(
        "OpenXR mirror surface failed: {0}. Renderer aborting because falling back after partial OpenXR init is unsafe"
    )]
    OpenxrMirrorSurface(#[source] GpuError),
}

impl TargetInitError {
    /// Exit reason that matches the target initialization failure.
    pub(super) const fn exit_reason(&self) -> ExitReason {
        match self {
            Self::WindowCreate(_) => ExitReason::WindowCreateFailed,
            Self::DesktopGpu(_) => ExitReason::DesktopGpuInitFailed,
            Self::OpenxrInit(_) => ExitReason::OpenxrInitFailed,
            Self::OpenxrMirrorSurface(_) => ExitReason::OpenxrMirrorSurfaceFailed,
        }
    }
}

#[derive(Debug, PartialEq, Eq)]
enum WindowSizeAction {
    Wait,
    Unmaximize,
    Complete,
    Request,
}

fn wayland_size(size: PhysicalSize<u32>, scale: f64) -> LogicalSize<u32> {
    let mut logical = size.to_logical::<u32>(scale);
    if logical.width == 0 || logical.height == 0 {
        static CLAMP: std::sync::Once = std::sync::Once::new();
        CLAMP.call_once(|| {
            logger::info!(
                "Wayland clamped {size:?} at scale {scale} to nonzero logical dimensions"
            );
        });
        logical.width = logical.width.max(1);
        logical.height = logical.height.max(1);
    }
    logical
}

#[test]
fn tiny_wayland_requests_have_nonzero_logical_dimensions() {
    let tiny = PhysicalSize::new(1, 1);
    assert_eq!(wayland_size(tiny, 3.), LogicalSize::new(1, 1));
    assert_eq!(
        window_size_action(tiny, PhysicalSize::new(3, 3), 3., false, false),
        WindowSizeAction::Complete
    );
}

fn window_size_action(
    requested: PhysicalSize<u32>,
    actual: PhysicalSize<u32>,
    scale: f64,
    fullscreen: bool,
    maximized: bool,
) -> WindowSizeAction {
    // Wayland stores whole logical pixels and rounds again for the swapchain.
    if fullscreen {
        WindowSizeAction::Wait
    } else if actual == requested
        || actual == wayland_size(requested, scale).to_physical::<u32>(scale)
    {
        WindowSizeAction::Complete
    } else if maximized {
        WindowSizeAction::Unmaximize
    } else {
        WindowSizeAction::Request
    }
}

#[test]
fn wayland_waits_for_windowed_mode_then_accepts_rounded_extents() {
    use WindowSizeAction::{Complete, Request, Unmaximize, Wait};
    let wanted = PhysicalSize::new(801, 601);
    let action = |actual, scale, full, max| window_size_action(wanted, actual, scale, full, max);
    assert_eq!(action(wanted, 1.0, true, true), Wait);
    let maximized = PhysicalSize::new(1920, 1040);
    assert_eq!(action(maximized, 1.0, false, true), Unmaximize);
    assert_eq!(action(wanted, 1.0, false, true), Complete);
    assert_eq!(action(wanted, 2.0, false, false), Complete);
    assert_eq!(
        action(PhysicalSize::new(802, 602), 2.0, false, false),
        Complete
    );
    assert_eq!(
        action(PhysicalSize::new(801, 602), 1.5, false, false),
        Complete
    );
    assert_eq!(
        action(PhysicalSize::new(800, 600), 1.5, false, false),
        Request
    );
}

impl Drop for RenderTarget {
    fn drop(&mut self) {
        // Also cover exits that bypass winit's last about_to_wait.
        self.finish_dispatch();
    }
}

impl RenderTarget {
    /// Creates the window, selects desktop vs OpenXR mode, and attaches the GPU to the runtime.
    pub(super) fn create(
        event_loop: &dyn ActiveEventLoop,
        runtime: &mut RendererRuntime,
        startup_gpu: GpuStartupConfig,
        display_handle: &OwnedDisplayHandle,
    ) -> Result<Self, TargetInitError> {
        let window = create_main_window(event_loop)?;
        let output_device = effective_output_device_for_gpu(runtime.pending_init());

        if let Some(init) = runtime.take_pending_init() {
            apply_window_title_from_init(&window, &init);
            if let Some(icon) = init.set_window_icon {
                runtime.queue_window_icon_request(icon);
            }
        }

        let (gpu, mode) = if head_output_device_wants_openxr(output_device) {
            crash_context::set_target_mode(TargetMode::OpenXr);
            create_openxr_target(&window, startup_gpu)?
        } else {
            crash_context::set_target_mode(TargetMode::Desktop);
            create_desktop_target(&window, startup_gpu, display_handle)?
        };

        runtime.attach_gpu(&gpu);
        enable_ime_on_window(window.as_ref());

        #[cfg(target_os = "linux")]
        let wayland = {
            use winit::platform::wayland::ActiveEventLoopExtWayland;
            event_loop.is_wayland()
        };
        #[cfg(not(target_os = "linux"))]
        let wayland = false;

        Ok(Self {
            window,
            wayland,
            barrier: dispatch::Barrier::for_backend(wayland),
            pending_fullscreen: None,
            pending_size: None,
            memory: WindowMemory::default(),
            monitor_refresh: MonitorRefresh::default(),
            gpu,
            output_device,
            mode,
        })
    }

    pub(super) fn finish_dispatch(&mut self) {
        if let Some(barrier) = &mut self.barrier {
            barrier.finish(&self.gpu);
        }
    }

    pub(super) fn scale_changed(&mut self, scale: f64) {
        if let Some(barrier) = &mut self.barrier {
            barrier.scale_changed(scale, &self.gpu);
        }
    }

    /// Main winit window.
    pub(super) fn window(&self) -> &Arc<dyn Window> {
        &self.window
    }

    /// Moving to another display may change the refresh rate even at the same DPI.
    pub(super) fn monitor_may_have_changed(&mut self) {
        self.monitor_refresh.window_moved = true;
    }

    /// Sample while visible too, since a hidden window can lose its monitor.
    pub(super) fn monitor_refresh_millihertz(
        &mut self,
        now: Instant,
        suspended: bool,
    ) -> Option<NonZeroU32> {
        self.monitor_refresh
            .sample(now, suspended || self.wayland, || {
                if self.wayland {
                    static INFO: std::sync::Once = std::sync::Once::new();
                    INFO.call_once(|| {
                        logger::info!(
                            "Wayland monitor refresh sampling enabled at one-second intervals"
                        );
                    });
                }
                self.window
                    .current_monitor()?
                    .current_video_mode()?
                    .refresh_rate_millihertz()
            })
    }

    pub(super) fn is_wayland(&self) -> bool {
        self.wayland
    }

    fn desired_fullscreen(&self) -> bool {
        FullscreenRequest::desired_or_configured(self.pending_fullscreen, || self.is_fullscreen())
    }

    /// Returns whether the main winit window is currently fullscreen.
    pub(super) fn is_fullscreen(&self) -> bool {
        self.window.fullscreen().is_some()
    }

    /// Toggles borderless fullscreen and returns the requested fullscreen state.
    pub(super) fn toggle_borderless_fullscreen(&mut self) -> bool {
        self.pending_size = None;
        let fullscreen = !self.desired_fullscreen();
        self.set_borderless_fullscreen(fullscreen);
        fullscreen
    }

    /// Applies borderless fullscreen when `fullscreen` is true, otherwise restores windowed mode.
    fn set_borderless_fullscreen(&mut self, fullscreen: bool) {
        if self.wayland {
            if self.pending_fullscreen.is_some() {
                static INFO: std::sync::Once = std::sync::Once::new();
                INFO.call_once(|| logger::info!("Wayland superseding pending fullscreen request with fullscreen={fullscreen}"));
            }
            self.pending_fullscreen = Some(FullscreenRequest {
                desired: fullscreen,
                deadline: Instant::now() + Duration::from_secs(2),
            });
        }
        let fullscreen = fullscreen.then(|| Fullscreen::Borderless(None));
        self.window.set_fullscreen(fullscreen);
    }

    /// Host sizes are physical pixels. Borderless mode uses the monitor extent.
    pub(super) fn apply_resolution(&mut self, cfg: crate::shared::ResolutionConfig) {
        if head_output_device_wants_openxr(self.output_device) {
            return;
        }
        self.pending_size = None;
        let max = self.gpu.limits().max_texture_dimension_2d();
        let size = PhysicalSize::new(
            cfg.resolution.x.max(0).cast_unsigned().min(max),
            cfg.resolution.y.max(0).cast_unsigned().min(max),
        );
        let request = WindowShape {
            size,
            fullscreen: cfg.fullscreen,
        };
        if !self.memory.request(request, Instant::now()) {
            return;
        }
        if self.desired_fullscreen() != cfg.fullscreen {
            self.set_borderless_fullscreen(cfg.fullscreen);
        }
        if cfg.fullscreen || size.width == 0 || size.height == 0 {
            return;
        }
        if self.wayland {
            self.pending_size = Some(size);
            self.retry_windowed_size();
            if self.pending_size.is_some() {
                static DEFERRED: std::sync::Once = std::sync::Once::new();
                DEFERRED.call_once(|| {
                    logger::info!(
                        "Wayland deferred window size {size:?} until a windowed configure"
                    );
                });
            }
            return;
        }
        if self.window.surface_size() == size {
            return;
        }
        if cfg!(target_os = "linux") && self.window.is_maximized() {
            // X11 window managers don't resize a maximized window.
            self.window.set_maximized(false);
        }
        if let Some(actual) = self.window.request_surface_size(size.into()) {
            self.gpu
                .request_surface_resize(Some((actual.width, actual.height)));
        }
    }

    /// Whether the user has changed the window to `size` and the host should remember that now.
    pub(super) fn should_remember_window(&mut self, size: PhysicalSize<u32>, now: Instant) -> bool {
        // The host's window size is not applied in VR, so it must not be replaced there either.
        if head_output_device_wants_openxr(self.output_device) || self.pending_fullscreen.is_some()
        {
            return false;
        }
        let shape = WindowShape {
            size,
            fullscreen: self.is_fullscreen(),
        };
        self.memory.observe(shape, now)
    }

    /// Reconcile on resize, with a fallback for ignored or coalesced requests.
    pub(super) fn reconcile_fullscreen(&mut self, now: Instant, resized: bool) {
        if let Some(request) = self.pending_fullscreen {
            if !resized && now < request.deadline {
                return;
            }
            let configured = self.is_fullscreen();
            if request.pending(configured, now) {
                return;
            }
            self.pending_fullscreen = None;
            if configured != request.desired {
                static WARN: std::sync::Once = std::sync::Once::new();
                WARN.call_once(|| {
                    logger::warn!(
                        "Wayland fullscreen transition timed out, configured={configured}"
                    );
                });
            }
        } else if !resized {
            return;
        }
        self.retry_windowed_size();
    }

    /// Wayland reports mode transitions as resizes even at unchanged dimensions.
    /// Tiling has no public getter. An ignored request returns the old extent
    /// and requests a redraw, so retry only on SurfaceResized, never on redraw.
    fn retry_windowed_size(&mut self) {
        if self.pending_fullscreen.is_some() {
            return;
        }
        let Some(size) = self.pending_size else {
            return;
        };
        let scale = self.window.scale_factor();
        match window_size_action(
            size,
            self.window.surface_size(),
            scale,
            self.is_fullscreen(),
            self.window.is_maximized(),
        ) {
            WindowSizeAction::Wait => {}
            WindowSizeAction::Unmaximize => self.window.set_maximized(false),
            WindowSizeAction::Complete => self.pending_size = None,
            WindowSizeAction::Request => {
                if let Some(actual) = self
                    .window
                    .request_surface_size(wayland_size(size, scale).into())
                {
                    if window_size_action(size, actual, scale, false, false)
                        == WindowSizeAction::Complete
                    {
                        self.pending_size = None;
                    }
                    self.gpu
                        .request_surface_resize(Some((actual.width, actual.height)));
                }
            }
        }
    }

    /// Active GPU context.
    pub(super) fn gpu(&self) -> &GpuContext {
        &self.gpu
    }

    /// Mutable active GPU context.
    pub(super) fn gpu_mut(&mut self) -> &mut GpuContext {
        &mut self.gpu
    }

    /// Host-requested output device that selected this target.
    pub(super) const fn output_device(&self) -> HeadOutputDevice {
        self.output_device
    }

    /// Mutable OpenXR session state when the target is in OpenXR mode.
    pub(super) fn xr_session_mut(&mut self) -> Option<&mut XrSessionBundle> {
        match &mut self.mode {
            RenderTargetMode::Desktop => None,
            RenderTargetMode::Openxr { session } => Some(session.as_mut()),
        }
    }

    /// Shared OpenXR session state when the target is in OpenXR mode.
    pub(super) fn xr_session(&self) -> Option<&XrSessionBundle> {
        match &self.mode {
            RenderTargetMode::Desktop => None,
            RenderTargetMode::Openxr { session } => Some(session.as_ref()),
        }
    }

    /// Mutable GPU and OpenXR session pair.
    pub(super) fn openxr_parts_mut(&mut self) -> Option<(&mut GpuContext, &mut XrSessionBundle)> {
        match &mut self.mode {
            RenderTargetMode::Desktop => None,
            RenderTargetMode::Openxr { session } => Some((&mut self.gpu, session.as_mut())),
        }
    }

    /// Advances graceful target shutdown and returns `true` once resources are quiescent.
    pub(super) fn poll_graceful_shutdown(&mut self, shutdown: &mut GracefulShutdown) -> bool {
        profiling::scope!("app::target_graceful_shutdown");
        // Let the event loop enforce its deadline. A failed worker may still own the
        // Vulkan queue, so don't enter wgpu or the compositor again in that case.
        match self.gpu.driver_ready() {
            Ok(()) => {}
            Err(crate::gpu::driver_thread::DriverWaitError::NotReady) => return false,
            Err(crate::gpu::driver_thread::DriverWaitError::Failed) => return true,
        }
        if self.gpu.present_pending() {
            return false;
        }
        match &mut self.mode {
            RenderTargetMode::Desktop => true,
            RenderTargetMode::Openxr { session } => {
                let quiesced = poll_openxr_shutdown(&mut session.handles.xr_session, shutdown);
                if quiesced {
                    poll_gpu_for_openxr_swapchain_shutdown(&self.gpu);
                }
                quiesced
            }
        }
    }
}

/// Returns whether shutdown should drain device work before OpenXR swapchain teardown.
fn should_poll_gpu_for_openxr_shutdown(device_lost: bool) -> bool {
    !device_lost
}

/// Drains GPU work that may still reference OpenXR swapchain images before session teardown.
fn poll_gpu_for_openxr_swapchain_shutdown(gpu: &GpuContext) {
    if !should_poll_gpu_for_openxr_shutdown(gpu.device_lost()) {
        logger::warn!(
            "OpenXR shutdown: skipping device poll(Wait) because the wgpu device is already lost"
        );
        return;
    }

    let poll_type = wgpu::PollType::Wait {
        submission_index: None,
        timeout: Some(GPU_SHUTDOWN_POLL_TIMEOUT),
    };
    if let Err(error) = gpu.device().poll(poll_type) {
        logger::warn!(
            "OpenXR shutdown: device poll(Wait) failed before swapchain teardown: {error:?}"
        );
    }
}

fn poll_openxr_shutdown(
    xr_session: &mut crate::xr::XrSessionState,
    shutdown: &mut GracefulShutdown,
) -> bool {
    xr_session.begin_shutdown();

    if !xr_session.poll_finalize_pending() {
        return false;
    }

    if let Err(error) = xr_session.poll_events() {
        logger::warn!("OpenXR shutdown poll_events failed: {error:?}");
    }
    if xr_session.shutdown_quiesced() {
        return true;
    }

    if !shutdown.openxr_exit_requested() {
        if let Err(error) = xr_session.request_exit_for_shutdown() {
            logger::warn!("OpenXR shutdown request_exit failed: {error:?}");
        }
        shutdown.mark_openxr_exit_requested();
    }

    if let Err(error) = xr_session.poll_events() {
        logger::warn!("OpenXR shutdown poll_events after request_exit failed: {error:?}");
    }
    xr_session.shutdown_quiesced()
}

#[cfg(test)]
mod tests {
    use std::num::NonZeroU32;
    use std::time::{Duration, Instant};

    use super::{MonitorRefresh, should_poll_gpu_for_openxr_shutdown};

    #[test]
    fn monitor_refresh_is_cached_and_survives_missing_video_modes() {
        let mut refresh = MonitorRefresh::default();
        let start = Instant::now();
        let rate = NonZeroU32::new(59_940);
        let new_rate = NonZeroU32::new(144_000);
        assert_eq!(refresh.sample(start, false, || rate), rate);
        assert_eq!(
            refresh.sample(start + Duration::from_millis(10), true, || new_rate),
            rate
        );
        assert_eq!(
            refresh.sample(start + Duration::from_secs(1), true, || None),
            rate
        );
        assert_eq!(
            refresh.sample(start + Duration::from_secs(2), true, || new_rate),
            new_rate
        );
    }

    #[test]
    fn periodic_sampling_recovers_after_output_enter_and_same_scale_move() {
        let mut refresh = MonitorRefresh::default();
        let start = Instant::now();
        let rate = NonZeroU32::new(60_000);
        let faster = NonZeroU32::new(144_000);
        assert_eq!(refresh.sample(start, true, || None), None);
        assert_eq!(refresh.sample(start, true, || rate), None);
        assert_eq!(
            refresh.sample(start + Duration::from_secs(1), true, || rate),
            rate
        );
        assert_eq!(
            refresh.sample(start + Duration::from_secs(2), true, || faster),
            faster
        );
        assert_eq!(
            refresh.sample(start + Duration::from_secs(3), true, || None),
            faster
        );
    }

    #[test]
    fn visible_window_only_resamples_after_moving_and_coalesces_drag_events() {
        let mut refresh = MonitorRefresh::default();
        let start = Instant::now();
        let rate = NonZeroU32::new(60_000);
        let new_rate = NonZeroU32::new(120_000);
        assert_eq!(refresh.sample(start, false, || rate), rate);
        let later = start + Duration::from_secs(2);
        assert_eq!(refresh.sample(later, false, || new_rate), rate);
        refresh.window_moved = true;
        assert_eq!(refresh.sample(later, false, || new_rate), new_rate);
        refresh.window_moved = true;
        assert_eq!(refresh.sample(later, false, || rate), new_rate);
        assert_eq!(
            refresh.sample(later + Duration::from_secs(1), false, || rate),
            rate
        );
    }

    #[test]
    fn openxr_shutdown_polls_gpu_while_device_is_healthy() {
        assert!(should_poll_gpu_for_openxr_shutdown(false));
    }

    #[test]
    fn openxr_shutdown_skips_gpu_poll_after_device_loss() {
        assert!(!should_poll_gpu_for_openxr_shutdown(true));
    }
}

fn create_main_window(
    event_loop: &dyn ActiveEventLoop,
) -> Result<Arc<dyn Window>, TargetInitError> {
    let attrs = WindowAttributes::default()
        .with_title("Renderide")
        .with_maximized(true)
        .with_visible(true);
    #[cfg(target_os = "windows")]
    let attrs = attrs.with_platform_attributes(Box::new(
        WindowAttributesWindows::default().with_use_system_scroll_speed(false),
    ));
    #[cfg(target_os = "linux")]
    let attrs = linux_window_attributes(attrs, event_loop);
    event_loop
        .create_window(attrs)
        .map(Arc::from)
        .map_err(|error| TargetInitError::WindowCreate(error.to_string()))
}

/// Adds what the desktop needs to recognize the window and to open it in a useful size.
#[cfg(target_os = "linux")]
fn linux_window_attributes(
    attrs: WindowAttributes,
    event_loop: &dyn ActiveEventLoop,
) -> WindowAttributes {
    use winit::platform::wayland::{ActiveEventLoopExtWayland, WindowAttributesWayland};
    use winit::platform::x11::WindowAttributesX11;

    /// Name for window rules and icons. The file name of the renderer differs in every session.
    const APP_ID: &str = "renderide";
    let wayland = event_loop.is_wayland();
    // Gamescope, the window system of the Steam Deck's game mode, shows one window at a time and
    // ignores the maximized state. Only a fullscreen window gets the size of its screen.
    let gamescope = std::env::var_os("GAMESCOPE_WAYLAND_DISPLAY").is_some();
    static INFO: std::sync::Once = std::sync::Once::new();
    INFO.call_once(|| {
        logger::info!("Window name={APP_ID} wayland={wayland} gamescope={gamescope}");
    });
    let attrs = if wayland {
        attrs.with_platform_attributes(Box::new(
            WindowAttributesWayland::default().with_name(APP_ID, APP_ID),
        ))
    } else {
        attrs.with_platform_attributes(Box::new(
            WindowAttributesX11::default().with_name(APP_ID, APP_ID),
        ))
    };
    // The size once the window is no longer maximized, and where nothing maximizes it.
    let attrs = attrs.with_surface_size(LogicalSize::new(1280.0, 720.0));
    if gamescope {
        attrs.with_fullscreen(Some(Fullscreen::Borderless(None)))
    } else {
        attrs
    }
}

fn create_desktop_target(
    window: &Arc<dyn Window>,
    startup_gpu: GpuStartupConfig,
    display_handle: &OwnedDisplayHandle,
) -> Result<(GpuContext, RenderTargetMode), TargetInitError> {
    let display_handle =
        WindowDisplayHandle::from_winit(display_handle).map_err(TargetInitError::DesktopGpu)?;
    pollster::block_on(GpuContext::new(
        Arc::clone(window),
        display_handle,
        startup_gpu.presentation_mode,
        startup_gpu.max_frame_latency,
        startup_gpu.gpu_validation_layers,
        startup_gpu.power_preference,
        startup_gpu.graphics_api,
    ))
    .map(|gpu| {
        logger::info!("GPU initialized (desktop)");
        (gpu, RenderTargetMode::Desktop)
    })
    .map_err(TargetInitError::DesktopGpu)
}

fn create_openxr_target(
    window: &Arc<dyn Window>,
    startup_gpu: GpuStartupConfig,
) -> Result<(GpuContext, RenderTargetMode), TargetInitError> {
    if !startup_gpu.graphics_api.is_openxr_compatible() {
        logger::warn!(
            "Configured graphics_api={} is incompatible with the OpenXR path; using Vulkan for OpenXR startup.",
            startup_gpu.graphics_api.as_persist_str()
        );
    }
    let handles = crate::xr::init_wgpu_openxr(
        startup_gpu.gpu_validation_layers,
        startup_gpu.power_preference,
    )
    .map_err(|error| TargetInitError::OpenxrInit(error.to_string()))?;
    let gpu = GpuContext::new_from_openxr_bootstrap(
        &handles.wgpu_instance,
        &handles.wgpu_adapter,
        Arc::clone(&handles.device),
        Arc::clone(&handles.queue),
        Arc::clone(window),
        startup_gpu.presentation_mode,
        startup_gpu.max_frame_latency,
    )
    .map_err(TargetInitError::OpenxrMirrorSurface)?;

    logger::info!("GPU initialized (OpenXR Vulkan device + mirror surface)");
    Ok((
        gpu,
        RenderTargetMode::Openxr {
            session: Box::new(XrSessionBundle::new(handles)),
        },
    ))
}

fn effective_output_device_for_gpu(pending: Option<&RendererInitData>) -> HeadOutputDevice {
    pending.map_or(HeadOutputDevice::Screen, |init| init.output_device)
}

fn apply_window_title_from_init(window: &Arc<dyn Window>, init: &RendererInitData) {
    if let Some(ref title) = init.window_title {
        window.set_title(title);
    }
}

#[cfg(test)]
mod effective_output_device_tests {
    use super::effective_output_device_for_gpu;
    use crate::shared::{HeadOutputDevice, RendererInitData};

    #[test]
    fn none_falls_back_to_screen() {
        assert_eq!(
            effective_output_device_for_gpu(None),
            HeadOutputDevice::Screen
        );
    }

    #[test]
    fn some_screen_returns_screen() {
        let init = RendererInitData {
            output_device: HeadOutputDevice::Screen,
            ..Default::default()
        };
        assert_eq!(
            effective_output_device_for_gpu(Some(&init)),
            HeadOutputDevice::Screen
        );
    }

    #[test]
    fn some_vr_device_is_passed_through() {
        let init = RendererInitData {
            output_device: HeadOutputDevice::SteamVR,
            ..Default::default()
        };
        assert_eq!(
            effective_output_device_for_gpu(Some(&init)),
            HeadOutputDevice::SteamVR
        );
    }

    #[test]
    fn some_autodetect_is_passed_through() {
        let init = RendererInitData {
            output_device: HeadOutputDevice::Autodetect,
            ..Default::default()
        };
        assert_eq!(
            effective_output_device_for_gpu(Some(&init)),
            HeadOutputDevice::Autodetect
        );
    }
}
