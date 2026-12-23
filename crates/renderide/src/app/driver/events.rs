//! Winit event handling for the app driver.

use winit::application::ApplicationHandler;
use winit::event::{DeviceEvent, WindowEvent};
use winit::event_loop::{ActiveEventLoop, ControlFlow, DeviceEvents};
use winit::window::WindowId;

use crate::config::PresentationModeSetting;
use crate::frontend::input::{apply_device_event, apply_window_event};

use super::super::redraw_plan::{
    RedrawDecision, RedrawInputs, plan_frame_callback_redraw, plan_redraw,
};
use super::shortcuts::{fullscreen_toggle_shortcut, imgui_visibility_shortcut};
use super::{AppDriver, RenderTarget};

impl AppDriver {
    #[cfg(feature = "tracy")]
    fn begin_about_to_wait_span(&mut self) {
        self.about_to_wait_span.begin_if_empty("app::about_to_wait");
    }

    #[cfg(not(feature = "tracy"))]
    fn begin_about_to_wait_span(&self) {
        self.about_to_wait_span.begin_if_empty("app::about_to_wait");
    }

    #[cfg(feature = "tracy")]
    fn end_about_to_wait_span(&mut self) {
        self.about_to_wait_span.end();
    }

    #[cfg(not(feature = "tracy"))]
    fn end_about_to_wait_span(&self) {
        self.about_to_wait_span.end();
    }

    fn ensure_render_target(&mut self, event_loop: &dyn ActiveEventLoop) {
        if self.target.is_some() {
            return;
        }
        profiling::scope!("startup::ensure_render_target");
        match RenderTarget::create(
            event_loop,
            &mut self.runtime,
            self.startup_gpu,
            &self.display_handle,
        ) {
            Ok(target) => {
                #[cfg(target_os = "linux")]
                {
                    use winit::platform::wayland::ActiveEventLoopExtWayland;
                    self.cursor_output_tracking.wayland = event_loop.is_wayland();
                    if self.clipboard.is_none() {
                        self.clipboard = super::clipboard::start(
                            event_loop,
                            self.cursor_output_tracking.wayland,
                        );
                    }
                }
                let window = target.window();
                self.input.sync_window_resolution(window.as_ref());
                self.input.set_window_focused(window.has_focus());
                self.input.set_fullscreen(target.is_fullscreen());
                self.target = Some(target);
                self.apply_pending_window_icons();
            }
            Err(error) => {
                logger::error!("{error}");
                self.request_exit(error.exit_reason(), event_loop);
            }
        }
    }

    fn handle_redraw_requested(&mut self, event_loop: &dyn ActiveEventLoop) {
        profiling::scope!("app::redraw_requested");
        if self.exit_is_requested() {
            self.poll_graceful_shutdown(event_loop);
            return;
        }
        if let Some(target) = self.target.as_mut() {
            self.input.set_fullscreen(target.is_fullscreen());
            self.input.sync_window_resolution(target.window().as_ref());
            let size = self.input.window_resolution.into();
            if target.should_remember_window(size, std::time::Instant::now()) {
                self.input.confirm_resolution();
            }
        }
        self.tick_frame(event_loop);
    }
}

impl ApplicationHandler for AppDriver {
    fn can_create_surfaces(&mut self, event_loop: &dyn ActiveEventLoop) {
        self.end_about_to_wait_span();
        self.ensure_render_target(event_loop);
    }

    fn resumed(&mut self, event_loop: &dyn ActiveEventLoop) {
        self.end_about_to_wait_span();
        profiling::scope!("app::resumed");
        if self.exit_is_requested() {
            return;
        }
        event_loop.listen_device_events(DeviceEvents::Always);
        self.ensure_render_target(event_loop);
    }

    #[cfg(target_os = "linux")]
    fn proxy_wake_up(&mut self, event_loop: &dyn ActiveEventLoop) {
        if let Some(bridge) = &mut self.clipboard {
            bridge.dispatch(event_loop);
        }
    }

    fn device_event(
        &mut self,
        _event_loop: &dyn ActiveEventLoop,
        _device_id: Option<winit::event::DeviceId>,
        event: DeviceEvent,
    ) {
        self.end_about_to_wait_span();
        profiling::scope!("app::device_event");
        if self.exit_is_requested() {
            return;
        }
        apply_device_event(&mut self.input, &event);
    }

    fn window_event(
        &mut self,
        event_loop: &dyn ActiveEventLoop,
        window_id: WindowId,
        event: WindowEvent,
    ) {
        let redraw_requested = {
            self.end_about_to_wait_span();
            profiling::scope!("app::window_event");
            let Some(target) = self.target.as_ref() else {
                return;
            };
            if target.window().id() != window_id {
                return;
            }
            #[cfg(target_os = "linux")]
            if let Some(bridge) = &mut self.clipboard
                && bridge.receive(&event)
            {
                return;
            }
            if matches!(event, WindowEvent::RedrawRequested) {
                // Hidden windows tick on the event-loop timer. Unsolicited
                // redraws must not bypass its cap.
                !target.gpu().surface_suspended()
            } else {
                let window = std::sync::Arc::clone(target.window());

                self.handle_window_event(event_loop, window, event);
                false
            }
        };

        if redraw_requested {
            self.handle_redraw_requested(event_loop);
            self.flush_logs_if_due();
        }
    }

    fn about_to_wait(&mut self, event_loop: &dyn ActiveEventLoop) {
        self.begin_about_to_wait_span();
        profiling::scope!("app::about_to_wait_body");
        self.schedule_redraw(event_loop);
        // Last action before winit can dispatch another buffer-scale change.
        // Includes early exits and the suspended-window timer tick.
        if let Some(target) = self.target.as_mut() {
            target.finish_dispatch();
        }
    }
}

impl AppDriver {
    /// Whether V-Sync comes from the frame callbacks of a native Wayland compositor.
    pub(super) fn follows_frame_callbacks(&self) -> bool {
        self.target.as_ref().is_some_and(RenderTarget::is_wayland)
            && self
                .runtime
                .settings()
                .read()
                .is_ok_and(|settings| settings.rendering.presentation_mode.is_vsync())
    }

    fn schedule_redraw(&mut self, event_loop: &dyn ActiveEventLoop) {
        let window_has_keyboard_focus = self
            .target
            .as_ref()
            .map_or(self.input.window_focused, |target| {
                target.window().has_focus()
            });
        if self.input.window_focused != window_has_keyboard_focus {
            self.input.set_window_focused(window_has_keyboard_focus);
            self.sync_cursor_output();
        }
        crate::profiling::plot_window_focused(self.input.window_focused);
        if self.exit_is_requested() {
            self.poll_graceful_shutdown(event_loop);
            self.flush_logs_if_due();
            return;
        }
        if self.check_external_shutdown(event_loop) {
            self.flush_logs_if_due();
            return;
        }
        if self.poll_stalled_driver(event_loop) {
            if !self.exit_is_requested() {
                let retry = std::time::Instant::now() + std::time::Duration::from_millis(10);
                event_loop.set_control_flow(ControlFlow::WaitUntil(retry));
            }
            self.flush_logs_if_due();
            return;
        }

        let wants_more_idle_asset_work = self
            .runtime
            .run_asset_integration_while_waiting_for_submit(std::time::Instant::now());

        let presentation_mode = self
            .runtime
            .settings()
            .read()
            .map(|settings| settings.rendering.presentation_mode)
            .unwrap_or(PresentationModeSetting::Immediate);
        let frame_pacing_caps = self.runtime.desktop_frame_pacing_caps();
        let now = std::time::Instant::now();
        if let Some(target) = self.target.as_mut() {
            target.reconcile_fullscreen(now, false);
        }
        let surface_suspended = self
            .target
            .as_ref()
            .is_some_and(|target| target.gpu().surface_suspended());
        let inputs = RedrawInputs {
            has_window: self.target.is_some(),
            surface_suspended,
            monitor_refresh_millihertz: self
                .target
                .as_mut()
                .and_then(|target| target.monitor_refresh_millihertz(now, surface_suspended)),
            exit_requested: self.exit_is_requested(),
            hmd_compositor_paced: self.hmd_compositor_paced_last_frame,
            presentation_mode,
            window_has_keyboard_focus: self.input.window_focused,
            foreground_fps_cap: frame_pacing_caps.foreground_fps_cap,
            background_fps_cap: frame_pacing_caps.background_fps_cap,
            last_frame_start: self.frame_clock.last_frame_start(),
            now,
        };
        let plan = if self.follows_frame_callbacks() {
            plan_frame_callback_redraw(inputs)
        } else {
            plan_redraw(inputs)
        };

        crate::profiling::plot_fps_cap_active(plan.fps_cap);
        crate::profiling::plot_event_loop_wait_ms(plan.wait_ms);

        match plan.decision {
            RedrawDecision::WaitUntil(deadline) => {
                event_loop.set_control_flow(ControlFlow::WaitUntil(deadline));
                self.flush_logs_if_due();
                return;
            }
            RedrawDecision::RedrawNow | RedrawDecision::RedrawBefore(_) => {
                if wants_more_idle_asset_work {
                    event_loop.set_control_flow(ControlFlow::Poll);
                    self.flush_logs_if_due();
                    return;
                }
                if let Some(target) = self.target.as_ref() {
                    target.window().request_redraw();
                }
                if let RedrawDecision::RedrawBefore(deadline) = plan.decision {
                    event_loop.set_control_flow(ControlFlow::WaitUntil(deadline));
                    self.flush_logs_if_due();
                    return;
                }
            }
            RedrawDecision::TickWithoutRedraw => {
                // Winit can stop delivering redraw requests while minimized.
                // Drive the usual IPC, completion, and XR phases directly.
                self.handle_redraw_requested(event_loop);
            }
            RedrawDecision::Idle => {}
        }

        if !self.exit_is_requested() {
            event_loop.set_control_flow(ControlFlow::Poll);
        }
        self.flush_logs_if_due();
    }
}

impl AppDriver {
    fn handle_window_event(
        &mut self,
        event_loop: &dyn ActiveEventLoop,
        window: std::sync::Arc<dyn winit::window::Window>,
        event: WindowEvent,
    ) {
        if imgui_visibility_shortcut(&event) {
            self.runtime.toggle_imgui_visibility();
            window.request_redraw();
            self.flush_logs_if_due();
            return;
        }

        apply_window_event(&mut self.input, event_loop, window.as_ref(), &event);
        if cfg!(target_os = "linux")
            && matches!(event, WindowEvent::Focused(true))
            && let Some(target) = self.target.as_mut()
        {
            target.gpu_mut().resume_surface_probes();
        }
        if matches!(event, WindowEvent::Focused(_))
            || (self.cursor_output_tracking.wayland
                && matches!(
                    event,
                    WindowEvent::PointerEntered {
                        kind: winit::event::PointerKind::Mouse,
                        ..
                    } | WindowEvent::PointerLeft {
                        kind: winit::event::PointerKind::Mouse,
                        ..
                    }
                ))
        {
            self.sync_cursor_output();
        }

        if fullscreen_toggle_shortcut(&event, self.input.keyboard_modifiers())
            && let Some(target) = self.target.as_mut()
        {
            let fullscreen = target.toggle_borderless_fullscreen();
            self.input.set_fullscreen(fullscreen);
            logger::info!(
                "Window fullscreen {}",
                if fullscreen { "enabled" } else { "disabled" }
            );
            window.request_redraw();
        }

        match event {
            WindowEvent::CloseRequested => {
                logger::info!("Window close requested");
                self.close_window(event_loop);
            }
            WindowEvent::SurfaceResized(size) => {
                profiling::scope!("app::window_event_resize");
                if !self.exit_is_requested()
                    && let Some(target) = self.target.as_mut()
                {
                    target
                        .gpu_mut()
                        .request_surface_resize(Some((size.width, size.height)));
                    target.reconcile_fullscreen(std::time::Instant::now(), true);
                }
            }
            WindowEvent::ScaleFactorChanged { scale_factor, .. } => {
                profiling::scope!("app::window_event_scale_factor");
                if !self.exit_is_requested()
                    && let Some(target) = self.target.as_mut()
                {
                    target.scale_changed(scale_factor);
                    target.monitor_may_have_changed();
                    target.gpu_mut().request_surface_resize(None);
                }
            }
            WindowEvent::Moved(_) => {
                if let Some(target) = self.target.as_mut() {
                    target.monitor_may_have_changed();
                }
            }
            WindowEvent::Occluded(occluded) => {
                if let Some(target) = self.target.as_mut() {
                    target.gpu_mut().set_surface_occluded(occluded);
                }
            }
            _ => {}
        }

        self.flush_logs_if_due();
    }
}
