//! Window surface configuration, resize coalescing, and acquire recovery.

mod state;

use std::sync::Arc;
use std::time::{Duration, Instant};

use winit::raw_window_handle::{HasWindowHandle, RawWindowHandle};
use winit::window::Window;

use crate::config::PresentationModeSetting;
use crate::gpu::adapter::msaa_support::MsaaSupport;
use crate::gpu::flight_recorder::{
    GpuFlightEventKind, GpuFlightSurfaceReconfigureOutcome, GpuFlightSurfaceReconfigureSite,
};

use self::state::{SurfaceState, SurfaceUpdate, has_area};
use super::{GpuContext, GpuError, GpuMsaa};

/// A window can be hidden without being minimized or receiving an occlusion event.
fn window_hidden(window: &dyn Window) -> bool {
    window.is_minimized() == Some(true) || window.is_visible() == Some(false)
}

/// On native Wayland a V-Sync present blocks inside the driver until the compositor asks for the
/// next frame, which it never does while the window is hidden. Mailbox does not block and cannot
/// tear there. The event loop follows the frame callbacks instead.
fn without_blocking_present(
    window: &dyn Window,
    mode: PresentationModeSetting,
) -> PresentationModeSetting {
    let wayland = window
        .window_handle()
        .is_ok_and(|handle| matches!(handle.as_raw(), RawWindowHandle::Wayland(_)));
    if wayland && mode.is_vsync() {
        PresentationModeSetting::Mailbox
    } else {
        mode
    }
}

/// A window remains windowed while its old surface is being replaced. The instance
/// and adapter must be the ones used to create the desktop or OpenXR device.
pub(super) struct WindowSurface {
    pub(super) surface: Option<wgpu::Surface<'static>>,
    handle: Arc<dyn Window>,
    instance: wgpu::Instance,
    adapter: wgpu::Adapter,
    presentation_mode: PresentationModeSetting,
    supported_present_modes: Vec<wgpu::PresentMode>,
    state: SurfaceState,
}

impl WindowSurface {
    pub(super) fn new(
        window: Arc<dyn Window>,
        instance: wgpu::Instance,
        adapter: wgpu::Adapter,
        surface: wgpu::Surface<'static>,
        config: &wgpu::SurfaceConfiguration,
        presentation_mode: PresentationModeSetting,
        supported_present_modes: Vec<wgpu::PresentMode>,
    ) -> Self {
        Self {
            presentation_mode: without_blocking_present(window.as_ref(), presentation_mode),
            surface: Some(surface),
            handle: window,
            instance,
            adapter,
            supported_present_modes,
            state: SurfaceState::new((config.width, config.height)),
        }
    }

    pub(super) fn initial_config(
        surface: &wgpu::Surface<'_>,
        adapter: &wgpu::Adapter,
        device: &wgpu::Device,
        window: &dyn Window,
        presentation_mode: PresentationModeSetting,
        max_frame_latency: u32,
    ) -> Result<(wgpu::SurfaceConfiguration, Vec<wgpu::PresentMode>), GpuError> {
        let size = window.surface_size();
        let extent = if window_hidden(window) {
            (0, 0)
        } else {
            (size.width, size.height)
        };
        let caps = surface.get_capabilities(adapter);
        let presentation_mode = without_blocking_present(window, presentation_mode);
        let config = window_config(&caps, extent, None, presentation_mode, max_frame_latency)?;
        if has_area(extent) {
            GpuContext::configure_surface_checked(surface, device, &config)
                .map_err(GpuError::SurfaceConfigure)?;
        }
        Ok((config, caps.present_modes))
    }

    /// Called only after the driver has released the preceding surface texture.
    fn configure(
        &mut self,
        update: SurfaceUpdate,
        device: &wgpu::Device,
        active: &wgpu::SurfaceConfiguration,
        extent: (u32, u32),
    ) -> Result<wgpu::SurfaceConfiguration, GpuError> {
        let config = match update {
            SurfaceUpdate::Configure => wgpu::SurfaceConfiguration {
                width: extent.0,
                height: extent.1,
                present_mode: self
                    .presentation_mode
                    .resolve_present_mode(&self.supported_present_modes),
                ..active.clone()
            },
            SurfaceUpdate::Recreate => {
                // Release the previous swapchain first. Some platforms allow only
                // one swapchain per native window, even across surface handles.
                self.surface = None;
                let surface = self
                    .instance
                    .create_surface(Arc::clone(&self.handle))
                    .map_err(|error| GpuError::Surface(error.to_string()))?;
                let caps = surface.get_capabilities(&self.adapter);
                let config = window_config(
                    &caps,
                    extent,
                    Some(active.format),
                    self.presentation_mode,
                    active.desired_maximum_frame_latency,
                )?;
                self.supported_present_modes = caps.present_modes;
                self.surface = Some(surface);
                config
            }
        };
        let surface = self.surface.as_ref().ok_or(GpuError::SurfaceUnsupported)?;
        GpuContext::configure_surface_checked(surface, device, &config)
            .map_err(GpuError::SurfaceConfigure)?;
        Ok(config)
    }
}

/// Keep the existing format when it is still advertised so a change in preference
/// order alone does not rebuild format-dependent resources.
fn window_config(
    caps: &wgpu::SurfaceCapabilities,
    (width, height): (u32, u32),
    previous_format: Option<wgpu::TextureFormat>,
    presentation_mode: PresentationModeSetting,
    desired_maximum_frame_latency: u32,
) -> Result<wgpu::SurfaceConfiguration, GpuError> {
    if caps.present_modes.is_empty()
        || !caps.usages.contains(wgpu::TextureUsages::RENDER_ATTACHMENT)
    {
        return Err(GpuError::SurfaceUnsupported);
    }
    let format = previous_format
        .filter(|format| caps.formats.contains(format))
        .or_else(|| caps.formats.first().copied())
        .ok_or(GpuError::SurfaceUnsupported)?;
    let alpha_mode = [
        wgpu::CompositeAlphaMode::Opaque,
        wgpu::CompositeAlphaMode::Inherit,
    ]
    .into_iter()
    .find(|mode| caps.alpha_modes.contains(mode))
    .or_else(|| caps.alpha_modes.first().copied())
    .ok_or(GpuError::SurfaceUnsupported)?;
    Ok(wgpu::SurfaceConfiguration {
        color_space: wgpu::SurfaceColorSpace::Auto,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
        format,
        width,
        height,
        present_mode: presentation_mode.resolve_present_mode(&caps.present_modes),
        desired_maximum_frame_latency,
        alpha_mode,
        view_formats: Vec::new(),
    })
}

impl GpuContext {
    /// Configures `surface` and reports wgpu validation/internal/OOM errors to the caller.
    fn configure_surface_checked(
        surface: &wgpu::Surface<'_>,
        device: &wgpu::Device,
        config: &wgpu::SurfaceConfiguration,
    ) -> Result<(), String> {
        let out_of_memory_scope = device.push_error_scope(wgpu::ErrorFilter::OutOfMemory);
        let internal_scope = device.push_error_scope(wgpu::ErrorFilter::Internal);
        let validation_scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
        surface.configure(device, config);
        let validation_error = pollster::block_on(validation_scope.pop());
        let internal_error = pollster::block_on(internal_scope.pop());
        let out_of_memory_error = pollster::block_on(out_of_memory_scope.pop());
        validation_error
            .or(internal_error)
            .or(out_of_memory_error)
            .map_or(Ok(()), |error| Err(format_wgpu_error(error)))
    }

    /// Keep only the most recent physical size. None requests a live size query
    /// after winit finishes applying a scale-factor change.
    pub(crate) fn request_surface_resize(&mut self, extent: Option<(u32, u32)>) {
        if let Some(window) = &mut self.window {
            window.state.request_resize(extent);
        }
    }

    pub(crate) fn resume_surface_probes(&mut self) {
        if let Some(window) = &mut self.window {
            window.state.resume_probes();
        }
    }

    /// Occlusion reported by the window system lasts until the next visibility event.
    pub(crate) fn set_surface_occluded(&mut self, occluded: bool) {
        if let Some(window) = &mut self.window {
            window.state.set_occluded(occluded);
        }
    }

    /// Whether host ticks should proceed without waiting for OS redraws or vsync.
    pub(crate) fn surface_suspended(&self) -> bool {
        self.window
            .as_ref()
            .is_some_and(|window| window.state.suspended() || window_hidden(window.handle.as_ref()))
    }

    /// Whether a desktop view or mirror can be presented this frame.
    pub(crate) fn can_present(&self) -> bool {
        self.window.as_ref().is_some_and(|window| {
            window.surface.is_some() && window.state.can_acquire(self.surface_extent_px())
        })
    }

    /// Apply resize, hot reload and any due recreation together before planning views.
    pub(crate) fn prepare_window_surface(&mut self, mode: Option<PresentationModeSetting>) {
        let old = self.surface_extent_px();
        let Some(window) = &mut self.window else {
            return;
        };
        if let Some(mode) = mode {
            window.presentation_mode = without_blocking_present(window.handle.as_ref(), mode);
        }
        let resolved = window
            .presentation_mode
            .resolve_present_mode(&window.supported_present_modes);
        let Some((update, extent)) = window.state.update(
            Instant::now(),
            old,
            self.config.present_mode != resolved,
            window_hidden(window.handle.as_ref()),
            || {
                let size = window.handle.surface_size();
                (size.width, size.height)
            },
        ) else {
            return;
        };
        let site = match update {
            SurfaceUpdate::Recreate => GpuFlightSurfaceReconfigureSite::Recreate,
            SurfaceUpdate::Configure if extent != old => GpuFlightSurfaceReconfigureSite::Resize,
            SurfaceUpdate::Configure if self.config.present_mode != resolved => {
                GpuFlightSurfaceReconfigureSite::PresentMode
            }
            SurfaceUpdate::Configure => GpuFlightSurfaceReconfigureSite::Recovery,
        };
        self.apply_surface_update(update, site, old, extent);
    }

    fn apply_surface_update(
        &mut self,
        update: SurfaceUpdate,
        site: GpuFlightSurfaceReconfigureSite,
        old: (u32, u32),
        extent: (u32, u32),
    ) {
        profiling::scope!("gpu::reconfigure_surface");
        if self.device_lost() {
            self.record_surface_reconfigure(
                site,
                GpuFlightSurfaceReconfigureOutcome::SkippedDeviceLost,
                old,
                extent,
            );
            return;
        }
        if self.wait_for_previous_present().is_err() || self.device_lost() {
            // Leave the request pending. The driver's stall policy owns this retry.
            return;
        }
        let Some(window) = &mut self.window else {
            return;
        };
        match window.configure(update, &self.device, &self.config, extent) {
            Ok(config) => {
                window.state.configured();
                let format_changed = config.format != self.config.format;
                if format_changed {
                    let features = self.device.features();
                    self.msaa = GpuMsaa::new(MsaaSupport::discover(
                        &window.adapter,
                        config.format,
                        crate::gpu::main_forward_depth_stencil_format(features),
                        features,
                        "GPU (surface recovery)",
                    ));
                }
                self.config = config;
                if extent != old {
                    self.depth_attachment = None;
                    self.depth_extent_px = (0, 0);
                }
                if extent != old || format_changed {
                    self.invalidate_primary_offscreen_targets();
                }
                self.record_surface_reconfigure(
                    site,
                    GpuFlightSurfaceReconfigureOutcome::Succeeded,
                    old,
                    extent,
                );
                logger::info!(
                    "Surface {site} succeeded: old_extent={old:?} extent={extent:?} format={:?} present_mode={:?} alpha_mode={:?}",
                    self.config.format,
                    self.config.present_mode,
                    self.config.alpha_mode,
                );
            }
            Err(error) => {
                window.state.retry_recreate(Instant::now());
                self.record_surface_reconfigure(
                    site,
                    GpuFlightSurfaceReconfigureOutcome::Failed(error.to_string()),
                    old,
                    extent,
                );
                logger::warn!("Surface {site} failed at {extent:?}, deferring recreation: {error}");
            }
        }
    }

    /// Last successfully configured extent, retained while the window is hidden.
    pub fn surface_extent_px(&self) -> (u32, u32) {
        (self.config.width, self.config.height)
    }

    /// Records a surface reconfiguration event in the GPU flight recorder.
    fn record_surface_reconfigure(
        &self,
        site: GpuFlightSurfaceReconfigureSite,
        outcome: GpuFlightSurfaceReconfigureOutcome,
        old_extent: (u32, u32),
        new_extent: (u32, u32),
    ) {
        self.record_gpu_flight_event(GpuFlightEventKind::SurfaceReconfigure {
            site,
            outcome,
            old_extent,
            new_extent,
            format: self.config.format,
            present_mode: self.config.present_mode,
        });
    }

    /// A missing surface during recovery does not make a window headless.
    pub fn is_headless(&self) -> bool {
        self.window.is_none()
    }

    /// Swapchain color format from the active surface configuration.
    pub fn config_format(&self) -> wgpu::TextureFormat {
        self.config.format
    }

    /// Swapchain present mode.
    pub fn present_mode(&self) -> wgpu::PresentMode {
        self.config.present_mode
    }

    /// Returns true only if a first loss was repaired in place. A second loss
    /// schedules recreation at a later frame boundary, before render planning.
    pub(in crate::gpu) fn recover_surface_loss(&mut self) -> bool {
        let Some(window) = &mut self.window else {
            return false;
        };
        if !window.state.lost(Instant::now()) {
            logger::warn!("Surface still unavailable after configuration, scheduling recreation");
            return false;
        }
        self.prepare_window_surface(None);
        self.can_present()
    }

    /// Acquire after the previous present, retrying once for transient loss.
    /// `Ok(None)` skips a hidden or unconfigured surface. Only actual wgpu
    /// acquisition errors can reach the validation handler in the present path.
    pub(in crate::gpu) fn acquire_with_recovery(
        &mut self,
    ) -> Result<Option<wgpu::SurfaceTexture>, wgpu::CurrentSurfaceTexture> {
        if self.device_lost() || self.is_headless() {
            return Err(wgpu::CurrentSurfaceTexture::Lost);
        }
        if !self.can_present() {
            return Ok(None);
        }
        if self.wait_for_previous_present().is_err() {
            return Err(wgpu::CurrentSurfaceTexture::Timeout);
        }
        // Only the first loss can retry here. A second loss schedules a later
        // recreation even when the in-place configure reported success.
        loop {
            if self.device_lost() {
                return Err(wgpu::CurrentSurfaceTexture::Lost);
            }
            let Some(window) = &mut self.window else {
                return Ok(None);
            };
            let Some(surface) = &window.surface else {
                return Ok(None);
            };
            let (texture, wait) = timed_surface_get_current_texture(surface);
            if cfg!(target_os = "linux") {
                if wait >= Duration::from_millis(100) {
                    static SLOW: std::sync::Once = std::sync::Once::new();
                    SLOW.call_once(|| logger::warn!("Slow surface acquire: {wait:?}"));
                }
                if window.state.observe_timeout(
                    matches!(texture, wgpu::CurrentSurfaceTexture::Timeout),
                    Instant::now(),
                ) {
                    static BACKOFF: std::sync::Once = std::sync::Once::new();
                    BACKOFF.call_once(|| logger::info!("Repeated surface timeouts, backing off probes from 100ms to 2s while IPC ticks continue (acquire {wait:?})"));
                }
            }
            let result = match texture {
                wgpu::CurrentSurfaceTexture::Success(texture)
                | wgpu::CurrentSurfaceTexture::Suboptimal(texture) => {
                    window.state.acquired();
                    Ok(Some(texture))
                }
                wgpu::CurrentSurfaceTexture::Occluded => {
                    window.state.defer_probe(Instant::now());
                    Err(wgpu::CurrentSurfaceTexture::Occluded)
                }
                other => Err(other),
            };
            self.record_frame_timing_excluded_wait(wait);
            match result {
                Err(wgpu::CurrentSurfaceTexture::Lost | wgpu::CurrentSurfaceTexture::Outdated) => {
                    if !self.recover_surface_loss() {
                        return Ok(None);
                    }
                }
                other => return other,
            }
        }
    }
}

/// Calls `Surface::get_current_texture` and returns the elapsed wall-clock time.
fn timed_surface_get_current_texture(
    surface: &wgpu::Surface<'_>,
) -> (wgpu::CurrentSurfaceTexture, Duration) {
    profiling::scope!("gpu::surface_get_current_texture");
    let start = Instant::now();
    let texture = surface.get_current_texture();
    let wait = start.elapsed();
    crate::profiling::plot_surface_get_current_texture_ms(wait);
    (texture, wait)
}

fn format_wgpu_error(error: wgpu::Error) -> String {
    match error {
        wgpu::Error::OutOfMemory { source } => format!("out of memory ({source})"),
        wgpu::Error::Validation {
            description,
            source,
        } => {
            format!("{description} ({source})")
        }
        wgpu::Error::Internal {
            description,
            source,
        } => {
            format!("{description} ({source})")
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use wgpu::{CompositeAlphaMode, PresentMode, SurfaceCapabilities, TextureFormat};

    #[test]
    fn replacement_uses_fresh_capabilities_and_preserves_latency() {
        let mut caps = SurfaceCapabilities {
            formats: vec![TextureFormat::Rgba8Unorm],
            present_modes: vec![PresentMode::Mailbox, PresentMode::Fifo],
            alpha_modes: vec![CompositeAlphaMode::Inherit],
            ..Default::default()
        };
        let previous = TextureFormat::Bgra8UnormSrgb;
        let config_for = |caps: &SurfaceCapabilities| {
            window_config(
                caps,
                (1920, 1080),
                Some(previous),
                PresentationModeSetting::Immediate,
                3,
            )
            .expect("compatible surface")
        };
        let changed = config_for(&caps);
        assert_eq!(changed.color_space, wgpu::SurfaceColorSpace::Auto);
        assert_eq!(changed.format, TextureFormat::Rgba8Unorm);
        assert_eq!(changed.present_mode, PresentMode::Mailbox);
        assert_eq!(changed.alpha_mode, CompositeAlphaMode::Inherit);
        assert_eq!(changed.desired_maximum_frame_latency, 3);
        caps.formats.push(previous);
        caps.present_modes.push(PresentMode::Immediate);
        caps.alpha_modes.push(CompositeAlphaMode::Opaque);
        let restored = config_for(&caps);
        assert_eq!(restored.format, previous);
        assert_eq!(restored.present_mode, PresentMode::Immediate);
        assert_eq!(restored.alpha_mode, CompositeAlphaMode::Opaque);
    }

    #[test]
    fn incomplete_capabilities_never_produce_a_configuration() {
        let mut caps = SurfaceCapabilities::default();
        let unsupported = |caps: &SurfaceCapabilities| {
            matches!(
                window_config(caps, (1, 1), None, PresentationModeSetting::Immediate, 2),
                Err(GpuError::SurfaceUnsupported)
            )
        };
        assert!(unsupported(&caps));
        caps.present_modes.push(PresentMode::Fifo);
        assert!(unsupported(&caps));
        caps.formats.push(TextureFormat::Bgra8Unorm);
        caps.alpha_modes.clear();
        assert!(unsupported(&caps));
    }
}
