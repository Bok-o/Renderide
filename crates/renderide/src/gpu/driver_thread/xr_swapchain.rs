//! OpenXR image ownership shared by the render thread and deferred driver finalizer.
//!
//! openxr 0.21's `Swapchain::wait_image` treats the positive `XR_TIMEOUT_EXPIRED`
//! status as success and sets a private flag used by `release_image`. Use the raw entry
//! points for both calls so a timed-out image can be waited on again without releasing it.

use std::ptr;

use openxr as xr;

/// Give the compositor 100 ms per image before returning to the app loop.
const WAIT_IMAGE_TIMEOUT_NS: i64 = 100_000_000;

/// One state machine per color or depth swapchain, protected by the swapchain mutex.
pub(crate) struct XrSwapchain {
    handle: xr::Swapchain<xr::Vulkan>,
    image: ImageState,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
enum ImageState {
    #[default]
    Idle,
    Acquired(u32),
    Waited,
    /// Image ownership is uncertain after a failed release. Retire this handle.
    ReleaseFailed,
}

impl ImageState {
    fn acquire_or_resume(&mut self, acquire: impl FnOnce() -> xr::Result<u32>) -> xr::Result<u32> {
        match *self {
            Self::Acquired(index) => Ok(index),
            Self::Waited | Self::ReleaseFailed => Err(xr::sys::Result::ERROR_CALL_ORDER_INVALID),
            Self::Idle => {
                let index = acquire()?;
                *self = Self::Acquired(index);
                Ok(index)
            }
        }
    }

    fn wait(
        &mut self,
        wait: impl FnOnce(&xr::sys::SwapchainImageWaitInfo) -> xr::sys::Result,
    ) -> xr::Result<()> {
        if !matches!(self, Self::Acquired(_)) {
            return Err(xr::sys::Result::ERROR_CALL_ORDER_INVALID);
        }
        let result = wait(&xr::sys::SwapchainImageWaitInfo {
            ty: xr::sys::SwapchainImageWaitInfo::TYPE,
            next: ptr::null(),
            // One bounded attempt per frame. Keep the acquired index on timeout.
            timeout: xr::Duration::from_nanos(WAIT_IMAGE_TIMEOUT_NS),
        });
        if result == xr::sys::Result::TIMEOUT_EXPIRED || result.into_raw() < 0 {
            return Err(result);
        }
        *self = Self::Waited;
        Ok(())
    }

    fn release(&mut self, release: impl FnOnce() -> xr::sys::Result) -> xr::Result<()> {
        if *self != Self::Waited {
            return Err(xr::sys::Result::ERROR_CALL_ORDER_INVALID);
        }
        let result = release();
        if result.into_raw() < 0 {
            *self = Self::ReleaseFailed;
            return Err(result);
        }
        *self = Self::Idle;
        Ok(())
    }

    /// Once the prior frame has drained, a waited image can only remain if
    /// import cleanup could not take the queue gate to call release.
    fn needs_recreation_after_finalize(self) -> bool {
        matches!(self, Self::ReleaseFailed | Self::Waited)
    }
}

impl XrSwapchain {
    pub(crate) fn new(handle: xr::Swapchain<xr::Vulkan>) -> Self {
        Self {
            handle,
            image: ImageState::Idle,
        }
    }

    /// Borrow the runtime handle only for projection layer construction.
    pub(super) fn handle(&self) -> &xr::Swapchain<xr::Vulkan> {
        &self.handle
    }

    pub(crate) fn acquire_or_resume(&mut self) -> xr::Result<u32> {
        self.image.acquire_or_resume(|| self.handle.acquire_image())
    }

    pub(crate) fn needs_recreation_after_finalize(&self) -> bool {
        self.image.needs_recreation_after_finalize()
    }

    pub(crate) fn wait_image(&mut self) -> xr::Result<()> {
        let handle = &self.handle;
        self.image.wait(|info| {
            // SAFETY: the locked handle has an acquired image and owns the instance
            // backing this function pointer. The initialized wait info lives through the call.
            unsafe { (handle.instance().fp().wait_swapchain_image)(handle.as_raw(), info) }
        })
    }

    pub(crate) fn release_image(&mut self) -> xr::Result<()> {
        let handle = &self.handle;
        self.image.release(|| {
            // SAFETY: the caller holds the queue gate and swapchain mutex. Only a
            // successfully waited image can reach this call. Release info is optional.
            unsafe {
                (handle.instance().fp().release_swapchain_image)(handle.as_raw(), ptr::null())
            }
        })
    }
}

#[cfg(test)]
mod tests {
    use super::ImageState;
    use openxr::sys::Result as XrResult;

    #[test]
    fn failed_release_retires_the_handle_without_retrying_an_uncertain_image() {
        let mut image = ImageState::Waited;
        assert_eq!(
            image.release(|| XrResult::ERROR_RUNTIME_FAILURE),
            Err(XrResult::ERROR_RUNTIME_FAILURE)
        );
        assert_eq!(image, ImageState::ReleaseFailed);
        assert!(image.needs_recreation_after_finalize());
        assert_eq!(
            image.release(|| panic!("double release")),
            Err(XrResult::ERROR_CALL_ORDER_INVALID)
        );
        assert_eq!(
            image.acquire_or_resume(|| panic!("reused retired swapchain")),
            Err(XrResult::ERROR_CALL_ORDER_INVALID)
        );
        let mut replacement = ImageState::default();
        assert!(!replacement.needs_recreation_after_finalize());
        assert_eq!(replacement.acquire_or_resume(|| Ok(0)), Ok(0));
    }

    #[test]
    fn repeated_timeouts_retry_one_acquisition_and_release_only_after_success() {
        let mut image = ImageState::default();
        assert_eq!(image.acquire_or_resume(|| Ok(7)), Ok(7));
        for _ in 0..2 {
            assert_eq!(
                image.wait(|info| {
                    assert!((1..i64::MAX).contains(&info.timeout.as_nanos()));
                    XrResult::TIMEOUT_EXPIRED
                }),
                Err(XrResult::TIMEOUT_EXPIRED)
            );
            assert_eq!(
                image.release(|| panic!("must not release before a successful wait")),
                Err(XrResult::ERROR_CALL_ORDER_INVALID)
            );
            assert!(!image.needs_recreation_after_finalize());
            assert_eq!(image.acquire_or_resume(|| panic!("double acquire")), Ok(7));
        }
        image.wait(|_| XrResult::SUCCESS).unwrap();
        image.release(|| XrResult::SUCCESS).unwrap();
        assert_eq!(image.acquire_or_resume(|| Ok(3)), Ok(3));
    }

    #[test]
    fn depth_timeout_does_not_delay_color_release_and_loss_is_preserved() {
        let mut color = ImageState::Acquired(1);
        let mut depth = ImageState::Acquired(2);
        color.wait(|_| XrResult::SUCCESS).unwrap();
        assert_eq!(
            depth.wait(|_| XrResult::TIMEOUT_EXPIRED),
            Err(XrResult::TIMEOUT_EXPIRED)
        );
        color.release(|| XrResult::SUCCESS).unwrap();
        assert_eq!(
            depth.wait(|_| XrResult::ERROR_SESSION_LOST),
            Err(XrResult::ERROR_SESSION_LOST)
        );
        assert_eq!(depth, ImageState::Acquired(2));
        assert_eq!(color, ImageState::Idle);
    }
}
