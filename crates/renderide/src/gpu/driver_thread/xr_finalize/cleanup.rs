//! Select the end-frame operation after releasing the projection images.

use openxr as xr;

use super::is_xr_loss_error;

/// Release failures are independent. Preserve the first error unless a later
/// call reports loss, which invalidates further calls and must reach the app.
pub(super) fn finish_projection(
    color: xr::Result<()>,
    release_depth: impl FnOnce() -> xr::Result<()>,
    end_projection: impl FnOnce() -> xr::Result<()>,
    end_empty: impl FnOnce() -> xr::Result<()>,
) -> xr::Result<()> {
    if color.is_err_and(is_xr_loss_error) {
        return color;
    }
    let depth = release_depth();
    if depth.is_err_and(is_xr_loss_error) {
        return depth;
    }
    let released = color.and(depth);
    if released.is_ok() {
        return end_projection();
    }
    let end = end_empty();
    if end.is_err_and(is_xr_loss_error) {
        return end;
    }
    released
}

#[cfg(test)]
mod tests {
    use super::finish_projection;
    use openxr::sys::Result as XrResult;
    use std::cell::Cell;

    #[test]
    fn release_failure_still_releases_depth_and_ends_once_without_layers() {
        let color_error = XrResult::ERROR_RUNTIME_FAILURE;
        let depth_error = XrResult::ERROR_CALL_ORDER_INVALID;
        for (color, depth, expected) in [
            (Err(color_error), Ok(()), color_error),
            (Ok(()), Err(depth_error), depth_error),
            (Err(color_error), Err(depth_error), color_error),
        ] {
            let depth_released = Cell::new(false);
            let mut ended = false;
            let result = finish_projection(
                color,
                || {
                    depth_released.set(true);
                    depth
                },
                || panic!("cannot project an unreleased image"),
                || {
                    assert!(depth_released.get());
                    ended = true;
                    Ok(())
                },
            );
            assert!(ended);
            assert_eq!(result, Err(expected));
        }
    }

    #[test]
    fn finalize_loss_stops_cleanup_and_takes_precedence_over_a_release_error() {
        let lost = Err(XrResult::ERROR_SESSION_LOST);
        let failed = Err(XrResult::ERROR_RUNTIME_FAILURE);
        let invalid = || panic!("call after session loss");
        assert_eq!(finish_projection(lost, invalid, invalid, invalid), lost);
        assert_eq!(finish_projection(failed, || lost, invalid, invalid), lost);
        assert_eq!(finish_projection(failed, || Ok(()), invalid, || lost), lost);
    }

    #[test]
    fn successful_releases_end_with_projection_and_preserve_end_error() {
        let end_error = Err(XrResult::ERROR_POSE_INVALID);
        assert_eq!(
            finish_projection(Ok(()), || Ok(()), || end_error, || panic!("empty frame")),
            end_error
        );
    }
}
