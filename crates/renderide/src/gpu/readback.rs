//! Bounded buffer mapping for synchronous camera, probe and headless readbacks.

use std::sync::mpsc::{self, RecvTimeoutError};
use std::time::{Duration, Instant};

/// Total budget for pumping the device and receiving the map callback.
const READBACK_TIMEOUT: Duration = Duration::from_secs(5);

/// Mapping failures translated to the caller's existing readback error.
#[derive(Debug, thiserror::Error)]
pub(crate) enum AwaitBufferMapError {
    /// The device rejected the poll request.
    #[error("readback poll failed: {0}")]
    Poll(wgpu::PollError),
    /// Polling or the callback consumed the readback budget.
    #[error("map_async timed out")]
    Timeout,
    /// The map or its callback failed.
    #[error("map_async failed: {0}")]
    Map(String),
}

/// Waits for a read-only mapping without giving the callback a second timeout after polling.
pub(crate) fn await_buffer_map(
    slice: wgpu::BufferSlice<'_>,
    device: &wgpu::Device,
) -> Result<(), AwaitBufferMapError> {
    let deadline = Instant::now() + READBACK_TIMEOUT;
    let (sender, receiver) = mpsc::channel();
    slice.map_async(wgpu::MapMode::Read, move |result| {
        // A late callback is harmless once the caller has abandoned this readback.
        let _ = sender.send(result);
    });
    poll_and_receive(
        deadline,
        |wait| device.poll(wait),
        |remaining| receiver.recv_timeout(remaining),
    )
}

fn poll_and_receive(
    deadline: Instant,
    poll: impl FnOnce(wgpu::PollType) -> Result<wgpu::PollStatus, wgpu::PollError>,
    receive: impl FnOnce(Duration) -> Result<Result<(), wgpu::BufferAsyncError>, RecvTimeoutError>,
) -> Result<(), AwaitBufferMapError> {
    let remaining = || {
        deadline
            .checked_duration_since(Instant::now())
            .filter(|time| !time.is_zero())
            .ok_or(AwaitBufferMapError::Timeout)
    };
    poll(wgpu::PollType::Wait {
        submission_index: None,
        timeout: Some(remaining()?),
    })
    .map_err(|error| match error {
        wgpu::PollError::Timeout => AwaitBufferMapError::Timeout,
        other @ wgpu::PollError::WrongSubmissionIndex(..) => AwaitBufferMapError::Poll(other),
    })?;
    match receive(remaining()?) {
        Ok(result) => result.map_err(|error| AwaitBufferMapError::Map(error.to_string())),
        Err(RecvTimeoutError::Timeout) => Err(AwaitBufferMapError::Timeout),
        Err(RecvTimeoutError::Disconnected) => Err(AwaitBufferMapError::Map(
            "map_async callback disconnected".to_owned(),
        )),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn poll_timeout_fails_only_the_map_without_waiting_for_the_callback() {
        let result = poll_and_receive(
            Instant::now() + READBACK_TIMEOUT,
            |wait| {
                let wgpu::PollType::Wait {
                    submission_index: None,
                    timeout: Some(timeout),
                } = wait
                else {
                    panic!("expected a finite wait for the latest submission");
                };
                assert!(timeout <= READBACK_TIMEOUT);
                Err(wgpu::PollError::Timeout)
            },
            |_| panic!("poll already timed out"),
        );
        assert!(matches!(result, Err(AwaitBufferMapError::Timeout)));
    }

    #[test]
    fn invalid_submission_is_a_poll_failure_without_a_second_wait() {
        let result = poll_and_receive(
            Instant::now() + READBACK_TIMEOUT,
            |_| Err(wgpu::PollError::WrongSubmissionIndex(2, 1)),
            |_| panic!("poll already failed"),
        );
        assert!(matches!(result, Err(AwaitBufferMapError::Poll(_))));
    }

    #[test]
    fn poll_and_callback_share_the_same_deadline() {
        let deadline = Instant::now() + READBACK_TIMEOUT;
        let mut before_poll_return = None;
        let mut callback_budget = None;
        poll_and_receive(
            deadline,
            |_| {
                before_poll_return = Some(Instant::now());
                Ok(wgpu::PollStatus::WaitSucceeded)
            },
            |remaining| {
                callback_budget = Some(remaining);
                Ok(Ok(()))
            },
        )
        .expect("ready callback");
        assert!(before_poll_return.unwrap() + callback_budget.unwrap() <= deadline);
    }

    #[test]
    fn expired_deadline_does_not_start_another_wait() {
        let expired = poll_and_receive(
            Instant::now(),
            |_| panic!("deadline already passed"),
            |_| panic!("deadline already passed"),
        );
        assert!(matches!(expired, Err(AwaitBufferMapError::Timeout)));
    }

    #[test]
    fn callback_timeout_and_disconnect_remain_distinct() {
        let wait = |err| {
            poll_and_receive(
                Instant::now() + READBACK_TIMEOUT,
                |_| Ok(wgpu::PollStatus::QueueEmpty),
                |_| Err(err),
            )
        };
        assert!(matches!(
            wait(RecvTimeoutError::Timeout),
            Err(AwaitBufferMapError::Timeout)
        ));
        assert!(matches!(
            wait(RecvTimeoutError::Disconnected),
            Err(AwaitBufferMapError::Map(_))
        ));
    }
}
