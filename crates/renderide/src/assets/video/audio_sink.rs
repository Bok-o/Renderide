//! [`ResoniteAudioSink`] wraps a GStreamer [`AppSink`] configured for raw F32LE audio output
//! and handles attaching it to a shared-memory publisher.

use gstreamer_app::{AppSink, AppSinkCallbacks};
use interprocess::{Publisher, QueueFactory, QueueOptions};
use std::sync::{Arc, Mutex, PoisonError};
use thiserror::Error;

/// Channels of the audio that goes to the host.
pub(super) const AUDIO_CHANNELS: i32 = 2;

/// Wraps a GStreamer [`AppSink`] configured for interleaved F32LE stereo audio.
///
/// Call [`ResoniteAudioSink::attach_queue`] to connect a shared-memory publisher
/// and start forwarding decoded samples to the host.
pub struct ResoniteAudioSink {
    /// GStreamer app sink receiving decoded raw audio buffers.
    sink: AppSink,
    /// Audio sample rate requested by the host audio system.
    sample_rate: i32,
    /// Queue to the host.
    queue: HostQueue,
}

/// Queue to the host once it has asked for a track.
type HostQueue = Arc<Mutex<Option<Publisher>>>;

impl ResoniteAudioSink {
    /// Builds an [`AppSink`] capped to the requested sample rate.
    pub fn new(sample_rate: i32) -> Self {
        Self::with_queue(sample_rate, HostQueue::default())
    }

    /// Builds a sink for the player that replaces the one of this sink.
    ///
    /// The host opens a queue only once, so the new sink has to go on with it.
    pub fn successor(&self) -> Self {
        Self::with_queue(self.sample_rate, Arc::clone(&self.queue))
    }

    /// Builds an [`AppSink`] that forwards its samples to `queue`.
    fn with_queue(sample_rate: i32, queue: HostQueue) -> Self {
        let callback_queue = Arc::clone(&queue);
        let sink = AppSink::builder()
            .caps(
                &gstreamer::Caps::builder("audio/x-raw")
                    .field("format", "F32LE")
                    .field("rate", sample_rate)
                    .field("channels", AUDIO_CHANNELS)
                    .field("layout", "interleaved")
                    .build(),
            )
            .max_buffers(1)
            .drop(true)
            .sync(true)
            .callbacks(
                AppSinkCallbacks::builder()
                    .new_sample(move |appsink| forward_sample(appsink, &callback_queue))
                    .build(),
            )
            .build();

        Self {
            sink,
            sample_rate,
            queue,
        }
    }

    /// Returns a reference to the inner [`AppSink`] for use as a playbin property.
    pub fn appsink(&self) -> &AppSink {
        &self.sink
    }

    /// Detaches the sample callback so shutdown does not retain queue publishers.
    pub fn begin_shutdown(&mut self) {
        self.sink.set_callbacks(AppSinkCallbacks::builder().build());
        self.queue = HostQueue::default();
    }

    /// Connects a shared-memory publisher identified by `queue_name` and `queue_capacity`.
    ///
    /// When the queue cannot be opened, no audio is forwarded to that queue.
    pub fn attach_queue(
        &self,
        queue_name: &str,
        queue_capacity: i32,
    ) -> Result<(), ResoniteAudioSinkError> {
        let queue_capacity = positive_queue_capacity(queue_capacity)?;

        // The host leaves the queue behind. It expects the renderer to remove it.
        let options = QueueOptions::with_destroy(queue_name, queue_capacity, true)
            .map_err(ResoniteAudioSinkError::QueueOptions)?;

        let publisher = QueueFactory::new()
            .create_publisher(options)
            .map_err(ResoniteAudioSinkError::Publisher)?;
        *self.queue.lock().unwrap_or_else(PoisonError::into_inner) = Some(publisher);

        Ok(())
    }
}

/// Copies one decoded sample into the queue of the host.
fn forward_sample(
    appsink: &AppSink,
    queue: &Mutex<Option<Publisher>>,
) -> Result<gstreamer::FlowSuccess, gstreamer::FlowError> {
    let sample = appsink
        .pull_sample()
        .map_err(|_err| gstreamer::FlowError::Eos)?;
    if let Some(publisher) = queue
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
        .as_mut()
        && let Some(buffer) = sample.buffer()
        && let Ok(map) = buffer.map_readable()
    {
        // Backpressure is expected when the host falls behind; keep this path quiet.
        let _ = publisher.try_enqueue(map.as_slice());
    }
    Ok(gstreamer::FlowSuccess::Ok)
}

/// Errors returned while attaching a host audio queue to [`ResoniteAudioSink`].
#[derive(Debug, Error)]
pub enum ResoniteAudioSinkError {
    /// Host provided a queue capacity that cannot hold any audio payloads.
    #[error("invalid audio queue capacity: {0}")]
    InvalidQueueCapacity(i32),

    /// Queue options could not be constructed for the host queue name.
    #[error("failed to build QueueOptions: {0}")]
    QueueOptions(String),

    /// Shared-memory publisher creation failed.
    #[error("failed to create publisher: {0}")]
    Publisher(#[source] interprocess::OpenError),
}

/// Converts host audio queue capacity to the signed queue API type.
pub fn positive_queue_capacity(queue_capacity: i32) -> Result<i64, ResoniteAudioSinkError> {
    if queue_capacity <= 0 || i64::from(queue_capacity) > QueueOptions::MAX_CAPACITY {
        Err(ResoniteAudioSinkError::InvalidQueueCapacity(queue_capacity))
    } else {
        Ok(i64::from(queue_capacity))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn invalid_audio_queue_capacity_is_rejected() {
        assert!(positive_queue_capacity(0).is_err());
        assert!(positive_queue_capacity(-1).is_err());
        assert!(matches!(positive_queue_capacity(64), Ok(64)));
    }

    #[test]
    fn oversized_audio_queue_capacity_is_rejected() {
        assert!(positive_queue_capacity((QueueOptions::MAX_CAPACITY + 8) as i32).is_err());
    }
}
