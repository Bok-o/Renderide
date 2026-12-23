//! Drops the second copy of raw pointer motion that the X server sends during a grab.

/// Raw motion as reported by one `XI_RawMotion` event.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RawMotion {
    /// Server time in milliseconds.
    pub time: u64,
    /// The physical device that moved.
    pub source: i32,
    /// Horizontal and vertical motion.
    pub motion: (f64, f64),
    /// Horizontal and vertical scrolling.
    pub scroll: (f64, f64),
}

/// Recognizes repeated raw motion events.
///
/// While a client grabs the pointer with `owner_events`, the server delivers each raw event to it
/// twice: once through the grab and once through its selection on the root window. The copies share
/// their time stamp, device and values. Applications that add up raw motion would move twice as far.
#[derive(Debug, Default)]
pub struct RawMotionFilter {
    last: Option<RawMotion>,
}

impl RawMotionFilter {
    /// Returns whether `event` is new motion. `grabbed` tells whether this client holds a grab.
    pub fn accept(&mut self, event: RawMotion, grabbed: bool) -> bool {
        if grabbed && self.last == Some(event) {
            // Forget it, so that equal motion within the same millisecond counts again.
            self.last = None;
            return false;
        }
        self.last = Some(event);
        true
    }
}
