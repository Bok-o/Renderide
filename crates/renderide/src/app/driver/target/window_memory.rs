//! Lets the host remember a window size or fullscreen mode that the user picks.
//!
//! The host asks for the window it remembers and overlooks any other one until its request counts
//! as applied. It then remembers the reported window and asks for that one in turn. Confirming
//! every request at once would bring back outdated sizes while the user still drags the window,
//! so this waits until the window differs from the request and has come to rest.

use std::time::{Duration, Instant};

use winit::dpi::PhysicalSize;

/// Longer than a slow compositor takes to follow a request.
const REST_TIME: Duration = Duration::from_secs(2);

/// Size and mode of the window.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) struct WindowShape {
    pub(super) size: PhysicalSize<u32>,
    pub(super) fullscreen: bool,
}

impl WindowShape {
    /// The host only restores landscape windows of at least 800x600.
    fn restorable(self) -> bool {
        self.size.width >= 800 && self.size.height >= 600 && self.size.width >= self.size.height
    }

    /// Fullscreen has the size of the monitor here, whatever size the host remembers for it.
    fn fulfils(self, request: Self) -> bool {
        self.fullscreen == request.fullscreen && (self.fullscreen || self.size == request.size)
    }
}

/// Watches the window until the host should remember its size and mode.
#[derive(Default)]
pub(super) struct WindowMemory {
    /// Request that the host waits for.
    request: Option<WindowShape>,
    /// What the host was told to remember, until it asks for that.
    remembered: Option<WindowShape>,
    /// Shape of the window and since when it has been the same.
    current: Option<(WindowShape, Instant)>,
}

impl WindowMemory {
    /// Notes a request of the host. Returns whether the window has to follow it.
    pub(super) fn request(&mut self, request: WindowShape, now: Instant) -> bool {
        self.request = Some(request);
        if let Some((_, since)) = &mut self.current {
            *since = now;
        }
        // The window already had the shape that the host was told to remember. If it looks
        // different by now, then the user has changed it again.
        self.remembered.take() != Some(request)
    }

    /// Notes the current shape. Returns whether the host should remember it now.
    pub(super) fn observe(&mut self, shape: WindowShape, now: Instant) -> bool {
        let since = match self.current {
            Some((current, since)) if current == shape => since,
            _ => now,
        };
        self.current = Some((shape, since));
        let remember = now.duration_since(since) >= REST_TIME
            && shape.restorable()
            && self.request.is_some_and(|request| !shape.fulfils(request));
        if remember {
            self.request = None;
            self.remembered = Some(shape);
        }
        remember
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn window(width: u32, height: u32) -> WindowShape {
        WindowShape {
            size: PhysicalSize::new(width, height),
            fullscreen: false,
        }
    }

    fn fullscreen(width: u32, height: u32) -> WindowShape {
        WindowShape {
            fullscreen: true,
            ..window(width, height)
        }
    }

    /// Memory of a window that has followed `request` for a while, and the time.
    fn settled(request: WindowShape) -> (WindowMemory, Instant) {
        let start = Instant::now();
        let mut memory = WindowMemory::default();
        assert!(!memory.observe(window(1000, 700), start));
        assert!(memory.request(request, start + REST_TIME * 2));
        assert!(!memory.observe(request, start + REST_TIME * 2));
        assert!(!memory.observe(request, start + REST_TIME * 4));
        (memory, start + REST_TIME * 4)
    }

    #[test]
    fn dragged_window_is_remembered_once_at_rest() {
        let (mut memory, mut now) = settled(window(2560, 1400));
        for width in 1000..1100 {
            now += REST_TIME / 20;
            assert!(!memory.observe(window(width, 700), now));
        }
        let left = window(1099, 700);
        assert!(!memory.observe(left, now + REST_TIME / 2));
        assert!(memory.observe(left, now + REST_TIME));
        assert!(!memory.observe(left, now + REST_TIME * 2));
    }

    #[test]
    fn request_for_the_remembered_size_does_not_undo_a_newer_one() {
        let (mut memory, now) = settled(window(2560, 1400));
        assert!(!memory.observe(window(1000, 700), now));
        assert!(memory.observe(window(1000, 700), now + REST_TIME));
        assert!(!memory.observe(window(1200, 800), now + REST_TIME));
        assert!(!memory.request(window(1000, 700), now + REST_TIME));
        // The newer size is next, and later requests count as usual.
        assert!(memory.observe(window(1200, 800), now + REST_TIME * 2));
        assert!(!memory.request(window(1200, 800), now + REST_TIME * 2));
        assert!(memory.request(window(1000, 700), now + REST_TIME * 3));
    }

    #[test]
    fn slow_window_system_gets_time_to_follow_a_request() {
        let (mut memory, now) = settled(window(1000, 700));
        assert!(memory.request(window(1200, 800), now));
        assert!(!memory.observe(window(1000, 700), now + REST_TIME / 2));
        assert!(!memory.observe(window(1200, 800), now + REST_TIME));
        assert!(!memory.observe(window(1200, 800), now + REST_TIME * 3));
    }

    #[test]
    fn fullscreen_is_remembered_but_keeps_the_size_chosen_for_it() {
        let (mut memory, now) = settled(window(1000, 700));
        assert!(!memory.observe(fullscreen(2560, 1440), now));
        assert!(memory.observe(fullscreen(2560, 1440), now + REST_TIME));

        let (mut memory, now) = settled(fullscreen(1920, 1080));
        assert!(!memory.observe(fullscreen(2560, 1440), now));
        assert!(!memory.observe(fullscreen(2560, 1440), now + REST_TIME * 2));
    }

    #[test]
    fn sizes_the_host_cannot_restore_are_not_remembered() {
        for (width, height) in [(0, 0), (700, 700), (1000, 500), (900, 1600)] {
            let (mut memory, now) = settled(window(1000, 700));
            assert!(!memory.observe(window(width, height), now));
            assert!(!memory.observe(window(width, height), now + REST_TIME * 2));
        }
    }
}
