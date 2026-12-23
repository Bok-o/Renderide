//! Thread that names the stack frames of a fatal signal.
//!
//! The signal handler runs on the alternate stack of the crashed thread. Its usual 16 KB are too
//! little for the DWARF parser inside [`backtrace::resolve`], and the crashed thread may hold an
//! allocator or loader lock. So the lookup runs on a thread that was started in advance, and the
//! handler waits for it only for a limited time.

use std::ffi::c_void;
use std::io::{PipeReader, PipeWriter, Read, Write};
use std::os::fd::AsRawFd;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicPtr, AtomicUsize, Ordering};

use super::stack_trace::{MAX_FRAMES, write_symbols};

/// Longest time the lookup may keep a crashed process alive.
const TIMEOUT_MS: libc::c_int = 10_000;

/// Instruction pointers of the crashed thread.
static FRAMES: [AtomicPtr<c_void>; MAX_FRAMES] =
    [const { AtomicPtr::new(core::ptr::null_mut()) }; MAX_FRAMES];

/// Number of valid entries in [`FRAMES`].
static FRAME_COUNT: AtomicUsize = AtomicUsize::new(0);

/// The signal handler's ends of the two pipes shared with the thread.
struct Handoff {
    /// One byte in here starts the lookup.
    start: PipeWriter,
    /// Becomes readable when the lookup is over.
    done: PipeReader,
}

static HANDOFF: OnceLock<Handoff> = OnceLock::new();

/// Starts the thread, which passes the names to `write_all` once a crash happens.
pub(super) fn start(write_all: fn(&[u8])) -> std::io::Result<()> {
    let (mut start_rx, start) = std::io::pipe()?;
    let (done, mut done_tx) = std::io::pipe()?;
    std::thread::Builder::new()
        .name("crash-symbols".to_owned())
        .spawn(move || {
            let mut byte = [0u8];
            if start_rx.read_exact(&mut byte).is_err() {
                return;
            }
            let count = FRAME_COUNT.load(Ordering::Acquire);
            let ips: Vec<*mut c_void> = FRAMES[..count]
                .iter()
                .map(|ip| ip.load(Ordering::Relaxed))
                .collect();
            write_symbols(&ips, write_all);
            let _ = done_tx.write_all(&byte);
        })?;
    let _ = HANDOFF.set(Handoff { start, done });
    Ok(())
}

/// Lets the thread name `ips` and waits until it is done or the time is up.
///
/// Called from the signal handler, so everything in here is async-signal-safe. If the lookup
/// itself crashes, its signal waits for the running handler and the time limit ends the wait.
pub(super) fn name_frames(ips: &[*mut c_void]) {
    let Some(handoff) = HANDOFF.get() else {
        return;
    };
    for (slot, ip) in FRAMES.iter().zip(ips) {
        slot.store(*ip, Ordering::Relaxed);
    }
    FRAME_COUNT.store(ips.len().min(MAX_FRAMES), Ordering::Release);
    if (&handoff.start).write_all(&[1]).is_err() {
        return;
    }
    let mut done = libc::pollfd {
        fd: handoff.done.as_raw_fd(),
        events: libc::POLLIN,
        revents: 0,
    };
    // SAFETY: `done` is one valid entry, and its descriptor stays open in `HANDOFF`.
    while unsafe { libc::poll(&raw mut done, 1, TIMEOUT_MS) } < 0
        && std::io::Error::last_os_error().kind() == std::io::ErrorKind::Interrupted
    {}
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Mutex;

    static WRITTEN: Mutex<Vec<u8>> = Mutex::new(Vec::new());

    #[test]
    fn frames_are_named_before_the_handler_goes_on() {
        let mut ips = Vec::new();
        backtrace::trace(|frame| {
            ips.push(frame.ip());
            true
        });
        start(|chunk| WRITTEN.lock().expect("lock").extend_from_slice(chunk)).expect("start");

        name_frames(&ips);

        let text = String::from_utf8(WRITTEN.lock().expect("lock").clone()).expect("utf8");
        assert!(text.contains("frames_are_named_before"), "{text}");
    }
}
