//! Unix install path: opens the log fd, duplicates the preserved terminal stderr fd, starts the
//! thread that names stack frames on Linux/Android, and attaches the crash handler with a
//! signal-safe callback.

use std::path::Path;
use std::sync::OnceLock;

use crash_handler::{CrashEventResult, CrashHandler};

use super::format::format_fatal_line_unix;
#[cfg(any(target_os = "linux", target_os = "android"))]
use super::stack_trace::write_stack_trace;

/// Global state for raw [`libc::write`] targets (log file + optional terminal duplicate).
struct UnixCrashFds {
    /// Dedicated append fd for the renderer log file.
    log_fd: std::os::unix::io::RawFd,
    /// Optional duplicate of the launching terminal stderr, used for tee output.
    term_fd: Option<std::os::unix::io::RawFd>,
    /// Preformatted final line pointing at the shared logs root.
    log_directory_footer: Box<[u8]>,
}

static UNIX_CRASH_FDS: OnceLock<UnixCrashFds> = OnceLock::new();

/// Opens the log fd, duplicates the preserved terminal stderr fd for tee output, starts the
/// thread that names stack frames on Linux/Android, and attaches [`crash_handler::CrashHandler`].
pub(super) fn install_impl(log_path: &Path) -> Result<(), String> {
    use std::fs::OpenOptions;
    use std::os::unix::io::IntoRawFd;

    let log_f = OpenOptions::new()
        .create(true)
        .append(true)
        .open(log_path)
        .map_err(|e| e.to_string())?;
    let log_fd = log_f.into_raw_fd();
    let term_fd =
        crate::native_stdio::duplicate_preserved_stderr_raw_fd().map(IntoRawFd::into_raw_fd);
    let log_directory_footer = super::log_directory_footer_bytes();

    UNIX_CRASH_FDS
        .set(UnixCrashFds {
            log_fd,
            term_fd,
            log_directory_footer,
        })
        .map_err(|_e| "fatal crash log fds already installed".to_string())?;

    #[cfg(any(target_os = "linux", target_os = "android"))]
    if let Err(e) = super::symbolicator::start(|chunk| {
        if let Some(fds) = UNIX_CRASH_FDS.get() {
            fds.write_all(chunk);
        }
    }) {
        logger::warn!("Fatal crashes are logged without function names: {e}");
    }

    // SAFETY: `CrashHandler::attach` installs a process-wide signal handler; the closure only
    // calls async-signal-safe operations (`libc::write`, `__errno_location`) and touches global
    // state via a `OnceLock`. Invoked once during process startup; the handle is `mem::forget`ed
    // below so the handler stays installed for the process lifetime.
    let handler = unsafe {
        CrashHandler::attach(crash_handler::make_crash_event(|ctx| {
            let mut buf = [0u8; 224];
            let n = format_fatal_line_unix(ctx, &mut buf);
            let data = &buf[..n];
            if let Some(fds) = UNIX_CRASH_FDS.get() {
                fds.write_all(data);
                let mut context_buf = [0u8; 512];
                let context_n = crate::crash_context::write_minimal_snapshot(&mut context_buf);
                fds.write_all(&context_buf[..context_n]);
                #[cfg(any(target_os = "linux", target_os = "android"))]
                write_stack_trace(|chunk| fds.write_all(chunk));
                fds.write_all(&fds.log_directory_footer);
            }
            CrashEventResult::from(false)
        }))
        .map_err(|e| e.to_string())?
    };
    #[expect(
        clippy::mem_forget,
        reason = "handler must stay installed for the process lifetime; see SAFETY comment above"
    )]
    std::mem::forget(handler);
    Ok(())
}

impl UnixCrashFds {
    fn write_all(&self, data: &[u8]) {
        // SAFETY: called from inside the signal handler; only uses async-signal-safe `libc::write`.
        // The `RawFd` values were obtained from `File::into_raw_fd` / `OwnedFd::into_raw_fd` at
        // install time and remain valid for the process lifetime (never closed).
        unsafe {
            let remainder = write_loop_fd(self.log_fd, data);
            if !remainder.is_empty() {
                let _pipe_remainder = write_loop_fd(libc::STDERR_FILENO, remainder);
                let _ = _pipe_remainder;
            }
            if let Some(fd) = self.term_fd {
                let _ = write_loop_fd(fd, data);
            }
        }
    }
}

/// Writes as much as possible to `fd`. Returns the **suffix of `data` that was not written** (empty
/// on full success). Retries on **`EINTR`** only.
///
/// # Safety
///
/// `fd` must be an open file descriptor valid for `write(2)` for the duration of the call. Uses
/// only async-signal-safe operations so it is callable from a crash signal handler.
unsafe fn write_loop_fd(fd: std::os::unix::io::RawFd, mut data: &[u8]) -> &[u8] {
    while !data.is_empty() {
        // SAFETY: see the function contract above -- `fd` is a valid open descriptor for write(2);
        // `errno_value()` only reads the thread-local errno pointer.
        let n = unsafe { libc::write(fd, data.as_ptr().cast(), data.len()) };
        if n < 0 {
            // SAFETY: reads the thread-local errno pointer per `errno_value`'s contract.
            if unsafe { errno_value() } == libc::EINTR {
                continue;
            }
            return data;
        }
        if n == 0 {
            return data;
        }
        data = &data[n as usize..];
    }
    &[]
}

/// Reads `errno` after a failed libc call (async-signal-safe on POSIX).
///
/// # Safety
///
/// Dereferences the thread-local errno pointer returned by libc. The pointer is guaranteed by
/// POSIX to be valid for the lifetime of the thread; callers must not retain the reference.
#[inline]
unsafe fn errno_value() -> libc::c_int {
    // SAFETY: see the function contract above -- the thread-local errno pointer is always valid.
    #[cfg(any(target_os = "linux", target_os = "android"))]
    unsafe {
        *libc::__errno_location()
    }
    #[cfg(target_os = "macos")]
    // SAFETY: `__error()` is the per-thread errno pointer on macOS; valid for the calling thread's lifetime.
    unsafe {
        *libc::__error()
    }
    #[cfg(all(
        unix,
        not(any(target_os = "linux", target_os = "android", target_os = "macos"))
    ))]
    // SAFETY: same contract as the Linux `__errno_location` branch; valid per-thread storage.
    unsafe {
        *libc::__errno_location()
    }
}
