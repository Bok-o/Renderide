//! Two-phase stack-trace capture for fatal crashes on Linux and Windows.
//!
//! Phase 1 walks frames via [`backtrace::trace_unsynchronized`] and formats hex instruction
//! pointers into a stack-local buffer (signal-safe, allocation-free). Phase 2 best-effort
//! symbolicates through [`backtrace::resolve`] (heap-allocating). Windows does that in the crash
//! callback under [`std::panic::catch_unwind`], Linux on the thread of
//! [`super::symbolicator`]. macOS is excluded: the Mach exception callback runs on a dedicated
//! thread, so a plain `trace` would walk the wrong stack.

use core::ffi::c_void;
use std::sync::atomic::{AtomicBool, Ordering};

use super::format::{write_decimal, write_hex_fixed};

/// Upper bound on captured stack frames per fatal crash.
///
/// Sized to cover realistic render-graph depths while keeping the Phase 1 hex buffer under
/// 2 KB and the capture itself on the alternate signal stack.
pub(super) const MAX_FRAMES: usize = 64;

/// Byte capacity of the stack-allocated buffer used by [`format_frames_hex`].
///
/// Holds [`MAX_FRAMES`] lines of `"  0x"` + 16 hex digits + newline (~=1.3 KB) plus the
/// `"STACK (N frames):\n"` header with headroom.
const HEX_BUF_LEN: usize = 2048;

/// Reentry guard for fatal-crash stack-trace collection.
///
/// [`write_stack_trace`] `compare_exchange`s this to `true` before doing any trace work; a
/// secondary fault inside [`write_symbols`] would find it already set and fall through
/// without attempting a nested capture. The flag is never cleared -- by the time it is set,
/// the process is about to terminate.
static CRASH_REENTRY: AtomicBool = AtomicBool::new(false);

/// Captures and emits a stack trace through the caller-supplied writer.
///
/// Phase 1 writes a signal-safe hex instruction-pointer list from a fixed stack buffer. Phase 2
/// adds the names. On Windows it is wrapped in [`std::panic::catch_unwind`] so an unrelated
/// fault inside symbolication cannot propagate back into the crash handler.
///
/// On reentry (another fault inside Phase 2), the guard short-circuits and the function
/// returns immediately.
pub(super) fn write_stack_trace<F>(write_all: F)
where
    F: Fn(&[u8]),
{
    if CRASH_REENTRY
        .compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
        .is_err()
    {
        return;
    }
    let mut ips: [*mut c_void; MAX_FRAMES] = [core::ptr::null_mut(); MAX_FRAMES];
    // SAFETY: `CRASH_REENTRY` was just set to `true`; no other thread can drive
    // `backtrace::trace_unsynchronized` concurrently via this handler for the lifetime of
    // the process.
    let n = unsafe { capture_frame_ips(&mut ips) };
    let mut hex_buf = [0u8; HEX_BUF_LEN];
    let hex_n = format_frames_hex(&ips[..n], &mut hex_buf);
    write_all(&hex_buf[..hex_n]);

    #[cfg(any(target_os = "linux", target_os = "android"))]
    super::symbolicator::name_frames(&ips[..n]);
    #[cfg(windows)]
    let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        write_symbols(&ips[..n], &write_all);
    }));
}

/// Walks the current thread's stack and stores up to [`MAX_FRAMES`] instruction pointers
/// into `out`, returning the count captured.
///
/// Uses [`backtrace::trace_unsynchronized`] so no locks are taken. No heap allocation; safe
/// to invoke from a crash handler when paired with [`CRASH_REENTRY`].
///
/// # Safety
///
/// Caller must ensure no other thread is unwinding concurrently through the `backtrace`
/// crate's globals. In the crash-handler path, [`CRASH_REENTRY`] enforces this for the
/// process lifetime.
unsafe fn capture_frame_ips(out: &mut [*mut c_void; MAX_FRAMES]) -> usize {
    let mut n = 0usize;
    // SAFETY: see function contract; the caller guarantees no concurrent unwinding.
    unsafe {
        backtrace::trace_unsynchronized(|frame| {
            if n < out.len() {
                out[n] = frame.ip();
                n += 1;
                true
            } else {
                false
            }
        });
    };
    n
}

/// Formats captured instruction pointers as `STACK (<n> frames):\n  0x...\n...` into a
/// caller-provided stack buffer. Returns bytes written; silently stops if the buffer would
/// overflow.
fn format_frames_hex(ips: &[*mut c_void], out: &mut [u8; HEX_BUF_LEN]) -> usize {
    const HDR_PREFIX: &[u8] = b"STACK (";
    const HDR_SUFFIX: &[u8] = b" frames):\n";
    const LINE_PREFIX: &[u8] = b"  0x";
    const LINE_SUFFIX: &[u8] = b"\n";
    const HEX_DIGITS: usize = 16;

    let mut w = 0usize;
    if w + HDR_PREFIX.len() > out.len() {
        return 0;
    }
    out[w..w + HDR_PREFIX.len()].copy_from_slice(HDR_PREFIX);
    w += HDR_PREFIX.len();
    w += write_decimal(ips.len() as u64, &mut out[w..]);
    if w + HDR_SUFFIX.len() > out.len() {
        return w;
    }
    out[w..w + HDR_SUFFIX.len()].copy_from_slice(HDR_SUFFIX);
    w += HDR_SUFFIX.len();

    for ip in ips {
        if w + LINE_PREFIX.len() + HEX_DIGITS + LINE_SUFFIX.len() > out.len() {
            break;
        }
        out[w..w + LINE_PREFIX.len()].copy_from_slice(LINE_PREFIX);
        w += LINE_PREFIX.len();
        w += write_hex_fixed::<16>(*ip as u64, &mut out[w..]);
        out[w..w + LINE_SUFFIX.len()].copy_from_slice(LINE_SUFFIX);
        w += LINE_SUFFIX.len();
    }
    w
}

/// Best-effort symbolicated trace as `SYMBOLS:\n  #NN <name> at <file>:<line>\n...`.
///
/// Allocates freely through [`backtrace::resolve`]. A fault in there (corrupt heap, exhausted
/// stack) must not recurse into the crash handler, which [`CRASH_REENTRY`] prevents. Each frame
/// goes out on its own, so the ones before such a fault are kept. If symbolication finds no name
/// for a frame, the line records `<no symbol>` so the indices still line up with the hex output
/// above.
pub(super) fn write_symbols(ips: &[*mut c_void], write_all: impl Fn(&[u8])) {
    use std::fmt::Write;

    write_all(b"SYMBOLS:\n");
    let mut out = String::with_capacity(256);
    for (idx, ip) in ips.iter().enumerate() {
        out.clear();
        backtrace::resolve(*ip, |sym| {
            let _ = write!(out, "  #{idx:02} ");
            match sym.name() {
                Some(name) => {
                    let _ = write!(out, "{name}");
                }
                None => {
                    out.push_str("???");
                }
            }
            if let Some(file) = sym.filename() {
                let _ = write!(out, " at {}", file.display());
                if let Some(line) = sym.lineno() {
                    let _ = write!(out, ":{line}");
                }
            }
            out.push('\n');
        });
        if out.is_empty() {
            let _ = write!(out, "  #{idx:02} <no symbol>");
            #[cfg(any(target_os = "linux", target_os = "android"))]
            append_module(*ip, &mut out);
            out.push('\n');
        }
        write_all(out.as_bytes());
    }
}

/// Appends the loaded file that contains `ip` and the offset in it.
///
/// Closed graphics drivers have no names for most of their code, but the file tells whose it is.
#[cfg(any(target_os = "linux", target_os = "android"))]
fn append_module(ip: *mut c_void, out: &mut String) {
    use std::fmt::Write;

    // SAFETY: `Dl_info` holds only pointers, for which all-zero is a valid bit pattern.
    let mut info: libc::Dl_info = unsafe { core::mem::zeroed() };
    // SAFETY: `dladdr` only compares `ip` with the loaded files and writes to `info`.
    if unsafe { libc::dladdr(ip, &raw mut info) } == 0 || info.dli_fname.is_null() {
        return;
    }
    // SAFETY: after success `dli_fname` is the loader's NUL-terminated name of a file that
    // contains code of the crashed stack, so it stays loaded.
    let path = unsafe { core::ffi::CStr::from_ptr(info.dli_fname) }.to_string_lossy();
    let file = path.rsplit('/').next().unwrap_or_default();
    let offset = (ip as usize).wrapping_sub(info.dli_fbase as usize);
    let _ = write!(out, " in {file}+0x{offset:X}");
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn format_frames_hex_shape() {
        let ips: [*mut c_void; 3] = [
            0xDEAD_BEEF_CAFE_BABE_u64 as *mut _,
            0x0123_4567_89AB_CDEF_u64 as *mut _,
            0xFFFF_FFFF_FFFF_FFFF_u64 as *mut _,
        ];
        let mut out = [0u8; HEX_BUF_LEN];
        let n = format_frames_hex(&ips, &mut out);
        let s = std::str::from_utf8(&out[..n]).expect("utf8");
        assert!(s.starts_with("STACK (3 frames):\n"), "header: {s:?}");
        assert!(s.contains("  0xDEADBEEFCAFEBABE\n"));
        assert!(s.contains("  0x0123456789ABCDEF\n"));
        assert!(s.contains("  0xFFFFFFFFFFFFFFFF\n"));
        assert!(s.ends_with('\n'));
    }

    #[test]
    fn reentry_guard_blocks_second_entry() {
        use std::cell::Cell;

        let count = Cell::new(0usize);
        write_stack_trace(|_chunk| {
            count.set(count.get() + 1);
        });
        let first = count.get();
        write_stack_trace(|_chunk| {
            count.set(count.get() + 1);
        });
        let second = count.get();

        assert!(
            first >= 1,
            "first call should have written at least the Phase 1 hex block"
        );
        assert_eq!(
            first, second,
            "second call should be blocked by the reentry guard"
        );
    }

    #[test]
    fn symbols_name_the_function_or_the_file() {
        use std::cell::RefCell;

        let mut ips = Vec::new();
        backtrace::trace(|frame| {
            ips.push(frame.ip());
            true
        });
        ips.push(core::ptr::null_mut());

        let captured: RefCell<Vec<u8>> = RefCell::new(Vec::new());
        write_symbols(&ips, |chunk| {
            captured.borrow_mut().extend_from_slice(chunk);
        });
        let text = String::from_utf8(captured.into_inner()).expect("utf8");
        assert!(text.starts_with("SYMBOLS:\n  #00 "), "{text}");
        assert!(text.contains("symbols_name_the_function"), "{text}");
        assert!(text.ends_with(" <no symbol>\n"), "{text}");

        #[cfg(any(target_os = "linux", target_os = "android"))]
        {
            let mut module = String::new();
            append_module(ips[0], &mut module);
            assert!(module.starts_with(" in renderide"), "{module}");
            assert!(module.contains("+0x"), "{module}");
        }
    }
}
