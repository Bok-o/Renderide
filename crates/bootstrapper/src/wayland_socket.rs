//! A compositor-provided connection belongs to exactly one renderer.

#[derive(Debug, PartialEq)]
enum Launch {
    Inherit,
    Named,
    Unavailable,
}

fn launch(first: bool, named: bool) -> Launch {
    match (first, named) {
        (true, _) => Launch::Inherit,
        (false, true) => Launch::Named,
        (false, false) => Launch::Unavailable,
    }
}

#[test]
fn only_first_renderer_can_take_the_socket() {
    assert_eq!(launch(true, false), Launch::Inherit);
    assert_eq!(launch(true, true), Launch::Inherit);
    assert_eq!(launch(false, true), Launch::Named);
    assert_eq!(launch(false, false), Launch::Unavailable);
}

#[cfg(target_os = "linux")]
pub use linux::*;

#[cfg(target_os = "linux")]
mod linux {
    use super::{Launch, launch};
    use std::os::fd::{AsRawFd, FromRawFd, OwnedFd};
    use std::os::unix::process::CommandExt;
    use std::process::{Child, Command};
    use std::sync::{Mutex, OnceLock};
    use std::{env, io};

    // Remains initialized after handoff so dialogs stay suppressed.
    static SOCKET: OnceLock<Mutex<Option<OwnedFd>>> = OnceLock::new();

    pub(crate) fn reserved() -> bool {
        SOCKET.get().is_some()
    }

    /// Remove the one-shot connection from the default environment of all children.
    ///
    /// # Safety
    /// Call once, before threads or other descriptor users start. WAYLAND_SOCKET
    /// must designate an inherited descriptor owned exclusively by the launcher.
    pub unsafe fn reserve_wayland_socket() -> io::Result<bool> {
        let Some(value) = env::var_os("WAYLAND_SOCKET").filter(|v| !v.is_empty()) else {
            return Ok(false);
        };
        // SAFETY: caller guarantees single-threaded startup.
        unsafe { env::remove_var("WAYLAND_SOCKET") };
        let fd = value
            .to_str()
            .and_then(|s| s.parse::<i32>().ok())
            .filter(|&fd| fd >= 3)
            .ok_or_else(|| io::Error::other("expected an inherited fd above stderr"))?;
        // SAFETY: F_SETFD takes an integer flag and fails for invalid fds.
        if unsafe { libc::fcntl(fd, libc::F_SETFD, libc::FD_CLOEXEC) } == -1 {
            return Err(io::Error::last_os_error());
        }
        // SAFETY: validated open above, ownership transferred by the caller.
        let socket = unsafe { OwnedFd::from_raw_fd(fd) };
        if SOCKET.set(Mutex::new(Some(socket))).is_err() {
            return Err(io::Error::other("socket already reserved"));
        }
        Ok(true)
    }

    pub(crate) fn spawn_renderer(cmd: &mut Command) -> io::Result<Child> {
        let Some(slot) = SOCKET.get() else {
            return cmd.spawn();
        };
        let mut socket = slot
            .lock()
            .map_err(|error| io::Error::other(format!("socket lock poisoned: {error}")))?;
        let named = env::var_os("WAYLAND_DISPLAY").is_some_and(|v| !v.is_empty());
        let inherited = socket.as_ref().map(AsRawFd::as_raw_fd);
        match (inherited, launch(inherited.is_some(), named)) {
            (_, Launch::Named) => {
                drop(socket);
                logger::info!("Replacement renderer using named display without WAYLAND_SOCKET");
                cmd.env_remove("WAYLAND_SOCKET").spawn()
            }
            (Some(fd), Launch::Inherit) => {
                cmd.env("WAYLAND_SOCKET", fd.to_string());
                // SAFETY: only async-signal-safe fcntl runs after fork. The
                // guard holds the descriptor open through this one spawn.
                unsafe {
                    cmd.pre_exec(move || {
                        if libc::fcntl(fd, libc::F_SETFD, 0) == -1 {
                            return Err(io::Error::last_os_error());
                        }
                        Ok(())
                    });
                }
                let child = cmd.spawn()?;
                drop(socket.take());
                drop(socket);
                Ok(child)
            }
            _ => {
                drop(socket);
                let message = "Cannot restart renderer: WAYLAND_SOCKET was consumed and WAYLAND_DISPLAY is unset. Relaunch with a named Wayland display or window_backend=x11 and DISPLAY without WAYLAND_SOCKET.";
                logger::error!("{message}");
                Err(io::Error::other(message))
            }
        }
    }
}
