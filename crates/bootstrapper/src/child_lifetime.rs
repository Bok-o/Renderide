//! Ties child processes to bootstrapper lifetime (job object on Windows, `PR_SET_PDEATHSIG` on Linux,
//! tracked PIDs + `SIGINT`/`SIGTERM`/`SIGKILL` on macOS).
//!
//! On **macOS** there is no `PR_SET_PDEATHSIG` or job object. [`ChildLifetimeGroup`] records each
//! direct child PID from [`Self::register_spawned`] and [`Self::shutdown_tracked_children`] sends
//! `SIGINT` first (so the engine can treat shutdown like Ctrl+C and flush logs), then `SIGTERM`,
//! then `SIGKILL` after a grace period. [`std::sync::Arc`]-shared [`Drop`] on the macOS backend runs the
//! same cleanup so panics or abrupt exits still attempt to tear down children (does not cover
//! `SIGKILL` of the bootstrapper itself).

#[cfg(all(unix, not(windows), not(target_os = "macos"), target_os = "linux"))]
mod linux;
#[cfg(target_os = "macos")]
mod macos;
#[cfg(all(unix, not(windows), not(target_os = "macos"), not(target_os = "linux")))]
mod other;
#[cfg(windows)]
mod windows;

#[cfg(windows)]
type Inner = windows::PlatformGroup;
#[cfg(target_os = "macos")]
type Inner = macos::PlatformGroup;
#[cfg(all(unix, not(windows), not(target_os = "macos"), target_os = "linux"))]
type Inner = linux::PlatformGroup;
#[cfg(all(unix, not(windows), not(target_os = "macos"), not(target_os = "linux")))]
type Inner = other::PlatformGroup;

use std::io;
use std::process::{Child, Command};

use crate::process_state::terminate_child;

/// Holds OS resources so direct children are terminated when the bootstrapper exits unexpectedly.
pub struct ChildLifetimeGroup(Inner);

impl ChildLifetimeGroup {
    /// Creates a lifetime group (job object on Windows, PID list on macOS, otherwise empty).
    pub(crate) fn new() -> io::Result<Self> {
        Ok(Self(Inner::new()?))
    }

    /// Applies platform-specific options so the child exits when the bootstrapper dies (where supported).
    pub(crate) fn prepare_command(&self, cmd: &mut Command) {
        self.0.prepare_command(cmd);
    }

    /// Transfers ownership back to the caller only after successful registration.
    pub(crate) fn register_spawned(&self, child: Child, name: &str) -> io::Result<Child> {
        let pid = child.id();
        register_or_terminate(
            child,
            |child| self.0.register_spawned(child),
            |child| terminate_child(child, name),
        )
        .map_err(|e| {
            io::Error::new(
                e.kind(),
                format!(
                    "Could not register {name} PID {pid} for process cleanup ({e}). Check the launcher's process permissions."
                ),
            )
        })
    }

    /// Ends `pid` with this group although the launcher did not start it.
    ///
    /// The Host starts its helpers itself and names them with `KILLONSHUTDOWN`.
    pub(crate) fn adopt(&self, pid: u32) -> io::Result<()> {
        if pid <= 1 || pid == std::process::id() {
            return Err(io::Error::from(io::ErrorKind::InvalidInput));
        }
        self.0.adopt(pid)
    }

    /// Forgets a registered child after it was reaped, because its PID can be reused.
    #[cfg(target_os = "macos")]
    pub(crate) fn release(&self, pid: u32) {
        self.0.release(pid);
    }

    /// Sends `SIGINT`, then `SIGTERM`, then `SIGKILL` after grace periods, to every PID registered via [`Self::register_spawned`].
    ///
    /// `SIGINT` is sent first so children can run the same path as interactive Ctrl+C (e.g. flush
    /// logging); `SIGTERM` follows if the process is still running.
    ///
    /// Idempotent: clears the tracking list on first run; later calls are no-ops until new children register.
    #[cfg(target_os = "macos")]
    pub fn shutdown_tracked_children(&self) {
        self.0.shutdown();
    }
}

/// A rejected child is outside the lifetime group and needs explicit teardown.
fn register_or_terminate<T>(
    child: T,
    register: impl FnOnce(&T) -> io::Result<()>,
    terminate: impl FnOnce(T),
) -> io::Result<T> {
    if let Err(error) = register(&child) {
        terminate(child);
        return Err(error);
    }
    Ok(child)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn child_lifetime_group_new_succeeds() {
        let g = ChildLifetimeGroup::new();
        assert!(g.is_ok(), "{:?}", g.err());
    }

    #[test]
    fn registration_failure_terminates_the_untracked_child_and_returns_the_cause() {
        let mut terminated = None;
        let error = register_or_terminate(
            42,
            |_| Err(io::Error::from(io::ErrorKind::PermissionDenied)),
            |pid| terminated = Some(pid),
        )
        .expect_err("registration should fail");
        assert_eq!(error.kind(), io::ErrorKind::PermissionDenied);
        assert_eq!(terminated, Some(42));
    }

    #[test]
    fn adopting_the_launcher_or_init_is_refused() {
        let g = ChildLifetimeGroup::new().expect("group");
        for pid in [0, 1, std::process::id()] {
            assert!(g.adopt(pid).is_err(), "{pid}");
        }
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn adopted_process_ends_with_the_group() {
        use std::os::unix::process::ExitStatusExt;
        let g = ChildLifetimeGroup::new().expect("group");
        let mut helper = Command::new("sleep").arg("60").spawn().expect("spawn");
        g.adopt(helper.id()).expect("adopt");
        assert!(helper.try_wait().expect("poll").is_none());
        drop(g);
        assert_eq!(helper.wait().expect("wait").signal(), Some(libc::SIGKILL));
    }

    #[cfg(unix)]
    #[test]
    fn prepare_command_true_round_trip() {
        let g = ChildLifetimeGroup::new().expect("group");
        let mut cmd = Command::new("true");
        g.prepare_command(&mut cmd);
        assert!(cmd.status().expect("status").success());
    }

    #[cfg(windows)]
    #[test]
    fn prepare_command_cmd_round_trip() {
        let g = ChildLifetimeGroup::new().expect("group");
        let mut cmd = Command::new("cmd.exe");
        cmd.arg("/c").arg("exit").arg("0");
        g.prepare_command(&mut cmd);
        assert!(cmd.status().expect("status").success());
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn shutdown_tracked_children_empty_no_panic() {
        let g = ChildLifetimeGroup::new().expect("group");
        g.shutdown_tracked_children();
    }

    #[cfg(unix)]
    #[test]
    fn register_spawned_with_exiting_child() {
        let g = ChildLifetimeGroup::new().expect("group");
        let mut cmd = Command::new("true");
        g.prepare_command(&mut cmd);
        let child = cmd.spawn().expect("spawn");
        if let Ok(mut child) = g.register_spawned(child, "test child") {
            let _ = child.wait();
        }
    }

    #[cfg(windows)]
    #[test]
    fn register_spawned_with_exiting_child_windows() {
        let g = ChildLifetimeGroup::new().expect("group");
        let mut cmd = Command::new("cmd.exe");
        cmd.arg("/c").arg("exit").arg("0");
        g.prepare_command(&mut cmd);
        let child = cmd.spawn().expect("spawn");
        if let Ok(mut child) = g.register_spawned(child, "test child") {
            let _ = child.wait();
        }
    }
}
