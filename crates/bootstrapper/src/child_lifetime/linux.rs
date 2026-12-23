//! Linux: `PR_SET_PDEATHSIG` so children receive `SIGTERM` when the bootstrapper exits.

use std::io;
use std::os::fd::{AsRawFd, FromRawFd, OwnedFd, RawFd};
use std::os::unix::process::CommandExt;
use std::process::{Child, Command};
use std::sync::Mutex;

/// Applies the parent-death signal in [`Self::prepare_command`] and holds adopted processes.
pub(super) struct PlatformGroup {
    /// A pidfd stays tied to one process, so a reused PID is never hit.
    adopted: Mutex<Vec<OwnedFd>>,
}

impl PlatformGroup {
    /// Always succeeds (no resources).
    pub(super) const fn new() -> io::Result<Self> {
        Ok(Self {
            adopted: Mutex::new(Vec::new()),
        })
    }

    /// Requests `SIGTERM` when the parent (bootstrapper) exits.
    pub(super) fn prepare_command(&self, cmd: &mut Command) {
        apply_parent_death_signal(cmd);
    }

    /// No PID tracking on Linux (kernel handles parent death).
    pub(super) const fn register_spawned(&self, _child: &Child) -> io::Result<()> {
        Ok(())
    }

    /// Kills the process when this group is dropped.
    pub(super) fn adopt(&self, pid: u32) -> io::Result<()> {
        let pid = libc::pid_t::try_from(pid).map_err(io::Error::other)?;
        // SAFETY: `pidfd_open` takes integers only and returns a new descriptor or -1.
        let fd = unsafe { libc::syscall(libc::SYS_pidfd_open, pid, 0) };
        if fd < 0 {
            return Err(io::Error::last_os_error());
        }
        let fd = RawFd::try_from(fd).map_err(io::Error::other)?;
        // SAFETY: the kernel just created this descriptor and nothing else owns it.
        let fd = unsafe { OwnedFd::from_raw_fd(fd) };
        self.adopted
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .push(fd);
        Ok(())
    }
}

impl Drop for PlatformGroup {
    fn drop(&mut self) {
        let adopted = self.adopted.get_mut().unwrap_or_else(|e| e.into_inner());
        for process in adopted.drain(..) {
            // SAFETY: the descriptor is open for this call. A null `siginfo_t` means plain `kill`.
            let sent = unsafe {
                libc::syscall(
                    libc::SYS_pidfd_send_signal,
                    process.as_raw_fd(),
                    libc::SIGKILL,
                    std::ptr::null::<libc::siginfo_t>(),
                    0,
                )
            };
            if sent == 0 {
                logger::info!("Ended a helper process of the Host");
            }
        }
    }
}

fn apply_parent_death_signal(cmd: &mut Command) {
    // SAFETY: `pre_exec` runs in the child after `fork` and before `exec`; `prctl` only affects the child.
    unsafe {
        cmd.pre_exec(|| {
            if libc::prctl(libc::PR_SET_PDEATHSIG, libc::SIGTERM) != 0 {
                return Err(io::Error::last_os_error());
            }
            Ok(())
        });
    }
}
