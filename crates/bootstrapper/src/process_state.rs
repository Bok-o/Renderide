//! Shared process slots used by watchdog and protocol threads.

use std::process::{Child, ExitStatus};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use crate::constants::CHILD_EXIT_POLL_INTERVAL;

/// The queue thread is the only writer of new generations. Keep the previous
/// child owned during spawn so a failed replacement can still tear it down.
struct SlotState<T> {
    child: Option<T>,
    generation: u64,
    replacing: bool,
}

impl<T> SlotState<T> {
    fn new(child: Option<T>) -> Self {
        Self {
            child,
            generation: 0,
            replacing: false,
        }
    }

    fn begin_replacement(&mut self, cancel: &AtomicBool) -> bool {
        if cancel.load(Ordering::SeqCst) {
            return false;
        }
        self.replacing = true;
        true
    }

    fn replace(&mut self, child: T) -> Option<T> {
        self.generation = self.generation.wrapping_add(1);
        self.replacing = false;
        self.child.replace(child)
    }

    fn cancel_if_current(&self, observed: u64, cancel: &AtomicBool) -> bool {
        if self.replacing || self.generation != observed || self.child.is_none() {
            return false;
        }
        !cancel.swap(true, Ordering::SeqCst)
    }
}

/// Thread-safe storage for one child process handle.
#[derive(Clone)]
pub(crate) struct SharedChildSlot {
    /// Synchronized child process handle storage.
    inner: Arc<Mutex<SlotState<Child>>>,
}

impl SharedChildSlot {
    /// Creates an empty process slot.
    pub(crate) fn empty() -> Self {
        Self {
            inner: Arc::new(Mutex::new(SlotState::new(None))),
        }
    }

    /// Creates a process slot containing an already spawned child.
    pub(crate) fn with_child(child: Child) -> Self {
        Self {
            inner: Arc::new(Mutex::new(SlotState::new(Some(child)))),
        }
    }

    /// Polls the current process without acting on the result.
    pub(crate) fn poll(&self) -> Result<ChildPoll, ChildSlotPoisoned> {
        self.poll_generation().map(|(_, poll)| poll)
    }

    /// Waits for the process to end by itself. Returns `false` when it is still running after
    /// `timeout` or once `stop` is set, and `true` when there is nothing left to wait for.
    pub(crate) fn wait_for_exit(&self, timeout: Duration, stop: &AtomicBool) -> bool {
        let start = Instant::now();
        loop {
            match self.poll() {
                Ok(ChildPoll::Missing | ChildPoll::Exited(_)) => return true,
                Ok(ChildPoll::Running) => {}
                Ok(ChildPoll::WaitError(_)) | Err(ChildSlotPoisoned) => return false,
            }
            if stop.load(Ordering::Relaxed) || start.elapsed() >= timeout {
                return false;
            }
            std::thread::sleep(CHILD_EXIT_POLL_INTERVAL);
        }
    }

    /// PID of the current process, also after it ended.
    #[cfg(target_os = "macos")]
    pub(crate) fn id(&self) -> Option<u32> {
        let guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        guard.child.as_ref().map(Child::id)
    }

    /// Asks a running process to end. Only Unix has a request a windowless process receives.
    #[cfg(unix)]
    pub(crate) fn request_exit(&self) {
        let mut guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(child) = guard.child.as_mut()
            && matches!(child.try_wait(), Ok(None))
            && let Ok(pid) = libc::pid_t::try_from(child.id())
        {
            // SAFETY: `kill` takes integers only. The child is not reaped yet, and the lock keeps
            // it that way, so the PID cannot belong to another process.
            unsafe { libc::kill(pid, libc::SIGTERM) };
        }
        drop(guard);
    }

    /// Snapshot the generation while polling its handle under the same lock.
    fn poll_generation(&self) -> Result<(u64, ChildPoll), ChildSlotPoisoned> {
        let mut guard = self.inner.lock().map_err(|_poisoned| ChildSlotPoisoned)?;
        let generation = guard.generation;
        let poll = match guard.child.as_mut() {
            Some(child) => match child.try_wait() {
                Ok(Some(status)) => ChildPoll::Exited(status),
                Ok(None) => ChildPoll::Running,
                Err(e) => ChildPoll::WaitError(e),
            },
            None => ChildPoll::Missing,
        };
        drop(guard);
        Ok((generation, poll))
    }

    /// Reserve the slot before doing any work to launch a replacement. If an
    /// exit already won the race, the queue must not start another renderer.
    pub(crate) fn begin_replacement(&self, cancel: &AtomicBool) -> Result<bool, ChildSlotPoisoned> {
        let mut guard = self.inner.lock().map_err(|_poisoned| ChildSlotPoisoned)?;
        Ok(guard.begin_replacement(cancel))
    }

    /// The generation check and cancellation share the same critical section
    /// as beginning a replacement and publishing its process handle.
    pub(crate) fn poll_renderer_exit(
        &self,
        cancel: &AtomicBool,
    ) -> Result<ChildPoll, ChildSlotPoisoned> {
        let (generation, poll) = self.poll_generation()?;
        if matches!(poll, ChildPoll::Exited(_) | ChildPoll::WaitError(_)) {
            let guard = self.inner.lock().map_err(|_poisoned| ChildSlotPoisoned)?;
            if !guard.cancel_if_current(generation, cancel) {
                return Ok(ChildPoll::Missing);
            }
        }
        Ok(poll)
    }

    /// Replaces the stored process and returns the previous process, if any.
    ///
    /// If the slot is poisoned, terminates the new process before returning an error.
    pub(crate) fn replace(&self, child: Child) -> Result<Option<Child>, ChildSlotPoisoned> {
        let Ok(mut guard) = self.inner.lock() else {
            terminate_child(child, "renderer");
            return Err(ChildSlotPoisoned);
        };
        Ok(guard.replace(child))
    }

    /// Recover the handle even on a poisoned slot and wait outside the lock.
    pub(crate) fn terminate(&self, name: &str) {
        let child = self
            .inner
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .child
            .take();
        if let Some(child) = child {
            terminate_child(child, name);
        }
    }
}

/// Reap a terminated process without blocking indefinitely if the kill failed.
pub(crate) fn terminate_child(mut child: Child, name: &str) {
    let pid = child.id();
    logger::info!("Terminating {name} PID {pid}");
    if let Err(e) = child.kill() {
        if !matches!(child.try_wait(), Ok(Some(_))) {
            logger::error!("Failed to terminate {name} PID {pid}: {e}");
        }
    } else if let Err(e) = child.wait() {
        logger::error!("Failed to reap {name} PID {pid}: {e}");
    }
}

/// Result of polling a child slot for process exit.
pub(crate) enum ChildPoll {
    /// No current child to report, including an exit superseded by a restart.
    Missing,
    /// The child is still running.
    Running,
    /// The child exited with the given status.
    Exited(ExitStatus),
    /// `Child::try_wait` failed.
    WaitError(std::io::Error),
}

/// Marker returned when a child-slot mutex is poisoned.
#[derive(Debug, Clone, Copy)]
pub(crate) struct ChildSlotPoisoned;

#[cfg(test)]
mod tests {
    use std::process::{Child, Command, Stdio};

    use super::{AtomicBool, ChildPoll, Ordering, SharedChildSlot, SlotState};

    #[test]
    fn empty_slot_polls_as_missing() {
        let slot = SharedChildSlot::empty();
        assert!(matches!(slot.poll(), Ok(ChildPoll::Missing)));
        let cancel = AtomicBool::new(false);
        assert!(matches!(
            slot.poll_renderer_exit(&cancel),
            Ok(ChildPoll::Missing)
        ));
        assert!(!cancel.load(Ordering::SeqCst));
    }

    #[test]
    fn exit_observed_before_restart_cannot_cancel_during_or_after_replacement() {
        let cancel = AtomicBool::new(false);
        let mut slot = SlotState::new(Some("old"));
        let observed = slot.generation;
        assert!(slot.begin_replacement(&cancel));
        assert!(!slot.cancel_if_current(observed, &cancel));
        assert_eq!(slot.replace("new"), Some("old"));
        assert!(!slot.cancel_if_current(observed, &cancel));
        assert!(!cancel.load(Ordering::SeqCst));
        assert!(slot.cancel_if_current(slot.generation, &cancel));
        assert!(cancel.load(Ordering::SeqCst));
    }

    #[test]
    fn current_exit_prevents_a_queued_restart_from_spawning() {
        let cancel = AtomicBool::new(false);
        let mut slot = SlotState::new(Some("current"));
        assert!(slot.cancel_if_current(slot.generation, &cancel));
        assert!(!slot.begin_replacement(&cancel));
        assert!(!slot.cancel_if_current(slot.generation, &cancel));
    }

    /// Make try_wait deterministic without polling sleeps or a renderer binary.
    fn exited_child() -> Child {
        let mut child = Command::new(std::env::current_exe().unwrap())
            .arg("--help")
            .stdout(Stdio::null())
            .spawn()
            .expect("spawn test binary");
        assert!(child.wait().unwrap().success());
        child
    }

    #[test]
    fn watchdog_ignores_retiring_child_and_observes_replacement_exit() {
        let cancel = AtomicBool::new(false);
        let slot = SharedChildSlot::empty();
        let first = exited_child();
        let old_pid = first.id();
        assert!(slot.begin_replacement(&cancel).unwrap());
        assert!(slot.replace(first).unwrap().is_none());

        assert!(slot.begin_replacement(&cancel).unwrap());
        assert!(matches!(
            slot.poll_renderer_exit(&cancel),
            Ok(ChildPoll::Missing)
        ));
        assert!(!cancel.load(Ordering::SeqCst));
        let mut previous = slot.replace(exited_child()).unwrap().expect("old child");
        assert_eq!(previous.id(), old_pid);
        assert!(previous.wait().unwrap().success());
        assert!(matches!(
            slot.poll_renderer_exit(&cancel),
            Ok(ChildPoll::Exited(_))
        ));
        assert!(cancel.load(Ordering::SeqCst));
        assert!(!slot.begin_replacement(&cancel).unwrap());
    }
}
