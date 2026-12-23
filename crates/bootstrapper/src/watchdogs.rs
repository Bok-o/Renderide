//! Process and heartbeat watchdog threads for the bootstrap sequence.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::JoinHandle;
use std::time::Instant;

use crate::config::ResoBootConfig;
use crate::constants::{
    HEARTBEAT_REFRESH_TIMEOUT_SECS, host_exit_watcher_poll_interval,
    renderer_exit_watcher_poll_interval, watchdog_poll_interval,
};
use crate::process_state::{ChildPoll, SharedChildSlot};

/// Watchdog thread handles kept alive for the duration of a bootstrap run.
pub(crate) struct WatchdogHandles {
    /// IPC heartbeat timeout watcher.
    _heartbeat: JoinHandle<()>,
    /// Host process exit watcher, disabled in Wine mode.
    _host_exit: Option<JoinHandle<()>>,
    /// Renderer process exit watcher.
    _renderer_exit: JoinHandle<()>,
}

/// Spawns heartbeat, optional Host exit, and renderer exit watchdogs.
pub(crate) fn spawn_watchdogs(
    config: &ResoBootConfig,
    cancel: Arc<AtomicBool>,
    heartbeat_deadline: Arc<Mutex<Instant>>,
    host_child: SharedChildSlot,
    renderer_child: SharedChildSlot,
    log_timestamp: String,
) -> WatchdogHandles {
    // In Wine mode the child is a shell wrapper, so only the heartbeat tells when the Host is gone.
    let session = (!config.is_wine).then(|| renderer_child.clone());
    let heartbeat = spawn_heartbeat_watchdog(
        Arc::clone(&cancel),
        Arc::clone(&heartbeat_deadline),
        session,
    );

    let host_exit = if config.is_wine {
        logger::info!("Wine mode: Host exit watcher disabled (child is shell wrapper)");
        None
    } else {
        logger::info!("Process watcher: cancel when Host process exits");
        Some(spawn_host_exit_watcher(
            host_child.clone(),
            Arc::clone(&cancel),
            log_timestamp,
        ))
    };

    let renderer_exit =
        spawn_renderer_exit_watcher(renderer_child, host_child, Arc::clone(&cancel));

    WatchdogHandles {
        _heartbeat: heartbeat,
        _host_exit: host_exit,
        _renderer_exit: renderer_exit,
    }
}

/// Thread: sets `cancel` when the IPC heartbeat deadline passes without refresh.
///
/// While the renderer in `session` runs, a missed deadline is only logged. Both processes are
/// watched directly then, and ending the launcher would end a game that recovers from a long stall.
fn spawn_heartbeat_watchdog(
    cancel: Arc<AtomicBool>,
    heartbeat_deadline: Arc<Mutex<Instant>>,
    session: Option<SharedChildSlot>,
) -> JoinHandle<()> {
    std::thread::spawn(move || {
        let start = Instant::now();
        let mut stalled = false;
        while !cancel.load(Ordering::Relaxed) {
            std::thread::sleep(watchdog_poll_interval());
            let Ok(deadline) = heartbeat_deadline.lock().map(|deadline| *deadline) else {
                logger::error!(
                    "heartbeat watchdog: deadline mutex poisoned, terminating watchdog and signalling cancel"
                );
                cancel.store(true, Ordering::SeqCst);
                break;
            };
            let overdue = Instant::now().saturating_duration_since(deadline);
            if overdue.is_zero() {
                if std::mem::take(&mut stalled) {
                    logger::info!("The Host sends heartbeats again");
                }
                continue;
            }
            if session
                .as_ref()
                .is_some_and(|renderer| matches!(renderer.poll(), Ok(ChildPoll::Running)))
            {
                if !std::mem::replace(&mut stalled, true) {
                    logger::warn!(
                        "No heartbeat from the Host for {HEARTBEAT_REFRESH_TIMEOUT_SECS} s. Its process still runs, so the session continues."
                    );
                }
                continue;
            }
            logger::warn!(
                "Bootstrapper messaging timeout: elapsed_s={:.3} overdue_ms={}",
                start.elapsed().as_secs_f64(),
                overdue.as_millis()
            );
            cancel.store(true, Ordering::SeqCst);
            break;
        }
    })
}

/// Thread: sets `cancel` when the Host child exits.
fn spawn_host_exit_watcher(
    host_child: SharedChildSlot,
    cancel: Arc<AtomicBool>,
    log_timestamp: String,
) -> JoinHandle<()> {
    let cancel_host = Arc::clone(&cancel);
    let host_out_name = format!("{log_timestamp}.log");
    std::thread::spawn(move || {
        let start = Instant::now();
        loop {
            if cancel_host.load(Ordering::Relaxed) {
                break;
            }
            match host_child.poll() {
                Ok(ChildPoll::Missing) => break,
                Ok(ChildPoll::Running) => std::thread::sleep(host_exit_watcher_poll_interval()),
                Ok(ChildPoll::Exited(status)) => {
                    let msg = format!(
                        "Host process exited after {:.3}s (exit code: {status}). Check logs/host/{host_out_name} for stdout/stderr.",
                        start.elapsed().as_secs_f64()
                    );
                    logger::info!("{msg}");
                    cancel_host.store(true, Ordering::SeqCst);
                    break;
                }
                Ok(ChildPoll::WaitError(e)) => {
                    logger::error!("Host process watcher try_wait error: {e}");
                    cancel_host.store(true, Ordering::SeqCst);
                    break;
                }
                Err(_) => {
                    logger::error!(
                        "host exit watcher: host_child mutex poisoned, terminating watchdog and signalling cancel"
                    );
                    cancel_host.store(true, Ordering::SeqCst);
                    break;
                }
            }
        }
    })
}

/// Thread: when a registered renderer child exits, sets `cancel`, and terminates the Host unless
/// the renderer closed normally. The Host tells the renderer to close before it finishes itself.
fn spawn_renderer_exit_watcher(
    renderer_child: SharedChildSlot,
    host_child: SharedChildSlot,
    cancel: Arc<AtomicBool>,
) -> JoinHandle<()> {
    std::thread::spawn(move || {
        let start = Instant::now();
        loop {
            if cancel.load(Ordering::Relaxed) {
                break;
            }
            match renderer_child.poll_renderer_exit(&cancel) {
                Ok(ChildPoll::Missing | ChildPoll::Running) => {}
                Ok(ChildPoll::Exited(status)) => {
                    let elapsed = start.elapsed().as_secs_f64();
                    if status.success() {
                        logger::info!("Renderer process closed after {elapsed:.3}s");
                    } else {
                        logger::info!(
                            "Renderer process exited after {elapsed:.3}s ({status}); terminating Host and stopping bootstrapper"
                        );
                        host_child.terminate("Host");
                    }
                    break;
                }
                Ok(ChildPoll::WaitError(e)) => {
                    logger::error!("Renderer exit watcher try_wait error: {e}");
                    break;
                }
                Err(_) => {
                    logger::error!(
                        "renderer exit watcher: renderer_child mutex poisoned, terminating watchdog and signalling cancel"
                    );
                    cancel.store(true, Ordering::SeqCst);
                    break;
                }
            }
            std::thread::sleep(renderer_exit_watcher_poll_interval());
        }
    })
}

#[cfg(unix)]
#[cfg(test)]
mod tests {
    use std::process::{Child, Command};
    use std::time::Duration;

    use super::*;

    fn run(program: &str, arg: &str) -> Child {
        Command::new(program).arg(arg).spawn().expect("spawn")
    }

    /// The deadline is long past in both cases. Only the renderer makes the difference.
    #[test]
    fn missed_heartbeat_ends_a_start_but_not_a_running_session() {
        let expired = || Arc::new(Mutex::new(Instant::now()));
        let starting = Arc::new(AtomicBool::new(false));
        spawn_heartbeat_watchdog(
            Arc::clone(&starting),
            expired(),
            Some(SharedChildSlot::empty()),
        )
        .join()
        .expect("watchdog");
        assert!(starting.load(Ordering::SeqCst));

        let running = Arc::new(AtomicBool::new(false));
        let renderer = SharedChildSlot::with_child(run("sleep", "60"));
        let watchdog =
            spawn_heartbeat_watchdog(Arc::clone(&running), expired(), Some(renderer.clone()));
        std::thread::sleep(watchdog_poll_interval() * 3);
        assert!(!running.load(Ordering::SeqCst));
        running.store(true, Ordering::SeqCst);
        watchdog.join().expect("watchdog");
        renderer.terminate("test renderer");
    }

    #[test]
    fn host_survives_a_renderer_that_closed_normally_but_not_a_crashed_one() {
        for (renderer, host_survives) in [("true", true), ("false", false)] {
            let cancel = Arc::new(AtomicBool::new(false));
            let host = SharedChildSlot::with_child(run("sleep", "60"));
            let renderer = SharedChildSlot::with_child(run(renderer, ""));
            spawn_renderer_exit_watcher(renderer, host.clone(), Arc::clone(&cancel))
                .join()
                .expect("watcher");
            assert!(cancel.load(Ordering::SeqCst));
            assert_eq!(!host.wait_for_exit(Duration::ZERO, &cancel), host_survives);
            host.terminate("test host");
        }
    }
}
