//! Renderer launch command handling.

use std::process::Command;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;

use crate::BootstrapError;
use crate::child_lifetime::ChildLifetimeGroup;
use crate::config::ResoBootConfig;
use crate::process_state::{ChildSlotPoisoned, SharedChildSlot, terminate_child};
use crate::protocol::LoopAction;
use crate::renderer_link;

/// Allow a brief backlog on bootstrapper_out without stalling the heartbeat loop.
const ACK_RETRIES: usize = 50;
const ACK_RETRY_DELAY: Duration = Duration::from_millis(20);

/// Spawns the renderer and registers it for lifetime and exit-watchdog management.
pub(super) fn handle_start_renderer(
    renderer_args: &[String],
    enqueue: impl FnMut(&[u8]) -> bool,
    config: &ResoBootConfig,
    lifetime: &ChildLifetimeGroup,
    renderer_child: &SharedChildSlot,
    cancel: &AtomicBool,
) -> Result<LoopAction, BootstrapError> {
    if !renderer_child
        .begin_replacement(cancel)
        .map_err(slot_error)?
    {
        return Ok(LoopAction::Break);
    }

    let args = launch_args(renderer_args, config.renderide_log_level);
    renderer_link::ensure_link(config);

    logger::info!(
        "Spawning renderer: exe={} cwd={} args={:?}",
        config.renderite_executable.display(),
        config.renderite_directory.display(),
        args
    );
    let mut renderer_cmd = Command::new(&config.renderite_executable);
    renderer_cmd
        .args(&args)
        .current_dir(&config.renderite_directory);
    lifetime.prepare_command(&mut renderer_cmd);
    #[cfg(target_os = "linux")]
    let spawned = super::native::spawn(&mut renderer_cmd);
    #[cfg(not(target_os = "linux"))]
    let spawned = renderer_cmd.spawn();
    let process = spawned.map_err(|e| {
        // The session link means nothing to a player, the file behind it does.
        let executable = std::fs::canonicalize(&config.renderite_executable)
            .unwrap_or_else(|_| config.renderite_executable.clone());
        BootstrapError::RendererStartup(format!(
            "Could not run {} in {} ({e}). Check that the renderer is installed beside the launcher and can be executed.",
            executable.display(),
            config.renderite_directory.display(),
        ))
    })?;
    let pid = process.id();
    let process = lifetime
        .register_spawned(process, "renderer")
        .map_err(|e| BootstrapError::RendererStartup(e.to_string()))?;

    if let Some(old) = renderer_child.replace(process).map_err(slot_error)? {
        terminate_child(old, "previous renderer");
    }
    logger::info!(
        "Renderer started PID {} cwd={} args={}",
        pid,
        config.renderite_directory.display(),
        args.join(" ")
    );
    acknowledge_start(pid, enqueue, cancel, ACK_RETRY_DELAY)
}

fn slot_error(_: ChildSlotPoisoned) -> BootstrapError {
    BootstrapError::RendererStartup(
        "Could not track the renderer process because its lock was poisoned. Restart Renderide."
            .into(),
    )
}

fn launch_args(renderer_args: &[String], level: Option<logger::LogLevel>) -> Vec<String> {
    let mut args = renderer_args.to_vec();
    if let Some(level) = level {
        args.push("-LogLevel".to_string());
        args.push(level.as_arg().to_string());
    }
    args
}

fn acknowledge_start(
    pid: u32,
    mut enqueue: impl FnMut(&[u8]) -> bool,
    cancel: &AtomicBool,
    retry_delay: Duration,
) -> Result<LoopAction, BootstrapError> {
    let response = format!("RENDERITE_STARTED:{pid}");
    for attempt in 0..=ACK_RETRIES {
        if cancel.load(Ordering::Relaxed) {
            return Ok(LoopAction::Break);
        }
        if enqueue(response.as_bytes()) {
            return Ok(LoopAction::Continue);
        }
        if attempt < ACK_RETRIES {
            std::thread::sleep(retry_delay);
        }
    }
    Err(BootstrapError::RendererStartup(format!(
        "Could not send {response} to the Host. The bootstrapper_out queue stayed full after {ACK_RETRIES} retries. Check the Host log for IPC errors."
    )))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn start_renderer_appends_log_level() {
        let args = launch_args(&["-Screen".into()], Some(logger::LogLevel::Warn));
        assert_eq!(args, ["-Screen", "-LogLevel", "warn"]);
    }

    #[test]
    fn acknowledgement_retries_the_same_pid_until_delivered() {
        let mut attempts = 0;
        let action = acknowledge_start(
            42,
            |message| {
                assert_eq!(message, b"RENDERITE_STARTED:42");
                attempts += 1;
                attempts == 3
            },
            &AtomicBool::new(false),
            Duration::ZERO,
        );
        assert_eq!(action.unwrap(), LoopAction::Continue);
        assert_eq!(attempts, 3);
    }

    #[test]
    fn permanently_full_queue_fails_after_bounded_retries() {
        let mut attempts = 0;
        let error = acknowledge_start(
            42,
            |_| {
                attempts += 1;
                false
            },
            &AtomicBool::new(false),
            Duration::ZERO,
        )
        .expect_err("full queue must stop launch");
        assert_eq!(attempts, 1 + ACK_RETRIES);
        assert!(error.to_string().contains("RENDERITE_STARTED:42"));
        assert!(error.to_string().contains("bootstrapper_out"));
    }

    #[test]
    fn cancellation_interrupts_acknowledgement_retries() {
        let cancel = AtomicBool::new(false);
        let result = acknowledge_start(
            42,
            |_| {
                assert!(!cancel.swap(true, Ordering::SeqCst));
                false
            },
            &cancel,
            Duration::ZERO,
        );
        assert_eq!(result.unwrap(), LoopAction::Break);
    }
}
