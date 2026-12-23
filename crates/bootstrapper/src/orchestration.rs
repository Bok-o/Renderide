//! Full bootstrap sequence: IPC, Host spawn, watchdogs, queue loop, orderly end, cleanup.
//!
//! Shared-memory queue files use [`crate::ipc::interprocess_backing_dir`] unless overridden; see
//! [`crate::ipc::RENDERIDE_INTERPROCESS_DIR_ENV`].

use std::env;
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use crate::BootstrapError;
use crate::child_lifetime::ChildLifetimeGroup;
use crate::cleanup;
use crate::config::ResoBootConfig;
use crate::constants::{
    CHILD_STOP_TIMEOUT, HOST_CLOSE_TIMEOUT, INITIAL_HEARTBEAT_TIMEOUT_SECS,
    initial_heartbeat_timeout,
};
use crate::host;
use crate::ipc::{BootstrapQueues, bootstrap_queue_base_names};
use crate::process_state::{ChildPoll, SharedChildSlot};
use crate::protocol::{self, LoopEnd};
use crate::renderer_failure;
use crate::watchdogs;

/// Paths and argv for a single bootstrap run (owned so a panic boundary can move it).
pub struct RunContext {
    /// Extra Host CLI args (before `-Invisible` / `-shmprefix` are appended).
    pub host_args: Vec<String>,
    /// Shared basename (no `.log`) for paths like `logs/host/{timestamp}.log` under [`logger::logs_root`].
    pub log_timestamp: String,
}

/// Logs Resonite / interprocess paths and queue names at bootstrap start.
fn log_run_intro(config: &ResoBootConfig) {
    if let Some(ref level) = config.renderide_log_level {
        logger::info!("Renderide log level: {}", level.as_arg());
    }

    logger::info!(
        "Bootstrapper start: version={} pid={} target={} {} arch={} exe={} cwd={}",
        env!("CARGO_PKG_VERSION"),
        std::process::id(),
        env::consts::OS,
        env::consts::FAMILY,
        env::consts::ARCH,
        env::current_exe()
            .map(|p| p.display().to_string())
            .unwrap_or_else(|e| format!("<unavailable: {e}>")),
        env::current_dir()
            .map(|p| p.display().to_string())
            .unwrap_or_else(|e| format!("<unavailable: {e}>")),
    );
    logger::info!("Shared memory prefix: {}", config.shared_memory_prefix);
    logger::info!(
        "Bootstrapper paths: current_directory={} renderite_directory={} renderite_executable={} runtime_config={} resonite_dir_override={}",
        config.current_directory.display(),
        config.renderite_directory.display(),
        config.renderite_executable.display(),
        config.runtime_config.display(),
        config
            .resonite_dir
            .as_ref()
            .map(|path| path.display().to_string())
            .unwrap_or_else(|| "<auto>".to_string()),
    );
    logger::info!(
        "Bok-o/Renderide build {}",
        option_env!("RENDERIDE_BUILD_ID").unwrap_or("local")
    );
    let backing = crate::ipc::interprocess_backing_dir();
    logger::info!(
        "Interprocess queue backing directory: {:?} (set {} to override; Host must match)",
        backing,
        crate::ipc::RENDERIDE_INTERPROCESS_DIR_ENV
    );
    for key in ["RENDERIDE_INTERPROCESS_DIR", "RENDERIDE_LOGS_ROOT"] {
        if let Ok(value) = env::var(key)
            && !value.trim().is_empty()
        {
            logger::info!("Bootstrapper env override: {key}={value}");
        }
    }
}

/// Appends `-shmprefix` and the generated prefix to Host argv.
pub fn assemble_host_args(mut host_args: Vec<String>, shared_memory_prefix: &str) -> Vec<String> {
    host_args.push("-shmprefix".to_string());
    host_args.push(shared_memory_prefix.to_string());
    host_args
}

/// Spawns the Host, raises priority, and starts stdout/stderr drainers into the host log file.
fn start_host_with_drainers(
    config: &ResoBootConfig,
    args: &[String],
    lifetime: &ChildLifetimeGroup,
    host_log_path: &Path,
) -> Result<host::HostLaunch, std::io::Error> {
    logger::ensure_log_dir(logger::LogComponent::Host)?;
    let (mut child, runtime_config) = host::spawn_host(config, args, lifetime)?;
    logger::info!("Process started. Id: {}", child.id());

    host::set_host_above_normal_priority(&child);

    logger::info!("Host stdout/stderr log path: {}", host_log_path.display());

    if let Some(stdout) = child.stdout.take() {
        let _stdout_drainer =
            host::spawn_output_drainer(host_log_path.to_path_buf(), stdout, "[Host stdout]");
    }
    if let Some(stderr) = child.stderr.take() {
        let _stderr_drainer =
            host::spawn_output_drainer(host_log_path.to_path_buf(), stderr, "[Host stderr]");
    }

    Ok((child, runtime_config))
}

/// Lets Ctrl+C, a closed terminal, a logout or a launcher app end the session in order.
#[cfg(target_os = "linux")]
fn install_signal_handlers(cancel: &Arc<AtomicBool>, interrupted: &Arc<AtomicBool>) {
    for signal in [libc::SIGINT, libc::SIGTERM, libc::SIGHUP] {
        // `nohup` and background jobs ignore some of these on purpose.
        if signal_is_ignored(signal) {
            continue;
        }
        for flag in [interrupted, cancel] {
            if let Err(e) = signal_hook::flag::register(signal, Arc::clone(flag)) {
                logger::warn!("Could not install a handler for signal {signal}: {e}");
            }
        }
    }
}

#[cfg(target_os = "linux")]
fn signal_is_ignored(signal: libc::c_int) -> bool {
    // SAFETY: `sigaction` is a plain C struct for which all zeros is a valid value.
    let mut current: libc::sigaction = unsafe { std::mem::zeroed() };
    // SAFETY: a null new action only reads the current one into `current`.
    let read = unsafe { libc::sigaction(signal, std::ptr::null(), &raw mut current) };
    read == 0 && current.sa_sigaction == libc::SIG_IGN
}

/// Installs Ctrl+C handler on macOS to end the session.
#[cfg(target_os = "macos")]
fn install_signal_handlers(cancel: &Arc<AtomicBool>, interrupted: &Arc<AtomicBool>) {
    let flags = [Arc::clone(interrupted), Arc::clone(cancel)];
    if let Err(e) = ctrlc::set_handler(move || {
        for flag in &flags {
            flag.store(true, Ordering::SeqCst);
        }
    }) {
        logger::warn!("macOS: could not install ctrlc (SIGINT/SIGTERM) handler: {e}");
    }
}

/// Explains a session that did not start or that the renderer ended with an error. The launcher is
/// the only one left who can tell the player.
fn session_failure(
    config: &ResoBootConfig,
    host: &SharedChildSlot,
    renderer: &SharedChildSlot,
    host_log_path: &Path,
) -> Option<BootstrapError> {
    match renderer.poll() {
        Ok(ChildPoll::Missing) => {}
        Ok(ChildPoll::Exited(status)) => {
            return renderer_failure::describe(status, renderer.id())
                .map(BootstrapError::RendererFailed);
        }
        _ => return None,
    }
    let reason = match host.poll() {
        Ok(ChildPoll::Exited(status)) if !status.success() => {
            host::describe_early_exit(status, config)
        }
        Ok(ChildPoll::Running) => {
            format!("It did not answer the launcher for {INITIAL_HEARTBEAT_TIMEOUT_SECS} s.")
        }
        _ => return None,
    };
    Some(BootstrapError::HostStartup(format!(
        "{reason}\n\nResonite's own messages\n{}",
        host_log_path.display()
    )))
}

/// Ends both children. A Host that is closing gets the time to finish first, because it still
/// ends its worlds and writes its database after it told everyone to shut down.
fn end_session(
    host_closing: bool,
    host: &SharedChildSlot,
    renderer: &SharedChildSlot,
    interrupted: &AtomicBool,
) {
    if host_closing {
        logger::info!("Waiting for the Host to finish closing");
        let start = Instant::now();
        if host.wait_for_exit(HOST_CLOSE_TIMEOUT, interrupted) {
            logger::info!(
                "Host finished closing after {:.1}s",
                start.elapsed().as_secs_f64()
            );
        } else {
            logger::warn!("Host has not finished closing, ending it");
        }
        renderer.wait_for_exit(CHILD_STOP_TIMEOUT, interrupted);
    }
    #[cfg(unix)]
    for child in [host, renderer] {
        child.request_exit();
    }
    // Windows has no request to wait for.
    let grace = if cfg!(unix) {
        CHILD_STOP_TIMEOUT
    } else {
        Duration::ZERO
    };
    for (child, name) in [(host, "Host"), (renderer, "renderer")] {
        if !child.wait_for_exit(grace, &AtomicBool::new(false)) {
            child.terminate(name);
        }
    }
}

/// Runs the bootstrapper main loop after logging is initialized.
pub fn run(config: &ResoBootConfig, ctx: RunContext) -> Result<(), BootstrapError> {
    log_run_intro(config);

    let lifetime = ChildLifetimeGroup::new().map_err(BootstrapError::Io)?;
    // Runs last, after both processes ended and the queues below are closed.
    let _cleanup = cleanup::SessionSharedMemory(&config.shared_memory_prefix);
    let mut queues = BootstrapQueues::open(&config.shared_memory_prefix)?;

    let (incoming_name, outgoing_name) = bootstrap_queue_base_names(&config.shared_memory_prefix);
    logger::info!(
        "Queues: incoming={incoming_name} outgoing={outgoing_name} (capacity {})",
        crate::ipc::BOOTSTRAP_QUEUE_CAPACITY
    );

    let RunContext {
        host_args,
        log_timestamp,
    } = ctx;

    let args = assemble_host_args(host_args, &config.shared_memory_prefix);
    logger::info!("Host args: {:?}", args);

    let cancel = Arc::new(AtomicBool::new(false));
    let interrupted = Arc::new(AtomicBool::new(false));
    #[cfg(any(target_os = "linux", target_os = "macos"))]
    install_signal_handlers(&cancel, &interrupted);

    let host_log_path = logger::log_file_path(logger::LogComponent::Host, &log_timestamp);
    let (host_process, _runtime_config) =
        start_host_with_drainers(config, &args, &lifetime, &host_log_path)
            .map_err(|e| BootstrapError::HostStartup(e.to_string()))?;

    let host_child = SharedChildSlot::with_child(host_process);
    let renderer_child = SharedChildSlot::empty();

    let heartbeat_deadline = Arc::new(Mutex::new(Instant::now() + initial_heartbeat_timeout()));
    let _watchdogs = watchdogs::spawn_watchdogs(
        config,
        Arc::clone(&cancel),
        Arc::clone(&heartbeat_deadline),
        host_child.clone(),
        renderer_child.clone(),
        log_timestamp,
    );

    let result = protocol::queue_loop(
        &mut queues.incoming,
        &mut queues.outgoing,
        config,
        &cancel,
        &lifetime,
        &heartbeat_deadline,
        &renderer_child,
    );

    let mut failure = None;
    let host_closing = match &result {
        Ok(LoopEnd::HostShutdown) => true,
        Ok(LoopEnd::Cancelled) => {
            if !interrupted.load(Ordering::SeqCst) {
                failure = session_failure(config, &host_child, &renderer_child, &host_log_path);
            }
            // The Host closes the renderer first and itself last.
            matches!(renderer_child.poll(), Ok(ChildPoll::Exited(status)) if status.success())
        }
        Err(_) => false,
    };
    #[cfg(target_os = "macos")]
    let reaped = [host_child.id(), renderer_child.id()];
    end_session(host_closing, &host_child, &renderer_child, &interrupted);
    #[cfg(target_os = "macos")]
    {
        reaped
            .into_iter()
            .flatten()
            .for_each(|pid| lifetime.release(pid));
        lifetime.shutdown_tracked_children();
    }
    logger::info!("Bootstrapper end");
    result.and_then(|_| failure.map_or(Ok(()), Err))
}

#[cfg(test)]
mod assemble_host_args_tests {
    use super::assemble_host_args;

    #[test]
    fn empty_argv_appends_shmprefix_and_prefix() {
        let out = assemble_host_args(vec![], "Ab12");
        assert_eq!(out, vec!["-shmprefix".to_string(), "Ab12".to_string()]);
    }

    #[test]
    fn preserves_order_and_appends_suffix() {
        let out = assemble_host_args(
            vec![
                "-Invisible".to_string(),
                "-Data".to_string(),
                "path".to_string(),
            ],
            "Z9",
        );
        assert_eq!(
            out,
            vec![
                "-Invisible".to_string(),
                "-Data".to_string(),
                "path".to_string(),
                "-shmprefix".to_string(),
                "Z9".to_string(),
            ]
        );
    }

    #[test]
    fn ends_with_shmprefix_then_prefix() {
        let prefix = "prefX";
        let out = assemble_host_args(vec!["a".into(), "b".into()], prefix);
        assert!(out.len() >= 2);
        assert_eq!(out[out.len() - 2], "-shmprefix");
        assert_eq!(out[out.len() - 1], prefix);
    }

    #[test]
    fn preserves_existing_shmprefix_arguments_and_appends_new_pair() {
        let out = assemble_host_args(
            vec![
                "-shmprefix".to_string(),
                "old".to_string(),
                "-Invisible".to_string(),
            ],
            "new",
        );

        assert_eq!(
            out,
            vec![
                "-shmprefix".to_string(),
                "old".to_string(),
                "-Invisible".to_string(),
                "-shmprefix".to_string(),
                "new".to_string(),
            ]
        );
    }

    #[test]
    fn accepts_empty_shared_memory_prefix_as_explicit_host_value() {
        let out = assemble_host_args(vec!["-Data".into()], "");

        assert_eq!(
            out,
            vec!["-Data".to_string(), "-shmprefix".to_string(), String::new()]
        );
    }
}
