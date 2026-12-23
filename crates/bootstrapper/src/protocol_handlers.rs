//! Per-variant handling for [`crate::protocol::HostCommand`] messages from the Host.

mod clipboard;
#[cfg(any(target_os = "linux", test))]
mod native;
#[cfg(target_os = "linux")]
pub(crate) use native::poll;
mod renderer;

use std::sync::atomic::AtomicBool;
use std::sync::{Arc, Mutex};
use std::time::Instant;

use interprocess::Publisher;

use crate::BootstrapError;
use crate::child_lifetime::ChildLifetimeGroup;
use crate::config::ResoBootConfig;
use crate::constants::heartbeat_refresh_timeout;
use crate::process_state::SharedChildSlot;
use crate::protocol::{HostCommand, LoopAction};

/// Extends the IPC watchdog deadline and logs receipt.
pub(super) fn handle_heartbeat(heartbeat_deadline: &Arc<Mutex<Instant>>) -> LoopAction {
    if let Ok(mut d) = heartbeat_deadline.lock() {
        *d = Instant::now() + heartbeat_refresh_timeout();
    }
    logger::debug!("Got heartbeat.");
    LoopAction::Continue
}

/// Acknowledges shutdown; the queue loop sets `cancel` when this returns [`LoopAction::Break`].
pub(super) fn handle_shutdown() -> LoopAction {
    logger::info!("Got shutdown command");
    LoopAction::Break
}

/// Answers a `STARTPROCESS` request, which the Host otherwise waits for without a time limit.
///
/// The Host only asks for this to run a Windows program through Proton, and there is no Proton
/// around this launcher. A PID of 0 is the stock launcher's answer for a failed start.
fn handle_start_process(outgoing: &mut Publisher) -> LoopAction {
    logger::warn!(
        "The Host asked for a helper program to run through Proton, which this launcher cannot do. Turn off \"Use Proton for MediaMTX\" in Resonite's debug settings."
    );
    if !outgoing.try_enqueue(b"PROCESS_STARTED:0") {
        logger::warn!("Could not answer the Host: bootstrapper_out is full");
    }
    LoopAction::Continue
}

/// Takes over a process the Host started, so it ends with the session.
fn handle_kill_on_shutdown(pid: u32, lifetime: &ChildLifetimeGroup) -> LoopAction {
    match lifetime.adopt(pid) {
        Ok(()) => logger::info!("Helper process {pid} ends with this session"),
        Err(e) => logger::warn!("Cannot end helper process {pid} with this session: {e}"),
    }
    LoopAction::Continue
}

/// Dispatches one parsed [`HostCommand`].
pub(crate) fn dispatch_command(
    cmd: HostCommand,
    outgoing: &mut Publisher,
    config: &ResoBootConfig,
    lifetime: &ChildLifetimeGroup,
    heartbeat_deadline: &Arc<Mutex<Instant>>,
    renderer_child: &SharedChildSlot,
    cancel: &AtomicBool,
) -> Result<LoopAction, BootstrapError> {
    #[cfg(target_os = "linux")]
    {
        // The Host reads answers in order, so earlier clipboard answers go out first.
        let answers_after_clipboard = matches!(
            cmd,
            HostCommand::StartRenderer(_) | HostCommand::StartProcess
        );
        if answers_after_clipboard || matches!(cmd, HostCommand::GetText | HostCommand::SetText(_))
        {
            native::wait_for_space(outgoing, cancel, answers_after_clipboard);
            if cancel.load(std::sync::atomic::Ordering::Relaxed) {
                return Ok(LoopAction::Break);
            }
        }
        match &cmd {
            HostCommand::GetText if native::submit(None) => return Ok(LoopAction::Continue),
            HostCommand::SetText(text) if native::submit(Some(text.clone())) => {
                return Ok(LoopAction::Continue);
            }
            _ => {}
        }
    }
    match cmd {
        HostCommand::Heartbeat => Ok(handle_heartbeat(heartbeat_deadline)),
        HostCommand::Shutdown => Ok(handle_shutdown()),
        HostCommand::GetText => Ok(clipboard::handle_get_text(outgoing, cancel)),
        HostCommand::SetText(text) => Ok(clipboard::handle_set_text(&text)),
        HostCommand::StartRenderer(args) => renderer::handle_start_renderer(
            &args,
            |response| outgoing.try_enqueue(response),
            config,
            lifetime,
            renderer_child,
            cancel,
        ),
        HostCommand::StartProcess => Ok(handle_start_process(outgoing)),
        HostCommand::KillOnShutdown(pid) => Ok(handle_kill_on_shutdown(pid, lifetime)),
        HostCommand::Unknown(_) => {
            logger::warn!("Ignored a message this launcher does not know");
            Ok(LoopAction::Continue)
        }
    }
}

#[cfg(test)]
mod tests {
    use std::path::PathBuf;
    use std::time::{Duration, Instant};

    use interprocess::{Publisher, QueueOptions, Subscriber};

    use super::*;
    use crate::constants::heartbeat_refresh_timeout;

    fn renderer_slot() -> SharedChildSlot {
        SharedChildSlot::empty()
    }

    fn sample_config(exe: PathBuf, dir: PathBuf) -> ResoBootConfig {
        ResoBootConfig {
            current_directory: dir.clone(),
            runtime_config: dir.join("Renderite.Host.runtimeconfig.json"),
            renderite_directory: dir.clone(),
            renderite_executable: exe,
            resonite_dir: None,
            shared_memory_prefix: "test".into(),
            is_wine: false,
            renderide_log_level: None,
        }
    }

    fn make_publisher_subscriber(dir: &std::path::Path) -> (Publisher, Subscriber) {
        // Windows identifies mappings by name alone. POSIX semaphores also
        // ignore the backing directory, so parallel tests need distinct names.
        static NEXT: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
        let id = NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let name = format!("ph_{}_{id}", std::process::id());
        let opts = QueueOptions::with_path_and_destroy(&name, dir, 4096, true).expect("opts");
        let publisher = Publisher::new(opts.clone()).expect("publisher");
        let subscriber = Subscriber::new(opts).expect("subscriber");
        (publisher, subscriber)
    }

    #[cfg(unix)]
    fn unix_noop_executable() -> PathBuf {
        use std::path::Path;
        for candidate in ["/usr/bin/true", "/bin/true"] {
            if Path::new(candidate).exists() {
                return PathBuf::from(candidate);
            }
        }
        PathBuf::from("true")
    }

    #[test]
    fn heartbeat_advances_deadline() {
        let deadline = Arc::new(Mutex::new(Instant::now()));
        let before = *deadline.lock().expect("lock");
        std::thread::sleep(Duration::from_millis(20));
        handle_heartbeat(&deadline);
        let after = *deadline.lock().expect("lock");
        assert!(after > before);
        let cap = Instant::now() + heartbeat_refresh_timeout() + Duration::from_millis(500);
        assert!(after <= cap);
    }

    #[test]
    fn shutdown_returns_break() {
        assert_eq!(handle_shutdown(), LoopAction::Break);
    }

    #[test]
    fn missing_renderer_returns_actionable_error_without_acknowledgement() {
        let dir = tempfile::tempdir().unwrap();
        let cfg = sample_config(dir.path().join("missing_renderer"), dir.path().into());
        let lifetime = ChildLifetimeGroup::new().expect("lifetime");
        let error = renderer::handle_start_renderer(
            &[],
            |_| panic!("failed spawn must not be acknowledged"),
            &cfg,
            &lifetime,
            &renderer_slot(),
            &AtomicBool::new(false),
        )
        .expect_err("missing executable must stop launch");
        assert!(matches!(error, BootstrapError::RendererStartup(_)));
        assert!(
            error
                .to_string()
                .contains(&cfg.renderite_executable.display().to_string())
        );
    }

    #[cfg(unix)]
    #[test]
    fn start_renderer_bin_true_enqueues_started() {
        let dir = std::env::temp_dir().join(format!("bootstrapper_ph_true_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let tmp = dir.join("game");
        std::fs::create_dir_all(&tmp).unwrap();
        let cfg = sample_config(unix_noop_executable(), tmp);
        let lifetime = ChildLifetimeGroup::new().expect("lifetime");
        let (mut publisher, mut subscriber) = make_publisher_subscriber(&dir);
        let slot = renderer_slot();
        assert_eq!(
            renderer::handle_start_renderer(
                &[],
                |response| publisher.try_enqueue(response),
                &cfg,
                &lifetime,
                &slot,
                &AtomicBool::new(false),
            )
            .expect("start renderer"),
            LoopAction::Continue
        );
        for _ in 0..50 {
            if let Some(body) = subscriber.try_dequeue() {
                let s = String::from_utf8(body).expect("utf8");
                assert!(
                    s.starts_with("RENDERITE_STARTED:"),
                    "unexpected message: {s}"
                );
                let _ = std::fs::remove_dir_all(&dir);
                return;
            }
            std::thread::sleep(Duration::from_millis(20));
        }
        panic!("expected RENDERITE_STARTED on queue");
    }

    #[test]
    fn dispatch_forwards_to_handlers() {
        let dir = std::env::temp_dir().join(format!("bootstrapper_ph_disp_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let tmp = dir.join("g");
        std::fs::create_dir_all(&tmp).unwrap();
        let cfg = sample_config(tmp.join("missing"), tmp);
        let lifetime = ChildLifetimeGroup::new().expect("lifetime");
        let (mut publisher, _) = make_publisher_subscriber(&dir);
        let deadline = Arc::new(Mutex::new(Instant::now()));
        let slot = renderer_slot();
        let cancel = AtomicBool::new(false);
        assert_eq!(
            dispatch_command(
                HostCommand::Heartbeat,
                &mut publisher,
                &cfg,
                &lifetime,
                &deadline,
                &slot,
                &cancel,
            )
            .expect("heartbeat"),
            LoopAction::Continue
        );
        assert_eq!(
            dispatch_command(
                HostCommand::Shutdown,
                &mut publisher,
                &cfg,
                &lifetime,
                &deadline,
                &slot,
                &cancel,
            )
            .expect("shutdown"),
            LoopAction::Break
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn set_text_returns_continue() {
        assert_eq!(clipboard::handle_set_text("hello"), LoopAction::Continue);
        assert_eq!(clipboard::handle_set_text(""), LoopAction::Continue);
    }

    #[test]
    fn get_text_enqueues_response_and_continues() {
        let dir = std::env::temp_dir().join(format!("bootstrapper_ph_gt_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let (mut publisher, mut subscriber) = make_publisher_subscriber(&dir);
        let sample = "clipboard \u{1f4cb}";
        assert_eq!(clipboard::handle_set_text(sample), LoopAction::Continue);
        assert_eq!(
            clipboard::handle_get_text(&mut publisher, &AtomicBool::new(false)),
            LoopAction::Continue
        );
        assert_eq!(subscriber.try_dequeue().as_deref(), Some(sample.as_bytes()));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn dispatch_forwards_gettext_settext_and_start_renderer() {
        let dir =
            std::env::temp_dir().join(format!("bootstrapper_ph_disp2_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let tmp = dir.join("g");
        std::fs::create_dir_all(&tmp).unwrap();
        let cfg = sample_config(tmp.join("definitely_missing_exe"), tmp);
        let lifetime = ChildLifetimeGroup::new().expect("lifetime");
        let (mut publisher, _subscriber) = make_publisher_subscriber(&dir);
        let deadline = Arc::new(Mutex::new(Instant::now()));
        let slot = renderer_slot();
        let cancel = AtomicBool::new(false);
        assert_eq!(
            dispatch_command(
                HostCommand::GetText,
                &mut publisher,
                &cfg,
                &lifetime,
                &deadline,
                &slot,
                &cancel,
            )
            .expect("get text"),
            LoopAction::Continue
        );
        assert_eq!(
            dispatch_command(
                HostCommand::SetText("payload".into()),
                &mut publisher,
                &cfg,
                &lifetime,
                &deadline,
                &slot,
                &cancel,
            )
            .expect("set text"),
            LoopAction::Continue
        );
        assert!(matches!(
            dispatch_command(
                HostCommand::StartRenderer(Vec::new()),
                &mut publisher,
                &cfg,
                &lifetime,
                &deadline,
                &slot,
                &cancel,
            ),
            Err(BootstrapError::RendererStartup(_))
        ));
        let _ = std::fs::remove_dir_all(&dir);
    }
}
