//! Parsing Host messages into bootstrapper commands.

/// Command sent from the Host over `bootstrapper_in`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum HostCommand {
    /// Extends the IPC watchdog deadline.
    Heartbeat,
    /// Clean shutdown request.
    Shutdown,
    /// Clipboard read request.
    GetText,
    /// Clipboard write (payload after `SETTEXT` prefix).
    SetText(String),
    /// Spawn renderer with argv-style tokens from the message (whitespace-separated).
    StartRenderer(Vec<String>),
    /// Start a helper program through the launcher. The Host waits for an answer.
    StartProcess,
    /// End a process the Host started, such as its video streaming server, with the session.
    KillOnShutdown(u32),
    /// A message this launcher does not know, reduced to its leading keyword.
    Unknown(String),
}

impl HostCommand {
    /// Redacted command summary safe for logs.
    pub fn log_summary(&self) -> String {
        match self {
            Self::Heartbeat => String::from("HEARTBEAT"),
            Self::Shutdown => String::from("SHUTDOWN"),
            Self::GetText => String::from("GETTEXT"),
            Self::SetText(text) => format!("SETTEXT redacted_len={}", text.len()),
            Self::StartRenderer(argv) => format!("STARTRENDERER argc={}", argv.len()),
            Self::StartProcess => String::from("STARTPROCESS"),
            Self::KillOnShutdown(pid) => format!("KILLONSHUTDOWN pid={pid}"),
            Self::Unknown(keyword) => format!("unknown keyword={keyword:?}"),
        }
    }
}

/// Parses a UTF-8 message from the Host into a [`HostCommand`].
///
/// Mirrors the message set of the stock launcher. Anything else must stay harmless: starting a
/// renderer for an unknown message would replace the one that is running.
pub fn parse_host_command(s: &str) -> HostCommand {
    match s {
        "HEARTBEAT" => return HostCommand::Heartbeat,
        "SHUTDOWN" => return HostCommand::Shutdown,
        "GETTEXT" => return HostCommand::GetText,
        _ => {}
    }
    if let Some(text) = s.strip_prefix("SETTEXT") {
        return HostCommand::SetText(text.to_owned());
    }
    if let Some(request) = s.strip_prefix("STARTRENDERER") {
        // `STARTRENDERER <path> ARGS=<args>`. The launcher runs its own renderer, not that path.
        return HostCommand::StartRenderer(
            request
                .split_once("ARGS=")
                .map_or_else(Vec::new, |(_path, args)| words(args)),
        );
    }
    if s.starts_with("STARTPROCESS") {
        return HostCommand::StartProcess;
    }
    if let Some(pid) = s.strip_prefix("KILLONSHUTDOWN")
        && let Ok(pid) = pid.trim().parse()
    {
        return HostCommand::KillOnShutdown(pid);
    }
    // Older Hosts send the renderer arguments alone.
    let args = words(s);
    if args
        .iter()
        .any(|arg| arg.eq_ignore_ascii_case("-QueueName"))
    {
        return HostCommand::StartRenderer(args);
    }
    HostCommand::Unknown(keyword(s))
}

fn words(s: &str) -> Vec<String> {
    s.split_whitespace().map(String::from).collect()
}

/// Leading command word only. What follows can hold paths or clipboard text.
fn keyword(s: &str) -> String {
    s.chars()
        .take_while(char::is_ascii_uppercase)
        .take(32)
        .collect()
}

#[cfg(test)]
mod tests {
    use super::{HostCommand, parse_host_command};

    #[test]
    fn settext_log_summary_redacts_payload() {
        let cmd = parse_host_command("SETTEXTsuper-secret-token");

        assert_eq!(
            cmd,
            HostCommand::SetText(String::from("super-secret-token"))
        );
        let summary = cmd.log_summary();
        assert!(summary.contains("redacted_len=18"));
        assert!(!summary.contains("super-secret-token"));
    }

    #[test]
    fn unknown_log_summary_keeps_only_the_keyword() {
        let summary = parse_host_command("NEWTHING/home/someone/file").log_summary();
        assert_eq!(summary, "unknown keyword=\"NEWTHING\"");
    }
}
