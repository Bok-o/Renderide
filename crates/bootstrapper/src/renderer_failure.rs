//! Explains a renderer that stopped with an error.
//!
//! It cannot show a message itself, so without this the game just disappears. That is also all a
//! player sees when VR cannot start.

use std::path::{Path, PathBuf};
use std::process::ExitStatus;

/// Exit code after the player closed a session whose Host did not answer.
const CLOSED_WITHOUT_HOST: i32 = 5;

/// Exit code after VR could not start.
const VR_START_FAILED: i32 = 2;

/// Most errors behind [`VR_START_FAILED`] come from a missing headset or runtime.
const VR_HINT: &str = "VR could not start. Check that the headset is connected and that its software (such as SteamVR, Monado or WiVRn) is running and set as the OpenXR runtime.\n\n";

/// What to tell the player about a renderer that ended with `status`, unless they ended it.
pub(crate) fn describe(status: ExitStatus, pid: Option<u32>) -> Option<String> {
    if status.success() || status.code() == Some(CLOSED_WITHOUT_HOST) {
        return None;
    }
    let folder = logger::log_dir_for(logger::LogComponent::Renderer);
    let log = pid.and_then(|pid| log_of(&folder, pid));
    let reason = log
        .as_deref()
        // It logs the reason before it exits by itself. A crash has no line of its own.
        .filter(|_| status.code().is_some_and(|code| (1..5).contains(&code)))
        .and_then(last_error)
        .unwrap_or_else(|| format!("It ended unexpectedly ({status})."));
    let hint = if status.code() == Some(VR_START_FAILED) {
        VR_HINT
    } else {
        ""
    };
    Some(format!(
        "{hint}{reason}\n\nRenderer log\n{}",
        log.unwrap_or(folder).display()
    ))
}

/// Finds the log by the process ID at the end of its name.
fn log_of(folder: &Path, pid: u32) -> Option<PathBuf> {
    let ending = format!("_{pid}.log");
    std::fs::read_dir(folder)
        .ok()?
        .flatten()
        .filter(|entry| entry.file_name().to_string_lossy().ends_with(&ending))
        // Process IDs come around again. The names start with the date.
        .max_by_key(std::fs::DirEntry::file_name)
        .map(|entry| entry.path())
}

fn last_error(log: &Path) -> Option<String> {
    String::from_utf8_lossy(&std::fs::read(log).ok()?)
        .lines()
        .rev()
        .find_map(|line| line.split_once("] ERROR "))
        .map(|(_, message)| message.trim().to_owned())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn finds_the_last_error_of_the_newest_log_with_the_pid() {
        let folder = tempfile::tempdir().unwrap();
        for (name, message) in [
            ("2026-01-02_10-00-00_000_77.log", "old"),
            ("2026-01-03_10-00-00_000_77.log", "OpenXR init failed"),
            ("2026-01-04_10-00-00_000_177.log", "other process"),
        ] {
            let log = format!(
                "[10:00:01.000] [a::b] ERROR first\n[10:00:02.000] [a::b] ERROR {message}\n[10:00:03.000] [a::b] INFO end\n"
            );
            std::fs::write(folder.path().join(name), log).unwrap();
        }
        let log = log_of(folder.path(), 77).unwrap();
        assert_eq!(last_error(&log).as_deref(), Some("OpenXR init failed"));
        assert_eq!(log_of(folder.path(), 7), None);
    }

    #[cfg(unix)]
    #[test]
    fn says_nothing_when_the_player_ended_it() {
        use std::os::unix::process::ExitStatusExt;
        let exited = |code: i32| ExitStatus::from_raw(code << 8);
        assert_eq!(describe(exited(0), None), None);
        assert_eq!(describe(exited(CLOSED_WITHOUT_HOST), None), None);
        assert!(!describe(exited(1), None).unwrap().contains(VR_HINT));
        assert!(
            describe(exited(VR_START_FAILED), None)
                .unwrap()
                .contains(VR_HINT)
        );
        let crashed = describe(ExitStatus::from_raw(libc::SIGSEGV), None).unwrap();
        assert!(crashed.contains("signal: 11"), "{crashed}");
    }
}
