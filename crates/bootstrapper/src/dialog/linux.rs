//! The dialog programs Linux desktops come with.
//!
//! `rfd` only knows `zenity`, and reports a missing one like a dialog the player closed. KDE
//! systems often have `kdialog` instead.

use std::io::Write;
use std::os::unix::fs::PermissionsExt;
use std::process::Command;

/// A dialog program this launcher can use.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Tool {
    /// The one `rfd` uses.
    Zenity,
    /// Used directly through [`kdialog`].
    Kdialog,
}

/// Finds the dialog program to use, if there is one.
pub(super) fn tool() -> Option<Tool> {
    tool_in(&std::env::var_os("PATH")?)
}

fn tool_in(path: &std::ffi::OsStr) -> Option<Tool> {
    [("zenity", Tool::Zenity), ("kdialog", Tool::Kdialog)]
        .into_iter()
        .find(|(name, _)| {
            std::env::split_paths(path).any(|folder| {
                folder
                    .join(name)
                    .metadata()
                    .is_ok_and(|file| file.is_file() && file.permissions().mode() & 0o111 != 0)
            })
        })
        .map(|(_, tool)| tool)
}

/// Shows a KDE dialog and returns which button ended it, counted from 0. A closed window counts as
/// the third one, whatever the dialog has.
pub(super) fn kdialog(title: &str, args: &[&str]) -> Option<i32> {
    match Command::new("kdialog")
        .args(["--title", title])
        .args(args)
        .output()
    {
        Ok(output) => output.status.code(),
        Err(e) => {
            logger::warn!("Could not show a dialog with kdialog: {e}");
            None
        }
    }
}

/// Writes to the terminal, for a player who cannot be reached with a dialog.
pub(super) fn tell(message: &str) {
    logger::info!("{message}");
    // Without a terminal there is nobody to tell.
    let _ = writeln!(std::io::stderr(), "{message}");
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn finds_the_dialog_program_that_is_installed() {
        let gnome = tempfile::tempdir().unwrap();
        let kde = tempfile::tempdir().unwrap();
        for (folder, name) in [(&gnome, "zenity"), (&kde, "kdialog")] {
            let program = folder.path().join(name);
            std::fs::write(&program, "").unwrap();
            assert_eq!(tool_in(folder.path().as_os_str()), None, "not executable");
            std::fs::set_permissions(&program, std::fs::Permissions::from_mode(0o755)).unwrap();
        }
        assert_eq!(tool_in(kde.path().as_os_str()), Some(Tool::Kdialog));
        let both = std::env::join_paths([kde.path(), gnome.path()]).unwrap();
        assert_eq!(tool_in(&both), Some(Tool::Zenity));
    }
}
