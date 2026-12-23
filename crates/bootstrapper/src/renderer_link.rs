//! Ensures the Host-visible renderer path (`Renderite.Renderer`) points at the real renderer binary on Unix.

#[cfg(any(target_os = "linux", target_os = "macos"))]
use std::fs;
#[cfg(any(target_os = "linux", target_os = "macos"))]
use std::path::Path;
#[cfg(target_os = "linux")]
use std::path::PathBuf;

use crate::config::ResoBootConfig;

/// Runs this session's renderer under a process name of its own and tells the Host about it. Lasts
/// as long as the returned folder exists.
///
/// The Host finds its renderer by process name and takes the first match. With one shared name it
/// can pick the renderer of another running game and then end together with that one. The link is
/// in a temporary folder, so the launcher's own folder can be read-only.
#[cfg(target_os = "linux")]
pub fn use_session_name(
    config: &mut ResoBootConfig,
    host_args: &mut Vec<String>,
) -> Option<tempfile::TempDir> {
    let target = config.renderite_directory.join("renderide-renderer");
    if config.is_wine || !target.exists() {
        return None;
    }
    let tag = config.shared_memory_prefix.get(..4)?;
    let link_in_new_folder = || {
        let folder = tempfile::Builder::new().prefix("renderide-").tempdir()?;
        // Linux cuts process names to 15 bytes and .NET drops everything after a dot.
        let link = folder.path().join(format!("renderide_{tag}"));
        std::os::unix::fs::symlink(&target, &link)?;
        let link = link.to_str().ok_or(std::io::ErrorKind::InvalidFilename)?;
        std::io::Result::Ok((folder, link.to_owned()))
    };
    match link_in_new_folder() {
        Ok((folder, link)) => {
            config.renderite_executable = PathBuf::from(&link);
            host_args.extend(["-RendererPath".to_owned(), link]);
            Some(folder)
        }
        Err(e) => {
            logger::warn!(
                "No separate renderer name for this session, a second running game can confuse the Host: {e}"
            );
            None
        }
    }
}

/// Only Linux looks the renderer up by name.
#[cfg(not(target_os = "linux"))]
pub const fn use_session_name(
    _config: &mut ResoBootConfig,
    _host_args: &mut Vec<String>,
) -> Option<tempfile::TempDir> {
    None
}

/// Returns `true` when `link` is a symlink that resolves to `target`.
#[cfg(target_os = "linux")]
fn symlink_points_to_target(link: &Path, target: &Path) -> bool {
    let Ok(destination) = fs::read_link(link) else {
        return false;
    };
    let destination = if destination.is_absolute() {
        destination
    } else if let Some(parent) = link.parent() {
        parent.join(destination)
    } else {
        destination
    };
    match (fs::canonicalize(destination), fs::canonicalize(target)) {
        (Ok(destination), Ok(target)) => destination == target,
        _ => false,
    }
}

/// Returns `true` when `lhs` and `rhs` refer to the same inode (e.g. a hard link to the renderer binary).
#[cfg(target_os = "macos")]
fn same_filesystem_inode(lhs: &Path, rhs: &Path) -> bool {
    use std::os::unix::fs::MetadataExt;
    match (fs::metadata(lhs), fs::metadata(rhs)) {
        (Ok(ma), Ok(mb)) => ma.dev() == mb.dev() && ma.ino() == mb.ino(),
        _ => false,
    }
}

/// Removes a stale Host-visible renderer path.
#[cfg(any(target_os = "linux", target_os = "macos"))]
fn remove_stale_link(link: &Path) -> bool {
    match fs::remove_file(link) {
        Ok(()) => true,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => true,
        Err(e) => {
            logger::warn!(
                "Failed to remove stale Renderite.Renderer at {}: {}",
                link.display(),
                e
            );
            false
        }
    }
}

/// Copies the renderer binary as a macOS fallback when a hard link cannot be created.
#[cfg(target_os = "macos")]
fn copy_renderer_stub(target: &Path, link: &Path) -> std::io::Result<()> {
    fs::copy(target, link)?;
    let permissions = fs::metadata(target)?.permissions();
    fs::set_permissions(link, permissions)?;
    Ok(())
}

/// On Linux, creates a symlink; on macOS, a hard link so argv0 / process naming match the real binary.
///
/// No-op on Windows and when `renderide-renderer` does not exist beside the launcher.
pub fn ensure_link(config: &ResoBootConfig) {
    #[cfg(any(target_os = "linux", target_os = "macos"))]
    {
        let link = &config.renderite_executable;
        let target = config.renderite_directory.join("renderide-renderer");
        if !target.exists() {
            logger::debug!(
                "Renderite.Renderer bridge not created because {} is missing",
                target.display()
            );
            return;
        }

        #[cfg(target_os = "linux")]
        {
            if symlink_points_to_target(link, &target) {
                logger::debug!("Renderite.Renderer symlink already points to renderide-renderer");
                return;
            }
            if !remove_stale_link(link) {
                return;
            }
            if let Err(e) = std::os::unix::fs::symlink(&target, link) {
                logger::warn!("Failed to create Renderite.Renderer symlink: {}", e);
            } else {
                logger::info!("Created Renderite.Renderer symlink for renderide-renderer");
            }
        }

        #[cfg(target_os = "macos")]
        {
            if same_filesystem_inode(link, &target) {
                logger::debug!("Renderite.Renderer hard link already points to renderide-renderer");
                return;
            }
            if !remove_stale_link(link) {
                return;
            }
            match fs::hard_link(&target, link) {
                Ok(()) => {
                    logger::info!("Created Renderite.Renderer hard link for renderide-renderer");
                }
                Err(hard_link_error) => match copy_renderer_stub(&target, link) {
                    Ok(()) => {
                        logger::warn!(
                            "Could not hard-link Renderite.Renderer: {}; copied renderide-renderer instead",
                            hard_link_error
                        );
                    }
                    Err(copy_error) => {
                        logger::warn!(
                            "Failed to create Renderite.Renderer hard link ({}) or copy fallback ({}).",
                            hard_link_error,
                            copy_error
                        );
                    }
                },
            }
        }
    }
    #[cfg(windows)]
    {
        let _ = config;
    }
}

#[cfg(all(test, target_os = "linux"))]
mod tests {
    use std::fs;

    use super::{ensure_link, use_session_name};
    use crate::config::ResoBootConfig;

    fn cfg_with_dirs(tmp: &std::path::Path, renderer_name: &std::path::Path) -> ResoBootConfig {
        ResoBootConfig {
            current_directory: tmp.to_path_buf(),
            runtime_config: tmp.join("Renderite.Host.runtimeconfig.json"),
            renderite_directory: tmp.to_path_buf(),
            renderite_executable: renderer_name.to_path_buf(),
            resonite_dir: None,
            shared_memory_prefix: "t".into(),
            is_wine: false,
            renderide_log_level: None,
        }
    }

    #[test]
    fn each_session_gets_a_renderer_name_the_host_can_tell_apart() {
        let dir = tempfile::tempdir().unwrap();
        let target = dir.path().join("renderide-renderer");
        fs::write(&target, b"").unwrap();
        // Must not need a writable launcher folder.
        fs::set_permissions(
            dir.path(),
            std::os::unix::fs::PermissionsExt::from_mode(0o555),
        )
        .unwrap();
        let default = dir.path().join("Renderite.Renderer");
        let mut names = Vec::new();
        for prefix in ["Ab12Cd34Ef56Gh78", "zz98yx76wv54ut32"] {
            let mut config = cfg_with_dirs(dir.path(), &default);
            config.shared_memory_prefix = prefix.into();
            let mut args = Vec::new();
            let folder = use_session_name(&mut config, &mut args).expect("session name");
            let link = config.renderite_executable.clone();
            assert_eq!(args, ["-RendererPath", link.to_str().unwrap()]);
            assert_eq!(fs::read_link(&link).unwrap(), target);
            ensure_link(&config);
            assert!(fs::symlink_metadata(&default).is_err());
            let name = link.file_name().unwrap().to_str().unwrap().to_owned();
            assert!(name.len() < 15 && !name.contains('.'), "{name}");
            names.push(name);
            drop(folder);
            assert!(fs::symlink_metadata(&link).is_err());
        }
        assert_ne!(names[0], names[1]);
    }

    #[test]
    fn session_name_is_skipped_without_a_renderer() {
        let dir = tempfile::tempdir().unwrap();
        let default = dir.path().join("Renderite.Renderer");
        let mut config = cfg_with_dirs(dir.path(), &default);
        config.shared_memory_prefix = "Ab12Cd34Ef56Gh78".into();
        let mut args = Vec::new();
        assert!(use_session_name(&mut config, &mut args).is_none());
        assert_eq!((config.renderite_executable, args), (default, Vec::new()));
    }

    #[test]
    fn ensure_link_creates_symlink_when_missing() {
        let tmp = std::env::temp_dir().join(format!("bootstrapper_stub_{}", std::process::id()));
        let _ = fs::remove_dir_all(&tmp);
        fs::create_dir_all(&tmp).unwrap();
        let target = tmp.join("renderide-renderer");
        fs::write(&target, b"").unwrap();
        let link = tmp.join("Renderite.Renderer");
        let c = cfg_with_dirs(&tmp, &link);
        ensure_link(&c);
        assert!(link.exists());
        let dest = fs::read_link(&link).expect("symlink");
        assert_eq!(dest, target);
        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn ensure_link_refreshes_broken_symlink() {
        let tmp = std::env::temp_dir().join(format!("bootstrapper_stub2_{}", std::process::id()));
        let _ = fs::remove_dir_all(&tmp);
        fs::create_dir_all(&tmp).unwrap();
        let target = tmp.join("renderide-renderer");
        fs::write(&target, b"").unwrap();
        let link = tmp.join("Renderite.Renderer");
        std::os::unix::fs::symlink(tmp.join("wrong"), &link).unwrap();
        let c = cfg_with_dirs(&tmp, &link);
        ensure_link(&c);
        assert_eq!(fs::read_link(&link).unwrap(), target);
        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn ensure_link_refreshes_stale_launcher_symlink() {
        let tmp = std::env::temp_dir().join(format!("bootstrapper_stub4_{}", std::process::id()));
        let _ = fs::remove_dir_all(&tmp);
        fs::create_dir_all(&tmp).unwrap();
        let stale_launcher = tmp.join("renderide");
        fs::write(&stale_launcher, b"launcher").unwrap();
        let target = tmp.join("renderide-renderer");
        fs::write(&target, b"renderer").unwrap();
        let link = tmp.join("Renderite.Renderer");
        std::os::unix::fs::symlink(&stale_launcher, &link).unwrap();
        let c = cfg_with_dirs(&tmp, &link);
        ensure_link(&c);
        assert_eq!(fs::read_link(&link).unwrap(), target);
        let _ = fs::remove_dir_all(&tmp);
    }

    /// When the renderer binary is not yet present (early-startup race or non-bundled deployment),
    /// `ensure_link` must not create a dangling symlink -- the linker stub is only useful when the
    /// real `renderide-renderer` binary already exists in the renderer directory.
    #[test]
    fn ensure_link_is_noop_when_target_missing() {
        let tmp = std::env::temp_dir().join(format!("bootstrapper_stub3_{}", std::process::id()));
        let _ = fs::remove_dir_all(&tmp);
        fs::create_dir_all(&tmp).unwrap();
        let link = tmp.join("Renderite.Renderer");
        let c = cfg_with_dirs(&tmp, &link);
        ensure_link(&c);
        assert!(
            !link.exists() && fs::symlink_metadata(&link).is_err(),
            "no symlink should be created when target is missing"
        );
        let _ = fs::remove_dir_all(&tmp);
    }
}

#[cfg(all(test, target_os = "macos"))]
mod tests_macos {
    use std::fs;

    use super::ensure_link;
    use crate::config::ResoBootConfig;

    fn cfg_with_dirs(tmp: &std::path::Path, link: &std::path::Path) -> ResoBootConfig {
        ResoBootConfig {
            current_directory: tmp.to_path_buf(),
            runtime_config: tmp.join("Renderite.Host.runtimeconfig.json"),
            renderite_directory: tmp.to_path_buf(),
            renderite_executable: link.to_path_buf(),
            resonite_dir: None,
            shared_memory_prefix: "t".into(),
            is_wine: false,
            renderide_log_level: None,
        }
    }

    #[test]
    fn ensure_link_hardlinks_when_missing() {
        let tmp =
            std::env::temp_dir().join(format!("bootstrapper_stub_mac_{}", std::process::id()));
        let _ = fs::remove_dir_all(&tmp);
        fs::create_dir_all(&tmp).unwrap();
        let target = tmp.join("renderide-renderer");
        fs::write(&target, b"bin").unwrap();
        let link = tmp.join("Renderite.Renderer");
        let c = cfg_with_dirs(&tmp, &link);
        ensure_link(&c);
        assert!(link.exists());
        let _ = fs::remove_dir_all(&tmp);
    }

    /// When the renderer binary is not yet present (early-startup race or non-bundled deployment),
    /// `ensure_link` must not create a dangling hard link -- the linker stub is only useful when the
    /// real `renderide-renderer` binary already exists in the renderer directory.
    #[test]
    fn ensure_link_is_noop_when_target_missing() {
        let tmp =
            std::env::temp_dir().join(format!("bootstrapper_stub_mac2_{}", std::process::id()));
        let _ = fs::remove_dir_all(&tmp);
        fs::create_dir_all(&tmp).unwrap();
        let link = tmp.join("Renderite.Renderer");
        let c = cfg_with_dirs(&tmp, &link);
        ensure_link(&c);
        assert!(
            !link.exists() && fs::symlink_metadata(&link).is_err(),
            "no link should be created when target is missing"
        );
        let _ = fs::remove_dir_all(&tmp);
    }
}
