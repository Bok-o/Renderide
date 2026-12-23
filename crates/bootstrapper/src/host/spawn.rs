//! Host command construction, spawning, and child lifetime registration.

use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};

use crate::child_lifetime::ChildLifetimeGroup;
use crate::config::ResoBootConfig;
use crate::paths;

use super::runtime_config::{
    prepare_native_host_runtime_config, strip_windows_desktop_from_runtime_config,
};
use super::startup_failure::missing_runtime;

/// Configures stdio pipes and working directory for a Host launch.
fn apply_host_stdio(cmd: &mut Command, cwd: &Path) {
    cmd.current_dir(cwd)
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
}

/// Prepares the command, spawns, and registers the child with `lifetime`.
fn finish_spawn(mut cmd: Command, lifetime: &ChildLifetimeGroup) -> std::io::Result<Child> {
    logger::info!(
        "Host spawn command: program={:?} cwd={:?}",
        cmd.get_program(),
        cmd.get_current_dir()
    );
    lifetime.prepare_command(&mut cmd);
    lifetime.register_spawned(cmd.spawn()?, "Host")
}

/// The optional config must outlive dotnet startup.
pub(crate) type HostLaunch = (Child, Option<tempfile::TempPath>);

/// Spawns the Renderite Host and registers it with `lifetime`.
pub fn spawn_host(
    config: &ResoBootConfig,
    args: &[String],
    lifetime: &ChildLifetimeGroup,
) -> std::io::Result<HostLaunch> {
    if config.is_wine {
        logger::info!("Detected Wine; altering startup sequence accordingly.");
        strip_windows_desktop_from_runtime_config(&config.runtime_config);
        logger::info!("Starting LinuxBootstrap.sh via `start` to run the main program.");
        let mut cmd = Command::new("start");
        cmd.args(["/b", "/unix", "./LinuxBootstrap.sh"]).args(args);
        apply_host_stdio(&mut cmd, &config.current_directory);
        Ok((finish_spawn(cmd, lifetime)?, None))
    } else {
        let resonite_dir =
            std::path::absolute(paths::resolve_resonite_dir(config.resonite_dir.as_deref())?)?;
        logger::info!("Resonite dir: {:?}", resonite_dir);

        let dotnet = paths::find_dotnet_for_host(&resonite_dir);
        let host_dll: PathBuf = resonite_dir.join(paths::RENDERITE_HOST_DLL);
        if !host_dll.is_file() {
            return Err(std::io::Error::new(
                std::io::ErrorKind::NotFound,
                format!(
                    "Expected a regular file at {}. Verify the Resonite game files in Steam.",
                    host_dll.display()
                ),
            ));
        }

        logger::info!(
            "Starting Renderite.Host via dotnet at {:?} with {:?}",
            dotnet,
            host_dll
        );
        let mut cmd = Command::new(&dotnet);
        #[cfg(target_os = "linux")]
        cmd.env_remove("WAYLAND_SOCKET");
        #[cfg(target_os = "macos")]
        {
            let bridge = config.renderite_directory.join("Renderide.MacOS.dll");
            let mut hooks = vec![bridge];
            if let Some(existing) = std::env::var_os("DOTNET_STARTUP_HOOKS") {
                hooks
                    .extend(std::env::split_paths(&existing).filter(|p| !p.as_os_str().is_empty()));
            }
            cmd.env(
                "DOTNET_STARTUP_HOOKS",
                std::env::join_paths(hooks).map_err(std::io::Error::other)?,
            );
        }
        let runtime_config = if cfg!(any(target_os = "linux", target_os = "macos")) {
            prepare_native_host_runtime_config(&resonite_dir)?
        } else {
            None
        };
        if let Some(path) = &runtime_config {
            cmd.args(["exec", "--runtimeconfig"]).arg(path);
        }
        cmd.arg(&host_dll).args(args);
        apply_host_stdio(&mut cmd, &resonite_dir);
        let child = finish_spawn(cmd, lifetime).map_err(|e| {
            // A bundled runtime has a full path and was found before.
            if e.kind() == std::io::ErrorKind::NotFound && dotnet.is_relative() {
                std::io::Error::new(e.kind(), missing_runtime(&resonite_dir))
            } else {
                std::io::Error::new(e.kind(), format!("Could not run {}: {e}", dotnet.display()))
            }
        })?;
        Ok((child, runtime_config))
    }
}
