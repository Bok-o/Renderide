//! Explains a Host that could not start.
//!
//! The usual cause is the .NET runtime. Resonite's own Linux start script installs and updates it,
//! but nothing does that for someone who only starts this launcher.

use std::path::Path;
use std::process::ExitStatus;

use crate::config::ResoBootConfig;
use crate::paths;

use super::runtime_config::required_dotnet;

/// Exit status of `dotnet` when no installed runtime fits the program. Unix keeps the lowest byte.
const FRAMEWORK_MISSING: u32 = if cfg!(unix) { 0x96 } else { 0x8000_8096 };

/// Reason to show for a Host that failed before it asked for a renderer.
pub(crate) fn describe_early_exit(status: ExitStatus, config: &ResoBootConfig) -> String {
    match paths::resolve_resonite_dir(config.resonite_dir.as_deref()) {
        Ok(dir) if status.code().map(i32::cast_unsigned) == Some(FRAMEWORK_MISSING) => {
            missing_runtime(&dir)
        }
        _ => format!("It ended while it was starting ({status})."),
    }
}

/// Names the missing .NET runtime and how to get it.
pub(super) fn missing_runtime(resonite_dir: &Path) -> String {
    let version = required_dotnet(resonite_dir);
    if let Some(version) = &version
        && cfg!(target_os = "linux")
        && resonite_dir.join("dotnet-install.sh").is_file()
    {
        return format!(
            "It needs the .NET {version} runtime. To install that for Resonite only, run these two commands in a terminal\n\ncd \"{}\"\nbash dotnet-install.sh --channel {version} --runtime dotnet --install-dir ./dotnet-runtime",
            resonite_dir.display()
        );
    }
    let version = version.map_or_else(String::new, |version| format!(" {version}"));
    format!("It needs the .NET{version} runtime, which is not installed.")
}

#[cfg(test)]
mod tests {
    use super::missing_runtime;

    #[test]
    fn missing_runtime_names_the_version_the_host_asks_for() {
        let dir = tempfile::tempdir().unwrap();
        assert!(missing_runtime(dir.path()).contains(".NET runtime"));
        std::fs::write(
            dir.path().join("Renderite.Host.runtimeconfig.json"),
            r#"{"runtimeOptions":{"tfm":"net11.0"}}"#,
        )
        .unwrap();
        assert!(missing_runtime(dir.path()).contains(".NET 11.0 runtime"));
        std::fs::write(dir.path().join("dotnet-install.sh"), "").unwrap();
        assert_eq!(
            missing_runtime(dir.path()).contains("--channel 11.0"),
            cfg!(target_os = "linux")
        );
    }
}
