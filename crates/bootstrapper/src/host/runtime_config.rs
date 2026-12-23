//! Runtime configuration adjustments needed before Host startup.

use std::fs;
use std::path::Path;

use serde_json::Value;

/// Runtime configuration file shipped next to `Renderite.Host.dll`.
const RENDERITE_HOST_RUNTIME_CONFIG: &str = "Renderite.Host.runtimeconfig.json";

fn without_windows_desktop(contents: &[u8]) -> std::io::Result<Option<Value>> {
    let mut json: Value =
        serde_json::from_slice(contents.strip_prefix(b"\xef\xbb\xbf").unwrap_or(contents))?;
    let Some(frameworks) = json
        .get_mut("runtimeOptions")
        .and_then(|options| options.get_mut("frameworks"))
        .and_then(Value::as_array_mut)
    else {
        return Ok(None);
    };
    let before = frameworks.len();
    frameworks.retain(|entry| {
        entry.get("name").and_then(Value::as_str) != Some("Microsoft.WindowsDesktop.App")
    });
    Ok((frameworks.len() != before).then_some(json))
}

/// .NET version the Host is built for, such as `11.0`.
pub(super) fn required_dotnet(resonite_dir: &Path) -> Option<String> {
    let contents = fs::read(resonite_dir.join(RENDERITE_HOST_RUNTIME_CONFIG)).ok()?;
    let json: Value =
        serde_json::from_slice(contents.strip_prefix(b"\xef\xbb\xbf").unwrap_or(&contents)).ok()?;
    let version = json["runtimeOptions"]["tfm"]
        .as_str()?
        .strip_prefix("net")?;
    Some(version.to_owned())
}

/// The Wine wrapper launches its own dotnet command and reads the depot config directly.
pub fn strip_windows_desktop_from_runtime_config(path: &Path) {
    let result = (|| -> std::io::Result<()> {
        if let Some(json) = without_windows_desktop(&fs::read(path)?)? {
            fs::write(path, serde_json::to_vec_pretty(&json)?)?;
        }
        Ok(())
    })();
    if let Err(error) = result
        && error.kind() != std::io::ErrorKind::NotFound
    {
        logger::warn!("Could not adjust Wine runtime config {path:?}: {error}");
    }
}

/// Native Unix launches can share a read-only Windows depot. Keep this file alive
/// until the host exits because dotnet opens it asynchronously after spawn.
pub(super) fn prepare_native_host_runtime_config(
    resonite_dir: &Path,
) -> std::io::Result<Option<tempfile::TempPath>> {
    let path = resonite_dir.join(RENDERITE_HOST_RUNTIME_CONFIG);
    let contents = match fs::read(&path) {
        Ok(contents) => contents,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(error) => return Err(error),
    };
    let Some(json) = without_windows_desktop(&contents)? else {
        return Ok(None);
    };
    let mut file = tempfile::Builder::new()
        .prefix("renderide-")
        .suffix(".runtimeconfig.json")
        .tempfile()?;
    serde_json::to_writer(&mut file, &json)?;
    Ok(Some(file.into_temp_path()))
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn native_override_keeps_the_original_depot_intact() {
        let depot = tempfile::tempdir().unwrap();
        let path = depot.path().join(RENDERITE_HOST_RUNTIME_CONFIG);
        let config = json!({"runtimeOptions":{
            "tfm":"net11.0",
            "frameworks":[
                {"name":"Microsoft.NETCore.App","version":"11.0.0"},
                {"name":"Microsoft.WindowsDesktop.App","version":"11.0.0"}
            ],
            "configProperties":{"example":true}
        }});
        let bytes = serde_json::to_vec(&config).unwrap();
        fs::write(&path, &bytes).unwrap();
        let temp = prepare_native_host_runtime_config(depot.path())
            .unwrap()
            .unwrap();
        let copy = temp.to_path_buf();
        assert_eq!(fs::read(&path).unwrap(), bytes);
        let mut expected = config;
        expected["runtimeOptions"]["frameworks"]
            .as_array_mut()
            .unwrap()
            .pop();
        assert_eq!(
            serde_json::from_slice::<Value>(&fs::read(&copy).unwrap()).unwrap(),
            expected
        );
        drop(temp);
        assert!(!copy.exists());
    }

    #[test]
    fn native_override_skips_missing_and_portable_configs() {
        let depot = tempfile::tempdir().unwrap();
        assert!(
            prepare_native_host_runtime_config(depot.path())
                .unwrap()
                .is_none()
        );
        fs::write(
            depot.path().join(RENDERITE_HOST_RUNTIME_CONFIG),
            br#"{"runtimeOptions":{"frameworks":[{"name":"Microsoft.NETCore.App"}]}}"#,
        )
        .unwrap();
        assert!(
            prepare_native_host_runtime_config(depot.path())
                .unwrap()
                .is_none()
        );
    }

    #[test]
    fn strip_windows_desktop_noop_when_missing_file() {
        let path = std::env::temp_dir().join(format!(
            "bootstrapper_runtime_cfg_missing_{}",
            std::process::id()
        ));
        let _ = fs::remove_file(&path);
        strip_windows_desktop_from_runtime_config(&path);
    }

    #[test]
    fn strip_windows_desktop_removes_desktop_framework() {
        let path = std::env::temp_dir().join(format!(
            "bootstrapper_runtime_cfg_strip_{}",
            std::process::id()
        ));
        let before = json!({
            "runtimeOptions": {
                "frameworks": [
                    {"name": "Microsoft.NETCore.App", "version": "8.0.0"},
                    {"name": "Microsoft.WindowsDesktop.App", "version": "8.0.0"}
                ]
            }
        });
        fs::write(&path, serde_json::to_string_pretty(&before).unwrap()).unwrap();
        strip_windows_desktop_from_runtime_config(&path);
        let after: Value = serde_json::from_str(&fs::read_to_string(&path).unwrap()).unwrap();
        let frameworks = after["runtimeOptions"]["frameworks"].as_array().unwrap();
        assert_eq!(frameworks.len(), 1);
        assert_eq!(
            frameworks[0]["name"].as_str(),
            Some("Microsoft.NETCore.App")
        );
        let _ = fs::remove_file(&path);
    }

    #[test]
    fn strip_windows_desktop_idempotent() {
        let path = std::env::temp_dir().join(format!(
            "bootstrapper_runtime_cfg_idem_{}",
            std::process::id()
        ));
        let before = json!({
            "runtimeOptions": {
                "frameworks": [
                    {"name": "Microsoft.NETCore.App", "version": "8.0.0"},
                    {"name": "Microsoft.WindowsDesktop.App", "version": "8.0.0"}
                ]
            }
        });
        fs::write(&path, serde_json::to_string_pretty(&before).unwrap()).unwrap();
        strip_windows_desktop_from_runtime_config(&path);
        let once = fs::read_to_string(&path).unwrap();
        strip_windows_desktop_from_runtime_config(&path);
        let twice = fs::read_to_string(&path).unwrap();
        assert_eq!(once, twice);
        let _ = fs::remove_file(&path);
    }

    #[test]
    fn strip_windows_desktop_no_runtime_options_no_rewrite() {
        let path = std::env::temp_dir().join(format!(
            "bootstrapper_runtime_cfg_noro_{}",
            std::process::id()
        ));
        let before = json!({ "other": 1 });
        fs::write(&path, serde_json::to_string_pretty(&before).unwrap()).unwrap();
        strip_windows_desktop_from_runtime_config(&path);
        let after: Value = serde_json::from_str(&fs::read_to_string(&path).unwrap()).unwrap();
        assert_eq!(after, before);
        let _ = fs::remove_file(&path);
    }

    #[test]
    fn strip_windows_desktop_empty_frameworks_array() {
        let path = std::env::temp_dir().join(format!(
            "bootstrapper_runtime_cfg_empty_fw_{}",
            std::process::id()
        ));
        let before = json!({ "runtimeOptions": { "frameworks": [] } });
        fs::write(&path, serde_json::to_string_pretty(&before).unwrap()).unwrap();
        strip_windows_desktop_from_runtime_config(&path);
        let after: Value = serde_json::from_str(&fs::read_to_string(&path).unwrap()).unwrap();
        assert_eq!(
            after["runtimeOptions"]["frameworks"]
                .as_array()
                .unwrap()
                .len(),
            0
        );
        let _ = fs::remove_file(&path);
    }

    #[test]
    fn strip_windows_desktop_non_array_frameworks_is_noop() {
        let path = std::env::temp_dir().join(format!(
            "bootstrapper_runtime_cfg_fw_object_{}",
            std::process::id()
        ));
        let before =
            json!({ "runtimeOptions": { "frameworks": {"name": "Microsoft.WindowsDesktop.App"} } });
        fs::write(&path, serde_json::to_string_pretty(&before).unwrap()).unwrap();

        strip_windows_desktop_from_runtime_config(&path);

        let after: Value = serde_json::from_str(&fs::read_to_string(&path).unwrap()).unwrap();
        assert_eq!(after, before);
        let _ = fs::remove_file(&path);
    }

    #[test]
    fn strip_windows_desktop_retains_framework_entries_without_name() {
        let path = std::env::temp_dir().join(format!(
            "bootstrapper_runtime_cfg_missing_name_{}",
            std::process::id()
        ));
        let before = json!({
            "runtimeOptions": {
                "frameworks": [
                    {"version": "8.0.0"},
                    {"name": "Microsoft.WindowsDesktop.App", "version": "8.0.0"},
                    {"name": "Microsoft.NETCore.App", "version": "8.0.0"}
                ]
            }
        });
        fs::write(&path, serde_json::to_string_pretty(&before).unwrap()).unwrap();

        strip_windows_desktop_from_runtime_config(&path);

        let after: Value = serde_json::from_str(&fs::read_to_string(&path).unwrap()).unwrap();
        let frameworks = after["runtimeOptions"]["frameworks"].as_array().unwrap();
        assert_eq!(frameworks.len(), 2);
        assert!(frameworks.iter().any(|f| f.get("name").is_none()));
        assert!(frameworks.iter().any(|f| {
            f.get("name").and_then(|name| name.as_str()) == Some("Microsoft.NETCore.App")
        }));
        let _ = fs::remove_file(&path);
    }

    #[test]
    fn strip_windows_desktop_removes_all_desktop_framework_entries() {
        let path = std::env::temp_dir().join(format!(
            "bootstrapper_runtime_cfg_multi_desktop_{}",
            std::process::id()
        ));
        let before = json!({
            "runtimeOptions": {
                "frameworks": [
                    {"name": "Microsoft.WindowsDesktop.App", "version": "7.0.0"},
                    {"name": "Microsoft.NETCore.App", "version": "8.0.0"},
                    {"name": "Microsoft.WindowsDesktop.App", "version": "8.0.0"}
                ]
            }
        });
        fs::write(&path, serde_json::to_string_pretty(&before).unwrap()).unwrap();

        strip_windows_desktop_from_runtime_config(&path);

        let after: Value = serde_json::from_str(&fs::read_to_string(&path).unwrap()).unwrap();
        let frameworks = after["runtimeOptions"]["frameworks"].as_array().unwrap();
        assert_eq!(frameworks.len(), 1);
        assert_eq!(
            frameworks[0]["name"].as_str(),
            Some("Microsoft.NETCore.App")
        );
        let _ = fs::remove_file(&path);
    }

    #[test]
    fn strip_windows_desktop_only_desktop_framework_removed() {
        let path = std::env::temp_dir().join(format!(
            "bootstrapper_runtime_cfg_only_desktop_{}",
            std::process::id()
        ));
        let before = json!({
            "runtimeOptions": {
                "frameworks": [
                    {"name": "Microsoft.WindowsDesktop.App", "version": "8.0.0"}
                ]
            }
        });
        fs::write(&path, serde_json::to_string_pretty(&before).unwrap()).unwrap();
        strip_windows_desktop_from_runtime_config(&path);
        let after: Value = serde_json::from_str(&fs::read_to_string(&path).unwrap()).unwrap();
        assert!(
            after["runtimeOptions"]["frameworks"]
                .as_array()
                .unwrap()
                .is_empty()
        );
        let _ = fs::remove_file(&path);
    }

    #[test]
    fn strip_windows_desktop_invalid_json_is_noop() {
        let path = std::env::temp_dir().join(format!(
            "bootstrapper_runtime_cfg_bad_{}",
            std::process::id()
        ));
        fs::write(&path, b"not json").unwrap();
        strip_windows_desktop_from_runtime_config(&path);
        assert_eq!(fs::read_to_string(&path).unwrap(), "not json");
        let _ = fs::remove_file(&path);
    }
}
