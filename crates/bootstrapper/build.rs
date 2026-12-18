//! Build script that embeds a Windows side-by-side manifest declaring a
//! dependency on Common Controls v6, so `rfd`'s `TaskDialogIndirect` import
//! resolves at process load time instead of failing with "Entry Point Not
//! Found in comctl32.dll".
mod build_support;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    println!("cargo:rerun-if-changed=build.rs");
    println!("cargo:rerun-if-changed=build_support.rs");
    println!("cargo:rerun-if-changed=build_support");
    emit_release_metadata();
    remove_stale_bootstrapper_artifacts();
    if std::env::var("CARGO_CFG_TARGET_OS").as_deref() == Ok("macos") {
        let out = std::path::PathBuf::from(std::env::var_os("OUT_DIR").ok_or("missing OUT_DIR")?);
        let profile = build_support::stale_bootstrapper_artifacts::artifact_dir_from_out_dir(&out)
            .ok_or("missing profile directory")?;
        for file in [
            "build.sh",
            "StartupHook.cs",
            "Renderide.MacOS.csproj",
            "semaphore.c",
        ] {
            println!("cargo:rerun-if-changed=../../platform/macos/{file}");
        }
        if !std::process::Command::new("bash")
            .arg("../../platform/macos/build.sh")
            .arg(profile)
            .status()?
            .success()
        {
            return Err(
                "macOS IPC bridge requires Xcode command line tools and .NET 10 SDK".into(),
            );
        }
    }
    if std::env::var_os("CARGO_CFG_WINDOWS").is_some() {
        use embed_manifest::{embed_manifest, new_manifest};
        embed_manifest(new_manifest("Renderide.Bootstrapper"))?;
    }
    Ok(())
}

/// Forwards CI release metadata into the compiled launcher when the release
/// workflow supplies it. Local builds leave these unset, which keeps update
/// checks disabled without needing fragile source-tree detection.
fn emit_release_metadata() {
    for key in [
        "RENDERIDE_RELEASE_CHANNEL",
        "RENDERIDE_RELEASE_TAG",
        "RENDERIDE_RELEASE_COMMIT",
        "RENDERIDE_RELEASE_PLATFORM",
    ] {
        println!("cargo:rerun-if-env-changed={key}");
        if let Ok(value) = std::env::var(key)
            && !value.trim().is_empty()
        {
            println!("cargo:rustc-env={key}={value}");
        }
    }
}

fn remove_stale_bootstrapper_artifacts() {
    let Some(out_dir) = std::env::var_os("OUT_DIR") else {
        println!("cargo:warning=bootstrapper cleanup: OUT_DIR is not set");
        return;
    };

    //TODO: Remove this migration cleanup after stale pre-rename bootstrapper artifacts have aged out of developer build directories.
    build_support::stale_bootstrapper_artifacts::remove_stale_bootstrapper_artifacts(
        &std::path::PathBuf::from(out_dir),
    );
}
