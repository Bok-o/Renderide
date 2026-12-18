//! Cargo artifact-directory helpers shared by build-script asset copy steps.

use std::path::{Path, PathBuf};

/// Locate the profile directory in both build/<package>-<hash>/out and
/// build/<package>/<hash>/out layouts, including custom and cross-target profiles.
pub fn artifact_dir_from_out_dir(out_dir: &Path) -> Option<PathBuf> {
    if !out_dir.ends_with("out") {
        return None;
    }
    out_dir
        .ancestors()
        .skip(2)
        .take(2)
        .find(|path| path.ends_with("build"))?
        .parent()
        .map(Path::to_path_buf)
}
