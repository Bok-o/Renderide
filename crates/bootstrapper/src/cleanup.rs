//! Best-effort removal of what a session leaves in shared memory.

#[cfg(target_os = "linux")]
use std::fs;
#[cfg(target_os = "linux")]
use std::path::Path;

#[cfg(target_os = "linux")]
use interprocess::LINUX_SHM_MEMORY_DIR;

/// Removes the shared memory of the session with this prefix when dropped.
pub struct SessionSharedMemory<'a>(pub &'a str);

impl Drop for SessionSharedMemory<'_> {
    fn drop(&mut self) {
        remove_session_shared_memory(self.0);
    }
}

/// Deletes the queue files, asset buffers and semaphores of one session.
///
/// The Host creates most of them and cannot remove them when it is killed or crashes. They live in
/// memory and would stay there until the next reboot. The random prefix keeps other sessions safe.
///
/// Linux only; other platforms compile to a no-op.
#[cfg(target_os = "linux")]
fn remove_session_shared_memory(shared_memory_prefix: &str) {
    // Every file name contains an empty prefix.
    if shared_memory_prefix.len() < 8 {
        return;
    }
    let shm = Path::new("/dev/shm");
    let mmf = Path::new(LINUX_SHM_MEMORY_DIR);

    for base in [shm, mmf] {
        if base.exists() {
            let _ = remove_files_recursive_matching(base, shared_memory_prefix);
        }
    }
}

/// Other platforms free named shared memory with its last handle.
#[cfg(not(target_os = "linux"))]
const fn remove_session_shared_memory(_shared_memory_prefix: &str) {}

/// Recursively deletes regular files under `dir` whose names contain `needle`.
#[cfg(target_os = "linux")]
fn remove_files_recursive_matching(dir: &Path, needle: &str) -> std::io::Result<()> {
    if !dir.exists() {
        return Ok(());
    }
    for entry in fs::read_dir(dir)? {
        let entry = entry?;
        let path = entry.path();
        let Ok(ty) = entry.file_type() else {
            continue;
        };
        if ty.is_dir() {
            let _ = remove_files_recursive_matching(&path, needle);
        } else if !ty.is_dir()
            && path
                .file_name()
                .and_then(|n| n.to_str())
                .is_some_and(|n| n.contains(needle))
        {
            let _ = fs::remove_file(&path);
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    #[cfg(target_os = "linux")]
    use super::*;
    #[cfg(target_os = "linux")]
    use std::io::Write;

    #[cfg(target_os = "linux")]
    #[test]
    fn remove_matching_only_prefix_files() {
        let tmp = std::env::temp_dir().join(format!("bootstrapper_cleanup_{}", std::process::id()));
        let _ = fs::remove_dir_all(&tmp);
        fs::create_dir_all(tmp.join("nested")).unwrap();
        let needle = "abc123PREFIX";
        let mut f = fs::File::create(tmp.join(format!("{needle}.qu"))).unwrap();
        writeln!(f, "x").unwrap();
        fs::File::create(tmp.join("other.qu")).unwrap();
        remove_files_recursive_matching(&tmp, needle).unwrap();
        assert!(!tmp.join(format!("{needle}.qu")).exists());
        assert!(tmp.join("other.qu").exists());
        let _ = fs::remove_dir_all(&tmp);
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn remove_nested_multiple_matches() {
        let tmp = std::env::temp_dir().join(format!(
            "bootstrapper_cleanup_nested_{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&tmp);
        let needle = "needleX";
        fs::create_dir_all(tmp.join("a/b")).unwrap();
        fs::write(tmp.join(format!("x_{needle}_1.qu")), b"1").unwrap();
        fs::write(tmp.join("a").join(format!("{needle}.qu")), b"2").unwrap();
        fs::write(tmp.join("a/b/keep.qu"), b"k").unwrap();
        remove_files_recursive_matching(&tmp, needle).unwrap();
        assert!(!tmp.join(format!("x_{needle}_1.qu")).exists());
        assert!(!tmp.join("a").join(format!("{needle}.qu")).exists());
        assert!(tmp.join("a/b/keep.qu").exists());
        let _ = fs::remove_dir_all(&tmp);
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn remove_missing_root_ok() {
        let p = std::env::temp_dir().join(format!(
            "bootstrapper_cleanup_missing_{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&p);
        remove_files_recursive_matching(&p, "x").unwrap();
    }
}
