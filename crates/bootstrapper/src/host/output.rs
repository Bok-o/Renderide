//! Host stdout and stderr draining into bootstrapper-owned log files.

use std::fs;
use std::io::{BufRead, BufReader, Read, Write};
use std::path::PathBuf;

/// Drains a reader into a log file line-by-line with a prefix.
///
/// Reads bytes, because the Host and the libraries it loads do not always write UTF-8. Keeps
/// reading without a log file, because a closed pipe ends programs that share the Host's output.
pub fn spawn_output_drainer(
    log_path: PathBuf,
    reader: impl Read + Send + 'static,
    prefix: &'static str,
) -> std::thread::JoinHandle<()> {
    std::thread::spawn(move || {
        let mut file = fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(&log_path)
            .inspect_err(|e| {
                logger::warn!("Could not open host log {log_path:?} for drainer: {e}");
            })
            .ok();
        let mut buf_reader = BufReader::new(reader);
        let mut line = Vec::new();
        while buf_reader.read_until(b'\n', &mut line).is_ok_and(|n| n > 0) {
            if let Some(file) = &mut file {
                let text = String::from_utf8_lossy(&line);
                let _ = writeln!(file, "{} {}", prefix, text.trim_end());
                let _ = file.flush();
            }
            line.clear();
        }
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Cursor;

    #[test]
    fn spawn_output_drainer_writes_prefixed_lines() {
        let log_path =
            std::env::temp_dir().join(format!("bootstrapper_drainer_{}.log", std::process::id()));
        let _ = fs::remove_file(&log_path);
        let input = b"line one\nline two\n";
        let handle = spawn_output_drainer(log_path.clone(), Cursor::new(input), "[P]");
        handle.join().expect("drain output");
        let out = fs::read_to_string(&log_path).expect("read log");
        assert!(out.contains("[P] line one"));
        assert!(out.contains("[P] line two"));
        let _ = fs::remove_file(&log_path);
    }

    #[test]
    fn lines_after_invalid_utf8_still_reach_the_log() {
        let dir = tempfile::tempdir().expect("dir");
        let log_path = dir.path().join("host.log");
        let input = b"before\ncaf\xe9\nafter\n";
        spawn_output_drainer(log_path.clone(), Cursor::new(input), "[P]")
            .join()
            .expect("drain output");
        let out = fs::read_to_string(&log_path).expect("read log");
        assert_eq!(out, "[P] before\n[P] caf\u{fffd}\n[P] after\n");
    }

    #[test]
    fn output_is_read_to_the_end_without_a_log_file() {
        struct CountReads(
            Cursor<Vec<u8>>,
            std::sync::Arc<std::sync::atomic::AtomicUsize>,
        );
        impl Read for CountReads {
            fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
                let n = self.0.read(buf)?;
                self.1.fetch_add(n, std::sync::atomic::Ordering::SeqCst);
                Ok(n)
            }
        }
        let dir = tempfile::tempdir().expect("dir");
        let read = std::sync::Arc::default();
        let input = CountReads(
            Cursor::new(vec![b'\n'; 100_000]),
            std::sync::Arc::clone(&read),
        );
        // A folder cannot be opened for appending.
        spawn_output_drainer(dir.path().to_path_buf(), input, "[P]")
            .join()
            .expect("drain output");
        assert_eq!(read.load(std::sync::atomic::Ordering::SeqCst), 100_000);
    }

    #[test]
    fn spawn_output_drainer_trims_line_endings_only() {
        let log_path = std::env::temp_dir().join(format!(
            "bootstrapper_drainer_trim_{}.log",
            std::process::id()
        ));
        let _ = fs::remove_file(&log_path);
        let handle = spawn_output_drainer(log_path.clone(), Cursor::new(b"  padded  \r\n"), "[P]");
        handle.join().expect("drain output");
        let out = fs::read_to_string(&log_path).expect("read log");
        assert!(out.contains("[P]   padded"));
        assert!(!out.contains('\r'));
        let _ = fs::remove_file(&log_path);
    }
}
