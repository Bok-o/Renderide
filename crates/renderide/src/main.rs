//! Renderer binary entry point.

use mimalloc::MiMalloc;

#[global_allocator]
static GLOBAL: MiMalloc = MiMalloc;

fn main() {
    #[cfg(target_os = "linux")]
    // SAFETY: single-threaded entry, before any other descriptor users. The
    // launcher transfers exclusive ownership of the advertised socket.
    unsafe {
        interprocess::clipboard::reserve();
    }
    match renderide::run() {
        Ok(exit) => std::process::exit(exit.process_code()),
        Err(e) => {
            if logger::is_initialized() {
                logger::error!("{e}");
            } else {
                #[expect(clippy::print_stderr, reason = "logger failed to initialize")]
                {
                    eprintln!("renderide: {e}");
                }
            }
            std::process::exit(1);
        }
    }
}
