//! Clipboard command handlers.

use interprocess::Publisher;

use crate::protocol::LoopAction;

// The test harness runs commands concurrently, including on headless hosts.
// Never replace the desktop user's clipboard or read its contents in a test.
#[cfg(test)]
thread_local! {
    static TEST_CLIPBOARD: std::cell::RefCell<String> = const { std::cell::RefCell::new(String::new()) };
}

/// Reads the system clipboard and enqueues UTF-8 bytes, or an empty string on failure.
pub(super) fn handle_get_text(outgoing: &mut Publisher) -> LoopAction {
    logger::info!("Getting clipboard text");
    #[cfg(test)]
    let text = TEST_CLIPBOARD.with_borrow(Clone::clone);
    #[cfg(not(test))]
    let text = match arboard::Clipboard::new().and_then(|mut c| c.get_text()) {
        Ok(t) => t,
        Err(e) => {
            logger::warn!("Clipboard read failed, returning empty string to Host: {e}");
            String::new()
        }
    };
    if !outgoing.try_enqueue(text.as_bytes()) {
        logger::warn!("Failed to enqueue GETTEXT response on bootstrapper_out");
    }
    LoopAction::Continue
}

/// Writes UTF-8 text to the system clipboard on a best-effort basis.
pub(super) fn handle_set_text(text: &str) -> LoopAction {
    logger::info!("Setting clipboard text");
    #[cfg(test)]
    TEST_CLIPBOARD.with_borrow_mut(|value| text.clone_into(value));
    #[cfg(not(test))]
    if let Ok(mut clipboard) = arboard::Clipboard::new() {
        let _ = clipboard.set_text(text);
    }
    LoopAction::Continue
}
