//! Clipboard command handlers.

use std::sync::Once;

use interprocess::Publisher;

use crate::protocol::LoopAction;

// The test harness runs commands concurrently, including on headless hosts.
// Never replace the desktop user's clipboard or read its contents in a test.
#[cfg(test)]
thread_local! {
    static TEST_CLIPBOARD: std::cell::RefCell<String> = const { std::cell::RefCell::new(String::new()) };
}

// The queue dispatches synchronously on one thread. Keep arboard's X11 selection
// server alive there between commands, even when no clipboard manager is running.
#[cfg(all(target_os = "linux", not(test)))]
thread_local! {
    static OWNER: std::cell::RefCell<Option<arboard::Clipboard>> = const { std::cell::RefCell::new(None) };
}

// Cache only successful opens. A later command can retry after a display error.
#[cfg(any(target_os = "linux", test))]
fn get_or_open<T>(slot: &mut Option<T>, open: impl FnOnce() -> Option<T>) -> Option<&mut T> {
    match slot {
        Some(owner) => Some(owner),
        None => Some(slot.insert(open()?)),
    }
}

#[cfg(not(test))]
fn open_clipboard() -> Option<arboard::Clipboard> {
    static FAILED: Once = Once::new();
    arboard::Clipboard::new()
        .inspect_err(|error| {
            FAILED.call_once(|| {
                logger::warn!(
                    "Clipboard initialization failed, will retry on next command: {error}"
                );
            });
        })
        .ok()
}

#[cfg(not(test))]
fn with_clipboard<T>(operation: impl FnOnce(&mut arboard::Clipboard) -> T) -> Option<T> {
    #[cfg(target_os = "linux")]
    {
        OWNER.with_borrow_mut(|slot| {
            let owner = get_or_open(slot, open_clipboard)?;
            static READY: Once = Once::new();
            READY.call_once(|| {
                logger::info!(
                    "Persistent X11 clipboard ready (Wayland requires XWayland bridging)"
                );
            });
            Some(operation(owner))
        })
    }
    #[cfg(not(target_os = "linux"))]
    {
        Some(operation(&mut open_clipboard()?))
    }
}

/// Reads the system clipboard and enqueues UTF-8 bytes, or an empty string on failure.
pub(super) fn handle_get_text(
    outgoing: &mut Publisher,
    cancel: &std::sync::atomic::AtomicBool,
) -> LoopAction {
    #[cfg(test)]
    let text = TEST_CLIPBOARD.with_borrow(Clone::clone);
    #[cfg(not(test))]
    let text = with_clipboard(arboard::Clipboard::get_text)
        .map(|result| {
            result.unwrap_or_else(|error| {
                static FAILED: Once = Once::new();
                FAILED.call_once(|| {
                    logger::warn!("Clipboard read failed, returning empty string to Host: {error}");
                });
                String::new()
            })
        })
        .unwrap_or_default();
    let text = if text.len() > interprocess::clipboard::LIMIT {
        ""
    } else {
        &text
    };
    while !publish(outgoing, text) {
        if cancel.load(std::sync::atomic::Ordering::Relaxed) {
            return LoopAction::Break;
        }
        std::thread::sleep(std::time::Duration::from_millis(5));
    }
    LoopAction::Continue
}

pub(super) fn publish(outgoing: &mut Publisher, text: &str) -> bool {
    if !outgoing.try_enqueue(text.as_bytes()) {
        static FAILED: Once = Once::new();
        FAILED.call_once(|| logger::warn!("GETTEXT response waiting for bootstrapper_out space"));
        return false;
    }
    true
}

/// Writes UTF-8 text to the system clipboard on a best-effort basis.
pub(super) fn handle_set_text(text: &str) -> LoopAction {
    #[cfg(test)]
    TEST_CLIPBOARD.with_borrow_mut(|value| text.clone_into(value));
    #[cfg(not(test))]
    if let Some(Err(error)) = with_clipboard(|clipboard| clipboard.set_text(text)) {
        static FAILED: Once = Once::new();
        FAILED.call_once(|| logger::warn!("Clipboard write failed: {error}"));
    }
    LoopAction::Continue
}

#[cfg(test)]
#[test]
fn retries_failed_open_then_reuses_live_owner() {
    let mut slot = None;
    assert!(get_or_open(&mut slot, || None).is_none());
    if let Some(owner) = get_or_open(&mut slot, || Some(String::new())) {
        owner.push_str("selection");
    }
    assert_eq!(
        get_or_open(&mut slot, || None).map(|s| s.as_str()),
        Some("selection")
    );
}
