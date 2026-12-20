//! Clipboard requests are serialized by the socket worker. A file drop may
//! still be fetching concurrently, even on the same window.
use interprocess::clipboard::{Frame, LIMIT};
use std::sync::mpsc::{Receiver, SyncSender};
use std::time::Instant;
use winit::data_transfer::{DataTransferId, DataTransferSendBuilder, TypeHint};
use winit::event::WindowEvent;
use winit::event_loop::{ActiveEventLoop, AsyncRequestSerial};

struct Request {
    frame: Frame,
    deadline: Instant,
    reply: SyncSender<Frame>,
}

struct Fetch {
    id: DataTransferId,
    serial: AsyncRequestSerial,
    request: u64,
    reply: SyncSender<Frame>,
}

pub(super) struct Bridge {
    incoming: Receiver<Request>,
    fetch: Option<Fetch>,
}

#[cfg(target_os = "linux")]
pub(super) fn start(event_loop: &dyn ActiveEventLoop, wayland: bool) -> Option<Bridge> {
    use interprocess::clipboard::{VERSION, take_channel};
    use std::{sync::mpsc, time::Duration};
    let (socket, generation) = take_channel()?;
    let proxy = event_loop.create_proxy();
    let (tx, incoming) = mpsc::sync_channel(1);
    std::thread::Builder::new()
        .name("clipboard".into())
        .spawn(move || {
            if Frame::Hello(VERSION, generation, wayland)
                .write(&socket)
                .is_err()
            {
                return;
            }
            logger::info!(
                "Clipboard backend={} generation={generation} native_read_limit={LIMIT} pipe_timeout_ms=450",
                if wayland {
                    "winit-wayland"
                } else {
                    "arboard-x11"
                }
            );
            if !wayland {
                return;
            }
            while let Ok(frame) = Frame::read(&socket) {
                let (Frame::GetText(id) | Frame::SetText(id, _)) = frame else {
                    break;
                };
                let (reply, response) = mpsc::sync_channel(1);
                let deadline = Instant::now() + Duration::from_millis(500);
                let result = match enqueue(&tx, Request { frame, deadline, reply }) {
                    Some(true) => {
                        proxy.wake_up();
                        response
                            .recv_timeout(deadline.saturating_duration_since(Instant::now()))
                            .unwrap_or_else(|_| fail(id))
                    }
                    Some(false) => fail(id),
                    None => break,
                };
                if result.write(&socket).is_err() {
                    break;
                }
            }
        })
        .ok()?;
    Some(Bridge {
        incoming,
        fetch: None,
    })
}

fn enqueue(tx: &SyncSender<Request>, request: Request) -> Option<bool> {
    use std::sync::mpsc::TrySendError;
    match tx.try_send(request) {
        Ok(()) => Some(true),
        Err(TrySendError::Full(_)) => Some(false),
        Err(TrySendError::Disconnected(_)) => None,
    }
}

#[cfg(test)]
#[path = "../../../../../vendor/winit-wayland/src/clipboard_read.rs"]
mod clipboard_read;

#[test]
fn bounded_selection_and_worker_recovery() {
    use std::sync::mpsc;
    let mut buf = vec![0; LIMIT - 1];
    assert!(clipboard_read::read_selection(&mut &[0u8][..], &mut buf).is_ok());
    assert!(clipboard_read::read_selection(&mut std::io::repeat(0), &mut buf).is_err());
    assert_eq!(buf.len(), LIMIT + 1);
    let (tx, rx) = mpsc::sync_channel(1);
    let send = || {
        enqueue(
            &tx,
            Request {
                frame: Frame::GetText(1),
                deadline: Instant::now(),
                reply: mpsc::sync_channel(1).0,
            },
        )
    };
    assert_eq!(send(), Some(true));
    assert_eq!(send(), Some(false));
    drop(rx.try_recv().unwrap());
    assert_eq!(send(), Some(true));
    drop(rx);
    assert_eq!(send(), None);
}

fn fail(id: u64) -> Frame {
    static FAILED: std::sync::Once = std::sync::Once::new();
    FAILED
        .call_once(|| logger::warn!("Clipboard backend=winit-wayland id={id} result=unavailable"));
    Frame::Error(id, "unavailable".into())
}

pub(super) trait Selection {
    fn fetch_text(&self) -> Option<(DataTransferId, AsyncRequestSerial)>;
    fn offer(&self, provider: Box<dyn winit::data_transfer::DataTransferSend>) -> bool;
}

impl Selection for dyn ActiveEventLoop + '_ {
    fn fetch_text(&self) -> Option<(DataTransferId, AsyncRequestSerial)> {
        let id = self.clipboard().ok()??;
        if !self.data_transfer(id).ok()?.has_type(&TypeHint::Plaintext) {
            return None;
        }
        Some((id, self.fetch_data_transfer(id, &TypeHint::Plaintext).ok()?))
    }
    fn offer(&self, provider: Box<dyn winit::data_transfer::DataTransferSend>) -> bool {
        self.set_clipboard(provider).is_ok()
    }
}

impl Bridge {
    pub(super) fn dispatch(&mut self, selection: &(impl Selection + ?Sized)) {
        while let Ok(Request {
            frame,
            deadline,
            reply,
        }) = self.incoming.try_recv()
        {
            // A new request means the previous fetch completed or timed out.
            self.fetch = None;
            if Instant::now() >= deadline {
                continue;
            }
            let response = match frame {
                Frame::SetText(id, text) => {
                    let bytes = text.len();
                    let provider = DataTransferSendBuilder::new(text)
                        .with_type(TypeHint::Plaintext, |value, _| Some(value.clone()))
                        .build();
                    if selection.offer(provider) {
                        static SET: std::sync::Once = std::sync::Once::new();
                        SET.call_once(|| {
                            logger::info!(
                                "Clipboard backend=winit-wayland op=set id={id} result=ok bytes={bytes}"
                            );
                        });
                        Frame::Ack(id)
                    } else {
                        fail(id)
                    }
                }
                Frame::GetText(request) => {
                    if let Some((id, serial)) = selection.fetch_text() {
                        self.fetch = Some(Fetch {
                            id,
                            serial,
                            request,
                            reply,
                        });
                        continue;
                    }
                    fail(request)
                }
                _ => continue,
            };
            let _ = reply.try_send(response);
        }
    }

    pub(super) fn receive(&mut self, event: &WindowEvent) -> bool {
        let WindowEvent::DataTransferReceived { id, serial, value } = event else {
            return false;
        };
        let Some(fetch) = self.fetch.take_if(|f| f.id == *id && f.serial == *serial) else {
            return false;
        };
        let id = fetch.request;
        let response = match value.try_as_string() {
            Ok(text) if text.len() <= LIMIT => {
                static GET: std::sync::Once = std::sync::Once::new();
                GET.call_once(|| {
                    logger::info!(
                        "Clipboard backend=winit-wayland op=get id={id} result=ok bytes={}",
                        text.len()
                    );
                });
                Frame::Text(id, text)
            }
            _ => fail(id),
        };
        let _ = fetch.reply.try_send(response);
        true
    }
}

#[test]
fn file_drops_pass_through() {
    use std::{
        io,
        sync::{Arc, mpsc},
    };
    use winit::data_transfer::{TransferType, TypedData};
    #[derive(Debug)]
    struct Sample;
    impl TypedData for Sample {
        fn type_(&self) -> &dyn TransferType {
            &TypeHint::Plaintext
        }
        fn try_read(&self) -> Option<Box<dyn io::BufRead>> {
            None
        }
        fn try_as_uris(&self) -> io::Result<Vec<String>> {
            Ok(Vec::new())
        }
        fn try_as_string(&self) -> io::Result<String> {
            Ok("猫".into())
        }
    }
    let (reply, result) = mpsc::sync_channel(1);
    let id = DataTransferId::from_raw(1);
    let serial = AsyncRequestSerial::get();
    struct Fake(DataTransferId, AsyncRequestSerial);
    impl Selection for Fake {
        fn fetch_text(&self) -> Option<(DataTransferId, AsyncRequestSerial)> {
            Some((self.0, self.1))
        }
        fn offer(&self, provider: Box<dyn winit::data_transfer::DataTransferSend>) -> bool {
            provider.data_for_type(&TypeHint::Plaintext).is_some()
        }
    }
    let (send, incoming) = mpsc::channel();
    let mut bridge = Bridge {
        incoming,
        fetch: None,
    };
    let selection = Fake(id, serial);
    let deadline = Instant::now() + std::time::Duration::from_secs(5);
    send.send(Request {
        frame: Frame::SetText(7, "test".into()),
        deadline,
        reply: reply.clone(),
    })
    .unwrap();
    bridge.dispatch(&selection);
    assert!(matches!(result.try_recv(), Ok(Frame::Ack(7))));
    send.send(Request {
        frame: Frame::GetText(8),
        deadline,
        reply,
    })
    .unwrap();
    bridge.dispatch(&selection);
    let event = |id, serial| WindowEvent::DataTransferReceived {
        id,
        serial,
        value: Arc::new(Sample),
    };
    assert!(!bridge.receive(&event(id, AsyncRequestSerial::get())));
    assert!(!bridge.receive(&event(DataTransferId::from_raw(2), serial)));
    assert!(bridge.receive(&event(id, serial)));
    assert!(!bridge.receive(&event(id, serial)));
    assert!(matches!(result.try_recv(),Ok(Frame::Text(8,s)) if s=="猫"));
}
