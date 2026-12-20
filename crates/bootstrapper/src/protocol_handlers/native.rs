//! One ordered request stream per renderer. Only the worker blocks on socket I/O.
use interprocess::clipboard::Frame;
use std::collections::VecDeque;
use std::sync::mpsc::{self, Receiver, SyncSender, TryRecvError};
use std::time::{Duration, Instant};

const MAX_PENDING: usize = 16;
const TIMEOUT: Duration = Duration::from_millis(750);

struct Job {
    request: Frame,
    deadline: Instant,
    reply: SyncSender<Frame>,
}

struct Pending {
    id: u64,
    get: bool,
    ready_text: Option<String>,
    receiver: Receiver<Frame>,
}

struct Client {
    generation: u64,
    ready: Receiver<u64>,
    connected: bool,
    jobs: SyncSender<Job>,
    pending: VecDeque<Pending>,
    next: u64,
    #[cfg(target_os = "linux")]
    control: std::os::unix::net::UnixStream,
}

impl Client {
    fn submit(&mut self, text: Option<String>, now: Instant) -> bool {
        self.connected |= self.ready.try_recv() == Ok(self.generation);
        if !self.connected {
            return false;
        }
        let id = self.next;
        self.next += 1;
        let (reply, receiver) = mpsc::sync_channel(1);
        let deadline = now + TIMEOUT;
        let get = text.is_none();
        let request = text.map_or(Frame::GetText(id), |s| Frame::SetText(id, s));
        if self.pending.len() >= MAX_PENDING {
            return false;
        }
        // Each job occupies a pending slot until the worker responds or drops it.
        // A disconnected worker therefore produces an ordered native failure.
        let _ = self.jobs.try_send(Job {
            request,
            deadline,
            reply,
        });
        self.pending.push_back(Pending {
            id,
            get,
            ready_text: None,
            receiver,
        });
        true
    }

    fn drain(&mut self, mut publish: impl FnMut(&str) -> bool) -> bool {
        while let Some(p) = self.pending.front_mut() {
            if let Some(text) = &p.ready_text {
                if !publish(text) {
                    return true;
                }
                self.pending.pop_front();
                continue;
            }
            let response = match p.receiver.try_recv() {
                Err(TryRecvError::Empty) => return true,
                result => result.ok(),
            };
            match response {
                Some(Frame::Text(id, text)) if p.get && id == p.id => {
                    p.ready_text = Some(text);
                    continue;
                }
                Some(Frame::Ack(id)) if !p.get && id == p.id => {}
                _ => {
                    static FAILED: std::sync::Once = std::sync::Once::new();
                    FAILED.call_once(|| {
                        logger::warn!(
                            "Clipboard backend=winit-wayland result=timeout-or-unavailable"
                        );
                    });
                    if p.get {
                        p.ready_text = Some(String::new());
                        continue;
                    }
                }
            }
            self.pending.pop_front();
        }
        false
    }
}

#[cfg(target_os = "linux")]
pub(crate) use linux::*;

#[cfg(target_os = "linux")]
mod linux {
    use super::{Client, Duration, Frame, Instant, Job, MAX_PENDING, TIMEOUT, VecDeque, mpsc};
    use interprocess::{
        Publisher,
        clipboard::{CHANNEL, VERSION},
    };
    use std::os::{
        fd::AsRawFd,
        unix::{net::UnixStream, process::CommandExt},
    };
    use std::process::{Child, Command};
    use std::{cell::RefCell, io};

    thread_local! {
        static CLIENT: RefCell<Option<Client>> = const { RefCell::new(None) };
    }

    pub(crate) fn poll(out: &mut Publisher) -> bool {
        CLIENT.with_borrow_mut(|slot| {
            slot.as_mut().is_some_and(|client| {
                client.drain(|text| super::super::clipboard::publish(out, text))
            })
        })
    }

    pub(crate) fn wait_for_space(
        out: &mut Publisher,
        cancel: &std::sync::atomic::AtomicBool,
        drain_all: bool,
    ) {
        while !cancel.load(std::sync::atomic::Ordering::Relaxed)
            && poll(out)
            && (drain_all
                || CLIENT.with_borrow(|slot| {
                    slot.as_ref()
                        .is_some_and(|client| client.pending.len() >= MAX_PENDING)
                }))
        {
            static FULL: std::sync::Once = std::sync::Once::new();
            FULL.call_once(|| logger::info!("Waiting for ordered native clipboard replies"));
            std::thread::sleep(Duration::from_millis(5));
        }
    }

    pub(crate) fn submit(text: Option<String>) -> bool {
        CLIENT.with_borrow_mut(|slot| {
            slot.as_mut()
                .is_some_and(|client| client.submit(text, Instant::now()))
        })
    }

    pub(crate) fn spawn(cmd: &mut Command) -> io::Result<Child> {
        use std::sync::atomic::{AtomicU64, Ordering};
        static NEXT: AtomicU64 = AtomicU64::new(1);
        let generation = NEXT.fetch_add(1, Ordering::Relaxed);
        CLIENT.set(None);
        cmd.env_remove(CHANNEL);
        let Ok((parent, child)) = UnixStream::pair() else {
            logger::warn!("Clipboard socket unavailable, using arboard");
            return crate::wayland_socket::spawn_renderer(cmd);
        };
        let fd = child.as_raw_fd();
        if fd < 3 || parent.set_write_timeout(Some(TIMEOUT)).is_err() {
            return crate::wayland_socket::spawn_renderer(cmd);
        }
        cmd.env(CHANNEL, format!("{fd}:{generation}"));
        // SAFETY: async-signal-safe fcntl in the child only. Both ends are
        // CLOEXEC in the launcher and child stays alive through this spawn.
        unsafe {
            cmd.pre_exec(move || {
                if libc::fcntl(fd, libc::F_SETFD, 0) == -1 {
                    return Err(io::Error::last_os_error());
                }
                Ok(())
            });
        }
        let process = crate::wayland_socket::spawn_renderer(cmd)?;
        drop(child);
        let (hello, ready) = mpsc::sync_channel(1);
        let (jobs, rx) = mpsc::sync_channel::<Job>(MAX_PENDING);
        let control = parent.try_clone();
        if let Ok(socket) = control {
            let worker = move || {
                if !matches!(Frame::read(&socket), Ok(Frame::Hello(VERSION, g, true)) if g == generation)
                {
                    return;
                }
                if socket.set_read_timeout(Some(TIMEOUT + TIMEOUT)).is_err()
                    || hello.send(generation).is_err()
                {
                    return;
                }
                for job in rx {
                    if Instant::now() >= job.deadline {
                        continue;
                    }
                    if job.request.write(&socket).is_err() {
                        break;
                    }
                    let Ok(response) = Frame::read(&socket) else {
                        break;
                    };
                    let _ = job.reply.send(response);
                }
            };
            let launched = std::thread::Builder::new()
                .name("clipboard".into())
                .spawn(worker);
            if launched.is_ok() {
                CLIENT.set(Some(Client {
                    generation,
                    ready,
                    connected: false,
                    jobs,
                    pending: VecDeque::new(),
                    next: 1,
                    control: parent,
                }));
            }
        }
        Ok(process)
    }
}

#[cfg(target_os = "linux")]
impl Drop for Client {
    fn drop(&mut self) {
        let _ = self.control.shutdown(std::net::Shutdown::Both);
    }
}

#[test]
fn ordered_bounded_and_generation_scoped() {
    let (hello, ready) = mpsc::sync_channel(1);
    let (jobs, rx) = mpsc::sync_channel(MAX_PENDING);
    let mut client = Client {
        generation: 2,
        ready,
        connected: false,
        jobs,
        pending: VecDeque::new(),
        next: 1,
        #[cfg(target_os = "linux")]
        control: std::os::unix::net::UnixStream::pair().unwrap().0,
    };
    let now = Instant::now();
    hello.send(1).unwrap();
    assert!(!client.submit(None, now));
    hello.send(2).unwrap();
    assert!(client.submit(None, now));
    assert!(client.submit(Some("猫".into()), now));
    assert!(client.submit(None, now));
    let first = rx.try_recv().unwrap();
    assert!(matches!(first.request, Frame::GetText(1)));
    assert_eq!(first.deadline, now + TIMEOUT);
    rx.try_recv().unwrap().reply.send(Frame::Ack(2)).unwrap();
    rx.try_recv()
        .unwrap()
        .reply
        .send(Frame::Text(3, "third".into()))
        .unwrap();
    assert!(client.drain(|_| panic!()));
    first.reply.send(Frame::Text(1, "first".into())).unwrap();
    let mut results = Vec::new();
    assert!(client.drain(|s| {
        assert_eq!(s, "first");
        false
    }));
    assert!(!client.drain(|s| {
        results.push(s.to_owned());
        true
    }));
    assert_eq!(results, ["first", "third"]);
    for _ in 0..MAX_PENDING {
        assert!(client.submit(None, now));
    }
    assert!(!client.submit(None, now));
    rx.try_recv()
        .unwrap()
        .reply
        .send(Frame::Text(4, "queued".into()))
        .unwrap();
    drop(rx);
    let mut queued = Vec::new();
    assert!(!client.drain(|s| {
        queued.push(s.to_owned());
        true
    }));
    assert_eq!(queued.len(), MAX_PENDING);
    assert_eq!(queued[0], "queued");
    assert!(queued[1..].iter().all(String::is_empty));
}
