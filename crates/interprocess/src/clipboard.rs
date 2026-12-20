//! Private launcher/renderer protocol. Each generation has a separate stream.
use std::io::{self, Read, Write};

/// Environment variable carrying fd:generation.
pub const CHANNEL: &str = "RENDERIDE_CLIPBOARD_CHANNEL";
/// Maximum UTF-8 payload in bytes.
pub const LIMIT: usize = 8192 - 8;
/// Wire protocol version.
pub const VERSION: u8 = 1;

/// The fixed prefix inside each frame is a tag and little-endian generation or request ID.
#[derive(PartialEq, Eq)]
pub enum Frame {
    /// Version, generation and whether the actual backend is Wayland.
    Hello(u8, u64, bool),
    /// Read text.
    GetText(u64),
    /// Replace text.
    SetText(u64, String),
    /// Read response.
    Text(u64, String),
    /// Private write acknowledgement.
    Ack(u64),
    /// Static failure reason.
    Error(u64, String),
}
fn invalid() -> io::Error {
    io::ErrorKind::InvalidData.into()
}

impl Frame {
    /// Write one bounded frame.
    pub fn write(&self, mut out: impl Write) -> io::Result<()> {
        let hello;
        let (tag, id, data): (u8, &u64, &[u8]) = match self {
            Self::Hello(v, g, w) => {
                hello = [*v, u8::from(*w)];
                (0, g, &hello)
            }
            Self::GetText(id) => (1, id, &[]),
            Self::SetText(id, s) => (2, id, s.as_bytes()),
            Self::Text(id, s) => (3, id, s.as_bytes()),
            Self::Ack(id) => (4, id, &[]),
            Self::Error(id, s) => (5, id, s.as_bytes()),
        };
        if data.len() > LIMIT {
            return Err(invalid());
        }
        out.write_all(&((9 + data.len()) as u32).to_le_bytes())?;
        out.write_all(&[tag])?;
        out.write_all(&id.to_le_bytes())?;
        out.write_all(data)
    }

    /// Reject invalid lengths before allocating the body.
    pub fn read(mut input: impl Read) -> io::Result<Self> {
        let mut len = [0; 4];
        input.read_exact(&mut len)?;
        let len = u32::from_le_bytes(len) as usize;
        if !(9..=9 + LIMIT).contains(&len) {
            return Err(invalid());
        }
        let mut tag = [0];
        let mut id = [0; 8];
        input.read_exact(&mut tag)?;
        input.read_exact(&mut id)?;
        let id = u64::from_le_bytes(id);
        let mut data = vec![0; len - 9];
        input.read_exact(&mut data)?;
        let string = |bytes| String::from_utf8(bytes).map_err(|_error| invalid());
        Ok(match tag[0] {
            0 if data.len() == 2 && data[1] <= 1 => Self::Hello(data[0], id, data[1] == 1),
            1 if data.is_empty() => Self::GetText(id),
            2 => Self::SetText(id, string(data)?),
            3 => Self::Text(id, string(data)?),
            4 if data.is_empty() => Self::Ack(id),
            5 => Self::Error(id, string(data)?),
            _ => return Err(invalid()),
        })
    }
}

#[cfg(test)]
#[test]
fn wire() -> io::Result<()> {
    use Frame::*;
    for frame in [
        Hello(VERSION, 42, true),
        GetText(2),
        SetText(3, "猫📋".into()),
        Text(4, String::new()),
        Ack(5),
        Error(6, "seat".into()),
    ] {
        let mut data = Vec::new();
        frame.write(&mut data)?;
        assert!(Frame::read(data.as_slice())? == frame);
        data.pop();
        assert!(Frame::read(data.as_slice()).is_err());
    }
    assert!(Frame::read(&u32::MAX.to_le_bytes()[..]).is_err());
    assert!(Text(1, "a".repeat(LIMIT + 1)).write(io::sink()).is_err());
    Ok(())
}

#[cfg(target_os = "linux")]
static SOCKET: std::sync::Mutex<Option<(std::os::unix::net::UnixStream, u64)>> =
    std::sync::Mutex::new(None);

/// Take ownership at renderer entry before threads or subprocesses start.
///
/// # Safety
/// Requires single-threaded startup and an exclusively owned inherited descriptor.
#[cfg(target_os = "linux")]
pub unsafe fn reserve() {
    use std::os::{fd::FromRawFd, unix::net::UnixStream};
    let Ok(value) = std::env::var(CHANNEL) else {
        return;
    };
    // SAFETY: caller guarantees single-threaded startup.
    unsafe {
        std::env::remove_var(CHANNEL);
    }
    let Some((fd, generation)) = value.split_once(':') else {
        return;
    };
    let (Ok(fd), Ok(generation)) = (fd.parse::<i32>(), generation.parse::<u64>()) else {
        return;
    };
    // SAFETY: F_SETFD accepts an integer flag and rejects invalid descriptors.
    if fd < 3 || unsafe { libc::fcntl(fd, libc::F_SETFD, libc::FD_CLOEXEC) } == -1 {
        return;
    }
    // SAFETY: validated open above and ownership transferred by the launcher.
    let stream = unsafe { UnixStream::from_raw_fd(fd) };
    if let Ok(mut slot) = SOCKET.lock() {
        *slot = Some((stream, generation));
    }
}

/// Consume the private channel after selecting the window backend.
#[cfg(target_os = "linux")]
pub fn take_channel() -> Option<(std::os::unix::net::UnixStream, u64)> {
    SOCKET.lock().ok()?.take()
}
