// Renderide patch. Keep in sync with interprocess::clipboard::LIMIT.
use std::io::{self, Read};

pub(crate) fn read_selection(file: &mut impl Read, bytes: &mut Vec<u8>) -> io::Result<usize> {
    const LIMIT: usize = 8184;
    // One extra byte distinguishes exact-size EOF from an oversized selection.
    let result = file
        .take((LIMIT + 1 - bytes.len()) as u64)
        .read_to_end(bytes);
    if bytes.len() > LIMIT {
        Err(io::ErrorKind::InvalidData.into())
    } else {
        result
    }
}
