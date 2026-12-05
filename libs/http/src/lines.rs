//! Splitting a byte stream into lines.

use bytes::{Bytes, BytesMut};
use futures::{StreamExt, stream};
use langchain_core::Error;

use crate::ByteStream;

#[derive(Default)]
struct LineBuffer {
    buffer: BytesMut,
    /// Bytes already known to contain no newline, so none is scanned twice.
    scanned: usize,
}

impl LineBuffer {
    fn next_line(&mut self) -> Option<Bytes> {
        let Some(at) = self.buffer[self.scanned..].iter().position(|b| *b == b'\n') else {
            self.scanned = self.buffer.len();
            return None;
        };
        let line = self.buffer.split_to(self.scanned + at + 1);
        self.scanned = 0;
        Some(strip_newline(line.freeze()))
    }
}

fn strip_newline(line: Bytes) -> Bytes {
    let end = line.strip_suffix(b"\n").unwrap_or(&line);
    let end = end.strip_suffix(b"\r").unwrap_or(end).len();
    line.slice(..end)
}

/// Yields lines without their terminator, however the network split them.
/// A line longer than `max` bytes is an error. The stream ends after an error.
pub fn decode_lines(source: ByteStream, max: usize) -> ByteStream {
    let state = Some((source, LineBuffer::default()));
    stream::unfold(state, move |state| async move {
        let (mut source, mut lines) = state?;
        loop {
            if let Some(line) = lines.next_line() {
                return Some((Ok(line), Some((source, lines))));
            }
            if lines.buffer.len() > max {
                let error = Error::LimitExceeded(format!("stream line is larger than {max} bytes"));
                return Some((Err(error), None));
            }
            match source.next().await {
                Some(Ok(bytes)) => lines.buffer.extend_from_slice(&bytes),
                Some(Err(e)) => return Some((Err(e), None)),
                None if lines.buffer.is_empty() => return None,
                None => return Some((Ok(strip_newline(lines.buffer.freeze())), None)),
            }
        }
    })
    .boxed()
}
