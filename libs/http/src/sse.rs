//! Server-sent events.

use futures::stream::BoxStream;
use futures::{StreamExt, stream};
use langchain_core::{Error, Result};

use crate::ByteStream;
use crate::lines::decode_lines;

/// One event.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct SseEvent {
    /// Event name; empty when the server sent none.
    pub event: String,
    /// Payload, with multiple `data` lines joined by newlines.
    pub data: String,
}

/// Decodes events. An event larger than `max` bytes is an error.
pub fn decode_sse(source: ByteStream, max: usize) -> BoxStream<'static, Result<SseEvent>> {
    let state = Some(decode_lines(source, max));
    stream::unfold(state, move |state| async move {
        let mut lines = state?;
        let mut event = SseEvent::default();
        let mut has_data = false;
        loop {
            let line = match lines.next().await {
                Some(Ok(line)) => line,
                Some(Err(e)) => return Some((Err(e), None)),
                None if has_data => return Some((Ok(event), None)),
                None => return None,
            };
            if line.is_empty() {
                if has_data {
                    return Some((Ok(event), Some(lines)));
                }
                event.event.clear();
                continue;
            }
            let Ok(line) = std::str::from_utf8(&line) else {
                return Some((Err(Error::Parse("stream is not valid UTF-8".into())), None));
            };
            let (field, value) = line.split_once(':').unwrap_or((line, ""));
            let value = value.strip_prefix(' ').unwrap_or(value);
            match field {
                "event" => value.clone_into(&mut event.event),
                "data" => {
                    if event.data.len() + value.len() > max {
                        let message = format!("stream event is larger than {max} bytes");
                        return Some((Err(Error::LimitExceeded(message)), None));
                    }
                    if has_data {
                        event.data.push('\n');
                    }
                    event.data.push_str(value);
                    has_data = true;
                }
                _ => {}
            }
        }
    })
    .boxed()
}

#[cfg(test)]
mod tests {
    use bytes::Bytes;

    use super::*;

    async fn decode(input: &[u8], step: usize, max: usize) -> Vec<Result<SseEvent>> {
        let parts: Vec<_> = input.chunks(step).map(|c| Ok(Bytes::copy_from_slice(c))).collect();
        decode_sse(stream::iter(parts).boxed(), max).collect().await
    }

    #[tokio::test]
    async fn is_independent_of_how_bytes_arrive() {
        let input =
            "event: a\r\ndata: {\"t\":\"ğ🦀\"}\r\n\r\n: ping\n\ndata:x\ndata: y\n\ndata: end";
        for step in 1..input.len() {
            let events: Vec<_> = decode(input.as_bytes(), step, 1000)
                .await
                .into_iter()
                .map(Result::unwrap)
                .collect();
            let got: Vec<_> = events.iter().map(|e| (e.event.as_str(), e.data.as_str())).collect();
            assert_eq!(got, [("a", "{\"t\":\"ğ🦀\"}"), ("", "x\ny"), ("", "end")], "step {step}");
        }
    }

    #[tokio::test]
    async fn bounds_memory() {
        let endless_line = [b'x'; 5000];
        assert!(decode(&endless_line, 100, 1000).await[0].is_err());
        let endless_event = b"data: xxxxxxxxxx\n".repeat(500);
        assert!(decode(&endless_event, 100, 1000).await[0].is_err());
    }
}
