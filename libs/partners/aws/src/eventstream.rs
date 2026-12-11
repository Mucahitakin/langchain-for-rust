//! The AWS event stream encoding (`application/vnd.amazon.eventstream`) of
//! `ConverseStream` replies, read as botocore's `eventstream` module reads
//! it: each message has a prelude (total and header lengths and their
//! CRC-32), headers, a payload and a CRC-32 of the whole message.

use std::collections::BTreeMap;

use bytes::{Buf, BytesMut};
use futures::stream::BoxStream;
use futures::{StreamExt, stream};
use langchain_core::{Error, Result};
use langchain_http::ByteStream;

/// Largest payload of one message botocore accepts (24 MiB).
const MAX_PAYLOAD_LENGTH: usize = 24 * 1024 * 1024;
/// Largest header section botocore accepts (128 KiB).
const MAX_HEADERS_LENGTH: usize = 128 * 1024;
const PRELUDE: usize = 12;

/// One decoded message.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Message {
    /// String headers such as `:event-type`; other types are left out.
    pub(crate) headers: BTreeMap<String, String>,
    pub(crate) payload: Vec<u8>,
}

fn error(message: impl Into<String>) -> Error {
    Error::Parse(format!("invalid AWS event stream: {}", message.into()))
}

fn u32_at(bytes: &[u8], at: usize) -> Result<u32> {
    bytes
        .get(at..at + 4)
        .and_then(|b| b.try_into().ok())
        .map(u32::from_be_bytes)
        .ok_or_else(|| error("truncated"))
}

fn headers(mut bytes: &[u8]) -> Result<BTreeMap<String, String>> {
    let mut out = BTreeMap::new();
    while let Some((&name_len, rest)) = bytes.split_first() {
        let name_len = usize::from(name_len);
        let name = rest.get(..name_len).ok_or_else(|| error("truncated header name"))?;
        let name = String::from_utf8_lossy(name).into_owned();
        let rest = &rest[name_len..];
        let (&kind, rest) = rest.split_first().ok_or_else(|| error("missing header type"))?;
        let fixed = match kind {
            0 | 1 => Some(0),
            2 => Some(1),
            3 => Some(2),
            4 => Some(4),
            5 | 8 => Some(8),
            9 => Some(16),
            6 | 7 => None,
            other => return Err(error(format!("unknown header type {other}"))),
        };
        bytes = match fixed {
            Some(len) => rest.get(len..).ok_or_else(|| error("truncated header value"))?,
            None => {
                let len = rest
                    .get(..2)
                    .map(|b| usize::from(u16::from_be_bytes([b[0], b[1]])))
                    .ok_or_else(|| error("truncated header length"))?;
                let value = rest.get(2..2 + len).ok_or_else(|| error("truncated header value"))?;
                if kind == 7 {
                    out.insert(name, String::from_utf8_lossy(value).into_owned());
                }
                &rest[2 + len..]
            }
        };
    }
    Ok(out)
}

/// Takes the first complete message off `buffer`, checking lengths and
/// checksums; `None` until a whole message has arrived.
fn next_message(buffer: &mut BytesMut) -> Result<Option<Message>> {
    if buffer.len() < PRELUDE {
        return Ok(None);
    }
    let total = u32_at(buffer, 0)? as usize;
    let headers_len = u32_at(buffer, 4)? as usize;
    let prelude_crc = u32_at(buffer, 8)?;
    if crc32fast::hash(&buffer[..8]) != prelude_crc {
        return Err(error("prelude checksum mismatch"));
    }
    if headers_len > MAX_HEADERS_LENGTH {
        return Err(error("headers too long"));
    }
    let payload_len = total
        .checked_sub(PRELUDE + headers_len + 4)
        .ok_or_else(|| error("message length too small"))?;
    if payload_len > MAX_PAYLOAD_LENGTH {
        return Err(Error::Parse(format!(
            "InvalidPayloadLength: Payload length of {payload_len} exceeded the maximum allowed \
             length of {MAX_PAYLOAD_LENGTH}"
        )));
    }
    if buffer.len() < total {
        return Ok(None);
    }
    let message = buffer.split_to(total);
    let crc = u32_at(&message, total - 4)?;
    if crc32fast::hash(&message[..total - 4]) != crc {
        return Err(error("message checksum mismatch"));
    }
    let headers = headers(&message[PRELUDE..PRELUDE + headers_len])?;
    let payload = message[PRELUDE + headers_len..total - 4].to_vec();
    Ok(Some(Message { headers, payload }))
}

/// The messages of a byte stream, as they complete. Bytes left over when
/// the stream ends are an error.
pub(crate) fn decode(bytes: ByteStream) -> BoxStream<'static, Result<Message>> {
    stream::unfold(Some((bytes, BytesMut::new())), |state| async move {
        let (mut bytes, mut buffer) = state?;
        loop {
            match next_message(&mut buffer) {
                Ok(Some(message)) => return Some((Ok(message), Some((bytes, buffer)))),
                Ok(None) => {}
                Err(e) => return Some((Err(e), None)),
            }
            match bytes.next().await {
                Some(Ok(more)) => buffer.extend_from_slice(&more),
                Some(Err(e)) => return Some((Err(e), None)),
                None if buffer.has_remaining() => {
                    return Some((Err(error("the stream ended inside a message")), None));
                }
                None => return None,
            }
        }
    })
    .boxed()
}

/// Encodes a message with string headers, as AWS sends them; for tests and
/// mock servers.
pub fn encode(headers: &[(&str, &str)], payload: &[u8]) -> Vec<u8> {
    let mut head = Vec::new();
    for (name, value) in headers {
        head.push(u8::try_from(name.len()).unwrap_or(u8::MAX));
        head.extend_from_slice(name.as_bytes());
        head.push(7);
        head.extend_from_slice(&u16::try_from(value.len()).unwrap_or(u16::MAX).to_be_bytes());
        head.extend_from_slice(value.as_bytes());
    }
    let total = PRELUDE + head.len() + payload.len() + 4;
    let mut out = Vec::with_capacity(total);
    out.extend_from_slice(&u32::try_from(total).unwrap_or(u32::MAX).to_be_bytes());
    out.extend_from_slice(&u32::try_from(head.len()).unwrap_or(u32::MAX).to_be_bytes());
    let prelude_crc = crc32fast::hash(&out);
    out.extend_from_slice(&prelude_crc.to_be_bytes());
    out.extend_from_slice(&head);
    out.extend_from_slice(payload);
    let crc = crc32fast::hash(&out);
    out.extend_from_slice(&crc.to_be_bytes());
    out
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used)]
    use super::*;

    #[tokio::test]
    async fn decodes_messages_split_across_chunks() {
        let mut bytes =
            encode(&[(":event-type", "messageStart"), (":message-type", "event")], b"{}");
        bytes.extend(encode(&[(":message-type", "exception")], b"x"));
        let parts: Vec<Result<bytes::Bytes>> =
            bytes.chunks(5).map(|c| Ok(bytes::Bytes::copy_from_slice(c))).collect();
        let messages: Vec<_> = decode(stream::iter(parts).boxed()).collect().await;
        assert_eq!(messages.len(), 2);
        let first = messages[0].as_ref().unwrap();
        assert_eq!(first.headers[":event-type"], "messageStart");
        assert_eq!(first.payload, b"{}");
        assert_eq!(messages[1].as_ref().unwrap().payload, b"x");

        let mut broken = encode(&[], b"{}");
        let last = broken.len() - 1;
        broken[last] ^= 1;
        let parts = vec![Ok(bytes::Bytes::from(broken))];
        let messages: Vec<_> = decode(stream::iter(parts).boxed()).collect().await;
        assert!(messages[0].is_err());
        let parts = vec![Ok(bytes::Bytes::from_static(&[0, 0, 0, 40, 0]))];
        let messages: Vec<_> = decode(stream::iter(parts).boxed()).collect().await;
        assert!(messages[0].is_err());
    }
}
