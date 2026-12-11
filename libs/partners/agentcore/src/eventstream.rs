//! The AWS event stream encoding (`application/vnd.amazon.eventstream`) of
//! `InvokeCodeInterpreter` replies, as botocore's `eventstream` module reads
//! it.

use std::collections::BTreeMap;

use langchain_core::{Error, Result};

/// Largest payload of one event botocore accepts (24 MiB); larger events
/// raise `InvalidPayloadLength`.
pub(crate) const MAX_PAYLOAD_LENGTH: usize = 24 * 1024 * 1024;
/// Largest header section botocore accepts (128 KiB).
const MAX_HEADERS_LENGTH: usize = 128 * 1024;
const PRELUDE: usize = 12;

/// Prefix of the error raised for an event over [`MAX_PAYLOAD_LENGTH`].
pub(crate) const INVALID_PAYLOAD_LENGTH: &str = "InvalidPayloadLength";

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
    while !bytes.is_empty() {
        let name_len = usize::from(bytes[0]);
        let name = bytes.get(1..1 + name_len).ok_or_else(|| error("truncated header name"))?;
        let name = String::from_utf8_lossy(name).into_owned();
        bytes = &bytes[1 + name_len..];
        let kind = *bytes.first().ok_or_else(|| error("missing header type"))?;
        bytes = &bytes[1..];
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
        match fixed {
            Some(len) => {
                bytes = bytes.get(len..).ok_or_else(|| error("truncated header value"))?;
            }
            None => {
                let len = bytes
                    .get(..2)
                    .map(|b| usize::from(u16::from_be_bytes([b[0], b[1]])))
                    .ok_or_else(|| error("truncated header length"))?;
                let value = bytes.get(2..2 + len).ok_or_else(|| error("truncated header value"))?;
                if kind == 7 {
                    out.insert(name, String::from_utf8_lossy(value).into_owned());
                }
                bytes = &bytes[2 + len..];
            }
        }
    }
    Ok(out)
}

/// Decodes every message of `bytes`, checking lengths and checksums.
pub(crate) fn decode(mut bytes: &[u8]) -> Result<Vec<Message>> {
    let mut messages = Vec::new();
    while !bytes.is_empty() {
        let total = u32_at(bytes, 0)? as usize;
        let headers_len = u32_at(bytes, 4)? as usize;
        let prelude_crc = u32_at(bytes, 8)?;
        if crc32fast::hash(&bytes[..8]) != prelude_crc {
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
                "{INVALID_PAYLOAD_LENGTH}: Payload length of {payload_len} exceeded the maximum \
                 allowed length of {MAX_PAYLOAD_LENGTH}"
            )));
        }
        let message = bytes.get(..total).ok_or_else(|| error("truncated message"))?;
        let crc = u32_at(message, total - 4)?;
        if crc32fast::hash(&message[..total - 4]) != crc {
            return Err(error("message checksum mismatch"));
        }
        let headers = headers(&message[PRELUDE..PRELUDE + headers_len])?;
        let payload = message[PRELUDE + headers_len..total - 4].to_vec();
        messages.push(Message { headers, payload });
        bytes = &bytes[total..];
    }
    Ok(messages)
}

/// Encodes a message with string headers, for tests and mock servers.
pub fn encode(headers: &[(&str, &str)], payload: &[u8]) -> Vec<u8> {
    let mut head = Vec::new();
    for (name, value) in headers {
        head.push(name.len() as u8);
        head.extend_from_slice(name.as_bytes());
        head.push(7);
        head.extend_from_slice(&(value.len() as u16).to_be_bytes());
        head.extend_from_slice(value.as_bytes());
    }
    let total = PRELUDE + head.len() + payload.len() + 4;
    let mut out = Vec::with_capacity(total);
    out.extend_from_slice(&(total as u32).to_be_bytes());
    out.extend_from_slice(&(head.len() as u32).to_be_bytes());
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
    use super::*;

    #[test]
    fn round_trips_and_checks_checksums() {
        let mut bytes = encode(&[(":event-type", "result"), (":message-type", "event")], b"{}");
        bytes.extend(encode(&[(":message-type", "exception")], b"x"));
        let messages = decode(&bytes).unwrap();
        assert_eq!(messages.len(), 2);
        assert_eq!(messages[0].headers[":event-type"], "result");
        assert_eq!(messages[0].payload, b"{}");
        assert_eq!(messages[1].payload, b"x");
        let last = bytes.len() - 1;
        bytes[last] ^= 1;
        assert!(decode(&bytes).is_err());
        assert!(decode(&bytes[..5]).is_err());
    }

    #[test]
    fn skips_headers_of_other_types() {
        // One boolean header, one int header, then a string.
        let mut head = vec![1, b'a', 0, 1, b'b', 4, 0, 0, 0, 1];
        head.extend([1, b'c', 7, 0, 1, b'z']);
        let total = PRELUDE + head.len() + 4;
        let mut bytes = (total as u32).to_be_bytes().to_vec();
        bytes.extend((head.len() as u32).to_be_bytes());
        let crc = crc32fast::hash(&bytes);
        bytes.extend(crc.to_be_bytes());
        bytes.extend(&head);
        let crc = crc32fast::hash(&bytes);
        bytes.extend(crc.to_be_bytes());
        let messages = decode(&bytes).unwrap();
        assert_eq!(messages[0].headers.len(), 1);
        assert_eq!(messages[0].headers["c"], "z");
    }
}
