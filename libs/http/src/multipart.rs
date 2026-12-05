//! `multipart/form-data` bodies (RFC 7578), built in memory so that a
//! request can be retried with the same bytes.

use std::collections::hash_map::RandomState;
use std::fmt::Write as _;
use std::hash::{BuildHasher, Hasher};

use bytes::{BufMut, Bytes, BytesMut};

/// One part of a `multipart/form-data` body: a text field or a file.
///
/// Field names and file names are written between quotes in the part's
/// `content-disposition` header, so carriage returns, line feeds, quotes and
/// backslashes in them are replaced with `_`: a name cannot add headers or
/// parts of its own.
#[derive(Clone)]
pub struct MultipartPart {
    name: String,
    filename: Option<String>,
    content_type: Option<String>,
    data: Bytes,
}

impl std::fmt::Debug for MultipartPart {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("MultipartPart")
            .field("name", &self.name)
            .field("filename", &self.filename)
            .field("content_type", &self.content_type)
            .field("bytes", &self.data.len())
            .finish()
    }
}

impl MultipartPart {
    /// A text field.
    pub fn text(name: &str, value: impl Into<String>) -> Self {
        Self {
            name: sanitize(name),
            filename: None,
            content_type: None,
            data: Bytes::from(value.into()),
        }
    }

    /// A file: its field name, file name, content type (such as
    /// `audio/mpeg`; `application/octet-stream` when it has line breaks or
    /// other control characters) and contents.
    pub fn file(name: &str, filename: &str, content_type: &str, data: impl Into<Bytes>) -> Self {
        let content_type = if content_type.is_empty() || content_type.chars().any(char::is_control)
        {
            "application/octet-stream".to_owned()
        } else {
            content_type.to_owned()
        };
        Self {
            name: sanitize(name),
            filename: Some(sanitize(filename)),
            content_type: Some(content_type),
            data: data.into(),
        }
    }

    /// The field name, as it is sent.
    pub fn name(&self) -> &str {
        &self.name
    }

    /// The file name, as it is sent.
    pub fn filename(&self) -> Option<&str> {
        self.filename.as_deref()
    }
}

/// `value` with the characters that could end a quoted header value or the
/// header line replaced.
fn sanitize(value: &str) -> String {
    value.chars().map(|c| if c.is_control() || c == '"' || c == '\\' { '_' } else { c }).collect()
}

/// A boundary of 32 random hexadecimal digits after a fixed prefix.
fn random_boundary() -> String {
    let mut boundary = String::from("langchain-rust-");
    for _ in 0..2 {
        // Every `RandomState` is seeded differently.
        let value = RandomState::new().build_hasher().finish();
        let _ = write!(boundary, "{value:016x}");
    }
    boundary
}

fn contains(haystack: &[u8], needle: &[u8]) -> bool {
    haystack.windows(needle.len()).any(|window| window == needle)
}

/// Encodes `parts` and returns the body and its content type. The boundary
/// is random and chosen again in the (unlikely) case a part contains it.
pub(crate) fn encode(parts: &[MultipartPart]) -> (Bytes, String) {
    let mut boundary = random_boundary();
    while parts.iter().any(|part| contains(&part.data, boundary.as_bytes())) {
        boundary = random_boundary();
    }
    let body = encode_with(parts, &boundary);
    (body, format!("multipart/form-data; boundary={boundary}"))
}

pub(crate) fn encode_with(parts: &[MultipartPart], boundary: &str) -> Bytes {
    let size: usize = parts.iter().map(|p| p.data.len() + p.name.len() + 200).sum();
    let mut body = BytesMut::with_capacity(size + boundary.len() * (parts.len() + 1));
    for part in parts {
        let mut head =
            format!("--{boundary}\r\ncontent-disposition: form-data; name=\"{}\"", part.name);
        if let Some(filename) = &part.filename {
            let _ = write!(head, "; filename=\"{filename}\"");
        }
        head.push_str("\r\n");
        if let Some(content_type) = &part.content_type {
            let _ = write!(head, "content-type: {content_type}\r\n");
        }
        head.push_str("\r\n");
        body.put_slice(head.as_bytes());
        body.put_slice(&part.data);
        body.put_slice(b"\r\n");
    }
    body.put_slice(format!("--{boundary}--\r\n").as_bytes());
    body.freeze()
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used)]

    use super::*;

    #[test]
    fn encodes_fields_and_files() {
        let parts = [
            MultipartPart::text("model", "whisper-1"),
            MultipartPart::file("file", "a.mp3", "audio/mpeg", &b"\x00\x01"[..]),
        ];
        let body = encode_with(&parts, "XyZ");
        let expected = b"--XyZ\r\ncontent-disposition: form-data; name=\"model\"\r\n\r\nwhisper-1\r\n\
--XyZ\r\ncontent-disposition: form-data; name=\"file\"; filename=\"a.mp3\"\r\ncontent-type: audio/mpeg\r\n\r\n\x00\x01\r\n\
--XyZ--\r\n";
        assert_eq!(&body[..], &expected[..]);
    }

    #[test]
    fn names_cannot_break_out_of_their_header() {
        let part = MultipartPart::file(
            "f\"ield",
            "evil\r\ncontent-type: text/html\r\n\r\n\".mp3",
            "audio/mpeg\r\nx-injected: 1",
            Bytes::new(),
        );
        assert_eq!(part.name(), "f_ield");
        let filename = part.filename().unwrap();
        assert!(!filename.contains(['\r', '\n', '"']), "{filename}");
        let body = encode_with(&[part], "b");
        let text = String::from_utf8(body.to_vec()).unwrap();
        // Boundary, two header lines, blank line, data, closing boundary.
        assert_eq!(text.matches("\r\n").count(), 6, "{text}");
        assert!(text.contains("content-type: application/octet-stream\r\n"));
        assert!(!text.contains("x-injected"));
    }

    #[test]
    fn boundaries_are_random_and_absent_from_the_data() {
        let (a, a_type) = encode(&[MultipartPart::text("a", "b")]);
        let (_, b_type) = encode(&[MultipartPart::text("a", "b")]);
        assert_ne!(a_type, b_type);
        let boundary = a_type.strip_prefix("multipart/form-data; boundary=").unwrap();
        assert_eq!(boundary.len(), "langchain-rust-".len() + 32);
        assert!(String::from_utf8(a.to_vec()).unwrap().ends_with(&format!("--{boundary}--\r\n")));
    }
}
