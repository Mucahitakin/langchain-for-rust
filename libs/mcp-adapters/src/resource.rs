//! Resources of a server as blobs, like Python's `load_mcp_resources`.

use langchain_core::{Error, Result};
use rmcp::model::ResourceContents;

/// Data of a resource, Python's `Blob.data`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum McpBlobData {
    /// Text contents.
    Text(String),
    /// Binary contents, decoded from base64.
    Bytes(Vec<u8>),
}

/// One part of a resource, Python's `Blob` from
/// `convert_mcp_resource_to_langchain_blob`, whose metadata is `{"uri": ...}`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct McpBlob {
    /// URI the resource was read with.
    pub uri: String,
    /// Media type the server gave, if any.
    pub mime_type: Option<String>,
    /// The contents.
    pub data: McpBlobData,
}

impl McpBlob {
    /// The contents as text: text as it is, bytes when they are UTF-8.
    pub fn as_string(&self) -> Option<&str> {
        match &self.data {
            McpBlobData::Text(text) => Some(text),
            McpBlobData::Bytes(bytes) => std::str::from_utf8(bytes).ok(),
        }
    }

    /// The contents as bytes.
    pub fn as_bytes(&self) -> &[u8] {
        match &self.data {
            McpBlobData::Text(text) => text.as_bytes(),
            McpBlobData::Bytes(bytes) => bytes,
        }
    }

    pub(crate) fn from_contents(uri: &str, contents: ResourceContents) -> Result<Self> {
        let (mime_type, data) = match contents {
            ResourceContents::TextResourceContents { mime_type, text, .. } => {
                (mime_type, McpBlobData::Text(text))
            }
            ResourceContents::BlobResourceContents { mime_type, blob, .. } => {
                let bytes = decode_base64(&blob).ok_or_else(|| {
                    Error::Parse(format!("the binary contents of resource {uri} are not base64"))
                })?;
                (mime_type, McpBlobData::Bytes(bytes))
            }
            #[allow(unreachable_patterns)]
            _ => {
                return Err(Error::Parse(format!("Unsupported content type for URI {uri}")));
            }
        };
        Ok(Self { uri: uri.to_owned(), mime_type, data })
    }
}

/// Decodes standard base64 like `base64.b64decode`: characters outside the
/// alphabet, such as line breaks, are skipped; padding is optional.
fn decode_base64(text: &str) -> Option<Vec<u8>> {
    let text = text.trim_end_matches('=');
    let mut out = Vec::with_capacity(text.len() * 3 / 4);
    let mut buffer = 0_u32;
    let mut bits = 0_u32;
    for byte in text.bytes() {
        let value = match byte {
            b'A'..=b'Z' => byte - b'A',
            b'a'..=b'z' => byte - b'a' + 26,
            b'0'..=b'9' => byte - b'0' + 52,
            b'+' => 62,
            b'/' => 63,
            _ => continue,
        };
        buffer = ((buffer << 6) | u32::from(value)) & 0xffff;
        bits += 6;
        if bits >= 8 {
            bits -= 8;
            out.push((buffer >> bits).to_le_bytes()[0]);
        }
    }
    // A single leftover character cannot encode a byte.
    (bits < 6).then_some(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn decodes_base64() {
        assert_eq!(decode_base64("aGVsbG8=").as_deref(), Some(&b"hello"[..]));
        assert_eq!(decode_base64("aGk").as_deref(), Some(&b"hi"[..]));
        assert_eq!(decode_base64("").as_deref(), Some(&b""[..]));
        assert_eq!(decode_base64("a"), None);
        assert_eq!(
            decode_base64(
                "aGVs
bG8="
            )
            .as_deref(),
            Some(&b"hello"[..])
        );
    }
}
