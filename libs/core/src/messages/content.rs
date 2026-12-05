//! Content blocks and tool calls.

use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

/// Where image bytes come from.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum ImageSource {
    /// A URL the provider downloads. This library never fetches it.
    Url {
        /// Image address.
        url: String,
    },
    /// Inline base64 data.
    Base64 {
        /// For example `image/png`.
        media_type: String,
        /// Base64 without line breaks.
        data: String,
    },
}

/// A request by the model to run a tool. The arguments are untrusted input.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ToolCall {
    /// Identifier echoed by the matching [`ToolMessage`](super::ToolMessage).
    pub id: String,
    /// Tool name.
    pub name: String,
    /// Parsed JSON arguments.
    pub args: Value,
}

/// One part of a message. Order is significant and preserved.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
#[non_exhaustive]
pub enum ContentBlock {
    /// Plain text.
    Text {
        /// The text.
        text: String,
    },
    /// An image.
    Image {
        /// Image bytes or address.
        source: ImageSource,
    },
    /// Other inline media, such as audio, video, or a document. Providers that
    /// do not handle it drop it; check [`ChatModel::supports_media`](crate::ChatModel::supports_media).
    Media {
        /// For example `audio/mpeg` or `video/mp4`.
        media_type: String,
        /// Base64 without line breaks.
        data: String,
    },
    /// A tool call with valid JSON object arguments.
    ToolCall(ToolCall),
    /// A tool call whose arguments were not a JSON object. Never executed.
    InvalidToolCall {
        /// Identifier echoed by the matching [`ToolMessage`](super::ToolMessage).
        id: String,
        /// Tool name.
        name: String,
        /// Raw argument text.
        args: String,
        /// Why parsing failed.
        error: String,
    },
    /// Provider-specific data (for example signed reasoning) that must be sent
    /// back unchanged to the same provider and is dropped for any other.
    Provider {
        /// Name of the provider that produced it.
        provider: String,
        /// Raw block.
        data: Value,
    },
}

impl ContentBlock {
    /// Creates a text block.
    pub fn text(text: impl Into<String>) -> Self {
        Self::Text { text: text.into() }
    }

    /// Builds a tool call from raw argument text, marking it invalid when the
    /// text is not a JSON object. Empty text means "no arguments".
    pub fn tool_call_from_raw(id: String, name: String, args: String) -> Self {
        if args.trim().is_empty() {
            return Self::ToolCall(ToolCall { id, name, args: Value::Object(Map::new()) });
        }
        match serde_json::from_str::<Value>(&args) {
            Ok(value @ Value::Object(_)) => Self::ToolCall(ToolCall { id, name, args: value }),
            Ok(_) => Self::InvalidToolCall {
                id,
                name,
                args,
                error: "arguments are not a JSON object".into(),
            },
            Err(e) => Self::InvalidToolCall { id, name, args, error: e.to_string() },
        }
    }
}

pub(super) fn join_text(blocks: &[ContentBlock]) -> String {
    let mut out = String::new();
    for block in blocks {
        if let ContentBlock::Text { text } = block {
            out.push_str(text);
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn truncated_or_non_object_arguments_are_never_callable() {
        for raw in ["{\"path\": \"/tm", "[1]", "\"x\""] {
            let block = ContentBlock::tool_call_from_raw("i".into(), "n".into(), raw.into());
            assert!(matches!(block, ContentBlock::InvalidToolCall { .. }), "{raw}");
        }
    }
}
