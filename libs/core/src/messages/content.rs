//! Content blocks and tool calls.
//!
//! The data blocks ([`ContentBlock::Image`], [`ContentBlock::Audio`],
//! [`ContentBlock::Video`], [`ContentBlock::File`] and
//! [`ContentBlock::PlainText`]) are LangChain's v1 standard multimodal blocks
//! (`langchain_core.messages.content`): the data comes from a `url`, inline
//! `base64` data (with a `mime_type`), or a provider `file_id`, and in JSON
//! they have the same flat shape as in Python, for example
//! `{"type": "image", "url": "https://…"}` or
//! `{"type": "file", "base64": "…", "mime_type": "application/pdf", "extras": {"filename": "a.pdf"}}`.
//!
//! Blocks saved by earlier versions of this library (`{"type": "image",
//! "source": {…}}` and `{"type": "media", …}`) and Python's v0 blocks (with
//! `source_type`) still load.

use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

/// The data of an image, audio, video or file block: LangChain's
/// `ImageContentBlock`, `AudioContentBlock`, `VideoContentBlock` and
/// `FileContentBlock` without the `type`.
///
/// At least one of [`url`](Self::url), [`base64`](Self::base64) and
/// [`file_id`](Self::file_id) should be set; the constructors set exactly
/// one. When several are set, each provider picks one as its Python
/// integration does, and a provider that cannot send any of them returns
/// [`Error::InvalidInput`](crate::Error::InvalidInput).
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(from = "WireData")]
pub struct DataContent {
    /// Identifier of the block itself (not of a stored file), LangChain's
    /// `id`. For audio a model produced, the provider's audio id.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub id: Option<String>,
    /// Address the provider downloads. This library never fetches it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub url: Option<String>,
    /// Inline data as base64 without line breaks; needs
    /// [`mime_type`](Self::mime_type).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub base64: Option<String>,
    /// Reference to a file stored with the provider, such as an OpenAI or
    /// Anthropic Files API id.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub file_id: Option<String>,
    /// MIME type, for example `image/png` or `application/pdf`. Required for
    /// base64 data.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mime_type: Option<String>,
    /// Provider-specific metadata, never the data itself; for example
    /// `filename` for a file, `detail` for an OpenAI image, or `cache_control`,
    /// `citations`, `title` and `context` for an Anthropic document.
    #[serde(default, skip_serializing_if = "Map::is_empty")]
    pub extras: Map<String, Value>,
}

impl DataContent {
    /// Data at a URL.
    pub fn from_url(url: impl Into<String>) -> Self {
        Self { url: Some(url.into()), ..Self::default() }
    }

    /// Inline base64 data of this MIME type.
    pub fn from_base64(mime_type: impl Into<String>, base64: impl Into<String>) -> Self {
        Self { base64: Some(base64.into()), mime_type: Some(mime_type.into()), ..Self::default() }
    }

    /// A file stored with the provider.
    pub fn from_file_id(file_id: impl Into<String>) -> Self {
        Self { file_id: Some(file_id.into()), ..Self::default() }
    }

    /// Sets the MIME type.
    #[must_use]
    pub fn with_mime_type(mut self, mime_type: impl Into<String>) -> Self {
        self.mime_type = Some(mime_type.into());
        self
    }

    /// Sets the block id.
    #[must_use]
    pub fn with_id(mut self, id: impl Into<String>) -> Self {
        self.id = Some(id.into());
        self
    }

    /// Sets one provider-specific field in [`extras`](Self::extras).
    #[must_use]
    pub fn with_extra(mut self, key: impl Into<String>, value: impl Into<Value>) -> Self {
        self.extras.insert(key.into(), value.into());
        self
    }

    /// Sets the file name, kept in [`extras`](Self::extras) as in LangChain.
    #[must_use]
    pub fn with_filename(self, filename: impl Into<String>) -> Self {
        self.with_extra("filename", filename.into())
    }

    /// The file name from [`extras`](Self::extras), if any.
    pub fn filename(&self) -> Option<&str> {
        self.extras.get("filename").and_then(Value::as_str)
    }

    /// A string field of [`extras`](Self::extras).
    pub fn extra_str(&self, key: &str) -> Option<&str> {
        self.extras.get(key).and_then(Value::as_str)
    }

    /// The data as a `data:` URL, when it is inline base64 with a MIME type.
    pub fn data_url(&self) -> Option<String> {
        match (&self.base64, &self.mime_type) {
            (Some(data), Some(mime)) => Some(format!("data:{mime};base64,{data}")),
            _ => None,
        }
    }
}

/// A plain-text document, LangChain's `PlainTextContentBlock`
/// (`{"type": "text-plain"}`): its text inline or from a source, with an
/// optional title and context.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct PlainTextContent {
    /// Where the text comes from when it is not inline, and the block's id,
    /// MIME type (`text/plain`) and extras.
    #[serde(flatten)]
    pub data: DataContent,
    /// The text itself.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub text: Option<String>,
    /// Title of the document.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub title: Option<String>,
    /// Context for the document, such as a description or summary.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub context: Option<String>,
}

impl PlainTextContent {
    /// A document with this text, MIME type `text/plain`.
    pub fn new(text: impl Into<String>) -> Self {
        Self {
            data: DataContent { mime_type: Some("text/plain".into()), ..DataContent::default() },
            text: Some(text.into()),
            ..Self::default()
        }
    }

    /// Sets the title.
    #[must_use]
    pub fn with_title(mut self, title: impl Into<String>) -> Self {
        self.title = Some(title.into());
        self
    }

    /// Sets the context.
    #[must_use]
    pub fn with_context(mut self, context: impl Into<String>) -> Self {
        self.context = Some(context.into());
        self
    }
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
#[serde(tag = "type", rename_all = "snake_case", from = "WireBlock")]
#[non_exhaustive]
pub enum ContentBlock {
    /// Plain text.
    Text {
        /// The text.
        text: String,
    },
    /// An image, LangChain's `ImageContentBlock`.
    Image(DataContent),
    /// Audio, LangChain's `AudioContentBlock`.
    Audio(DataContent),
    /// Video, LangChain's `VideoContentBlock`.
    Video(DataContent),
    /// Any other file, such as a PDF, LangChain's `FileContentBlock`.
    File(DataContent),
    /// A plain-text document, LangChain's `PlainTextContentBlock`.
    #[serde(rename = "text-plain")]
    PlainText(PlainTextContent),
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

    /// An image at a URL.
    pub fn image_url(url: impl Into<String>) -> Self {
        Self::Image(DataContent::from_url(url))
    }

    /// An inline base64 image of this MIME type.
    pub fn image_base64(mime_type: impl Into<String>, data: impl Into<String>) -> Self {
        Self::Image(DataContent::from_base64(mime_type, data))
    }

    /// Inline base64 data of this MIME type as the matching block: an image,
    /// audio or video block for `image/*`, `audio/*` and `video/*`, a
    /// plain-text block for `text/plain`, and a file block otherwise.
    pub fn from_base64(mime_type: impl Into<String>, data: impl Into<String>) -> Self {
        let data = DataContent::from_base64(mime_type, data);
        let mime = data.mime_type.as_deref().unwrap_or_default();
        if mime.starts_with("image/") {
            Self::Image(data)
        } else if mime.starts_with("audio/") {
            Self::Audio(data)
        } else if mime.starts_with("video/") {
            Self::Video(data)
        } else if mime == "text/plain" {
            Self::PlainText(PlainTextContent { data, ..PlainTextContent::default() })
        } else {
            Self::File(data)
        }
    }

    /// The data of an image, audio, video, file or plain-text block.
    pub fn data(&self) -> Option<&DataContent> {
        match self {
            Self::Image(d) | Self::Audio(d) | Self::Video(d) | Self::File(d) => Some(d),
            Self::PlainText(p) => Some(&p.data),
            _ => None,
        }
    }

    /// LangChain's block type name, such as `text`, `image` or `text-plain`.
    pub fn type_name(&self) -> &'static str {
        match self {
            Self::Text { .. } => "text",
            Self::Image(_) => "image",
            Self::Audio(_) => "audio",
            Self::Video(_) => "video",
            Self::File(_) => "file",
            Self::PlainText(_) => "text-plain",
            Self::ToolCall(_) => "tool_call",
            Self::InvalidToolCall { .. } => "invalid_tool_call",
            Self::Provider { .. } => "provider",
        }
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

impl From<PlainTextContent> for ContentBlock {
    fn from(value: PlainTextContent) -> Self {
        Self::PlainText(value)
    }
}

/// The text blocks of `blocks` joined, LangChain's `.text` of list content.
pub fn text_of(blocks: &[ContentBlock]) -> String {
    join_text(blocks)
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

// ---- Loading current, older and Python v0 formats ----

/// The image source of blocks saved by earlier versions of this library.
#[derive(Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
enum LegacyImageSource {
    Url { url: String },
    Base64 { media_type: String, data: String },
}

/// Every field a data block may have had in JSON.
#[derive(Deserialize)]
struct WireData {
    #[serde(default)]
    id: Option<String>,
    #[serde(default)]
    url: Option<String>,
    #[serde(default)]
    base64: Option<String>,
    #[serde(default)]
    file_id: Option<String>,
    #[serde(default)]
    mime_type: Option<String>,
    #[serde(default)]
    extras: Option<Map<String, Value>>,
    /// Earlier versions of this library: `{"source": {"type": "url", …}}`.
    #[serde(default)]
    source: Option<LegacyImageSource>,
    /// Earlier `media` blocks of this library.
    #[serde(default)]
    media_type: Option<String>,
    /// Python v0: `url`, `base64` (data in `data`) or `id` (a file id).
    #[serde(default)]
    source_type: Option<String>,
    #[serde(default)]
    data: Option<String>,
    /// Python v0 kept these at the top level; v1 keeps them in `extras`.
    #[serde(default)]
    filename: Option<String>,
    #[serde(default)]
    metadata: Option<Map<String, Value>>,
}

impl From<WireData> for DataContent {
    fn from(wire: WireData) -> Self {
        let mut extras = wire.extras.unwrap_or_default();
        if let Some(metadata) = wire.metadata {
            for (key, value) in metadata {
                extras.entry(key).or_insert(value);
            }
        }
        if let Some(filename) = wire.filename {
            extras.insert("filename".into(), Value::String(filename));
        }
        let mut out = Self {
            id: wire.id,
            url: wire.url,
            base64: wire.base64,
            file_id: wire.file_id,
            mime_type: wire.mime_type.or(wire.media_type),
            extras,
        };
        match wire.source {
            Some(LegacyImageSource::Url { url }) => out.url = Some(url),
            Some(LegacyImageSource::Base64 { media_type, data }) => {
                out.base64 = Some(data);
                out.mime_type = Some(media_type);
            }
            None => {}
        }
        match wire.source_type.as_deref() {
            Some("id") if out.file_id.is_none() => out.file_id = out.id.take(),
            Some("base64") | None if out.base64.is_none() => out.base64 = wire.data,
            _ => {}
        }
        out
    }
}

/// [`ContentBlock`] as it may appear in JSON, including earlier forms.
#[derive(Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
enum WireBlock {
    Text {
        text: String,
        /// Python v0 plain-text data block: `{"type": "text", "source_type": "text"}`.
        #[serde(default)]
        source_type: Option<String>,
    },
    Image(DataContent),
    Audio(DataContent),
    Video(DataContent),
    File(PlainTextOrData),
    #[serde(rename = "text-plain")]
    PlainText(PlainTextContent),
    /// Earlier versions of this library: inline media of any type.
    Media(DataContent),
    ToolCall(ToolCall),
    InvalidToolCall {
        id: String,
        name: String,
        args: String,
        error: String,
    },
    Provider {
        provider: String,
        data: Value,
    },
}

/// A `file` block, which Python v0 also used for plain text
/// (`source_type: "text"`).
#[derive(Deserialize)]
struct PlainTextOrData {
    #[serde(flatten)]
    data: DataContent,
    #[serde(default)]
    source_type: Option<String>,
    #[serde(default)]
    text: Option<String>,
    #[serde(default)]
    title: Option<String>,
    #[serde(default)]
    context: Option<String>,
}

impl From<WireBlock> for ContentBlock {
    fn from(wire: WireBlock) -> Self {
        match wire {
            WireBlock::Text { text, source_type: Some(kind) } if kind == "text" => {
                Self::PlainText(PlainTextContent {
                    data: DataContent {
                        mime_type: Some("text/plain".into()),
                        ..DataContent::default()
                    },
                    text: Some(text),
                    ..PlainTextContent::default()
                })
            }
            WireBlock::Text { text, .. } => Self::Text { text },
            WireBlock::Image(d) => Self::Image(d),
            WireBlock::Audio(d) => Self::Audio(d),
            WireBlock::Video(d) => Self::Video(d),
            WireBlock::File(f) if f.source_type.as_deref() == Some("text") => {
                // Python v0 put the text in `url`.
                let mut data = f.data;
                let text = f.text.or_else(|| data.url.take());
                data.mime_type.get_or_insert_with(|| "text/plain".into());
                Self::PlainText(PlainTextContent { data, text, title: f.title, context: f.context })
            }
            WireBlock::File(f) => {
                // The flattened data never sees `source_type`.
                let mut data = f.data;
                if f.source_type.as_deref() == Some("id") && data.file_id.is_none() {
                    data.file_id = data.id.take();
                }
                Self::File(data)
            }
            WireBlock::PlainText(p) => Self::PlainText(p),
            WireBlock::Media(d) => {
                let mime = d.mime_type.as_deref().unwrap_or_default();
                if mime.starts_with("image/") {
                    Self::Image(d)
                } else if mime.starts_with("audio/") {
                    Self::Audio(d)
                } else if mime.starts_with("video/") {
                    Self::Video(d)
                } else {
                    Self::File(d)
                }
            }
            WireBlock::ToolCall(call) => Self::ToolCall(call),
            WireBlock::InvalidToolCall { id, name, args, error } => {
                Self::InvalidToolCall { id, name, args, error }
            }
            WireBlock::Provider { provider, data } => Self::Provider { provider, data },
        }
    }
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used)]

    use serde_json::json;

    use super::*;

    #[test]
    fn truncated_or_non_object_arguments_are_never_callable() {
        for raw in ["{\"path\": \"/tm", "[1]", "\"x\""] {
            let block = ContentBlock::tool_call_from_raw("i".into(), "n".into(), raw.into());
            assert!(matches!(block, ContentBlock::InvalidToolCall { .. }), "{raw}");
        }
    }

    fn round_trip(block: &ContentBlock) -> Value {
        let value = serde_json::to_value(block).unwrap();
        assert_eq!(&serde_json::from_value::<ContentBlock>(value.clone()).unwrap(), block);
        value
    }

    #[test]
    fn data_blocks_have_python_v1_shape_and_round_trip() {
        let cases = [
            (
                ContentBlock::image_url("https://x.test/a.png"),
                json!({"type": "image", "url": "https://x.test/a.png"}),
            ),
            (
                ContentBlock::image_base64("image/png", "AAAA"),
                json!({"type": "image", "base64": "AAAA", "mime_type": "image/png"}),
            ),
            (
                ContentBlock::Image(DataContent::from_file_id("file-1").with_id("lc_1")),
                json!({"type": "image", "id": "lc_1", "file_id": "file-1"}),
            ),
            (
                ContentBlock::Audio(DataContent::from_base64("audio/wav", "UklG")),
                json!({"type": "audio", "base64": "UklG", "mime_type": "audio/wav"}),
            ),
            (
                ContentBlock::Video(
                    DataContent::from_url("gs://b/v.mp4").with_mime_type("video/mp4"),
                ),
                json!({"type": "video", "url": "gs://b/v.mp4", "mime_type": "video/mp4"}),
            ),
            (
                ContentBlock::File(
                    DataContent::from_base64("application/pdf", "JVBE").with_filename("a.pdf"),
                ),
                json!({"type": "file", "base64": "JVBE", "mime_type": "application/pdf",
                       "extras": {"filename": "a.pdf"}}),
            ),
            (
                PlainTextContent::new("hello").with_title("T").into(),
                json!({"type": "text-plain", "mime_type": "text/plain", "text": "hello", "title": "T"}),
            ),
        ];
        for (block, expected) in cases {
            assert_eq!(round_trip(&block), expected);
        }
    }

    #[test]
    fn earlier_formats_still_load() {
        let load = |v: Value| serde_json::from_value::<ContentBlock>(v).unwrap();
        assert_eq!(
            load(
                json!({"type": "image", "source": {"type": "url", "url": "https://x.test/a.png"}})
            ),
            ContentBlock::image_url("https://x.test/a.png")
        );
        assert_eq!(
            load(
                json!({"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "AAAA"}})
            ),
            ContentBlock::image_base64("image/png", "AAAA")
        );
        assert_eq!(
            load(json!({"type": "media", "media_type": "audio/mpeg", "data": "SUQz"})),
            ContentBlock::Audio(DataContent::from_base64("audio/mpeg", "SUQz"))
        );
        assert_eq!(
            load(json!({"type": "media", "media_type": "video/mp4", "data": "AAAA"})),
            ContentBlock::Video(DataContent::from_base64("video/mp4", "AAAA"))
        );
        assert_eq!(
            load(json!({"type": "media", "media_type": "application/pdf", "data": "JVBE"})),
            ContentBlock::File(DataContent::from_base64("application/pdf", "JVBE"))
        );
        // Python v0 blocks.
        assert_eq!(
            load(json!({"type": "file", "source_type": "base64", "mime_type": "application/pdf",
                        "data": "JVBE", "filename": "a.pdf"})),
            ContentBlock::File(
                DataContent::from_base64("application/pdf", "JVBE").with_filename("a.pdf")
            )
        );
        assert_eq!(
            load(json!({"type": "file", "source_type": "id", "id": "file-1"})),
            ContentBlock::File(DataContent::from_file_id("file-1"))
        );
        assert_eq!(
            load(json!({"type": "text", "source_type": "text", "text": "doc"})),
            ContentBlock::PlainText(PlainTextContent::new("doc"))
        );
        assert_eq!(load(json!({"type": "text", "text": "hi"})), ContentBlock::text("hi"));
    }

    #[test]
    fn from_base64_picks_the_block_type() {
        assert!(matches!(ContentBlock::from_base64("image/png", "x"), ContentBlock::Image(_)));
        assert!(matches!(ContentBlock::from_base64("audio/wav", "x"), ContentBlock::Audio(_)));
        assert!(matches!(ContentBlock::from_base64("video/mp4", "x"), ContentBlock::Video(_)));
        assert!(matches!(ContentBlock::from_base64("text/plain", "x"), ContentBlock::PlainText(_)));
        let pdf = ContentBlock::from_base64("application/pdf", "x");
        assert_eq!(
            pdf.data().and_then(DataContent::data_url).unwrap(),
            "data:application/pdf;base64,x"
        );
        assert_eq!(pdf.type_name(), "file");
    }
}
