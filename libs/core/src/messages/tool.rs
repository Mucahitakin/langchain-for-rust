//! Tool results.

use std::borrow::Cow;

use serde::{Deserialize, Serialize, Serializer};
use serde_json::{Map, Value};

use super::content::{ContentBlock, join_text};

/// The result of a tool call.
///
/// Like LangChain's `ToolMessage`, whose `content` is a string or a list of
/// content blocks, a result is either plain text or multimodal:
///
/// - plain text: [`content`](Self::content) holds it and
///   [`content_blocks`](Self::content_blocks) is empty;
/// - multimodal (for example an image a tool or an MCP server returned):
///   [`content_blocks`](Self::content_blocks) holds the blocks, which are what
///   providers send, and [`content`](Self::content) their text, so that code
///   that only reads text keeps working.
///
/// Build a multimodal result with [`with_blocks`](Self::with_blocks) and
/// replace the content with [`set_text`](Self::set_text) or
/// [`set_blocks`](Self::set_blocks), which keep both fields consistent. Read
/// it with [`text`](Self::text) and [`blocks`](Self::blocks).
///
/// In JSON, `content` is a string for plain text and a list of blocks for a
/// multimodal result, as in LangChain; results saved as a string by earlier
/// versions still load.
#[derive(Debug, Clone, Default, PartialEq, Deserialize)]
#[serde(from = "WireToolMessage")]
pub struct ToolMessage {
    /// Identifier of the call this answers.
    pub tool_call_id: String,
    /// Name of the tool that ran.
    pub name: String,
    /// Output shown to the model, as text. For a multimodal result, the text
    /// of [`content_blocks`](Self::content_blocks).
    pub content: String,
    /// The blocks of a multimodal result, LangChain's list `content`; empty
    /// for plain text. When not empty, providers send these instead of
    /// [`content`](Self::content).
    pub content_blocks: Vec<ContentBlock>,
    /// LangChain's `content` is a list even when
    /// [`content_blocks`](Self::content_blocks) is empty: `[]`, not `""`.
    /// [`set_blocks`](Self::set_blocks) sets it and
    /// [`set_text`](Self::set_text) clears it.
    pub list_content: bool,
    /// Whether the call failed.
    pub is_error: bool,
    /// Data kept with the result but never sent to the model, LangChain's
    /// `artifact` (from tools with `response_format="content_and_artifact"`).
    pub artifact: Option<Value>,
    /// Identifier of the message itself, LangChain's `id` (not the tool
    /// call's).
    pub id: Option<String>,
    /// Extra provider payload, LangChain's `additional_kwargs`.
    pub additional_kwargs: Map<String, Value>,
    /// Response metadata, LangChain's `response_metadata`.
    pub response_metadata: Map<String, Value>,
}

impl ToolMessage {
    /// A plain-text result.
    pub fn new(
        tool_call_id: impl Into<String>,
        name: impl Into<String>,
        content: impl Into<String>,
    ) -> Self {
        Self {
            tool_call_id: tool_call_id.into(),
            name: name.into(),
            content: content.into(),
            ..Self::default()
        }
    }

    /// Replaces the content with these blocks; see [`set_blocks`](Self::set_blocks).
    #[must_use]
    pub fn with_blocks(mut self, blocks: Vec<ContentBlock>) -> Self {
        self.set_blocks(blocks);
        self
    }

    /// Replaces the content with plain text.
    pub fn set_text(&mut self, text: impl Into<String>) {
        self.content = text.into();
        self.content_blocks.clear();
        self.list_content = false;
    }

    /// Replaces the content with these blocks, LangChain's list `content`.
    /// [`content`](Self::content) becomes their text. No blocks means empty
    /// text, but a list (`[]`) for providers and serialization.
    pub fn set_blocks(&mut self, blocks: Vec<ContentBlock>) {
        self.content = join_text(&blocks);
        self.content_blocks = blocks;
        self.list_content = true;
    }

    /// Whether the content is a list of blocks (possibly empty, see
    /// [`list_content`](Self::list_content)) rather than plain text.
    pub fn is_multimodal(&self) -> bool {
        self.list_content || !self.content_blocks.is_empty()
    }

    /// The text of the result, LangChain's `ToolMessage.text`: the text
    /// blocks joined for a multimodal result.
    pub fn text(&self) -> String {
        if self.content_blocks.is_empty() {
            self.content.clone()
        } else {
            join_text(&self.content_blocks)
        }
    }

    /// The content as blocks, LangChain's `content_blocks`: one text block
    /// for plain text (none if it is empty).
    pub fn blocks(&self) -> Cow<'_, [ContentBlock]> {
        if !self.content_blocks.is_empty() {
            Cow::Borrowed(&self.content_blocks)
        } else if self.content.is_empty() {
            Cow::Borrowed(&[])
        } else {
            Cow::Owned(vec![ContentBlock::text(self.content.clone())])
        }
    }

    /// Changes every piece of text of the result: [`content`](Self::content)
    /// of plain text, or each text block of a multimodal result (after which
    /// `content` is their text again). `edit` returns `None` to leave a
    /// piece as it is.
    pub fn edit_text<E>(
        &mut self,
        mut edit: impl FnMut(&str) -> Result<Option<String>, E>,
    ) -> Result<bool, E> {
        if self.content_blocks.is_empty() {
            return Ok(match edit(&self.content)? {
                Some(text) => {
                    self.content = text;
                    true
                }
                None => false,
            });
        }
        let mut changed = false;
        for block in &mut self.content_blocks {
            if let ContentBlock::Text { text, .. } = block
                && let Some(new) = edit(text)?
            {
                *text = new;
                changed = true;
            }
        }
        if changed {
            self.content = join_text(&self.content_blocks);
        }
        Ok(changed)
    }
}

/// Content of a tool result in JSON: a string or a list of blocks.
#[derive(Serialize, Deserialize)]
#[serde(untagged)]
enum WireContent<T, B> {
    Text(T),
    Blocks(B),
}

#[derive(Deserialize)]
struct WireToolMessage {
    tool_call_id: String,
    name: String,
    content: WireContent<String, Vec<ContentBlock>>,
    #[serde(default)]
    is_error: bool,
    #[serde(default)]
    artifact: Option<Value>,
    #[serde(default)]
    id: Option<String>,
    #[serde(default)]
    additional_kwargs: Map<String, Value>,
    #[serde(default)]
    response_metadata: Map<String, Value>,
}

impl From<WireToolMessage> for ToolMessage {
    fn from(wire: WireToolMessage) -> Self {
        let message = Self {
            tool_call_id: wire.tool_call_id,
            name: wire.name,
            is_error: wire.is_error,
            artifact: wire.artifact,
            id: wire.id,
            additional_kwargs: wire.additional_kwargs,
            response_metadata: wire.response_metadata,
            ..Self::default()
        };
        match wire.content {
            WireContent::Text(text) => Self { content: text, ..message },
            WireContent::Blocks(blocks) => message.with_blocks(blocks),
        }
    }
}

#[derive(Serialize)]
struct WireToolMessageRef<'a> {
    tool_call_id: &'a str,
    name: &'a str,
    content: WireContent<&'a str, &'a [ContentBlock]>,
    is_error: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    artifact: Option<&'a Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    id: Option<&'a str>,
    #[serde(skip_serializing_if = "Map::is_empty")]
    additional_kwargs: &'a Map<String, Value>,
    #[serde(skip_serializing_if = "Map::is_empty")]
    response_metadata: &'a Map<String, Value>,
}

impl Serialize for ToolMessage {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        let content = if !self.is_multimodal() {
            WireContent::Text(self.content.as_str())
        } else {
            WireContent::Blocks(self.content_blocks.as_slice())
        };
        WireToolMessageRef {
            tool_call_id: &self.tool_call_id,
            name: &self.name,
            content,
            is_error: self.is_error,
            artifact: self.artifact.as_ref(),
            id: self.id.as_deref(),
            additional_kwargs: &self.additional_kwargs,
            response_metadata: &self.response_metadata,
        }
        .serialize(serializer)
    }
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used)]

    use serde_json::json;

    use super::*;
    use crate::messages::Message;

    fn image() -> ContentBlock {
        ContentBlock::image_base64("image/png", "AAAA")
    }

    #[test]
    fn plain_text_is_a_string_and_blocks_are_a_list() {
        let plain = ToolMessage::new("1", "t", "ok");
        let value = serde_json::to_value(&plain).unwrap();
        assert_eq!(value["content"], json!("ok"));
        assert_eq!(serde_json::from_value::<ToolMessage>(value).unwrap(), plain);

        let rich = ToolMessage::new("1", "t", "").with_blocks(vec![
            ContentBlock::text("a "),
            image(),
            ContentBlock::text("b"),
        ]);
        assert_eq!(rich.content, "a b");
        assert_eq!(rich.text(), "a b");
        let value = serde_json::to_value(Message::Tool(rich.clone())).unwrap();
        assert_eq!(value["content"][1]["type"], "image");
        let back: Message = serde_json::from_value(value).unwrap();
        assert_eq!(back, Message::Tool(rich));
    }

    #[test]
    fn old_results_still_load() {
        let old = json!({"tool_call_id": "1", "name": "t", "content": "ok"});
        let message: ToolMessage = serde_json::from_value(old).unwrap();
        assert_eq!((message.content.as_str(), message.is_multimodal()), ("ok", false));
        assert!(!message.is_error);
    }

    #[test]
    fn blocks_and_edits_keep_both_fields_consistent() {
        let mut message = ToolMessage::new("1", "t", "hi");
        assert_eq!(message.blocks().as_ref(), [ContentBlock::text("hi")]);
        assert!(ToolMessage::default().blocks().is_empty());
        message.set_blocks(vec![ContentBlock::text("secret"), image()]);
        let changed = message
            .edit_text(|text| Ok::<_, ()>((text == "secret").then(|| "[x]".to_owned())))
            .unwrap();
        assert!(changed);
        assert_eq!((message.content.as_str(), message.content_blocks.len()), ("[x]", 2));
        message.set_text("plain");
        assert!(!message.is_multimodal());
        assert_eq!(message.text(), "plain");
    }
}
