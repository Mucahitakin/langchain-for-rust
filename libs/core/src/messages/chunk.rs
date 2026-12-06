//! Streamed chunks and the accumulator that joins them.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

use super::{AiMessage, ContentBlock, StopReason, Usage};
use crate::{Error, Result};

/// One increment of a streamed content block. `index` orders blocks.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
#[non_exhaustive]
pub enum ContentDelta {
    /// More text.
    Text {
        /// Block position.
        index: u32,
        /// Text to append.
        text: String,
    },
    /// More of a tool call.
    ToolCall {
        /// Block position.
        index: u32,
        /// Set on the first increment.
        id: Option<String>,
        /// Set on the first increment.
        name: Option<String>,
        /// Argument text to append.
        args: String,
    },
    /// A complete block.
    Block {
        /// Block position.
        index: u32,
        /// The block.
        block: ContentBlock,
    },
}

/// One streamed increment of an [`AiMessage`].
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct AiMessageChunk {
    /// Content increments.
    #[serde(default)]
    pub deltas: Vec<ContentDelta>,
    /// Message identifier, once known.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub id: Option<String>,
    /// Model name, once known.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model: Option<String>,
    /// Stop reason, near the end.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub stop_reason: Option<StopReason>,
    /// Cumulative token counts; a later value replaces an earlier one.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub usage: Option<Usage>,
    /// Name of the author, once known; see [`AiMessage::name`].
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
}

impl AiMessageChunk {
    /// Text carried by this chunk.
    pub fn text(&self) -> String {
        let mut out = String::new();
        for delta in &self.deltas {
            match delta {
                ContentDelta::Text { text, .. }
                | ContentDelta::Block { block: ContentBlock::Text { text }, .. } => {
                    out.push_str(text);
                }
                _ => {}
            }
        }
        out
    }
}

impl From<AiMessage> for AiMessageChunk {
    fn from(message: AiMessage) -> Self {
        Self {
            deltas: (0..)
                .zip(message.content)
                .map(|(index, block)| ContentDelta::Block { index, block })
                .collect(),
            id: message.id,
            model: message.model,
            stop_reason: message.stop_reason,
            usage: message.usage,
            name: message.name,
        }
    }
}

enum Partial {
    Text(String),
    ToolCall { id: String, name: String, args: String },
    Done(ContentBlock),
}

/// Joins chunks into an [`AiMessage`], with bounds on how much it will hold.
pub struct MessageAccumulator {
    blocks: BTreeMap<u32, Partial>,
    message: AiMessage,
    bytes: usize,
    max_bytes: usize,
    max_blocks: usize,
}

impl Default for MessageAccumulator {
    fn default() -> Self {
        Self::with_limits(32 * 1024 * 1024, 4096)
    }
}

impl MessageAccumulator {
    /// Creates an accumulator with explicit limits.
    pub fn with_limits(max_bytes: usize, max_blocks: usize) -> Self {
        Self {
            blocks: BTreeMap::new(),
            message: AiMessage::default(),
            bytes: 0,
            max_bytes,
            max_blocks,
        }
    }

    /// Adds one chunk.
    pub fn push(&mut self, chunk: AiMessageChunk) -> Result<()> {
        for delta in chunk.deltas {
            match delta {
                ContentDelta::Text { index, text } => {
                    self.grow(text.len())?;
                    match self.blocks.entry(index).or_insert_with(|| Partial::Text(String::new())) {
                        Partial::Text(buffer) => buffer.push_str(&text),
                        _ => return Err(conflict(index)),
                    }
                }
                ContentDelta::ToolCall { index, id, name, args } => {
                    self.grow(args.len())?;
                    let entry = self.blocks.entry(index).or_insert_with(|| Partial::ToolCall {
                        id: String::new(),
                        name: String::new(),
                        args: String::new(),
                    });
                    let Partial::ToolCall { id: i, name: n, args: a } = entry else {
                        return Err(conflict(index));
                    };
                    if let Some(id) = id.filter(|v| !v.is_empty()) {
                        *i = id;
                    }
                    if let Some(name) = name.filter(|v| !v.is_empty()) {
                        *n = name;
                    }
                    a.push_str(&args);
                }
                ContentDelta::Block { index, block } => {
                    if self.blocks.insert(index, Partial::Done(block)).is_some() {
                        return Err(conflict(index));
                    }
                }
            }
            if self.blocks.len() > self.max_blocks {
                return Err(Error::LimitExceeded(format!(
                    "streamed message has more than {} blocks",
                    self.max_blocks
                )));
            }
        }
        let m = &mut self.message;
        m.id = chunk.id.or(m.id.take());
        m.model = chunk.model.or(m.model.take());
        m.stop_reason = chunk.stop_reason.or(m.stop_reason.take());
        m.usage = chunk.usage.or(m.usage);
        m.name = chunk.name.or(m.name.take());
        Ok(())
    }

    /// Finishes the message, parsing tool arguments.
    pub fn finish(mut self) -> AiMessage {
        self.message.content = self
            .blocks
            .into_values()
            .map(|partial| match partial {
                Partial::Text(text) => ContentBlock::Text { text },
                Partial::ToolCall { id, name, args } => {
                    ContentBlock::tool_call_from_raw(id, name, args)
                }
                Partial::Done(block) => block,
            })
            .collect();
        self.message
    }

    fn grow(&mut self, by: usize) -> Result<()> {
        self.bytes = self.bytes.saturating_add(by);
        if self.bytes > self.max_bytes {
            return Err(Error::LimitExceeded(format!(
                "streamed message is larger than {} bytes",
                self.max_bytes
            )));
        }
        Ok(())
    }
}

fn conflict(index: u32) -> Error {
    Error::Parse(format!("stream sent conflicting data for content block {index}"))
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;

    fn tool(index: u32, id: Option<&str>, args: &str) -> AiMessageChunk {
        AiMessageChunk {
            deltas: vec![ContentDelta::ToolCall {
                index,
                id: id.map(Into::into),
                name: id.map(|_| "add".into()),
                args: args.into(),
            }],
            ..Default::default()
        }
    }

    fn text(text: &str) -> AiMessageChunk {
        AiMessageChunk {
            deltas: vec![ContentDelta::Text { index: 0, text: text.into() }],
            ..Default::default()
        }
    }

    #[test]
    fn accumulates_interleaved_blocks_in_index_order() {
        let mut acc = MessageAccumulator::default();
        for chunk in [tool(2, Some("b"), "{\"x\":"), tool(1, Some("a"), ""), tool(2, None, "1}")] {
            acc.push(chunk).unwrap();
        }
        acc.push(text("hi")).unwrap();
        let m = acc.finish();
        assert_eq!(m.text(), "hi");
        let calls: Vec<_> = m.tool_calls().collect();
        assert_eq!((calls[0].id.as_str(), &calls[0].args), ("a", &json!({})));
        assert_eq!((calls[1].id.as_str(), &calls[1].args), ("b", &json!({"x": 1})));
    }

    #[test]
    fn enforces_the_size_limit() {
        let mut acc = MessageAccumulator::with_limits(3, 10);
        assert!(matches!(acc.push(text("four")), Err(Error::LimitExceeded(_))));
    }
}
