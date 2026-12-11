//! Streamed chunks and the accumulator that joins them.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

use super::content::{Annotation, ReasoningContent, ServerToolCallChunk, ToolCall};
use super::{AiMessage, ContentBlock, StopReason, Usage};
use crate::utils::merge_dicts;
use crate::{Error, Result};

/// Where a chunk is in its stream, LangChain's `chunk_position`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum ChunkPosition {
    /// The last chunk of the message, LangChain's `"last"`.
    Last,
}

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
    /// More reasoning, LangChain's streamed `reasoning` block. `extras` are
    /// merged into the block's extras with [`merge_dicts`], so a streamed
    /// signature is concatenated.
    Reasoning {
        /// Block position.
        index: u32,
        /// Reasoning text to append.
        #[serde(default)]
        reasoning: String,
        /// Provider fields to merge, such as part of Anthropic's `signature`.
        #[serde(default, skip_serializing_if = "Map::is_empty")]
        extras: Map<String, Value>,
    },
    /// An annotation, such as a citation, of the text block at `index`
    /// (Anthropic's `citations_delta`).
    TextAnnotation {
        /// Block position.
        index: u32,
        /// The annotation to add.
        annotation: Annotation,
    },
    /// A complete block. A text or reasoning block at the index of a text
    /// or reasoning block already streamed is merged into it, as Python's
    /// `merge_lists` merges blocks with the same `index`.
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
    /// Token counts of this chunk. Chunks' counts are added up, as
    /// LangChain's `add_ai_message_chunks` does with `add_usage`, so a
    /// provider that reports running totals must send the increments.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub usage: Option<Usage>,
    /// Name of the author, once known; see [`AiMessage::name`].
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
    /// Part of [`AiMessage::additional_kwargs`]; chunks are joined with
    /// [`merge_dicts`].
    #[serde(default, skip_serializing_if = "Map::is_empty")]
    pub additional_kwargs: Map<String, Value>,
    /// Part of [`AiMessage::response_metadata`]; chunks are joined with
    /// [`merge_dicts`], so strings are concatenated (providers send a value
    /// such as `finish_reason` or `model_name` once).
    #[serde(default, skip_serializing_if = "Map::is_empty")]
    pub response_metadata: Map<String, Value>,
    /// Set on the last chunk of a stream, LangChain's `chunk_position`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub chunk_position: Option<ChunkPosition>,
    /// Counts to take off the sum of the chunks' [`usage`](Self::usage)
    /// (input, output and total tokens): Python's negative increments in a
    /// chunk's `usage_metadata`, which unsigned counts cannot hold. Gemini
    /// 2.0 reports a lower running prompt count in its last chunk, which
    /// Python takes as the input count.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub usage_decrease: Option<Box<Usage>>,
}

impl AiMessageChunk {
    /// Text carried by this chunk.
    pub fn text(&self) -> String {
        let mut out = String::new();
        for delta in &self.deltas {
            match delta {
                ContentDelta::Text { text, .. }
                | ContentDelta::Block { block: ContentBlock::Text { text, .. }, .. } => {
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
            additional_kwargs: message.additional_kwargs,
            response_metadata: message.response_metadata,
            chunk_position: Some(ChunkPosition::Last),
            usage_decrease: None,
        }
    }
}

#[derive(Clone)]
enum Partial {
    Text {
        text: String,
        annotations: Vec<Annotation>,
        id: Option<String>,
        index: Option<Value>,
        extras: Map<String, Value>,
    },
    Reasoning {
        reasoning: String,
        id: Option<String>,
        index: Option<Value>,
        extras: Map<String, Value>,
    },
    ToolCall {
        id: String,
        name: String,
        args: String,
        extras: Map<String, Value>,
    },
    /// A streamed server tool call, until the whole call arrives.
    ServerToolCall(ServerToolCallChunk),
    Done(ContentBlock),
}

/// Joins chunks into an [`AiMessage`], with bounds on how much it will hold.
#[derive(Clone)]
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
                    match self.text_at(index) {
                        Some((buffer, _)) => buffer.push_str(&text),
                        None => return Err(conflict(index)),
                    }
                }
                ContentDelta::TextAnnotation { index, annotation } => match self.text_at(index) {
                    Some((_, annotations)) => annotations.push(annotation),
                    None => return Err(conflict(index)),
                },
                ContentDelta::Reasoning { index, reasoning, extras } => {
                    self.grow(reasoning.len())?;
                    let entry = self.blocks.entry(index).or_insert_with(|| Partial::Reasoning {
                        reasoning: String::new(),
                        id: None,
                        index: None,
                        extras: Map::new(),
                    });
                    let Partial::Reasoning { reasoning: buffer, extras: old, .. } = entry else {
                        return Err(conflict(index));
                    };
                    buffer.push_str(&reasoning);
                    merge_dicts(old, extras)?;
                }
                ContentDelta::ToolCall { index, id, name, args } => {
                    self.grow(args.len())?;
                    let entry = self.blocks.entry(index).or_insert_with(|| Partial::ToolCall {
                        id: String::new(),
                        name: String::new(),
                        args: String::new(),
                        extras: Map::new(),
                    });
                    let Partial::ToolCall { id: i, name: n, args: a, .. } = entry else {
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
                ContentDelta::Block { index, block } => self.block(index, block)?,
            }
            if self.blocks.len() > self.max_blocks {
                return Err(Error::LimitExceeded(format!(
                    "streamed message has more than {} blocks",
                    self.max_blocks
                )));
            }
        }
        let m = &mut self.message;
        // Python's `add_ai_message_chunks`: the first id the provider
        // gave, else the first `lc_run-` id, else the first other one.
        if let Some(id) = chunk.id.filter(|id| id_rank(id) > m.id.as_deref().map_or(-1, id_rank)) {
            m.id = Some(id);
        }
        m.model = chunk.model.or(m.model.take());
        m.stop_reason = chunk.stop_reason.or(m.stop_reason.take());
        // Python's `add_usage`: usage of every chunk is added up.
        match (&mut m.usage, chunk.usage) {
            (Some(total), Some(usage)) => total.accumulate(&usage),
            (total @ None, usage) => *total = usage,
            (Some(_), None) => {}
        }
        if let (Some(total), Some(decrease)) = (&mut m.usage, &chunk.usage_decrease) {
            total.decrease(decrease);
        }
        m.name = chunk.name.or(m.name.take());
        merge_dicts(&mut m.additional_kwargs, chunk.additional_kwargs)?;
        merge_dicts(&mut m.response_metadata, chunk.response_metadata)?;
        Ok(())
    }

    /// Finishes the message, parsing tool arguments.
    pub fn finish(mut self) -> AiMessage {
        self.message.content = self
            .blocks
            .into_values()
            .map(|partial| match partial {
                Partial::Text { text, annotations, id, index, extras } => {
                    ContentBlock::Text { text, annotations, id, index, extras }
                }
                Partial::Reasoning { reasoning, id, index, extras } => {
                    ContentBlock::Reasoning(ReasoningContent { id, index, reasoning, extras })
                }
                Partial::ToolCall { id, name, args, extras } => {
                    match ContentBlock::tool_call_from_raw(id, name, args) {
                        ContentBlock::ToolCall(call) => {
                            ContentBlock::ToolCall(ToolCall { extras, ..call })
                        }
                        ContentBlock::InvalidToolCall { id, name, args, error, index, .. } => {
                            ContentBlock::InvalidToolCall { id, name, args, error, index, extras }
                        }
                        other => other,
                    }
                }
                Partial::ServerToolCall(chunk) => ContentBlock::ServerToolCallChunk(chunk),
                Partial::Done(block) => block,
            })
            .collect();
        self.message
    }

    fn text_at(&mut self, index: u32) -> Option<(&mut String, &mut Vec<Annotation>)> {
        let entry = self.blocks.entry(index).or_insert_with(|| Partial::Text {
            text: String::new(),
            annotations: Vec::new(),
            id: None,
            index: None,
            extras: Map::new(),
        });
        match entry {
            Partial::Text { text, annotations, .. } => Some((text, annotations)),
            _ => None,
        }
    }

    /// Adds a complete block. Text and reasoning blocks merge into the
    /// text or reasoning block at the same index as Python's `merge_lists`
    /// merges them (text appended, `id` kept when equal and joined
    /// otherwise, `index` and `extras` merged with [`merge_dicts`]); any
    /// other block
    /// must have the index to itself.
    fn block(&mut self, index: u32, block: ContentBlock) -> Result<()> {
        let existing = self.blocks.get_mut(&index);
        match (existing, block) {
            (None, ContentBlock::Text { text, annotations, id, index: at, extras }) => {
                self.grow(text.len())?;
                self.blocks
                    .insert(index, Partial::Text { text, annotations, id, index: at, extras });
            }
            (None, ContentBlock::Reasoning(r)) => {
                self.grow(r.reasoning.len())?;
                let ReasoningContent { id, index: at, reasoning, extras } = r;
                self.blocks.insert(index, Partial::Reasoning { reasoning, id, index: at, extras });
            }
            (None, ContentBlock::ServerToolCallChunk(chunk)) => {
                self.grow(chunk.args.as_ref().map_or(0, String::len))?;
                self.blocks.insert(index, Partial::ServerToolCall(chunk));
            }
            (None, block) => {
                self.blocks.insert(index, Partial::Done(block));
            }
            // Pieces of a streamed server tool call, merged as Python's
            // `merge_lists` merges blocks with the same `index`.
            (Some(Partial::ServerToolCall(chunk)), ContentBlock::ServerToolCallChunk(more)) => {
                let grown = more.args.as_ref().map_or(0, String::len);
                match (&mut chunk.args, more.args) {
                    (Some(args), Some(added)) => args.push_str(&added),
                    (args @ None, added) => *args = added,
                    (Some(_), None) => {}
                }
                merge_id(&mut chunk.id, more.id);
                merge_id(&mut chunk.name, more.name);
                merge_index(&mut chunk.index, more.index)?;
                merge_dicts(&mut chunk.extras, more.extras)?;
                self.grow(grown)?;
            }
            // The whole call, sent when its block ends, replaces its pieces.
            (
                Some(partial @ Partial::ServerToolCall(_)),
                block @ ContentBlock::ServerToolCall(_),
            ) => {
                *partial = Partial::Done(block);
            }
            (
                Some(Partial::Text { text, annotations, id, index: at, extras }),
                ContentBlock::Text {
                    text: more,
                    annotations: added,
                    id: new_id,
                    index: new_at,
                    extras: new,
                },
            ) => {
                let grown = more.len();
                text.push_str(&more);
                annotations.extend(added);
                merge_id(id, new_id);
                merge_index(at, new_at)?;
                merge_dicts(extras, new)?;
                self.grow(grown)?;
            }
            (
                Some(Partial::Reasoning { reasoning, id, index: at, extras }),
                ContentBlock::Reasoning(more),
            ) => {
                let grown = more.reasoning.len();
                reasoning.push_str(&more.reasoning);
                merge_id(id, more.id);
                merge_index(at, more.index)?;
                merge_dicts(extras, more.extras)?;
                self.grow(grown)?;
            }
            // A tool call block at the index of a streamed tool call adds
            // its `extras` (merged as Python's `merge_dicts` merges a
            // tool call chunk's), such as an item id.
            (Some(Partial::ToolCall { extras, .. }), ContentBlock::ToolCall(more)) => {
                merge_dicts(extras, more.extras)?;
            }
            (Some(_), _) => return Err(conflict(index)),
        }
        Ok(())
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

/// Python's `merge_dicts` on a block's `id`: a missing one takes the new
/// one, equal ones are kept once, and different ones are joined.
fn merge_id(id: &mut Option<String>, new: Option<String>) {
    match (id, new) {
        (_, None) => {}
        (id @ None, new) => *id = new,
        (Some(old), Some(new)) if *old == new => {}
        (Some(old), Some(new)) => old.push_str(&new),
    }
}

/// Python's `merge_dicts` on a block's `index`.
fn merge_index(index: &mut Option<Value>, new: Option<Value>) -> Result<()> {
    let mut left = Map::new();
    if let Some(index) = index.take() {
        left.insert("index".into(), index);
    }
    let mut right = Map::new();
    if let Some(new) = new {
        right.insert("index".into(), new);
    }
    merge_dicts(&mut left, right)?;
    *index = left.remove("index");
    Ok(())
}

/// Preference of a message id in Python's `add_ai_message_chunks`: 2 for
/// one the provider assigned, 1 for `lc_run-…`, 0 for other `lc_…` ids, and
/// -1 for an empty one.
fn id_rank(id: &str) -> i8 {
    if id.is_empty() {
        -1
    } else if id.starts_with("lc_run-") {
        1
    } else if id.starts_with("lc_") {
        0
    } else {
        2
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
    fn tool_call_blocks_add_extras_to_streamed_calls() {
        let mut acc = MessageAccumulator::default();
        acc.push(tool(0, Some("a"), "{}")).unwrap();
        let mut extras = Map::new();
        extras.insert("item_id".into(), json!("fc_1"));
        let block = ContentBlock::ToolCall(ToolCall { extras, ..ToolCall::default() });
        let chunk = AiMessageChunk {
            deltas: vec![ContentDelta::Block { index: 0, block }],
            ..Default::default()
        };
        acc.push(chunk).unwrap();
        let m = acc.finish();
        let call = m.tool_calls().next().unwrap();
        assert_eq!((call.id.as_str(), &call.extras["item_id"]), ("a", &json!("fc_1")));
    }

    #[test]
    fn reasoning_annotations_and_metadata_merge_like_python() {
        let mut acc = MessageAccumulator::default();
        let meta = |v: serde_json::Value| v.as_object().cloned().unwrap();
        let chunks = [
            AiMessageChunk {
                deltas: vec![ContentDelta::Reasoning {
                    index: 0,
                    reasoning: "Hm".into(),
                    extras: Map::new(),
                }],
                response_metadata: meta(json!({"model_provider": "anthropic"})),
                ..Default::default()
            },
            AiMessageChunk {
                deltas: vec![
                    ContentDelta::Reasoning {
                        index: 0,
                        reasoning: "m.".into(),
                        extras: meta(json!({"signature": "ab"})),
                    },
                    ContentDelta::Reasoning {
                        index: 0,
                        reasoning: String::new(),
                        extras: meta(json!({"signature": "cd"})),
                    },
                ],
                ..Default::default()
            },
            AiMessageChunk {
                deltas: vec![
                    ContentDelta::Text { index: 1, text: "Yes".into() },
                    ContentDelta::TextAnnotation {
                        index: 1,
                        annotation: Annotation::NonStandardAnnotation {
                            id: None,
                            value: json!({"k": 1}),
                        },
                    },
                ],
                response_metadata: meta(
                    json!({"model_provider": "anthropic", "stop_reason": "end_turn"}),
                ),
                chunk_position: Some(ChunkPosition::Last),
                ..Default::default()
            },
        ];
        for chunk in chunks {
            acc.push(chunk).unwrap();
        }
        let message = acc.finish();
        assert_eq!(
            message.content[0],
            ContentBlock::Reasoning(ReasoningContent {
                id: None,
                index: None,
                reasoning: "Hmm.".into(),
                extras: meta(json!({"signature": "abcd"})),
            })
        );
        let ContentBlock::Text { text, annotations, .. } = &message.content[1] else {
            unreachable!()
        };
        assert_eq!((text.as_str(), annotations.len()), ("Yes", 1));
        assert_eq!(
            serde_json::Value::Object(message.response_metadata),
            json!({"model_provider": "anthropic", "stop_reason": "end_turn"})
        );
    }

    #[test]
    fn ids_and_usage_merge_like_add_ai_message_chunks() {
        let chunk = |id: Option<&str>, usage: Option<Usage>| AiMessageChunk {
            id: id.map(Into::into),
            usage,
            ..Default::default()
        };
        let mut acc = MessageAccumulator::default();
        for c in [
            chunk(Some("lc_abc"), Some(Usage::new(5, 0))),
            chunk(Some("lc_run-1"), None),
            chunk(Some("msg_1"), Some(Usage::new(0, 3))),
            chunk(Some("msg_2"), Some(Usage::new(0, 4))),
            chunk(Some("lc_run-2"), None),
        ] {
            acc.push(c).unwrap();
        }
        let message = acc.finish();
        assert_eq!(message.id.as_deref(), Some("msg_1"));
        let usage = message.usage.unwrap();
        assert_eq!((usage.input_tokens, usage.output_tokens), (5, 7));
        // Without a provider id, the first `lc_run-` id wins over `lc_` ones.
        let mut acc = MessageAccumulator::default();
        for id in ["lc_a", "lc_run-1", "lc_run-2", "lc_b"] {
            acc.push(chunk(Some(id), None)).unwrap();
        }
        assert_eq!(acc.finish().id.as_deref(), Some("lc_run-1"));
    }

    #[test]
    fn text_and_reasoning_blocks_keep_ids_and_extras() {
        let meta = |v: serde_json::Value| v.as_object().cloned().unwrap();
        let block = |block: ContentBlock| AiMessageChunk {
            deltas: vec![ContentDelta::Block { index: 0, block }],
            ..Default::default()
        };
        let mut acc = MessageAccumulator::default();
        acc.push(block(ContentBlock::Text {
            text: "a".into(),
            annotations: Vec::new(),
            id: Some("t1".into()),
            index: None,
            extras: meta(json!({"k": "x"})),
        }))
        .unwrap();
        acc.push(text("b")).unwrap();
        acc.push(block(ContentBlock::Text {
            text: "c".into(),
            annotations: Vec::new(),
            id: Some("t1".into()),
            index: None,
            extras: meta(json!({"k": "y", "n": 1})),
        }))
        .unwrap();
        assert_eq!(
            acc.finish().content,
            [ContentBlock::Text {
                text: "abc".into(),
                annotations: Vec::new(),
                id: Some("t1".into()),
                index: None,
                extras: meta(json!({"k": "xy", "n": 1})),
            }]
        );
        let mut acc = MessageAccumulator::default();
        acc.push(block(ContentBlock::Reasoning(ReasoningContent {
            id: Some("r1".into()),
            index: None,
            reasoning: "x".into(),
            extras: Map::new(),
        })))
        .unwrap();
        acc.push(AiMessageChunk {
            deltas: vec![ContentDelta::Reasoning {
                index: 0,
                reasoning: "y".into(),
                extras: meta(json!({"signature": "s"})),
            }],
            ..Default::default()
        })
        .unwrap();
        assert_eq!(
            acc.finish().content,
            [ContentBlock::Reasoning(ReasoningContent {
                id: Some("r1".into()),
                index: None,
                reasoning: "xy".into(),
                extras: meta(json!({"signature": "s"})),
            })]
        );
    }

    #[test]
    fn enforces_the_size_limit() {
        let mut acc = MessageAccumulator::with_limits(3, 10);
        assert!(matches!(acc.push(text("four")), Err(Error::LimitExceeded(_))));
    }
}
