//! Streamed responses.

use std::collections::HashMap;

use langchain_core::messages::{AiMessageChunk, ContentBlock, ContentDelta, ServerToolCallChunk};
use langchain_core::utils::python::truthy;
use langchain_core::{Error, Result};
use langchain_http::{ChunkDecoder, SseEvent, stream_error};
use serde::Deserialize;
use serde_json::{Map, Value};

use super::response::{
    WireUsage, block, citation, finish_reason_fields, first_server_tool_call_chunk,
    refusal_from_stop_details, stop_reason,
};
use crate::PROVIDER;

#[derive(Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
enum Event {
    MessageStart {
        message: Start,
    },
    ContentBlockStart {
        index: u32,
        content_block: Value,
    },
    ContentBlockDelta {
        index: u32,
        delta: Part,
    },
    ContentBlockStop {
        index: u32,
    },
    MessageDelta {
        delta: End,
        usage: Option<Box<WireUsage>>,
        context_management: Option<Value>,
    },
    MessageStop,
    Error {
        error: Failure,
    },
    #[serde(other)]
    Unknown,
}

#[derive(Deserialize)]
struct Start {
    id: Option<String>,
    model: Option<String>,
}

#[derive(Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
enum Part {
    TextDelta {
        text: String,
    },
    InputJsonDelta {
        partial_json: String,
    },
    ThinkingDelta {
        thinking: String,
    },
    SignatureDelta {
        signature: String,
    },
    CitationsDelta {
        citation: Value,
    },
    #[serde(other)]
    Unknown,
}

#[derive(Deserialize)]
struct End {
    stop_reason: Option<String>,
    stop_sequence: Option<String>,
    stop_details: Option<Value>,
    container: Option<Value>,
}

#[derive(Deserialize)]
struct Failure {
    r#type: Option<String>,
    message: Option<String>,
}

/// A block other than text, a tool call or thinking, such as a server tool
/// call, while its parts arrive; it is sent whole when it stops.
struct OpenBlock {
    data: Value,
    input: String,
}

pub(super) struct Decoder {
    open: HashMap<u32, OpenBlock>,
    /// One past the highest block index seen, where a refusal block goes.
    next_index: u32,
    held_bytes: usize,
    max_bytes: usize,
    done: bool,
}

impl Decoder {
    pub fn new(max_bytes: usize) -> Self {
        Self { open: HashMap::new(), next_index: 0, held_bytes: 0, max_bytes, done: false }
    }

    fn start_block(&mut self, index: u32, data: Value) -> Vec<ContentDelta> {
        let field = |name: &str| data.get(name).and_then(Value::as_str).map(str::to_owned);
        match data.get("type").and_then(Value::as_str) {
            Some("text") => {
                let mut deltas: Vec<ContentDelta> = field("text")
                    .map(|text| ContentDelta::Text { index, text })
                    .into_iter()
                    .collect();
                if let Some(Value::Array(citations)) = data.get("citations") {
                    deltas.extend(citations.iter().map(|c| ContentDelta::TextAnnotation {
                        index,
                        annotation: citation(c.clone()),
                    }));
                }
                deltas
            }
            Some("tool_use") => vec![ContentDelta::ToolCall {
                index,
                id: field("id"),
                name: field("name"),
                args: String::new(),
            }],
            Some("thinking") => {
                let mut extras = Map::new();
                if let Some(signature) = field("signature").filter(|s| !s.is_empty()) {
                    extras.insert("signature".into(), signature.into());
                }
                let reasoning = field("thinking").unwrap_or_default();
                vec![ContentDelta::Reasoning { index, reasoning, extras }]
            }
            kind => {
                // Python streams a server tool call as it comes: the call
                // without arguments first, then each piece of its input
                // (`server_tool_call_chunk`); the whole call is sent when
                // the block ends.
                let first = matches!(kind, Some("server_tool_use" | "mcp_tool_use"))
                    .then(|| data.as_object().and_then(|d| first_server_tool_call_chunk(d, index)))
                    .flatten();
                self.open.insert(index, OpenBlock { data, input: String::new() });
                first
                    .map(|chunk| ContentDelta::Block {
                        index,
                        block: ContentBlock::ServerToolCallChunk(chunk),
                    })
                    .into_iter()
                    .collect()
            }
        }
    }

    fn extend_block(&mut self, index: u32, delta: Part) -> Result<Option<ContentDelta>> {
        let Some(open) = self.open.get_mut(&index) else {
            return Ok(match delta {
                Part::TextDelta { text } => Some(ContentDelta::Text { index, text }),
                Part::InputJsonDelta { partial_json: args } => {
                    Some(ContentDelta::ToolCall { index, id: None, name: None, args })
                }
                Part::ThinkingDelta { thinking } => {
                    Some(ContentDelta::Reasoning { index, reasoning: thinking, extras: Map::new() })
                }
                Part::SignatureDelta { signature } => Some(ContentDelta::Reasoning {
                    index,
                    reasoning: String::new(),
                    extras: Map::from_iter([("signature".to_owned(), signature.into())]),
                }),
                Part::CitationsDelta { citation: raw } => {
                    Some(ContentDelta::TextAnnotation { index, annotation: citation(raw) })
                }
                Part::Unknown => None,
            });
        };
        let (key, part) = match delta {
            Part::ThinkingDelta { thinking } => ("thinking", thinking),
            Part::SignatureDelta { signature } => ("signature", signature),
            Part::TextDelta { text } => ("text", text),
            Part::InputJsonDelta { partial_json } => ("input", partial_json),
            Part::CitationsDelta { citation } => {
                if let Some(Value::Array(list)) = open
                    .data
                    .as_object_mut()
                    .map(|o| o.entry("citations").or_insert_with(|| Value::Array(Vec::new())))
                {
                    list.push(citation);
                }
                return Ok(None);
            }
            Part::Unknown => return Ok(None),
        };
        self.held_bytes = self.held_bytes.saturating_add(part.len());
        if self.held_bytes > self.max_bytes {
            return Err(Error::LimitExceeded("streamed reply is too large".into()));
        }
        if key == "input" {
            open.input.push_str(&part);
            let kind = open.data.get("type").and_then(Value::as_str);
            if matches!(kind, Some("server_tool_use" | "mcp_tool_use")) {
                let chunk = ServerToolCallChunk {
                    index: Some(index.into()),
                    args: Some(part),
                    ..ServerToolCallChunk::default()
                };
                let block = ContentBlock::ServerToolCallChunk(chunk);
                return Ok(Some(ContentDelta::Block { index, block }));
            }
        } else if let Some(object) = open.data.as_object_mut() {
            match object.get_mut(key) {
                Some(Value::String(text)) => text.push_str(&part),
                _ => {
                    object.insert(key.into(), part.into());
                }
            }
        }
        Ok(None)
    }

    fn stop_block(&mut self, index: u32) -> Option<ContentDelta> {
        let OpenBlock { mut data, input } = self.open.remove(&index)?;
        // The input arrives as `partial_json`, kept as LangChain merges it;
        // translating the block reads it when it is a JSON object and ignores
        // it otherwise, so a broken input does not fail the stream.
        if let Some(object) = data.as_object_mut().filter(|_| !input.is_empty()) {
            object.insert("partial_json".into(), input.into());
        }
        Some(ContentDelta::Block { index, block: block(data) })
    }
}

impl ChunkDecoder for Decoder {
    type Event = SseEvent;

    fn decode(&mut self, event: SseEvent) -> Result<Option<AiMessageChunk>> {
        let event: Event = serde_json::from_str(&event.data)
            .map_err(|e| Error::Parse(format!("unexpected anthropic stream event: {e}")))?;
        let delta = match event {
            Event::MessageStart { message } => {
                let mut metadata = Map::new();
                metadata.insert("model_provider".into(), PROVIDER.into());
                if let Some(model) = &message.model {
                    metadata.insert("model_name".into(), model.clone().into());
                }
                return Ok(Some(AiMessageChunk {
                    id: message.id,
                    model: message.model,
                    response_metadata: metadata,
                    ..Default::default()
                }));
            }
            Event::MessageDelta { delta, usage, context_management } => {
                // LangChain reports the usage of each `message_delta` as it
                // is, and none at `message_start`: chunk usage is summed.
                let mut metadata = Map::new();
                metadata.insert("stop_reason".into(), delta.stop_reason.clone().into());
                metadata.insert("stop_sequence".into(), delta.stop_sequence.into());
                finish_reason_fields(delta.stop_reason.as_deref(), &mut metadata);
                let stop_details = delta.stop_details.filter(truthy);
                if let Some(details) = &stop_details {
                    metadata.insert("stop_details".into(), details.clone());
                }
                if let Some(edits) = context_management.filter(truthy) {
                    metadata.insert("context_management".into(), edits);
                }
                if let Some(container) = delta.container.filter(truthy) {
                    metadata.insert("container".into(), container);
                }
                // LangChain's v1 translation of this chunk adds the refusal.
                let deltas = if delta.stop_reason.as_deref() == Some("refusal") {
                    let block = refusal_from_stop_details(stop_details.as_ref());
                    vec![ContentDelta::Block { index: self.next_index, block }]
                } else {
                    Vec::new()
                };
                return Ok(Some(AiMessageChunk {
                    deltas,
                    stop_reason: delta.stop_reason.map(stop_reason),
                    usage: usage.map(|usage| usage.total()),
                    response_metadata: metadata,
                    ..Default::default()
                }));
            }
            Event::ContentBlockStart { index, content_block } => {
                self.next_index = self.next_index.max(index.saturating_add(1));
                let deltas = self.start_block(index, content_block);
                return Ok(
                    (!deltas.is_empty()).then(|| AiMessageChunk { deltas, ..Default::default() })
                );
            }
            Event::ContentBlockDelta { index, delta } => self.extend_block(index, delta)?,
            Event::ContentBlockStop { index } => self.stop_block(index),
            Event::MessageStop => {
                self.done = true;
                None
            }
            Event::Error { error } => {
                let kind = error.r#type.unwrap_or_default();
                let retryable =
                    matches!(kind.as_str(), "overloaded_error" | "api_error" | "rate_limit_error");
                let message = format!("{kind}: {}", error.message.unwrap_or_default());
                return Err(stream_error(PROVIDER, message, retryable));
            }
            Event::Unknown => None,
        };
        Ok(delta.map(|delta| AiMessageChunk { deltas: vec![delta], ..Default::default() }))
    }

    fn is_done(&self) -> bool {
        self.done
    }
}
