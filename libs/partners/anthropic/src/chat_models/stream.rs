//! Streamed responses.

use std::collections::HashMap;

use langchain_core::messages::{AiMessageChunk, ContentDelta};
use langchain_core::{ContentBlock, Error, Result};
use langchain_http::{ChunkDecoder, SseEvent, stream_error};
use serde::Deserialize;
use serde_json::Value;

use super::response::{WireUsage, stop_reason};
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
        usage: Option<WireUsage>,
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
    usage: Option<WireUsage>,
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
    #[serde(other)]
    Unknown,
}

#[derive(Deserialize)]
struct End {
    stop_reason: Option<String>,
}

#[derive(Deserialize)]
struct Failure {
    r#type: Option<String>,
    message: Option<String>,
}

/// A block kept verbatim, such as thinking, while its parts arrive.
struct OpenBlock {
    data: Value,
    input: String,
}

pub(super) struct Decoder {
    open: HashMap<u32, OpenBlock>,
    usage: WireUsage,
    held_bytes: usize,
    max_bytes: usize,
    done: bool,
}

impl Decoder {
    pub fn new(max_bytes: usize) -> Self {
        Self {
            open: HashMap::new(),
            usage: WireUsage::default(),
            held_bytes: 0,
            max_bytes,
            done: false,
        }
    }

    fn start_block(&mut self, index: u32, data: Value) -> Option<ContentDelta> {
        let field = |name: &str| data.get(name).and_then(Value::as_str).map(str::to_owned);
        match data.get("type").and_then(Value::as_str) {
            Some("text") => Some(ContentDelta::Text { index, text: field("text")? }),
            Some("tool_use") => Some(ContentDelta::ToolCall {
                index,
                id: field("id"),
                name: field("name"),
                args: String::new(),
            }),
            _ => {
                self.open.insert(index, OpenBlock { data, input: String::new() });
                None
            }
        }
    }

    fn extend_block(&mut self, index: u32, delta: Part) -> Result<Option<ContentDelta>> {
        let Some(block) = self.open.get_mut(&index) else {
            return Ok(match delta {
                Part::TextDelta { text } => Some(ContentDelta::Text { index, text }),
                Part::InputJsonDelta { partial_json: args } => {
                    Some(ContentDelta::ToolCall { index, id: None, name: None, args })
                }
                _ => None,
            });
        };
        let (key, part) = match delta {
            Part::ThinkingDelta { thinking } => ("thinking", thinking),
            Part::SignatureDelta { signature } => ("signature", signature),
            Part::TextDelta { text } => ("text", text),
            Part::InputJsonDelta { partial_json } => ("input", partial_json),
            Part::Unknown => return Ok(None),
        };
        self.held_bytes = self.held_bytes.saturating_add(part.len());
        if self.held_bytes > self.max_bytes {
            return Err(Error::LimitExceeded("streamed reply is too large".into()));
        }
        if key == "input" {
            block.input.push_str(&part);
        } else if let Some(object) = block.data.as_object_mut() {
            match object.get_mut(key) {
                Some(Value::String(text)) => text.push_str(&part),
                _ => {
                    object.insert(key.into(), part.into());
                }
            }
        }
        Ok(None)
    }

    fn stop_block(&mut self, index: u32) -> Result<Option<ContentDelta>> {
        let Some(OpenBlock { mut data, input }) = self.open.remove(&index) else {
            return Ok(None);
        };
        if let Some(object) = data.as_object_mut().filter(|_| !input.is_empty()) {
            let input = serde_json::from_str(&input)
                .map_err(|e| Error::Parse(format!("invalid server tool input: {e}")))?;
            object.insert("input".into(), input);
        }
        let block = ContentBlock::Provider { provider: PROVIDER.into(), data };
        Ok(Some(ContentDelta::Block { index, block }))
    }
}

impl ChunkDecoder for Decoder {
    type Event = SseEvent;

    fn decode(&mut self, event: SseEvent) -> Result<Option<AiMessageChunk>> {
        let event: Event = serde_json::from_str(&event.data)
            .map_err(|e| Error::Parse(format!("unexpected anthropic stream event: {e}")))?;
        let delta = match event {
            Event::MessageStart { message } => {
                self.usage.update(message.usage.unwrap_or_default());
                return Ok(Some(AiMessageChunk {
                    id: message.id,
                    model: message.model,
                    ..Default::default()
                }));
            }
            Event::MessageDelta { delta, usage } => {
                self.usage.update(usage.unwrap_or_default());
                return Ok(Some(AiMessageChunk {
                    stop_reason: delta.stop_reason.map(stop_reason),
                    usage: Some(self.usage.total()),
                    ..Default::default()
                }));
            }
            Event::ContentBlockStart { index, content_block } => {
                self.start_block(index, content_block)
            }
            Event::ContentBlockDelta { index, delta } => self.extend_block(index, delta)?,
            Event::ContentBlockStop { index } => self.stop_block(index)?,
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
