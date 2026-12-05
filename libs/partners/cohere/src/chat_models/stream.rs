//! Streamed responses.
//!
//! The API numbers text blocks and tool calls separately, both from 0, so
//! each gets its own position in the message here. Thinking and the tool plan
//! are gathered and sent as one provider block each when they end; citations
//! are gathered into one block sent at the end of the message.

use std::collections::HashMap;

use langchain_core::messages::{AiMessageChunk, ContentDelta};
use langchain_core::{Error, Result};
use langchain_http::{ChunkDecoder, SseEvent};
use serde::Deserialize;
use serde_json::{Value, json};

use super::response::{WireUsage, citations_block, provider, stop_reason, tool_plan_block};

#[derive(Deserialize)]
struct Event {
    r#type: String,
    index: Option<u32>,
    id: Option<String>,
    delta: Option<Delta>,
}

#[derive(Default, Deserialize)]
struct Delta {
    message: Option<DeltaMessage>,
    finish_reason: Option<String>,
    usage: Option<WireUsage>,
}

#[derive(Default, Deserialize)]
struct DeltaMessage {
    content: Option<DeltaContent>,
    tool_plan: Option<String>,
    /// One call, though the schema allows a list.
    tool_calls: Option<Value>,
    citations: Option<Value>,
}

#[derive(Deserialize)]
struct DeltaContent {
    r#type: Option<String>,
    text: Option<String>,
    thinking: Option<String>,
}

enum Open {
    Text(u32),
    Thinking(u32, String),
}

pub(super) struct Decoder {
    model: String,
    next_index: u32,
    content: HashMap<u32, Open>,
    tool_calls: HashMap<u32, u32>,
    tool_plan: Option<(u32, String)>,
    citations: Vec<Value>,
    held_bytes: usize,
    max_bytes: usize,
    done: bool,
}

impl Decoder {
    pub fn new(model: String, max_bytes: usize) -> Self {
        Self {
            model,
            next_index: 0,
            content: HashMap::new(),
            tool_calls: HashMap::new(),
            tool_plan: None,
            citations: Vec::new(),
            held_bytes: 0,
            max_bytes,
            done: false,
        }
    }

    fn allocate(&mut self) -> u32 {
        let index = self.next_index;
        self.next_index += 1;
        index
    }

    /// Counts bytes held back until a block ends.
    fn hold(&mut self, bytes: usize) -> Result<()> {
        self.held_bytes = self.held_bytes.saturating_add(bytes);
        if self.held_bytes > self.max_bytes {
            return Err(Error::LimitExceeded("streamed reply is too large".into()));
        }
        Ok(())
    }

    fn flush_tool_plan(&mut self) -> Option<ContentDelta> {
        let (index, plan) = self.tool_plan.take()?;
        Some(ContentDelta::Block { index, block: tool_plan_block(plan) })
    }

    fn content_part(&mut self, index: u32, part: DeltaContent) -> Result<Option<ContentDelta>> {
        if !self.content.contains_key(&index) {
            let out = self.allocate();
            let open = match part.r#type.as_deref() {
                Some("thinking") => Open::Thinking(out, String::new()),
                _ => Open::Text(out),
            };
            self.content.insert(index, open);
        }
        let Some(open) = self.content.get_mut(&index) else { return Ok(None) };
        match open {
            Open::Text(out) => {
                let out = *out;
                Ok(part
                    .text
                    .filter(|t| !t.is_empty())
                    .map(|text| ContentDelta::Text { index: out, text }))
            }
            Open::Thinking(_, buffer) => {
                let thinking = part.thinking.unwrap_or_default();
                buffer.push_str(&thinking);
                self.hold(thinking.len())?;
                Ok(None)
            }
        }
    }

    fn end_content(&mut self, index: u32) -> Option<ContentDelta> {
        match self.content.remove(&index)? {
            Open::Thinking(out, thinking) => Some(ContentDelta::Block {
                index: out,
                block: provider(json!({"type": "thinking", "thinking": thinking})),
            }),
            Open::Text(_) => None,
        }
    }

    fn tool_call(&mut self, index: u32, call: Value, starts: bool) -> Vec<ContentDelta> {
        let call = match call {
            Value::Array(mut calls) if !calls.is_empty() => calls.swap_remove(0),
            other => other,
        };
        let text = |value: Option<&Value>| value.and_then(Value::as_str).map(str::to_owned);
        let function = call.get("function");
        let args = text(function.and_then(|f| f.get("arguments"))).unwrap_or_default();
        let mut deltas = Vec::new();
        let out = match self.tool_calls.get(&index) {
            Some(out) => *out,
            None => {
                deltas.extend(self.flush_tool_plan());
                let out = self.allocate();
                self.tool_calls.insert(index, out);
                out
            }
        };
        let (id, name) = if starts {
            (text(call.get("id")), text(function.and_then(|f| f.get("name"))))
        } else {
            (None, None)
        };
        deltas.push(ContentDelta::ToolCall { index: out, id, name, args });
        deltas
    }

    fn citation(&mut self, citations: Value) -> Result<()> {
        self.hold(citations.to_string().len())?;
        match citations {
            Value::Array(items) => self.citations.extend(items),
            Value::Null => {}
            item => self.citations.push(item),
        }
        Ok(())
    }
}

impl ChunkDecoder for Decoder {
    type Event = SseEvent;

    fn decode(&mut self, event: SseEvent) -> Result<Option<AiMessageChunk>> {
        let event: Event = serde_json::from_str(&event.data)
            .map_err(|e| Error::Parse(format!("unexpected cohere stream event: {e}")))?;
        let index = event.index.unwrap_or(0);
        let mut delta = event.delta.unwrap_or_default();
        let message = delta.message.take().unwrap_or_default();
        let deltas: Vec<ContentDelta> = match event.r#type.as_str() {
            "message-start" => {
                return Ok(Some(AiMessageChunk {
                    id: event.id,
                    model: Some(self.model.clone()),
                    ..Default::default()
                }));
            }
            "content-start" | "content-delta" => match message.content {
                Some(part) => self.content_part(index, part)?.into_iter().collect(),
                None => Vec::new(),
            },
            "content-end" => self.end_content(index).into_iter().collect(),
            "tool-plan-delta" => {
                let part = message.tool_plan.unwrap_or_default();
                self.hold(part.len())?;
                if self.tool_plan.is_none() {
                    let out = self.allocate();
                    self.tool_plan = Some((out, String::new()));
                }
                if let Some((_, plan)) = &mut self.tool_plan {
                    plan.push_str(&part);
                }
                Vec::new()
            }
            kind @ ("tool-call-start" | "tool-call-delta") => match message.tool_calls {
                Some(call) => self.tool_call(index, call, kind == "tool-call-start"),
                None => Vec::new(),
            },
            "citation-start" => {
                self.citation(message.citations.unwrap_or_default())?;
                Vec::new()
            }
            "message-end" => {
                self.done = true;
                let mut deltas: Vec<_> = self.flush_tool_plan().into_iter().collect();
                if !self.citations.is_empty() {
                    let index = self.allocate();
                    let block = citations_block(std::mem::take(&mut self.citations));
                    deltas.push(ContentDelta::Block { index, block });
                }
                return Ok(Some(AiMessageChunk {
                    deltas,
                    stop_reason: delta.finish_reason.map(stop_reason),
                    usage: delta.usage.map(|u| u.total()),
                    ..Default::default()
                }));
            }
            _ => Vec::new(),
        };
        Ok((!deltas.is_empty()).then(|| AiMessageChunk { deltas, ..Default::default() }))
    }

    fn is_done(&self) -> bool {
        self.done
    }
}
