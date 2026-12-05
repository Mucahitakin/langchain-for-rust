//! Streamed responses.

use langchain_core::messages::{AiMessageChunk, ContentDelta};
use langchain_core::{Error, Result, StopReason};
use langchain_http::{ChunkDecoder, SseEvent, stream_error};
use serde::Deserialize;
use serde_json::{Map, Value};

use super::response::{WireUsage, reasoning, stop_reason};
use crate::Compatibility;
use crate::compat::{kept_fields, reasoning_block, response_fields_block};

#[derive(Deserialize)]
struct WireChunk {
    id: Option<String>,
    model: Option<String>,
    #[serde(default)]
    choices: Vec<Choice>,
    usage: Option<WireUsage>,
    /// Groq reports streamed usage here.
    x_groq: Option<GroqExtra>,
    error: Option<Value>,
    /// Other top-level fields, some of which [`Compatibility::response_fields`] keeps.
    #[serde(flatten)]
    rest: Map<String, Value>,
}

#[derive(Deserialize)]
struct GroqExtra {
    usage: Option<WireUsage>,
}

#[derive(Deserialize)]
struct Choice {
    #[serde(default)]
    delta: Delta,
    finish_reason: Option<String>,
}

#[derive(Default, Deserialize)]
struct Delta {
    content: Option<String>,
    refusal: Option<String>,
    tool_calls: Option<Vec<CallDelta>>,
    /// Other fields, such as the reasoning of some servers.
    #[serde(flatten)]
    rest: Map<String, Value>,
}

#[derive(Deserialize)]
struct CallDelta {
    index: Option<u32>,
    id: Option<String>,
    function: Option<FunctionDelta>,
}

#[derive(Deserialize)]
struct FunctionDelta {
    name: Option<String>,
    arguments: Option<String>,
}

/// Text is block 0 and tool call `n` is block `n + 1`. When the server sends
/// reasoning, the reasoning is block 0 and the others move up by one. Kept
/// response fields are the last block, at `u32::MAX`.
pub(super) struct Decoder {
    compat: Compatibility,
    /// Index of the text block.
    offset: u32,
    reasoning: String,
    max_reasoning_bytes: usize,
    reasoning_sent: bool,
    /// Latest value of each kept response field.
    fields: Map<String, Value>,
    fields_sent: bool,
    done: bool,
    finished: bool,
    refused: bool,
}

impl Decoder {
    pub fn new(compat: Compatibility, max_reasoning_bytes: usize) -> Self {
        Self {
            compat,
            offset: u32::from(compat.reasoning_field.is_some()),
            reasoning: String::new(),
            max_reasoning_bytes,
            reasoning_sent: false,
            fields: Map::new(),
            fields_sent: false,
            done: false,
            finished: false,
            refused: false,
        }
    }

    /// Adds the collected reasoning to `chunk` as one complete block.
    fn flush_reasoning(&mut self, chunk: &mut AiMessageChunk) {
        if self.reasoning.is_empty() || self.reasoning_sent {
            return;
        }
        self.reasoning_sent = true;
        let text = std::mem::take(&mut self.reasoning);
        chunk.deltas.insert(
            0,
            ContentDelta::Block { index: 0, block: reasoning_block(self.compat.provider, text) },
        );
    }

    /// Adds the kept response fields to `chunk` as one complete block.
    fn flush_fields(&mut self, chunk: &mut AiMessageChunk) {
        if self.fields.is_empty() || self.fields_sent {
            return;
        }
        self.fields_sent = true;
        let fields = std::mem::take(&mut self.fields);
        chunk.deltas.push(ContentDelta::Block {
            index: u32::MAX,
            block: response_fields_block(self.compat.provider, fields),
        });
    }
}

impl ChunkDecoder for Decoder {
    type Event = SseEvent;

    fn decode(&mut self, event: SseEvent) -> Result<Option<AiMessageChunk>> {
        let provider = self.compat.provider;
        if event.data == "[DONE]" {
            self.done = true;
            let mut chunk = AiMessageChunk::default();
            self.flush_reasoning(&mut chunk);
            self.flush_fields(&mut chunk);
            return Ok((!chunk.deltas.is_empty()).then_some(chunk));
        }
        let mut wire: WireChunk = serde_json::from_str(&event.data)
            .map_err(|e| Error::Parse(format!("unexpected {provider} stream event: {e}")))?;
        if let Some(error) = wire.error {
            let text = error.get("message").and_then(Value::as_str).map(str::to_owned);
            return Err(stream_error(provider, text.unwrap_or_else(|| error.to_string()), true));
        }

        if !self.fields_sent {
            self.fields.extend(kept_fields(&mut wire.rest, &self.compat));
        }
        let usage = wire.usage.or_else(|| wire.x_groq.and_then(|x| x.usage));
        let mut chunk = AiMessageChunk {
            id: wire.id,
            model: wire.model,
            usage: usage.map(Into::into),
            ..Default::default()
        };
        if let Some(choice) = wire.choices.into_iter().next() {
            let Delta { content, refusal, tool_calls, rest } = choice.delta;
            if let Some(text) = reasoning(&rest, &self.compat).filter(|_| !self.reasoning_sent) {
                if self.reasoning.len().saturating_add(text.len()) > self.max_reasoning_bytes {
                    return Err(Error::LimitExceeded(format!(
                        "streamed reasoning is larger than {} bytes",
                        self.max_reasoning_bytes
                    )));
                }
                self.reasoning.push_str(text);
            }
            self.refused |= refusal.as_ref().is_some_and(|t| !t.is_empty());
            for text in [content, refusal].into_iter().flatten().filter(|t| !t.is_empty()) {
                chunk.deltas.push(ContentDelta::Text { index: self.offset, text });
            }
            // Servers that send each call whole in one delta may leave out the index.
            for (position, call) in tool_calls.unwrap_or_default().into_iter().enumerate() {
                let index = call.index.unwrap_or(u32::try_from(position).unwrap_or(u32::MAX));
                let (name, args) = call.function.map_or((None, None), |f| (f.name, f.arguments));
                chunk.deltas.push(ContentDelta::ToolCall {
                    index: index.saturating_add(1).saturating_add(self.offset),
                    id: call.id,
                    name,
                    args: args.unwrap_or_default(),
                });
            }
            if let Some(reason) = choice.finish_reason {
                self.finished = true;
                let refused = self.refused.then_some(StopReason::Refusal);
                let reason = match refused {
                    Some(refused) => refused,
                    None => stop_reason(provider, reason)?,
                };
                chunk.stop_reason = Some(reason);
                self.flush_reasoning(&mut chunk);
                // Fields that only come later are sent with `[DONE]`.
                self.flush_fields(&mut chunk);
            }
        }
        let useful =
            !chunk.deltas.is_empty() || chunk.stop_reason.is_some() || chunk.usage.is_some();
        Ok(useful.then_some(chunk))
    }

    fn is_done(&self) -> bool {
        self.done
    }

    /// Some compatible servers close the connection without `[DONE]`.
    fn may_end(&self) -> bool {
        self.finished
    }
}
