//! Responses. A stream is a series of the same objects, one per line.

use std::sync::atomic::{AtomicU64, Ordering};

use langchain_core::messages::{AiMessageChunk, ContentDelta};
use langchain_core::{AiMessage, ContentBlock, Error, Result, StopReason, ToolCall, Usage};
use langchain_http::{ChunkDecoder, stream_error};
use serde::Deserialize;
use serde_json::{Map, Value};

use crate::PROVIDER;

#[derive(Deserialize)]
pub(super) struct WireResponse {
    model: Option<String>,
    #[serde(default)]
    message: Reply,
    #[serde(default)]
    done: bool,
    done_reason: Option<String>,
    prompt_eval_count: Option<u64>,
    eval_count: Option<u64>,
    error: Option<String>,
    /// Timings and other fields LangChain puts in `response_metadata`.
    #[serde(flatten)]
    rest: Map<String, Value>,
}

#[derive(Default, Deserialize)]
struct Reply {
    #[serde(default)]
    content: String,
    /// Reasoning of thinking models (with `think`).
    #[serde(default)]
    thinking: String,
    tool_calls: Option<Vec<Call>>,
}

#[derive(Deserialize)]
struct Call {
    id: Option<String>,
    function: Function,
}

#[derive(Deserialize)]
struct Function {
    name: String,
    #[serde(default)]
    arguments: Value,
}

impl Call {
    fn into_block(self) -> ContentBlock {
        /// Not every server version sends identifiers, and results need one.
        static NEXT_ID: AtomicU64 = AtomicU64::new(0);
        let id = self
            .id
            .filter(|id| !id.is_empty())
            .unwrap_or_else(|| format!("ollama-call-{}", NEXT_ID.fetch_add(1, Ordering::Relaxed)));
        let Function { name, arguments } = self.function;
        match arguments {
            args @ Value::Object(_) => ContentBlock::ToolCall(ToolCall { id, name, args }),
            Value::Null => ContentBlock::tool_call_from_raw(id, name, String::new()),
            Value::String(raw) => ContentBlock::tool_call_from_raw(id, name, raw),
            other => ContentBlock::tool_call_from_raw(id, name, other.to_string()),
        }
    }
}

impl WireResponse {
    fn check(&mut self) -> Result<()> {
        match self.error.take() {
            Some(message) => Err(stream_error(PROVIDER, message, false)),
            None => Ok(()),
        }
    }

    fn stop_reason(&mut self) -> Option<StopReason> {
        self.done_reason.take().map(|reason| match reason.as_str() {
            "stop" => StopReason::EndTurn,
            "length" => StopReason::MaxTokens,
            _ => StopReason::Other(reason),
        })
    }

    fn usage(&self) -> Option<Usage> {
        self.done
            .then(|| Usage::new(self.prompt_eval_count.unwrap_or(0), self.eval_count.unwrap_or(0)))
    }

    /// LangChain's `response_metadata`: `model_provider`, and once the reply
    /// is done the final response without its message (timings, counts,
    /// `done_reason`) with `model_name`.
    fn metadata(&self, done_reason: Option<&str>) -> Map<String, Value> {
        let mut metadata = Map::new();
        metadata.insert("model_provider".into(), PROVIDER.into());
        if !self.done {
            return metadata;
        }
        metadata.extend(self.rest.clone());
        if let Some(model) = &self.model {
            metadata.insert("model".into(), model.clone().into());
            metadata.insert("model_name".into(), model.clone().into());
        }
        metadata.insert("done".into(), true.into());
        if let Some(reason) = done_reason {
            metadata.insert("done_reason".into(), reason.into());
        }
        for (key, count) in
            [("prompt_eval_count", self.prompt_eval_count), ("eval_count", self.eval_count)]
        {
            if let Some(count) = count {
                metadata.insert(key.into(), count.into());
            }
        }
        metadata
    }

    pub fn into_message(mut self) -> Result<AiMessage> {
        self.check()?;
        let metadata = self.metadata(self.done_reason.clone().as_deref());
        let (stop_reason, usage) = (self.stop_reason(), self.usage());
        let mut content = Vec::new();
        if !self.message.thinking.is_empty() {
            content.push(ContentBlock::reasoning(std::mem::take(&mut self.message.thinking)));
        }
        if !self.message.content.is_empty() {
            content.push(ContentBlock::text(self.message.content));
        }
        content.extend(self.message.tool_calls.into_iter().flatten().map(Call::into_block));
        Ok(AiMessage {
            content,
            model: self.model,
            stop_reason,
            usage,
            response_metadata: metadata,
            ..AiMessage::default()
        })
    }
}

/// Reasoning, when the model thinks, is block 0, text block 1, and tool
/// calls, which arrive whole, follow in order.
#[derive(Default)]
pub(super) struct Decoder {
    tool_calls: u32,
    done: bool,
}

const REASONING_INDEX: u32 = 0;
const TEXT_INDEX: u32 = 1;

impl ChunkDecoder for Decoder {
    type Event = bytes::Bytes;

    fn decode(&mut self, line: Self::Event) -> Result<Option<AiMessageChunk>> {
        if line.is_empty() {
            return Ok(None);
        }
        let mut wire: WireResponse = serde_json::from_slice(&line)
            .map_err(|e| Error::Parse(format!("unexpected ollama stream line: {e}")))?;
        wire.check()?;
        self.done = wire.done;
        let metadata = wire.metadata(wire.done_reason.clone().as_deref());
        let (stop_reason, usage) = (wire.stop_reason(), wire.usage());
        let mut deltas = Vec::new();
        if !wire.message.thinking.is_empty() {
            deltas.push(ContentDelta::Reasoning {
                index: REASONING_INDEX,
                reasoning: wire.message.thinking,
                extras: Map::new(),
            });
        }
        if !wire.message.content.is_empty() {
            deltas.push(ContentDelta::Text { index: TEXT_INDEX, text: wire.message.content });
        }
        for call in wire.message.tool_calls.into_iter().flatten() {
            self.tool_calls += 1;
            let index = TEXT_INDEX + self.tool_calls;
            deltas.push(ContentDelta::Block { index, block: call.into_block() });
        }
        Ok((!deltas.is_empty() || wire.done).then_some(AiMessageChunk {
            deltas,
            model: wire.model,
            stop_reason,
            usage,
            response_metadata: metadata,
            ..AiMessageChunk::default()
        }))
    }

    fn is_done(&self) -> bool {
        self.done
    }
}
