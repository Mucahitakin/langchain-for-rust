//! Responses. A stream is a series of the same objects, one per line.

use std::sync::atomic::{AtomicU64, Ordering};

use langchain_core::messages::{AiMessageChunk, ContentDelta};
use langchain_core::{AiMessage, ContentBlock, Error, Result, StopReason, ToolCall, Usage};
use langchain_http::{ChunkDecoder, stream_error};
use serde::Deserialize;
use serde_json::Value;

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
}

#[derive(Default, Deserialize)]
struct Reply {
    #[serde(default)]
    content: String,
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
        self.done.then(|| Usage {
            input_tokens: self.prompt_eval_count.unwrap_or(0),
            output_tokens: self.eval_count.unwrap_or(0),
            cached_input_tokens: 0,
        })
    }

    pub fn into_message(mut self) -> Result<AiMessage> {
        self.check()?;
        let (stop_reason, usage) = (self.stop_reason(), self.usage());
        let mut content = Vec::new();
        if !self.message.content.is_empty() {
            content.push(ContentBlock::text(self.message.content));
        }
        content.extend(self.message.tool_calls.into_iter().flatten().map(Call::into_block));
        Ok(AiMessage { content, id: None, model: self.model, stop_reason, usage, name: None })
    }
}

/// Text is block 0 and tool calls, which arrive whole, follow in order.
#[derive(Default)]
pub(super) struct Decoder {
    tool_calls: u32,
    done: bool,
}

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
        let (stop_reason, usage) = (wire.stop_reason(), wire.usage());
        let mut deltas = Vec::new();
        if !wire.message.content.is_empty() {
            deltas.push(ContentDelta::Text { index: 0, text: wire.message.content });
        }
        for call in wire.message.tool_calls.into_iter().flatten() {
            self.tool_calls += 1;
            deltas.push(ContentDelta::Block { index: self.tool_calls, block: call.into_block() });
        }
        Ok((!deltas.is_empty() || wire.done).then_some(AiMessageChunk {
            deltas,
            id: None,
            model: wire.model,
            stop_reason,
            usage,
            name: None,
        }))
    }

    fn is_done(&self) -> bool {
        self.done
    }
}
