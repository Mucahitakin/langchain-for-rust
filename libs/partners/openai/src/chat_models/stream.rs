//! Streamed responses.

use langchain_core::messages::{AiMessageChunk, ContentDelta};
use langchain_core::{Error, Result, StopReason, Usage};
use langchain_http::{ChunkDecoder, SseEvent, stream_error};
use serde::Deserialize;
use serde_json::{Map, Value};

use super::response::{reasoning, stop_reason, usage_from};
use super::typed_content::{Indexer, WireText};
use crate::Compatibility;
use crate::compat::{chat_finish_reason_fields, kept_fields, response_fields_block};

#[derive(Deserialize)]
struct WireChunk {
    id: Option<String>,
    model: Option<String>,
    #[serde(default)]
    choices: Vec<Choice>,
    usage: Option<Value>,
    /// Groq reports streamed usage here.
    x_groq: Option<GroqExtra>,
    error: Option<Value>,
    system_fingerprint: Option<String>,
    service_tier: Option<String>,
    /// Other top-level fields, some of which [`Compatibility::response_fields`] keeps.
    #[serde(flatten)]
    rest: Map<String, Value>,
}

#[derive(Deserialize)]
struct GroqExtra {
    usage: Option<Value>,
}

#[derive(Deserialize)]
struct Choice {
    #[serde(default)]
    delta: Delta,
    finish_reason: Option<String>,
    logprobs: Option<Value>,
}

#[derive(Default, Deserialize)]
struct Delta {
    content: Option<WireText>,
    refusal: Option<String>,
    tool_calls: Option<super::response::Raw<Vec<CallDelta>>>,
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
    reasoning_bytes: usize,
    max_reasoning_bytes: usize,
    /// Latest value of each kept response field.
    fields: Map<String, Value>,
    fields_sent: bool,
    done: bool,
    finished: bool,
    refused: bool,
    /// Whether a tool call delta arrived, for `normalized_finish_reason`
    /// (LangChain's `_StreamFinishTracker`).
    saw_tool_call: bool,
    /// The last usage the server reported, for
    /// [`Compatibility::cumulative_stream_usage`].
    reported_usage: Option<Usage>,
    /// Block positions of content lists, for
    /// [`Compatibility::typed_content_lists`].
    indexer: Indexer,
}

/// Where tool calls start when content lists number the blocks before them.
const TYPED_TOOL_CALLS: u32 = 1 << 16;

impl Decoder {
    pub fn new(compat: Compatibility, max_reasoning_bytes: usize) -> Self {
        Self {
            compat,
            offset: u32::from(compat.reasoning_field.is_some()),
            reasoning_bytes: 0,
            max_reasoning_bytes,
            fields: Map::new(),
            fields_sent: false,
            done: false,
            finished: false,
            refused: false,
            saw_tool_call: false,
            reported_usage: None,
            indexer: Indexer::default(),
        }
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
        let usage = usage.as_ref().and_then(|raw| usage_from(raw, wire.service_tier.as_deref()));
        let cumulative = self.compat.cumulative_stream_usage;
        let usage = usage.map(|total| {
            if !cumulative {
                return total;
            }
            let increment = match &self.reported_usage {
                Some(previous) => subtract_usage(&total, previous),
                None => total.clone(),
            };
            self.reported_usage = Some(total);
            increment
        });
        let mut chunk =
            AiMessageChunk { id: wire.id, model: wire.model.clone(), usage, ..Default::default() };
        // LangChain's `_convert_chunk_to_generation_chunk`.
        chunk.response_metadata.insert("model_provider".into(), provider.into());
        if let Some(choice) = wire.choices.into_iter().next() {
            let Delta { content, refusal, tool_calls, rest } = choice.delta;
            if let Some(text) = reasoning(&rest, &self.compat) {
                self.reasoning_bytes = self.reasoning_bytes.saturating_add(text.len());
                if self.reasoning_bytes > self.max_reasoning_bytes {
                    return Err(Error::LimitExceeded(format!(
                        "streamed reasoning is larger than {} bytes",
                        self.max_reasoning_bytes
                    )));
                }
                chunk.deltas.push(ContentDelta::Reasoning {
                    index: 0,
                    reasoning: text.to_owned(),
                    extras: Map::new(),
                });
            }
            for field in self.compat.reasoning_kwargs {
                if let Some(text) = rest.get(*field).filter(|v| super::response::is_text(v)) {
                    chunk.additional_kwargs.insert((*field).into(), text.clone());
                }
            }
            // Refusal deltas are not kept on the chunk, as in LangChain; they
            // only make the finish reason a refusal.
            if refusal.as_ref().is_some_and(|t| !t.is_empty()) {
                self.refused = true;
            }
            // `_convert_delta_to_message_chunk` reads the text alone: neither
            // the refusal nor `annotations` become content.
            match content {
                Some(content) if self.compat.typed_content_lists => {
                    chunk.deltas.extend(self.indexer.deltas(content));
                }
                Some(WireText::Text(text)) if !text.is_empty() => {
                    chunk.deltas.push(ContentDelta::Text { index: self.offset, text });
                }
                Some(WireText::Chunks(_)) => {
                    return Err(Error::Parse(format!(
                        "unexpected {provider} stream event: the content is a list"
                    )));
                }
                _ => {}
            }
            if let Some(logprobs) = choice.logprobs.filter(|l| !l.is_null()) {
                chunk.response_metadata.insert("logprobs".into(), logprobs);
            }
            // Servers that send each call whole in one delta may leave out the index.
            let tool_calls = match tool_calls {
                Some(super::response::Raw { raw, parsed }) => {
                    // Merged by `index` as chunks are added.
                    if self.compat.raw_tool_calls && !parsed.is_empty() {
                        chunk.additional_kwargs.insert("tool_calls".into(), raw);
                    }
                    parsed
                }
                None => Vec::new(),
            };
            self.saw_tool_call |= !tool_calls.is_empty();
            for (position, call) in tool_calls.into_iter().enumerate() {
                let index = call.index.unwrap_or(u32::try_from(position).unwrap_or(u32::MAX));
                let (name, args) = call.function.map_or((None, None), |f| (f.name, f.arguments));
                chunk.deltas.push(ContentDelta::ToolCall {
                    index: index.saturating_add(1).saturating_add(self.offset).saturating_add(
                        if self.compat.typed_content_lists { TYPED_TOOL_CALLS } else { 0 },
                    ),
                    id: call.id,
                    name,
                    args: args.unwrap_or_default(),
                });
            }
            let finish_reason = choice.finish_reason.clone();
            if let Some(reason) = choice.finish_reason {
                self.finished = true;
                let refused = self.refused.then_some(StopReason::Refusal);
                let reason = match refused {
                    Some(refused) => refused,
                    None => stop_reason(reason),
                };
                chunk.stop_reason = Some(reason);
                let metadata = &mut chunk.response_metadata;
                if let Some(finish) = &finish_reason {
                    metadata.insert("finish_reason".into(), finish.clone().into());
                }
                if let Some(normalized) = chat_finish_reason_fields(
                    finish_reason.as_deref(),
                    self.saw_tool_call,
                    self.refused,
                ) {
                    metadata.insert("normalized_finish_reason".into(), normalized.into());
                }
                if let Some(model) = wire.model.filter(|m| !m.is_empty()) {
                    metadata.insert("model_name".into(), model.into());
                }
                if let Some(fingerprint) = wire.system_fingerprint.filter(|f| !f.is_empty()) {
                    metadata.insert("system_fingerprint".into(), fingerprint.into());
                }
                if let Some(tier) = wire.service_tier.filter(|t| !t.is_empty()) {
                    metadata.insert("service_tier".into(), tier.into());
                }
                // Fields that only come later are sent with `[DONE]`.
                self.flush_fields(&mut chunk);
            }
        }
        let useful = !chunk.deltas.is_empty()
            || chunk.stop_reason.is_some()
            || chunk.usage.is_some()
            || !chunk.additional_kwargs.is_empty();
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

/// LangChain's `subtract_usage(left, right)`: every count of `left` less
/// that of `right`, floored at zero; a detail either side reports is kept.
fn subtract_usage(left: &Usage, right: &Usage) -> Usage {
    fn sub(left: Option<u64>, right: Option<u64>) -> Option<u64> {
        (left.is_some() || right.is_some())
            .then(|| left.unwrap_or(0).saturating_sub(right.unwrap_or(0)))
    }
    fn sub_map(
        left: &std::collections::BTreeMap<String, u64>,
        right: &std::collections::BTreeMap<String, u64>,
    ) -> std::collections::BTreeMap<String, u64> {
        left.keys()
            .chain(right.keys())
            .map(|key| {
                let value = left
                    .get(key)
                    .copied()
                    .unwrap_or(0)
                    .saturating_sub(right.get(key).copied().unwrap_or(0));
                (key.clone(), value)
            })
            .collect()
    }
    let mut out = Usage {
        input_tokens: left.input_tokens.saturating_sub(right.input_tokens),
        output_tokens: left.output_tokens.saturating_sub(right.output_tokens),
        total_tokens: left.total_tokens.saturating_sub(right.total_tokens),
        ..Usage::default()
    };
    let (li, ri) = (&left.input_token_details, &right.input_token_details);
    out.input_token_details.audio = sub(li.audio, ri.audio);
    out.input_token_details.cache_creation = sub(li.cache_creation, ri.cache_creation);
    out.input_token_details.cache_read = sub(li.cache_read, ri.cache_read);
    out.input_token_details.other = sub_map(&li.other, &ri.other);
    let (lo, ro) = (&left.output_token_details, &right.output_token_details);
    out.output_token_details.audio = sub(lo.audio, ro.audio);
    out.output_token_details.reasoning = sub(lo.reasoning, ro.reasoning);
    out.output_token_details.other = sub_map(&lo.other, &ro.other);
    out
}
