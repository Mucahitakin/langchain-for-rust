//! Streamed responses: each event is a fragment of a complete response.

use langchain_core::messages::{AiMessageChunk, Annotation, ContentBlock, ContentDelta};
use langchain_core::{Error, Result, StopReason, Usage};
use langchain_http::{ChunkDecoder, SseEvent, stream_error};
use serde_json::{Map, Value};

use super::response::{
    Meaning, PromptFeedback, WireResponse, candidate_metadata, grounding_citations,
    grounding_metadata, prompt_feedback_metadata, provider_block, read_part, stop_reason, usage_of,
};

/// Decodes the server-sent events of `streamGenerateContent?alt=sse` into
/// chunks; run it with [`chunk_stream`](langchain_http::chunk_stream) over
/// [`decode_sse`](langchain_http::decode_sse).
pub struct Decoder {
    /// Name of the provider, in errors and the provider block.
    provider: &'static str,
    /// Parts to send back, emitted as one provider block at the end.
    raw: Vec<Value>,
    calls: usize,
    next_index: u32,
    /// Block that text goes into until a thought or a call interrupts it.
    text_index: Option<u32>,
    /// Block that thoughts go into until text or a call follows.
    reasoning_index: Option<u32>,
    held_bytes: usize,
    max_bytes: usize,
    finished: bool,
    /// The sum of the usage sent so far: Gemini reports cumulative counts
    /// with every fragment, and chunks carry increments.
    sent_usage: Option<Usage>,
    /// The first text block, which grounding citations annotate.
    first_text_index: Option<u32>,
    /// Citations that arrived before any text.
    pending_citations: Vec<Annotation>,
    /// Whether to add `ChatVertexAI`'s log probability metadata.
    vertex: bool,
    /// How many alternatives each `logprobs_result` entry lists.
    logprobs_top: Option<u64>,
    /// The last audio part of the fragment being read: LangChain keeps it in
    /// the chunk's `additional_kwargs["audio"]`, so it follows the chunk's
    /// other blocks.
    chunk_audio: Option<ContentBlock>,
    /// The function calls of the fragment being read, which follow its
    /// audio as the chunk's `tool_calls`.
    chunk_calls: Vec<ContentBlock>,
}

impl Decoder {
    /// Creates a decoder that names `provider` in errors and in the block of
    /// raw parts, and accepts at most `max_bytes` of events in all.
    pub fn new(provider: &'static str, max_bytes: usize) -> Self {
        Self {
            provider,
            raw: Vec::new(),
            calls: 0,
            next_index: 0,
            text_index: None,
            reasoning_index: None,
            held_bytes: 0,
            max_bytes,
            finished: false,
            sent_usage: None,
            first_text_index: None,
            pending_citations: Vec::new(),
            vertex: false,
            logprobs_top: None,
            chunk_audio: None,
            chunk_calls: Vec::new(),
        }
    }

    /// Adds `ChatVertexAI`'s log probability metadata to chunks:
    /// `avg_logprobs`, and with `top` (`Some(0)` for `logprobs=True`)
    /// `logprobs_result`.
    #[must_use]
    pub fn with_vertex_logprobs(mut self, top: Option<u64>) -> Self {
        self.vertex = true;
        self.logprobs_top = top;
        self
    }

    /// LangChain's `subtract_usage(cumulative, prev_usage)`, every count
    /// floored at zero, and the sum of what was sent updated (`add_usage`).
    /// The second value is what Python's increments take off the sum that
    /// unsigned counts cannot (the chunk's `usage_decrease`): when the
    /// running input count drops (Gemini 2.0's last chunk) Python sends a
    /// negative input increment, taken as ground truth, and a total
    /// increment of zero adds nothing in Python while here a total of zero
    /// means "not reported".
    fn increment(&mut self, total: Usage) -> (Usage, Option<Usage>) {
        let Some(sent) = &mut self.sent_usage else {
            self.sent_usage = Some(total.clone());
            return (total, None);
        };
        let increment = subtract_usage(&total, sent);
        let mut decrease = Usage {
            input_tokens: sent.input_tokens.saturating_sub(total.input_tokens),
            ..Usage::default()
        };
        if increment.total_tokens == 0 && sent.total_tokens != 0 {
            decrease.total_tokens = increment.input_tokens.saturating_add(increment.output_tokens);
        }
        sent.accumulate(&increment);
        sent.decrease(&decrease);
        (increment, (decrease != Usage::default()).then_some(decrease))
    }

    fn next_index(&mut self) -> u32 {
        let index = self.next_index;
        self.next_index = self.next_index.saturating_add(1);
        index
    }

    fn read(&mut self, part: Value, deltas: &mut Vec<ContentDelta>) {
        match read_part(&part, self.calls) {
            Meaning::Thought(text) => {
                if !text.is_empty() {
                    // As in a complete reply, text after a thought starts a
                    // new block.
                    self.text_index = None;
                    let index = match self.reasoning_index {
                        Some(index) => index,
                        None => {
                            let index = self.next_index();
                            self.reasoning_index = Some(index);
                            index
                        }
                    };
                    deltas.push(ContentDelta::Reasoning {
                        index,
                        reasoning: text,
                        extras: Map::new(),
                    });
                }
                return;
            }
            Meaning::Text(text) if text.is_empty() => {}
            Meaning::Text(text) => {
                self.reasoning_index = None;
                let index = match self.text_index {
                    Some(index) => index,
                    None => {
                        let index = self.next_index();
                        self.text_index = Some(index);
                        self.first_text_index.get_or_insert(index);
                        index
                    }
                };
                deltas.push(ContentDelta::Text { index, text });
            }
            Meaning::Call(block) => {
                self.calls += 1;
                self.text_index = None;
                self.reasoning_index = None;
                self.chunk_calls.push(*block);
            }
            Meaning::Block(block) if matches!(*block, ContentBlock::Audio(_)) => {
                self.chunk_audio = Some(*block);
            }
            Meaning::Block(block) => {
                self.text_index = None;
                self.reasoning_index = None;
                deltas.push(ContentDelta::Block { index: self.next_index(), block: *block });
            }
            Meaning::Other => {}
        }
        push_raw(&mut self.raw, part);
    }
}

/// Text arrives in many small parts; one part per run is enough to send back.
fn push_raw(raw: &mut Vec<Value>, part: Value) {
    if is_plain_text(&part)
        && let Some(last) = raw.last_mut().filter(|last| is_plain_text(last))
        && last.get("thoughtSignature").is_none()
        && let (Some(last), Some(part)) = (last.as_object_mut(), part.as_object())
    {
        if let (Some(Value::String(text)), Some(more)) =
            (last.get_mut("text"), part.get("text").and_then(Value::as_str))
        {
            text.push_str(more);
        }
        if let Some(signature) = part.get("thoughtSignature") {
            last.insert("thoughtSignature".into(), signature.clone());
        }
        return;
    }
    raw.push(part);
}

fn is_plain_text(part: &Value) -> bool {
    part.as_object().is_some_and(|fields| {
        fields.get("text").is_some_and(Value::is_string)
            && fields.keys().all(|key| key == "text" || key == "thoughtSignature")
    })
}

impl ChunkDecoder for Decoder {
    type Event = SseEvent;

    fn decode(&mut self, event: SseEvent) -> Result<Option<AiMessageChunk>> {
        self.held_bytes = self.held_bytes.saturating_add(event.data.len());
        if self.held_bytes > self.max_bytes {
            return Err(Error::LimitExceeded("streamed reply is too large".into()));
        }
        let wire: WireResponse = serde_json::from_str(&event.data)
            .map_err(|e| Error::Parse(format!("unexpected {} stream event: {e}", self.provider)))?;
        if let Some(error) = wire.error {
            let field = |name: &str| error.get(name).and_then(Value::as_str);
            let retryable = matches!(
                field("status"),
                Some("UNAVAILABLE" | "RESOURCE_EXHAUSTED" | "INTERNAL" | "DEADLINE_EXCEEDED")
            );
            let message = field("message").map_or_else(|| error.to_string(), str::to_owned);
            return Err(stream_error(self.provider, message, retryable));
        }

        let usage = usage_of(wire.usage_metadata).map(|total| self.increment(total));
        let mut chunk = AiMessageChunk {
            id: wire.response_id,
            model: wire.model_version,
            usage: usage.as_ref().map(|(increment, _)| increment.clone()),
            usage_decrease: usage.and_then(|(_, decrease)| decrease).map(Box::new),
            ..Default::default()
        };
        chunk.response_metadata.insert("model_provider".into(), self.provider.into());
        if let Some(feedback) = &wire.prompt_feedback {
            chunk
                .response_metadata
                .insert("prompt_feedback".into(), prompt_feedback_metadata(feedback));
        }
        if let Some(mut candidate) = wire.candidates.into_iter().next() {
            if self.vertex {
                chunk.response_metadata.extend(candidate.logprob_metadata(self.logprobs_top));
            }
            if let Some(metadata) = candidate.grounding_metadata.take().filter(|m| !m.is_null()) {
                let metadata = grounding_metadata(metadata);
                self.pending_citations.extend(grounding_citations(&metadata));
                chunk.response_metadata.insert("grounding_metadata".into(), metadata);
            }
            for part in candidate.content.take().unwrap_or_default().parts {
                self.read(part, &mut chunk.deltas);
            }
            // As in LangChain's content blocks of a chunk: its other blocks,
            // then its audio, then its tool calls.
            let tail: Vec<ContentBlock> =
                self.chunk_audio.take().into_iter().chain(self.chunk_calls.drain(..)).collect();
            for block in tail {
                chunk.deltas.push(ContentDelta::Block { index: self.next_index(), block });
            }
            // LangChain annotates the first text block of the merged message.
            if let Some(index) = self.first_text_index {
                for annotation in self.pending_citations.drain(..) {
                    chunk.deltas.push(ContentDelta::TextAnnotation { index, annotation });
                }
            }
            if let Some(reason) = candidate.finish_reason {
                self.finished = true;
                chunk.response_metadata.extend(candidate_metadata(
                    self.provider,
                    chunk.model.as_deref(),
                    Some(&reason),
                    candidate.safety_ratings,
                ));
                chunk.stop_reason = Some(stop_reason(reason, self.calls > 0));
                if !self.raw.is_empty() {
                    let block = provider_block(self.provider, std::mem::take(&mut self.raw));
                    chunk.deltas.push(ContentDelta::Block { index: self.next_index(), block });
                }
            }
        } else if PromptFeedback::blocked(wire.prompt_feedback.as_ref()) {
            self.finished = true;
            chunk.stop_reason = Some(StopReason::Refusal);
        }
        let useful = !chunk.deltas.is_empty()
            || chunk.stop_reason.is_some()
            || chunk.usage.is_some()
            || chunk.response_metadata.contains_key("grounding_metadata")
            || chunk.response_metadata.contains_key("logprobs_result");
        Ok(useful.then_some(chunk))
    }

    /// The API sends no end marker; the connection closes after the last fragment.
    fn is_done(&self) -> bool {
        false
    }

    /// A stream that closes before any finish reason was cut off.
    fn may_end(&self) -> bool {
        self.finished
    }
}

/// `left - right` for every count, floored at zero; a detail either side
/// reports is kept, as `_dict_int_op` does.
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
