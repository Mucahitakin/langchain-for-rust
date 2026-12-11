//! Complete responses, and reading reply parts, which streaming shares.

use base64::Engine as _;
use base64::engine::general_purpose::STANDARD;
use langchain_core::messages::{
    Annotation, Citation, DataContent, ServerToolCall, ServerToolResult, ServerToolStatus,
};
use langchain_core::utils::uuid4;
use langchain_core::{AiMessage, ContentBlock, Error, Result, StopReason, ToolCall, Usage};
use serde::Deserialize;
use serde_json::{Map, Value, json};

use super::GENERATED_ID_PREFIX;

/// A `generateContent` response, or one fragment of a stream. Deserialize
/// it from the JSON body and turn it into a message with
/// [`into_message`](Self::into_message).
#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct WireResponse {
    #[serde(default)]
    pub(super) candidates: Vec<Candidate>,
    pub(super) prompt_feedback: Option<PromptFeedback>,
    pub(super) usage_metadata: Option<WireUsage>,
    pub(super) response_id: Option<String>,
    pub(super) model_version: Option<String>,
    /// Only sent inside a stream; failed requests get an error status instead.
    pub(super) error: Option<Value>,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
pub(super) struct Candidate {
    pub content: Option<WireContent>,
    pub finish_reason: Option<String>,
    pub safety_ratings: Option<Vec<Value>>,
    pub grounding_metadata: Option<Value>,
    pub avg_logprobs: Option<f64>,
    pub logprobs_result: Option<Value>,
}

impl Candidate {
    /// `ChatVertexAI`'s `get_generation_info` log probability fields:
    /// `avg_logprobs` when below 0, and, with `top` (0 for `logprobs=True`),
    /// `logprobs_result` when it has an entry.
    pub fn logprob_metadata(&self, top: Option<u64>) -> Map<String, Value> {
        let mut out = Map::new();
        if let Some(avg) = self.avg_logprobs.filter(|a| !a.is_nan() && *a < 0.0) {
            out.insert("avg_logprobs".into(), avg.into());
        }
        if let (Some(top), Some(result)) = (top, &self.logprobs_result) {
            let entries = logprobs_result(result, top);
            if !entries.is_empty() {
                out.insert("logprobs_result".into(), Value::Array(entries));
            }
        }
        out
    }
}

/// A valid log probability: a number, not NaN, at most 0.
/// A candidate's log probability when it is valid (`0.0` or negative). The
/// JSON wire leaves proto3 defaults out, so a missing one is `0.0`, as
/// LangChain reads it from the proto message.
fn valid_logprob(candidate: &Value) -> Option<f64> {
    match candidate.get("logProbability") {
        None | Some(Value::Null) => Some(0.0),
        Some(value) => value.as_f64().filter(|p| !p.is_nan() && *p <= 0.0),
    }
}

/// A candidate's token, `""` (the proto3 default) when left out.
fn token_of(candidate: &Value) -> Value {
    candidate.get("token").cloned().filter(|t| !t.is_null()).unwrap_or_else(|| "".into())
}

/// `[{"token", "logprob", "top_logprobs": [{"token", "logprob"}]}]` from a
/// candidate's `logprobsResult`, the chosen tokens with up to `top`
/// alternatives each; tokens with an invalid log probability are left out.
fn logprobs_result(result: &Value, top: u64) -> Vec<Value> {
    let empty = Vec::new();
    let list = |key: &str| result.get(key).and_then(Value::as_array).unwrap_or(&empty);
    let (chosen, tops) = (list("chosenCandidates"), list("topCandidates"));
    let top = usize::try_from(top).unwrap_or(usize::MAX);
    chosen
        .iter()
        .enumerate()
        .filter_map(|(i, candidate)| {
            let logprob = valid_logprob(candidate)?;
            let token = token_of(candidate);
            let alternatives: Vec<Value> = if top > 0 {
                tops.get(i)
                    .and_then(|t| t.get("candidates"))
                    .and_then(Value::as_array)
                    .unwrap_or(&empty)
                    .iter()
                    .take(top)
                    .filter_map(|alt| {
                        let logprob = valid_logprob(alt)?;
                        Some(json!({"token": token_of(alt), "logprob": logprob}))
                    })
                    .collect()
            } else {
                Vec::new()
            };
            Some(json!({"token": token, "logprob": logprob, "top_logprobs": alternatives}))
        })
        .collect()
}

#[derive(Default, Deserialize)]
pub(super) struct WireContent {
    #[serde(default)]
    pub parts: Vec<Value>,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
pub(super) struct PromptFeedback {
    pub block_reason: Option<String>,
    #[serde(default)]
    pub safety_ratings: Vec<Value>,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
pub(super) struct WireUsage {
    prompt_token_count: Option<u64>,
    candidates_token_count: Option<u64>,
    thoughts_token_count: Option<u64>,
    cached_content_token_count: Option<u64>,
    total_token_count: Option<u64>,
    /// Prompt tokens of server-side tool use, such as agentic video
    /// processing; counted in `total_token_count`.
    tool_use_prompt_token_count: Option<u64>,
}

impl From<WireUsage> for Usage {
    /// LangChain's `_response_to_result` usage of `ChatGoogleGenerativeAI`:
    /// the prompt tokens of server-side tool use count as input, thoughts
    /// count as output and as reasoning, cached content as cache reads (the
    /// prompt count already includes it); a cached count above the prompt
    /// count cannot be trusted and becomes 0.
    fn from(usage: WireUsage) -> Self {
        let thoughts = usage.thoughts_token_count.unwrap_or(0);
        let prompt = usage.prompt_token_count.unwrap_or(0);
        let cached = usage.cached_content_token_count.unwrap_or(0);
        let mut out = Self {
            input_tokens: prompt.saturating_add(usage.tool_use_prompt_token_count.unwrap_or(0)),
            output_tokens: usage.candidates_token_count.unwrap_or(0).saturating_add(thoughts),
            total_tokens: usage.total_token_count.unwrap_or(0),
            ..Self::default()
        };
        out.input_token_details.cache_read = Some(if cached > prompt { 0 } else { cached });
        if thoughts > 0 {
            out.output_token_details.reasoning = Some(thoughts);
        }
        out
    }
}

/// The usage of a response, `None` when every count is zero, as LangChain
/// reports none then.
pub(super) fn usage_of(usage: Option<WireUsage>) -> Option<Usage> {
    usage.map(Usage::from).filter(|u| {
        u.input_tokens > 0
            || u.output_tokens > 0
            || u.total_tokens > 0
            || u.input_token_details.cache_read.is_some_and(|c| c > 0)
    })
}

/// Gemini's camelCase keys in snake case, as LangChain's `proto.Message.to_dict`
/// writes them.
pub(super) fn snake_keys(value: Value) -> Value {
    match value {
        Value::Object(fields) => Value::Object(
            fields
                .into_iter()
                .map(|(key, value)| {
                    let mut snake = String::with_capacity(key.len() + 4);
                    for c in key.chars() {
                        if c.is_ascii_uppercase() {
                            snake.push('_');
                            snake.push(c.to_ascii_lowercase());
                        } else {
                            snake.push(c);
                        }
                    }
                    (snake, snake_keys(value))
                })
                .collect(),
        ),
        Value::Array(items) => Value::Array(items.into_iter().map(snake_keys).collect()),
        other => other,
    }
}

/// LangChain's `generation_info` of a candidate: `finish_reason`,
/// `model_name`, `safety_ratings`, with `model_provider`.
pub(super) fn candidate_metadata(
    provider: &str,
    model: Option<&str>,
    finish_reason: Option<&str>,
    safety_ratings: Option<Vec<Value>>,
) -> Map<String, Value> {
    let mut metadata = Map::new();
    metadata.insert("model_provider".into(), provider.into());
    if let Some(model) = model {
        metadata.insert("model_name".into(), model.into());
    }
    if let Some(reason) = finish_reason {
        metadata.insert("finish_reason".into(), reason.into());
    }
    if let Some(ratings) = safety_ratings {
        metadata.insert("safety_ratings".into(), snake_keys(Value::Array(ratings)));
    }
    metadata
}

/// LangChain's `prompt_feedback` metadata.
pub(super) fn prompt_feedback_metadata(feedback: &PromptFeedback) -> Value {
    json!({
        "block_reason": feedback.block_reason,
        "safety_ratings": snake_keys(Value::Array(feedback.safety_ratings.clone())),
    })
}

impl PromptFeedback {
    pub fn blocked(feedback: Option<&Self>) -> bool {
        feedback.is_some_and(|f| f.block_reason.is_some())
    }
}

/// `STOP` is also sent after function calls, so those decide `ToolUse`.
pub(super) fn stop_reason(reason: String, called_tools: bool) -> StopReason {
    match reason.as_str() {
        "STOP" if called_tools => StopReason::ToolUse,
        "STOP" => StopReason::EndTurn,
        "MAX_TOKENS" => StopReason::MaxTokens,
        "SAFETY" | "RECITATION" | "BLOCKLIST" | "PROHIBITED_CONTENT" | "SPII" | "LANGUAGE" => {
            StopReason::Refusal
        }
        _ => StopReason::Other(reason),
    }
}

/// What one reply part means for the provider-neutral blocks.
pub(super) enum Meaning {
    /// A thought summary: a reasoning block, not needed again.
    Thought(String),
    Text(String),
    Call(Box<ContentBlock>),
    /// Code execution, an inline image or audio, or a server-side tool step.
    Block(Box<ContentBlock>),
    /// Kept only in the raw parts.
    Other,
}

/// Reads a part. `call_number` counts earlier calls in the reply and goes
/// into ids the API did not provide.
pub(super) fn read_part(part: &Value, call_number: usize) -> Meaning {
    if part.get("thought").and_then(Value::as_bool) == Some(true) {
        let text = part.get("text").and_then(Value::as_str).unwrap_or_default();
        return Meaning::Thought(text.to_owned());
    }
    if let Some(text) = part.get("text").and_then(Value::as_str) {
        return Meaning::Text(text.to_owned());
    }
    if let Some(block) = server_part(part) {
        return Meaning::Block(Box::new(block));
    }
    let Some(call) = part.get("functionCall") else { return Meaning::Other };
    let field = |name: &str| call.get(name).and_then(Value::as_str).map(str::to_owned);
    let id = field("id").filter(|id| !id.is_empty()).unwrap_or_else(|| {
        format!("{GENERATED_ID_PREFIX}{call_number}_{:016x}", fastrand::u64(..))
    });
    let name = field("name").unwrap_or_default();
    Meaning::Call(Box::new(match call.get("args") {
        None | Some(Value::Null) => ContentBlock::ToolCall(ToolCall {
            extras: Default::default(),
            id,
            name,
            args: json!({}),
        }),
        Some(args @ Value::Object(_)) => ContentBlock::ToolCall(ToolCall {
            extras: Default::default(),
            id,
            name,
            args: args.clone(),
        }),
        Some(other) => ContentBlock::InvalidToolCall {
            extras: Default::default(),
            id,
            name,
            args: other.to_string(),
            error: "arguments are not a JSON object".into(),
            index: None,
        },
    }))
}

/// Code execution, inline media and server-side tool steps, as LangChain's
/// `_parse_response_candidate` reads them, in their standard form:
///
/// - `executableCode` with code and a language: a `code_interpreter` server
///   tool call with a new id and `{"code", "language"}` arguments;
/// - `codeExecutionResult` with output: its result, `success` for
///   `OUTCOME_OK` (or no outcome), extras `block_type` and `outcome` (1 or 2);
/// - `toolCall` / `toolResponse` (such as agentic video processing): a server
///   tool call or result named by the lower-cased tool type, or
///   `media_processing`;
/// - `inlineData` of an image: an image block; of audio: an audio block of
///   WAV data (mono, 16-bit, 24 kHz), which LangChain keeps in
///   `additional_kwargs["audio"]`.
fn server_part(part: &Value) -> Option<ContentBlock> {
    let signature = part.get("thoughtSignature").and_then(Value::as_str).filter(|s| !s.is_empty());
    let str_of =
        |value: &Value, name: &str| value.get(name).and_then(Value::as_str).map(str::to_owned);
    if let Some(code) = part.get("executableCode") {
        let (Some(text), Some(language)) = (str_of(code, "code"), str_of(code, "language")) else {
            return None;
        };
        if text.is_empty() || language.is_empty() {
            return None;
        }
        return Some(ContentBlock::ServerToolCall(ServerToolCall {
            id: uuid4(),
            name: "code_interpreter".into(),
            args: json!({"code": text, "language": language}),
            ..ServerToolCall::default()
        }));
    }
    if let Some(result) = part.get("codeExecutionResult") {
        let output = str_of(result, "output").filter(|o| !o.is_empty())?;
        let outcome = match result.get("outcome").and_then(Value::as_str) {
            None | Some("OUTCOME_OK") => 1,
            Some(_) => 2,
        };
        let mut extras = Map::new();
        extras.insert("block_type".into(), "code_execution_result".into());
        extras.insert("outcome".into(), outcome.into());
        return Some(ContentBlock::ServerToolResult(ServerToolResult {
            tool_call_id: String::new(),
            status: if outcome == 1 { ServerToolStatus::Success } else { ServerToolStatus::Error },
            output: Some(output.into()),
            extras,
            ..ServerToolResult::default()
        }));
    }
    let tool_name = |step: &Value| {
        step.get("toolType")
            .and_then(Value::as_str)
            .map_or_else(|| "media_processing".to_owned(), str::to_lowercase)
    };
    let mut signed = Map::new();
    if let Some(signature) = signature {
        signed.insert("signature".into(), signature.into());
    }
    if let Some(call) = part.get("toolCall") {
        return Some(ContentBlock::ServerToolCall(ServerToolCall {
            id: str_of(call, "id").filter(|id| !id.is_empty()).unwrap_or_else(uuid4),
            name: tool_name(call),
            args: match call.get("args") {
                Some(args @ Value::Object(_)) => args.clone(),
                _ => json!({}),
            },
            extras: signed,
            ..ServerToolCall::default()
        }));
    }
    if let Some(response) = part.get("toolResponse") {
        let mut extras = Map::new();
        extras.insert("block_type".into(), tool_name(response).into());
        extras.extend(signed);
        return Some(ContentBlock::ServerToolResult(ServerToolResult {
            tool_call_id: str_of(response, "id").unwrap_or_default(),
            status: ServerToolStatus::Success,
            output: Some(match response.get("response") {
                Some(output @ Value::Object(_)) => output.clone(),
                _ => json!({}),
            }),
            extras,
            ..ServerToolResult::default()
        }));
    }
    let inline = part.get("inlineData")?;
    let (data, mime) = (str_of(inline, "data")?, str_of(inline, "mimeType")?);
    if data.is_empty() || mime.is_empty() {
        return None;
    }
    if mime.starts_with("image/") {
        return Some(ContentBlock::Image(DataContent::from_base64(mime, data)));
    }
    if mime.starts_with("audio/") {
        let pcm = STANDARD.decode(data.as_bytes()).ok()?;
        let wav = STANDARD.encode(wav(&pcm));
        return Some(ContentBlock::Audio(DataContent::from_base64("audio/wav", wav)));
    }
    None
}

/// PCM samples in a WAV file: mono, 16-bit, 24 kHz, as LangChain writes them.
fn wav(pcm: &[u8]) -> Vec<u8> {
    const RATE: u32 = 24_000;
    let size = u32::try_from(pcm.len()).unwrap_or(u32::MAX);
    let mut out = Vec::with_capacity(pcm.len().saturating_add(44));
    out.extend_from_slice(b"RIFF");
    out.extend_from_slice(&size.saturating_add(36).to_le_bytes());
    out.extend_from_slice(b"WAVEfmt ");
    out.extend_from_slice(&16u32.to_le_bytes());
    out.extend_from_slice(&1u16.to_le_bytes()); // PCM
    out.extend_from_slice(&1u16.to_le_bytes()); // mono
    out.extend_from_slice(&RATE.to_le_bytes());
    out.extend_from_slice(&(RATE * 2).to_le_bytes()); // byte rate
    out.extend_from_slice(&2u16.to_le_bytes()); // block align
    out.extend_from_slice(&16u16.to_le_bytes()); // bits per sample
    out.extend_from_slice(b"data");
    out.extend_from_slice(&size.to_le_bytes());
    out.extend_from_slice(pcm);
    out
}

/// LangChain's `grounding_metadata`: the candidate's metadata in snake case,
/// with `grounding_supports`, `grounding_chunks`, `web_search_queries` and
/// `image_search_queries` lists even when the API left them out.
pub(super) fn grounding_metadata(metadata: Value) -> Value {
    let mut metadata = snake_keys(metadata);
    if let Some(fields) = metadata.as_object_mut() {
        for key in
            ["grounding_supports", "grounding_chunks", "web_search_queries", "image_search_queries"]
        {
            match fields.get(key) {
                None | Some(Value::Null) => {
                    fields.insert(key.into(), json!([]));
                }
                Some(_) => {}
            }
        }
    }
    metadata
}

/// LangChain's `translate_grounding_metadata_to_citations`: a citation for
/// every grounding chunk a support names, with the chunk's maps (else web)
/// source, the support's segment, and `google_ai_metadata` extras.
pub(super) fn grounding_citations(metadata: &Value) -> Vec<Annotation> {
    let empty = Vec::new();
    let list = |key: &str| metadata.get(key).and_then(Value::as_array).unwrap_or(&empty);
    let (chunks, supports) = (list("grounding_chunks"), list("grounding_supports"));
    let queries = metadata.get("web_search_queries").cloned().unwrap_or_else(|| json!([]));
    let mut citations = Vec::new();
    for support in supports {
        let segment = support.get("segment");
        let index = |key: &str| segment.and_then(|s| s.get(key)).and_then(Value::as_u64);
        let cited = segment.and_then(|s| s.get("text")).and_then(Value::as_str).map(str::to_owned);
        let indices =
            support.get("grounding_chunk_indices").and_then(Value::as_array).unwrap_or(&empty);
        for chunk_index in indices.iter().filter_map(Value::as_u64) {
            let Some(chunk) = usize::try_from(chunk_index).ok().and_then(|i| chunks.get(i)) else {
                continue;
            };
            let source = |key: &str| {
                let field =
                    |kind: &str| chunk.get(kind).and_then(|c| c.get(key)).and_then(Value::as_str);
                field("maps").or_else(|| field("web")).map(str::to_owned)
            };
            let mut google = Map::new();
            google.insert("web_search_queries".into(), queries.clone());
            google.insert("grounding_chunk_index".into(), chunk_index.into());
            google.insert(
                "confidence_scores".into(),
                support
                    .get("confidence_scores")
                    .cloned()
                    .filter(|v| !v.is_null())
                    .unwrap_or_else(|| json!([])),
            );
            if let Some(place) =
                chunk.get("maps").and_then(|m| m.get("place_id")).filter(|p| !p.is_null())
            {
                google.insert("place_id".into(), place.clone());
            }
            let mut extras = Map::new();
            extras.insert("google_ai_metadata".into(), Value::Object(google));
            citations.push(Annotation::Citation(Citation {
                id: Some(format!("lc_{}", uuid4())),
                url: source("uri"),
                title: source("title"),
                start_index: index("start_index"),
                end_index: index("end_index"),
                cited_text: cited.clone(),
                extras,
            }));
        }
    }
    citations
}

pub(super) fn provider_block(provider: &str, parts: Vec<Value>) -> ContentBlock {
    ContentBlock::Provider { provider: provider.into(), data: json!({"parts": parts}) }
}

impl WireResponse {
    /// The reply as a message. The raw parts go into a provider block named
    /// `provider`, which [`GeminiRequest::new`](crate::gemini::GeminiRequest::new)
    /// sends back when given the same name.
    pub fn into_message(self, provider: &str) -> Result<AiMessage> {
        self.into_message_with_logprobs(provider, None, false)
    }

    /// As [`into_message`](Self::into_message), with `ChatVertexAI`'s log
    /// probability metadata when `vertex`: `avg_logprobs`, and with `top`
    /// (`Some(0)` for `logprobs=True`, `Some(n)` for `n` alternatives)
    /// `logprobs_result`.
    pub fn into_message_with_logprobs(
        self,
        provider: &str,
        top: Option<u64>,
        vertex: bool,
    ) -> Result<AiMessage> {
        let logprobs = match (vertex, self.candidates.first()) {
            (true, Some(candidate)) => candidate.logprob_metadata(top),
            _ => Map::new(),
        };
        let mut message = self.read(provider)?;
        message.response_metadata.extend(logprobs);
        Ok(message)
    }

    fn read(self, provider: &str) -> Result<AiMessage> {
        let mut message = AiMessage {
            id: self.response_id,
            model: self.model_version,
            usage: usage_of(self.usage_metadata),
            ..Default::default()
        };
        let mut candidates = self.candidates.into_iter();
        let candidate = candidates.next();
        message.response_metadata = candidate_metadata(
            provider,
            message.model.as_deref(),
            candidate.as_ref().and_then(|c| c.finish_reason.as_deref()),
            candidate.as_ref().and_then(|c| c.safety_ratings.clone()),
        );
        if let Some(feedback) = &self.prompt_feedback {
            message
                .response_metadata
                .insert("prompt_feedback".into(), prompt_feedback_metadata(feedback));
        }
        let Some(candidate) = candidate else {
            if PromptFeedback::blocked(self.prompt_feedback.as_ref()) {
                message.stop_reason = Some(StopReason::Refusal);
                return Ok(message);
            }
            return Err(Error::Parse("the response has no candidates".into()));
        };
        let mut raw = Vec::new();
        let mut calls = 0;
        // LangChain keeps the last audio part in `additional_kwargs["audio"]`,
        // which its v1 content puts after the other blocks and before the
        // tool calls.
        let mut audio = None;
        let mut tool_calls = Vec::new();
        for part in candidate.content.unwrap_or_default().parts {
            match read_part(&part, calls) {
                Meaning::Thought(text) => {
                    if !text.is_empty() {
                        match message.content.last_mut() {
                            Some(ContentBlock::Reasoning(last)) => last.reasoning.push_str(&text),
                            _ => message.content.push(ContentBlock::reasoning(text)),
                        }
                    }
                    continue;
                }
                Meaning::Text(text) if text.is_empty() => {}
                Meaning::Text(text) => match message.content.last_mut() {
                    Some(ContentBlock::Text { text: last, .. }) => last.push_str(&text),
                    _ => message.content.push(ContentBlock::text(text)),
                },
                // LangChain's v1 content lists tool calls after every other
                // block (and after the audio).
                Meaning::Call(block) => {
                    calls += 1;
                    tool_calls.push(*block);
                }
                Meaning::Block(block) if matches!(*block, ContentBlock::Audio(_)) => {
                    audio = Some(*block);
                }
                Meaning::Block(block) => message.content.push(*block),
                Meaning::Other => {}
            }
            raw.push(part);
        }
        message.content.extend(audio);
        message.content.extend(tool_calls);
        if let Some(metadata) = candidate.grounding_metadata.filter(|m| !m.is_null()) {
            let metadata = grounding_metadata(metadata);
            let citations = grounding_citations(&metadata);
            if let Some(ContentBlock::Text { annotations, .. }) =
                message.content.iter_mut().find(|b| matches!(b, ContentBlock::Text { .. }))
            {
                annotations.extend(citations);
            }
            message.response_metadata.insert("grounding_metadata".into(), metadata);
        }
        if !raw.is_empty() {
            message.content.push(provider_block(provider, raw));
        }
        message.stop_reason = candidate.finish_reason.map(|r| stop_reason(r, calls > 0));
        Ok(message)
    }
}
