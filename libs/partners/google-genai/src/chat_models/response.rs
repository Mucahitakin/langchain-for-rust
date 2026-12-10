//! Complete responses, and reading reply parts, which streaming shares.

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
fn snake_keys(value: Value) -> Value {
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
    let Some(call) = part.get("functionCall") else { return Meaning::Other };
    let field = |name: &str| call.get(name).and_then(Value::as_str).map(str::to_owned);
    let id = field("id").filter(|id| !id.is_empty()).unwrap_or_else(|| {
        format!("{GENERATED_ID_PREFIX}{call_number}_{:016x}", fastrand::u64(..))
    });
    let name = field("name").unwrap_or_default();
    Meaning::Call(Box::new(match call.get("args") {
        None | Some(Value::Null) => ContentBlock::ToolCall(ToolCall { id, name, args: json!({}) }),
        Some(args @ Value::Object(_)) => {
            ContentBlock::ToolCall(ToolCall { id, name, args: args.clone() })
        }
        Some(other) => ContentBlock::InvalidToolCall {
            id,
            name,
            args: other.to_string(),
            error: "arguments are not a JSON object".into(),
            index: None,
        },
    }))
}

pub(super) fn provider_block(provider: &str, parts: Vec<Value>) -> ContentBlock {
    ContentBlock::Provider { provider: provider.into(), data: json!({"parts": parts}) }
}

impl WireResponse {
    /// The reply as a message. The raw parts go into a provider block named
    /// `provider`, which [`GeminiRequest::new`](crate::gemini::GeminiRequest::new)
    /// sends back when given the same name.
    pub fn into_message(self, provider: &str) -> Result<AiMessage> {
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
                Meaning::Call(block) => {
                    calls += 1;
                    message.content.push(*block);
                }
                Meaning::Other => {}
            }
            raw.push(part);
        }
        if !raw.is_empty() {
            message.content.push(provider_block(provider, raw));
        }
        message.stop_reason = candidate.finish_reason.map(|r| stop_reason(r, calls > 0));
        Ok(message)
    }
}
