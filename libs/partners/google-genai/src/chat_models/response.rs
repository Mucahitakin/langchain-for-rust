//! Complete responses, and reading reply parts, which streaming shares.

use langchain_core::{AiMessage, ContentBlock, Error, Result, StopReason, ToolCall, Usage};
use serde::Deserialize;
use serde_json::{Value, json};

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
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
pub(super) struct WireUsage {
    prompt_token_count: Option<u64>,
    candidates_token_count: Option<u64>,
    thoughts_token_count: Option<u64>,
    cached_content_token_count: Option<u64>,
}

impl From<WireUsage> for Usage {
    fn from(usage: WireUsage) -> Self {
        Self {
            // The prompt count already includes cached tokens.
            input_tokens: usage.prompt_token_count.unwrap_or(0),
            output_tokens: usage
                .candidates_token_count
                .unwrap_or(0)
                .saturating_add(usage.thoughts_token_count.unwrap_or(0)),
            cached_input_tokens: usage.cached_content_token_count.unwrap_or(0),
        }
    }
}

impl PromptFeedback {
    pub fn blocked(feedback: Option<Self>) -> bool {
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
    /// A thought summary: neither text nor needed again.
    Thought,
    Text(String),
    Call(Box<ContentBlock>),
    /// Kept only in the raw parts.
    Other,
}

/// Reads a part. `call_number` counts earlier calls in the reply and goes
/// into ids the API did not provide.
pub(super) fn read_part(part: &Value, call_number: usize) -> Meaning {
    if part.get("thought").and_then(Value::as_bool) == Some(true) {
        return Meaning::Thought;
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
            usage: self.usage_metadata.map(Into::into),
            ..Default::default()
        };
        let Some(candidate) = self.candidates.into_iter().next() else {
            if PromptFeedback::blocked(self.prompt_feedback) {
                message.stop_reason = Some(StopReason::Refusal);
                return Ok(message);
            }
            return Err(Error::Parse("the response has no candidates".into()));
        };
        let mut raw = Vec::new();
        let mut calls = 0;
        for part in candidate.content.unwrap_or_default().parts {
            match read_part(&part, calls) {
                Meaning::Thought => continue,
                Meaning::Text(text) if text.is_empty() => {}
                Meaning::Text(text) => match message.content.last_mut() {
                    Some(ContentBlock::Text { text: last }) => last.push_str(&text),
                    _ => message.content.push(ContentBlock::Text { text }),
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
