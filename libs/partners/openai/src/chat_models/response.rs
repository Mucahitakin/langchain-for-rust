//! Complete responses.

use langchain_core::{AiMessage, ContentBlock, Error, Result, StopReason, Usage};
use langchain_http::stream_error;
use serde::Deserialize;
use serde_json::{Map, Value};

use crate::Compatibility;
use crate::compat::{kept_fields, reasoning_block, response_fields_block};

#[derive(Deserialize)]
pub(super) struct WireResponse {
    id: Option<String>,
    model: Option<String>,
    choices: Vec<Choice>,
    usage: Option<WireUsage>,
    /// Other top-level fields, some of which [`Compatibility::response_fields`] keeps.
    #[serde(flatten)]
    rest: Map<String, Value>,
}

#[derive(Deserialize)]
struct Choice {
    message: Reply,
    finish_reason: Option<String>,
}

#[derive(Deserialize)]
struct Reply {
    content: Option<String>,
    refusal: Option<String>,
    tool_calls: Option<Vec<Call>>,
    /// Other fields, such as the reasoning of some servers.
    #[serde(flatten)]
    rest: Map<String, Value>,
}

#[derive(Deserialize)]
struct Call {
    id: String,
    function: Function,
}

#[derive(Deserialize)]
struct Function {
    name: String,
    arguments: String,
}

#[derive(Deserialize)]
pub(super) struct WireUsage {
    #[serde(default)]
    prompt_tokens: u64,
    #[serde(default)]
    completion_tokens: u64,
    prompt_tokens_details: Option<PromptDetails>,
    /// DeepSeek's name for cached input tokens.
    prompt_cache_hit_tokens: Option<u64>,
}

#[derive(Deserialize)]
struct PromptDetails {
    cached_tokens: Option<u64>,
}

impl From<WireUsage> for Usage {
    fn from(usage: WireUsage) -> Self {
        Self {
            input_tokens: usage.prompt_tokens,
            output_tokens: usage.completion_tokens,
            cached_input_tokens: usage
                .prompt_tokens_details
                .and_then(|d| d.cached_tokens)
                .or(usage.prompt_cache_hit_tokens)
                .unwrap_or(0),
        }
    }
}

/// Maps `finish_reason`. Values only some servers send are included; OpenAI
/// never sends them, so they cost it nothing.
pub(super) fn stop_reason(provider: &str, reason: String) -> Result<StopReason> {
    Ok(match reason.as_str() {
        "stop" => StopReason::EndTurn,
        // Mistral: the model's context window, rather than the request's cap, ran out.
        "length" | "model_length" => StopReason::MaxTokens,
        "tool_calls" | "function_call" => StopReason::ToolUse,
        "content_filter" => StopReason::Refusal,
        // Mistral, OpenRouter: generation failed part way, so the output
        // cannot be trusted.
        "error" => {
            return Err(stream_error(provider, "the model stopped with an error".into(), true));
        }
        // DeepSeek: the server ran out of capacity part way.
        "insufficient_system_resource" => {
            return Err(stream_error(provider, "the server ran out of resources".into(), true));
        }
        _ => StopReason::Other(reason),
    })
}

impl WireResponse {
    pub fn into_message(mut self, compat: &Compatibility) -> Result<AiMessage> {
        let provider = compat.provider;
        let choice = self
            .choices
            .into_iter()
            .next()
            .ok_or_else(|| Error::Parse("the response has no choices".into()))?;
        let mut stop = choice.finish_reason.map(|r| stop_reason(provider, r)).transpose()?;
        let mut content = Vec::new();
        if let Some(text) = reasoning(&choice.message.rest, compat) {
            content.push(reasoning_block(provider, text));
        }
        if let Some(text) = choice.message.content.filter(|t| !t.is_empty()) {
            content.push(ContentBlock::text(text));
        }
        if let Some(text) = choice.message.refusal.filter(|t| !t.is_empty()) {
            content.push(ContentBlock::text(text));
            stop = Some(StopReason::Refusal);
        }
        for call in choice.message.tool_calls.unwrap_or_default() {
            let Function { name, arguments } = call.function;
            content.push(ContentBlock::tool_call_from_raw(call.id, name, arguments));
        }
        let kept = kept_fields(&mut self.rest, compat);
        if !kept.is_empty() {
            content.push(response_fields_block(provider, kept));
        }
        Ok(AiMessage {
            content,
            id: self.id,
            model: self.model,
            stop_reason: stop,
            usage: self.usage.map(Into::into),
            name: None,
        })
    }
}

/// Non-empty reasoning text in the server's reasoning field, if it has one.
pub(super) fn reasoning<'a>(
    fields: &'a Map<String, Value>,
    compat: &Compatibility,
) -> Option<&'a str> {
    let field = compat.reasoning_field?;
    fields.get(field).and_then(Value::as_str).filter(|t| !t.is_empty())
}
