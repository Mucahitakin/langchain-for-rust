//! Complete responses.

use langchain_core::{AiMessage, ContentBlock, StopReason, Usage};
use serde::Deserialize;
use serde_json::{Value, json};

use crate::PROVIDER;

#[derive(Deserialize)]
pub(super) struct WireResponse {
    id: Option<String>,
    finish_reason: Option<String>,
    message: Option<Reply>,
    usage: Option<WireUsage>,
}

#[derive(Deserialize)]
struct Reply {
    content: Option<Vec<Value>>,
    tool_plan: Option<String>,
    tool_calls: Option<Vec<WireToolCall>>,
    citations: Option<Vec<Value>>,
}

#[derive(Deserialize)]
struct WireToolCall {
    id: Option<String>,
    function: Option<Function>,
}

#[derive(Deserialize)]
struct Function {
    name: Option<String>,
    arguments: Option<String>,
}

/// Token counts. The API may send them as floating point numbers.
#[derive(Default, Deserialize)]
pub(super) struct WireUsage {
    billed_units: Option<Tokens>,
    tokens: Option<Tokens>,
    cached_tokens: Option<f64>,
}

#[derive(Default, Deserialize)]
struct Tokens {
    input_tokens: Option<f64>,
    output_tokens: Option<f64>,
}

impl WireUsage {
    /// Prefers the tokens the model saw over the billed ones, which leave out
    /// the prompt template.
    pub fn total(&self) -> Usage {
        let count = |pick: fn(&Tokens) -> Option<f64>| {
            let seen = self.tokens.as_ref().and_then(pick);
            let billed = self.billed_units.as_ref().and_then(pick);
            to_count(seen.or(billed))
        };
        let mut usage = Usage::new(count(|t| t.input_tokens), count(|t| t.output_tokens));
        if self.cached_tokens.is_some() {
            usage.input_token_details.cache_read = Some(to_count(self.cached_tokens));
        }
        usage
    }
}

#[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
fn to_count(value: Option<f64>) -> u64 {
    value.filter(|v| v.is_finite() && *v > 0.0).map_or(0, |v| v.round() as u64)
}

pub(super) fn stop_reason(reason: String) -> StopReason {
    match reason.as_str() {
        "COMPLETE" => StopReason::EndTurn,
        "MAX_TOKENS" => StopReason::MaxTokens,
        "TOOL_CALL" => StopReason::ToolUse,
        "STOP_SEQUENCE" => StopReason::StopSequence,
        _ => StopReason::Other(reason),
    }
}

pub(super) fn provider(data: Value) -> ContentBlock {
    ContentBlock::Provider { provider: PROVIDER.into(), data }
}

pub(super) fn tool_plan_block(plan: String) -> ContentBlock {
    provider(json!({"type": "tool_plan", "tool_plan": plan}))
}

pub(super) fn citations_block(citations: Vec<Value>) -> ContentBlock {
    provider(json!({"type": "citations", "citations": citations}))
}

fn block(data: Value) -> ContentBlock {
    match data.get("type").and_then(Value::as_str) {
        Some("text") => {
            ContentBlock::text(data.get("text").and_then(Value::as_str).unwrap_or_default())
        }
        _ => provider(data),
    }
}

impl WireResponse {
    /// Blocks come in the order of the stream: plan, content, tool calls,
    /// citations.
    pub fn into_message(self, model: &str) -> AiMessage {
        let mut content = Vec::new();
        if let Some(reply) = self.message {
            content.extend(reply.tool_plan.filter(|p| !p.is_empty()).map(tool_plan_block));
            content.extend(reply.content.unwrap_or_default().into_iter().map(block));
            content.extend(reply.tool_calls.unwrap_or_default().into_iter().map(|call| {
                let function = call.function.unwrap_or(Function { name: None, arguments: None });
                ContentBlock::tool_call_from_raw(
                    call.id.unwrap_or_default(),
                    function.name.unwrap_or_default(),
                    function.arguments.unwrap_or_default(),
                )
            }));
            let citations = reply.citations.unwrap_or_default();
            if !citations.is_empty() {
                content.push(citations_block(citations));
            }
        }
        AiMessage {
            content,
            id: self.id,
            model: Some(model.to_owned()),
            stop_reason: self.finish_reason.map(stop_reason),
            usage: self.usage.map(|u| u.total()),
            name: None,
            ..AiMessage::default()
        }
    }
}
