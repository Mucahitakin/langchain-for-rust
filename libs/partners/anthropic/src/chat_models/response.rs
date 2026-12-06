//! Complete responses.

use langchain_core::{AiMessage, ContentBlock, StopReason, ToolCall, Usage};
use serde::Deserialize;
use serde_json::Value;

use crate::PROVIDER;

#[derive(Deserialize)]
pub(super) struct WireResponse {
    id: Option<String>,
    model: Option<String>,
    content: Vec<Value>,
    stop_reason: Option<String>,
    usage: Option<WireUsage>,
}

#[derive(Default, Deserialize)]
pub(super) struct WireUsage {
    input_tokens: Option<u64>,
    output_tokens: Option<u64>,
    cache_creation_input_tokens: Option<u64>,
    cache_read_input_tokens: Option<u64>,
}

impl WireUsage {
    /// Takes every field that `newer` reports.
    pub fn update(&mut self, newer: WireUsage) {
        self.input_tokens = newer.input_tokens.or(self.input_tokens);
        self.output_tokens = newer.output_tokens.or(self.output_tokens);
        self.cache_creation_input_tokens =
            newer.cache_creation_input_tokens.or(self.cache_creation_input_tokens);
        self.cache_read_input_tokens =
            newer.cache_read_input_tokens.or(self.cache_read_input_tokens);
    }

    /// The API reports cached tokens separately from `input_tokens`.
    pub fn total(&self) -> Usage {
        let cached = self.cache_read_input_tokens.unwrap_or(0);
        Usage {
            input_tokens: self
                .input_tokens
                .unwrap_or(0)
                .saturating_add(self.cache_creation_input_tokens.unwrap_or(0))
                .saturating_add(cached),
            output_tokens: self.output_tokens.unwrap_or(0),
            cached_input_tokens: cached,
        }
    }
}

pub(super) fn stop_reason(reason: String) -> StopReason {
    match reason.as_str() {
        "end_turn" => StopReason::EndTurn,
        "max_tokens" | "model_context_window_exceeded" => StopReason::MaxTokens,
        "tool_use" => StopReason::ToolUse,
        "stop_sequence" => StopReason::StopSequence,
        "refusal" => StopReason::Refusal,
        _ => StopReason::Other(reason),
    }
}

/// Converts a complete block. Anything but text and client tool calls, such as
/// signed thinking, is kept verbatim so it can be sent back.
fn block(mut data: Value) -> ContentBlock {
    let field = |name: &str| data.get(name).and_then(Value::as_str).unwrap_or_default().to_owned();
    match data.get("type").and_then(Value::as_str) {
        Some("text") => ContentBlock::text(field("text")),
        Some("tool_use") => {
            let (id, name) = (field("id"), field("name"));
            match data.get_mut("input").map(Value::take) {
                Some(args @ Value::Object(_)) => {
                    ContentBlock::ToolCall(ToolCall { id, name, args })
                }
                other => ContentBlock::InvalidToolCall {
                    id,
                    name,
                    args: other.unwrap_or_default().to_string(),
                    error: "arguments are not a JSON object".into(),
                },
            }
        }
        _ => ContentBlock::Provider { provider: PROVIDER.into(), data },
    }
}

impl WireResponse {
    pub fn into_message(self) -> AiMessage {
        AiMessage {
            content: self.content.into_iter().map(block).collect(),
            id: self.id,
            model: self.model,
            stop_reason: self.stop_reason.map(stop_reason),
            usage: self.usage.map(|u| u.total()),
            name: None,
        }
    }
}
