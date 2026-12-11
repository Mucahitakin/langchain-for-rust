//! Model replies.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

use super::content::{ContentBlock, ToolCall, join_text};

/// Breakdown of input tokens, LangChain's `InputTokenDetails`. Each count is
/// part of [`Usage::input_tokens`]; counts a provider does not report are
/// `None`.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct InputTokenDetails {
    /// Audio input tokens.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub audio: Option<u64>,
    /// Input tokens written to the provider's cache (a cache miss that
    /// creates an entry), such as Anthropic's `cache_creation_input_tokens`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cache_creation: Option<u64>,
    /// Input tokens read from the provider's cache (a cache hit), such as
    /// OpenAI's `cached_tokens`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cache_read: Option<u64>,
    /// Other provider-specific counts, such as Anthropic's
    /// `ephemeral_5m_input_tokens`.
    #[serde(flatten)]
    pub other: BTreeMap<String, u64>,
}

impl InputTokenDetails {
    /// Whether no count is set.
    pub fn is_empty(&self) -> bool {
        self.audio.is_none()
            && self.cache_creation.is_none()
            && self.cache_read.is_none()
            && self.other.is_empty()
    }

    fn accumulate(&mut self, other: &Self) {
        add_count(&mut self.audio, other.audio);
        add_count(&mut self.cache_creation, other.cache_creation);
        add_count(&mut self.cache_read, other.cache_read);
        add_counts(&mut self.other, &other.other);
    }
}

/// Breakdown of output tokens, LangChain's `OutputTokenDetails`. Each count
/// is part of [`Usage::output_tokens`]; counts a provider does not report
/// are `None`.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct OutputTokenDetails {
    /// Audio output tokens.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub audio: Option<u64>,
    /// Reasoning (thinking) tokens, such as OpenAI's `reasoning_tokens` or
    /// Gemini's `thoughts_token_count`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reasoning: Option<u64>,
    /// Other provider-specific counts.
    #[serde(flatten)]
    pub other: BTreeMap<String, u64>,
}

impl OutputTokenDetails {
    /// Whether no count is set.
    pub fn is_empty(&self) -> bool {
        self.audio.is_none() && self.reasoning.is_none() && self.other.is_empty()
    }

    fn accumulate(&mut self, other: &Self) {
        add_count(&mut self.audio, other.audio);
        add_count(&mut self.reasoning, other.reasoning);
        add_counts(&mut self.other, &other.other);
    }
}

fn add_count(total: &mut Option<u64>, more: Option<u64>) {
    if let Some(more) = more {
        *total = Some(total.unwrap_or(0).saturating_add(more));
    }
}

fn add_counts(total: &mut BTreeMap<String, u64>, more: &BTreeMap<String, u64>) {
    for (key, value) in more {
        let entry = total.entry(key.clone()).or_default();
        *entry = entry.saturating_add(*value);
    }
}

/// Token counts reported by the provider, LangChain's `UsageMetadata`.
///
/// In JSON it has Python's shape: `input_tokens`, `output_tokens`,
/// `total_tokens`, and `input_token_details` / `output_token_details` when
/// set. Counts saved by earlier versions (with `cached_input_tokens`) still
/// load.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(from = "WireUsage")]
pub struct Usage {
    /// All input tokens, including cached ones (Anthropic's cache reads and
    /// writes are added in, as LangChain does).
    pub input_tokens: u64,
    /// Output tokens, including reasoning.
    pub output_tokens: u64,
    /// Total tokens as the provider reports them; `0` means "not reported",
    /// and [`total`](Self::total) then adds input and output.
    pub total_tokens: u64,
    /// Breakdown of the input tokens.
    #[serde(default, skip_serializing_if = "InputTokenDetails::is_empty")]
    pub input_token_details: InputTokenDetails,
    /// Breakdown of the output tokens.
    #[serde(default, skip_serializing_if = "OutputTokenDetails::is_empty")]
    pub output_token_details: OutputTokenDetails,
}

#[derive(Deserialize)]
struct WireUsage {
    #[serde(default)]
    input_tokens: u64,
    #[serde(default)]
    output_tokens: u64,
    #[serde(default)]
    total_tokens: u64,
    #[serde(default)]
    input_token_details: InputTokenDetails,
    #[serde(default)]
    output_token_details: OutputTokenDetails,
    /// Earlier versions of this library.
    #[serde(default)]
    cached_input_tokens: Option<u64>,
}

impl From<WireUsage> for Usage {
    fn from(wire: WireUsage) -> Self {
        let mut input_token_details = wire.input_token_details;
        if let Some(cached) = wire.cached_input_tokens.filter(|c| *c > 0) {
            input_token_details.cache_read.get_or_insert(cached);
        }
        Self {
            input_tokens: wire.input_tokens,
            output_tokens: wire.output_tokens,
            total_tokens: wire.total_tokens,
            input_token_details,
            output_token_details: wire.output_token_details,
        }
    }
}

impl Usage {
    /// Counts with these input and output tokens and their sum as the total.
    pub fn new(input_tokens: u64, output_tokens: u64) -> Self {
        Self {
            input_tokens,
            output_tokens,
            total_tokens: input_tokens.saturating_add(output_tokens),
            ..Self::default()
        }
    }

    /// Sets the input tokens read from the cache.
    #[must_use]
    pub fn with_cache_read(mut self, tokens: u64) -> Self {
        self.input_token_details.cache_read = Some(tokens);
        self
    }

    /// Sets the reasoning tokens.
    #[must_use]
    pub fn with_reasoning(mut self, tokens: u64) -> Self {
        self.output_token_details.reasoning = Some(tokens);
        self
    }

    /// The total: [`total_tokens`](Self::total_tokens) if the provider
    /// reported it, otherwise input plus output.
    pub fn total(&self) -> u64 {
        if self.total_tokens > 0 {
            self.total_tokens
        } else {
            self.input_tokens.saturating_add(self.output_tokens)
        }
    }

    /// The part of [`input_tokens`](Self::input_tokens) read from the
    /// provider's cache: `input_token_details.cache_read`, or `0`.
    pub fn cached_input_tokens(&self) -> u64 {
        self.input_token_details.cache_read.unwrap_or(0)
    }

    /// Adds another count to this one, LangChain's `add_usage`: every count
    /// and detail is added. The total stays "not reported" (`0`) when
    /// neither count reported one.
    pub fn accumulate(&mut self, other: &Usage) {
        let total = if self.total_tokens == 0 && other.total_tokens == 0 {
            0
        } else {
            self.total().saturating_add(other.total())
        };
        self.input_tokens = self.input_tokens.saturating_add(other.input_tokens);
        self.output_tokens = self.output_tokens.saturating_add(other.output_tokens);
        self.total_tokens = total;
        self.input_token_details.accumulate(&other.input_token_details);
        self.output_token_details.accumulate(&other.output_token_details);
    }

    /// Takes counts off this one (input, output and total tokens, each
    /// floored at zero): a negative increment of Python's `add_usage`, see
    /// [`AiMessageChunk::usage_decrease`](super::AiMessageChunk::usage_decrease).
    pub fn decrease(&mut self, other: &Usage) {
        self.input_tokens = self.input_tokens.saturating_sub(other.input_tokens);
        self.output_tokens = self.output_tokens.saturating_sub(other.output_tokens);
        self.total_tokens = self.total_tokens.saturating_sub(other.total_tokens);
    }
}

/// Why the model stopped.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum StopReason {
    /// Natural end.
    EndTurn,
    /// The output token cap was reached, so the output is incomplete.
    MaxTokens,
    /// The model wants tools to run.
    ToolUse,
    /// A stop sequence was produced.
    StopSequence,
    /// The provider or model declined; content may be missing or partial.
    Refusal,
    /// Anything else, verbatim.
    Other(String),
}

/// A model reply.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct AiMessage {
    /// Ordered content.
    pub content: Vec<ContentBlock>,
    /// Provider's message identifier.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub id: Option<String>,
    /// Model that actually answered.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model: Option<String>,
    /// Why generation stopped.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub stop_reason: Option<StopReason>,
    /// Token counts.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub usage: Option<Usage>,
    /// Optional name of the author, LangChain's `name`; an agent made with a
    /// name sets it on its replies. Providers that support it (such as
    /// OpenAI) send it with the message.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
    /// Extra provider payload, LangChain's `additional_kwargs`, such as an
    /// OpenAI `refusal`.
    #[serde(default, skip_serializing_if = "Map::is_empty")]
    pub additional_kwargs: Map<String, Value>,
    /// Response metadata, LangChain's `response_metadata`: for example
    /// `model_name`, `model_provider`, `finish_reason` (OpenAI) or
    /// `stop_reason` (Anthropic), `id`, `system_fingerprint` and `logprobs`,
    /// as each provider's LangChain integration sets them.
    #[serde(default, skip_serializing_if = "Map::is_empty")]
    pub response_metadata: Map<String, Value>,
}

impl AiMessage {
    /// Creates a text-only reply.
    pub fn new(text: impl Into<String>) -> Self {
        Self { content: vec![ContentBlock::text(text)], ..Self::default() }
    }

    /// All text blocks joined.
    pub fn text(&self) -> String {
        join_text(&self.content)
    }

    /// Valid tool calls, in order.
    pub fn tool_calls(&self) -> impl Iterator<Item = &ToolCall> {
        self.content.iter().filter_map(|b| match b {
            ContentBlock::ToolCall(call) => Some(call),
            _ => None,
        })
    }
}
