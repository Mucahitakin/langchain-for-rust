//! Complete responses.

use langchain_core::{AiMessage, ContentBlock, Error, Result, StopReason, Usage};
use serde::Deserialize;
use serde_json::{Map, Value};

use super::typed_content::WireText;
use crate::Compatibility;
use crate::compat::{
    chat_finish_reason_fields, kept_fields, reasoning_block, response_fields_block,
};

#[derive(Deserialize)]
pub(super) struct WireResponse {
    id: Option<String>,
    model: Option<String>,
    choices: Vec<Choice>,
    /// Kept raw: LangChain puts it in `response_metadata["token_usage"]`.
    usage: Option<Value>,
    system_fingerprint: Option<String>,
    /// Other top-level fields, some of which [`Compatibility::response_fields`] keeps.
    #[serde(flatten)]
    rest: Map<String, Value>,
}

#[derive(Deserialize)]
struct Choice {
    message: Reply,
    finish_reason: Option<String>,
    /// Other fields, such as `logprobs`.
    #[serde(flatten)]
    rest: Map<String, Value>,
}

#[derive(Deserialize)]
struct Reply {
    content: Option<super::typed_content::WireText>,
    refusal: Option<String>,
    tool_calls: Option<Raw<Vec<Call>>>,
    /// Other fields, such as the reasoning of some servers or `audio`.
    #[serde(flatten)]
    rest: Map<String, Value>,
}

/// A field read both as it was sent and as `T`.
pub(super) struct Raw<T> {
    pub raw: Value,
    pub parsed: T,
}

impl<'de, T: serde::de::DeserializeOwned> Deserialize<'de> for Raw<T> {
    fn deserialize<D: serde::Deserializer<'de>>(
        deserializer: D,
    ) -> std::result::Result<Self, D::Error> {
        let raw = Value::deserialize(deserializer)?;
        let parsed = T::deserialize(&raw).map_err(serde::de::Error::custom)?;
        Ok(Self { raw, parsed })
    }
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

#[derive(Default, Deserialize)]
pub(super) struct WireUsage {
    #[serde(default)]
    prompt_tokens: u64,
    #[serde(default)]
    completion_tokens: u64,
    total_tokens: Option<u64>,
    prompt_tokens_details: Option<TokenDetails>,
    completion_tokens_details: Option<TokenDetails>,
    /// DeepSeek's name for cached input tokens.
    prompt_cache_hit_tokens: Option<u64>,
}

#[derive(Default, Deserialize)]
struct TokenDetails {
    cached_tokens: Option<u64>,
    cache_write_tokens: Option<u64>,
    audio_tokens: Option<u64>,
    reasoning_tokens: Option<u64>,
}

impl WireUsage {
    /// LangChain's `_create_usage_metadata`: cache reads, cache writes and
    /// audio input, reasoning and audio output, and for the `priority` and
    /// `flex` service tiers, counts by tier. A reported `total_tokens` is
    /// kept as it is, even `0`.
    pub fn into_usage(self, service_tier: Option<&str>) -> Usage {
        let input_tokens = self.prompt_tokens;
        let output_tokens = self.completion_tokens;
        let total_tokens = self.total_tokens.unwrap_or(input_tokens.saturating_add(output_tokens));
        let tier = service_tier.filter(|t| matches!(*t, "priority" | "flex"));
        let prompt = self.prompt_tokens_details.unwrap_or_default();
        let completion = self.completion_tokens_details.unwrap_or_default();
        let cache_read = prompt.cached_tokens.or(self.prompt_cache_hit_tokens);
        let mut usage = Usage { input_tokens, output_tokens, total_tokens, ..Usage::default() };
        usage.input_token_details.audio = prompt.audio_tokens;
        usage.output_token_details.audio = completion.audio_tokens;
        match tier {
            None => {
                usage.input_token_details.cache_read = cache_read;
                usage.input_token_details.cache_creation = prompt.cache_write_tokens;
                usage.output_token_details.reasoning = completion.reasoning_tokens;
            }
            Some(tier) => {
                let input = &mut usage.input_token_details.other;
                if let Some(read) = cache_read {
                    input.insert(format!("{tier}_cache_read"), read);
                }
                if let Some(written) = prompt.cache_write_tokens {
                    input.insert(format!("{tier}_cache_creation"), written);
                }
                input.insert(tier.to_owned(), input_tokens.saturating_sub(cache_read.unwrap_or(0)));
                let output = &mut usage.output_token_details.other;
                if let Some(reasoning) = completion.reasoning_tokens {
                    output.insert(format!("{tier}_reasoning"), reasoning);
                }
                output.insert(
                    tier.to_owned(),
                    output_tokens.saturating_sub(completion.reasoning_tokens.unwrap_or(0)),
                );
            }
        }
        usage
    }
}

/// Reads a raw usage object.
pub(super) fn usage_from(raw: &Value, service_tier: Option<&str>) -> Option<Usage> {
    WireUsage::deserialize(raw).ok().map(|u| u.into_usage(service_tier))
}

/// Maps `finish_reason`. Values only some servers send are included; OpenAI
/// never sends them, so they cost it nothing.
pub(super) fn stop_reason(reason: String) -> StopReason {
    match reason.as_str() {
        "stop" => StopReason::EndTurn,
        // Mistral: the model's context window, rather than the request's cap, ran out.
        "length" | "model_length" => StopReason::MaxTokens,
        "tool_calls" | "function_call" => StopReason::ToolUse,
        "content_filter" => StopReason::Refusal,
        // Others, such as Mistral's and OpenRouter's `error` or DeepSeek's
        // `insufficient_system_resource`, are kept as they are: no LangChain
        // integration raises on a finish reason.
        _ => StopReason::Other(reason),
    }
}

impl WireResponse {
    pub fn into_message(self, compat: &Compatibility) -> Result<AiMessage> {
        self.into_messages(compat)?
            .into_iter()
            .next()
            .ok_or_else(|| Error::Parse("the response has no choices".into()))
    }

    /// A message for every choice, LangChain's `_create_chat_result`
    /// generations; each has the response's usage and metadata.
    pub fn into_messages(mut self, compat: &Compatibility) -> Result<Vec<AiMessage>> {
        if self.choices.is_empty() {
            return Err(Error::Parse("the response has no choices".into()));
        }
        let kept = kept_fields(&mut self.rest, compat);
        let service_tier = self.rest.get("service_tier").cloned();
        let choices = std::mem::take(&mut self.choices);
        choices
            .into_iter()
            .map(|choice| self.choice_message(choice, compat, &kept, service_tier.as_ref()))
            .collect()
    }

    fn choice_message(
        &self,
        choice: Choice,
        compat: &Compatibility,
        kept: &Map<String, Value>,
        service_tier: Option<&Value>,
    ) -> Result<AiMessage> {
        let provider = compat.provider;
        let mut stop = choice.finish_reason.clone().map(stop_reason);
        let mut additional_kwargs = Map::new();
        let mut content = Vec::new();
        if let Some(text) = reasoning(&choice.message.rest, compat) {
            content.push(reasoning_block(provider, text));
        }
        for field in compat.reasoning_kwargs {
            if let Some(text) = choice.message.rest.get(*field).filter(|v| is_text(v)) {
                additional_kwargs.insert((*field).into(), text.clone());
            }
        }
        // `_convert_dict_to_message`: the text alone (Chat Completions
        // `annotations` are not read), and a refusal only in
        // `additional_kwargs`, the content staying empty.
        match choice.message.content {
            Some(WireText::Text(text)) if !text.is_empty() => {
                content.push(ContentBlock::text(text));
            }
            Some(WireText::Chunks(chunks)) if compat.typed_content_lists => {
                content.extend(super::typed_content::blocks(&chunks));
            }
            Some(WireText::Chunks(_)) => {
                return Err(Error::Parse(format!(
                    "unexpected {provider} response: the message content is a list"
                )));
            }
            _ => {}
        }
        let refused = choice.message.refusal.as_ref().is_some_and(|t| !t.is_empty());
        if let Some(text) = choice.message.refusal.filter(|t| !t.is_empty()) {
            additional_kwargs.insert("refusal".into(), Value::String(text));
            stop = Some(StopReason::Refusal);
        }
        if let Some(audio) = choice.message.rest.get("audio").filter(|a| !a.is_null()) {
            additional_kwargs.insert("audio".into(), audio.clone());
        }
        let calls = match choice.message.tool_calls {
            Some(Raw { raw, parsed }) => {
                // `if tool_calls := _dict.get("tool_calls")`.
                if compat.raw_tool_calls && !parsed.is_empty() {
                    additional_kwargs.insert("tool_calls".into(), raw);
                }
                parsed
            }
            None => Vec::new(),
        };
        let has_tool_calls = !calls.is_empty();
        for call in calls {
            let Function { name, arguments } = call.function;
            content.push(ContentBlock::tool_call_from_raw(call.id, name, arguments));
        }
        if !kept.is_empty() {
            content.push(response_fields_block(provider, kept.clone()));
        }
        let tier = service_tier.and_then(Value::as_str);
        let usage = self.usage.as_ref().and_then(|raw| usage_from(raw, tier));

        // LangChain's `llm_output` merged with the choice's `generation_info`.
        let mut metadata = Map::new();
        if let Some(raw) = &self.usage {
            metadata.insert("token_usage".into(), raw.clone());
        }
        metadata.insert("model_provider".into(), provider.into());
        if let Some(model) = &self.model {
            metadata.insert("model_name".into(), model.clone().into());
        }
        metadata.insert(
            "system_fingerprint".into(),
            self.system_fingerprint.clone().unwrap_or_default().into(),
        );
        if let Some(id) = &self.id {
            metadata.insert("id".into(), id.clone().into());
        }
        if let Some(tier) = service_tier {
            metadata.insert("service_tier".into(), tier.clone());
        }
        let normalized =
            chat_finish_reason_fields(choice.finish_reason.as_deref(), has_tool_calls, refused);
        metadata.insert(
            "finish_reason".into(),
            choice.finish_reason.map_or(Value::Null, Value::String),
        );
        if let Some(logprobs) = choice.rest.get("logprobs") {
            metadata.insert("logprobs".into(), logprobs.clone());
        }
        if let Some(normalized) = normalized {
            metadata.insert("normalized_finish_reason".into(), normalized.into());
        }
        Ok(AiMessage {
            content,
            id: self.id.clone(),
            model: self.model.clone(),
            stop_reason: stop,
            usage,
            additional_kwargs,
            response_metadata: metadata,
            ..AiMessage::default()
        })
    }
}

/// Whether a field holds non-empty text.
pub(super) fn is_text(value: &Value) -> bool {
    value.as_str().is_some_and(|t| !t.is_empty())
}

/// Non-empty reasoning text in the server's reasoning field, if it has one.
pub(super) fn reasoning<'a>(
    fields: &'a Map<String, Value>,
    compat: &Compatibility,
) -> Option<&'a str> {
    let field = compat.reasoning_field?;
    fields.get(field).and_then(Value::as_str).filter(|t| !t.is_empty())
}
