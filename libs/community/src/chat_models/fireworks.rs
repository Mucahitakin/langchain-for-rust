//! Fireworks AI chat models.
//!
//! Fireworks serves OpenAI's Chat Completions API at
//! `https://api.fireworks.ai/inference/v1`, with the key from
//! `FIREWORKS_API_KEY`. Differences from OpenAI:
//!
//! - The output cap is `max_tokens`.
//! - Reasoning models (such as DeepSeek or Qwen3 thinking models) return
//!   their reasoning in `reasoning_content`; it becomes a reasoning block
//!   (see [`reasoning_text`](crate::reasoning_text)) and is not sent back.
//! - An output schema is sent as
//!   `{"type": "json_object", "schema": ...}`, as LangChain's
//!   `ChatFireworks` does, and enforced during generation, so
//!   [`ChatModel::supports_native_structured_output`] is `true`. Fireworks
//!   turns reasoning off while a schema is enforced.
//! - Usage arrives in the last stream chunk without `stream_options`.
//! - Images are accepted by vision models only.
//! - Without a `max_tokens` in the request, the model profile's
//!   `max_output_tokens` is sent, as LangChain's `ChatFireworks` does.
//! - Inside [`with_prompt_cache_affinity`], a request is sent with that
//!   prompt-cache session affinity as `prompt_cache_key` and the
//!   `x-session-affinity` header, unless the model sets `user`,
//!   `prompt_cache_key`, or that header itself, as LangChain's
//!   `_PROMPT_CACHE_AFFINITY` default does.
//!
//! [`ChatModel::supports_native_structured_output`]: langchain_core::ChatModel::supports_native_structured_output

use std::future::Future;

use async_trait::async_trait;
use langchain_core::language_models::{ModelProfile, ModelProfileRegistry};
use langchain_core::{AiMessage, ChatModel, ChatRequest, ChunkStream, Result, SecretString};
use langchain_openai::llm_string::{Arguments, Binding, Choice, SchemaFormat, Strict, process_env};
use langchain_openai::{ChatOpenAi, Compatibility, HttpConfig};

use crate::compat::openai_chat_model;

pub(crate) const API_KEY_VARIABLE: &str = "FIREWORKS_API_KEY";
pub(crate) const BASE_URL: &str = "https://api.fireworks.ai/inference/v1";

pub(crate) const COMPAT: Compatibility = Compatibility {
    provider: "fireworks",
    legacy_max_tokens: true,
    stream_usage_option: false,
    reasoning_field: Some("reasoning_content"),
    message_names: false,
    // Its LangChain integration sends no tool extras.
    tool_extras: &[],
    // Images only, as before; its LangChain integration sends them as
    // `image_url` parts.
    media_types: langchain_openai::IMAGE_MEDIA_TYPES,
    // `ChatFireworks` is a `BaseChatModel`: `with_structured_output` drops
    // `strict`, names the tool in `tool_choice` without
    // `parallel_tool_calls`, and sends `json_schema` as
    // `{"type": "json_object", "schema": convert_to_json_schema(schema)}`.
    structured_output: crate::compat::JSON_OBJECT_SCHEMA_STYLE,
    json_object_schema: true,
    // Its LangChain integration sends no refusal content parts.
    refusal_parts: false,
    ..Compatibility::openai()
};

/// `ChatFireworks`' fields, without the API key and `model_kwargs`.
const FIELDS: &[&str] = &[
    "model_name",
    "temperature",
    "stop",
    "fireworks_api_base",
    "request_timeout",
    "streaming",
    "stream_usage",
    "n",
    "max_tokens",
    "max_retries",
    "service_tier",
    "reasoning_effort",
    "output_version",
];

/// How `ChatFireworks` binds the keyword arguments of a call.
const BINDING: Binding = Binding {
    choice: Choice::Keywords(&["auto", "any", "none"]),
    any_is_required: false,
    strict: Strict::InTools,
    schema: SchemaFormat::JsonObject,
    ..Binding::KEYWORDS
};

openai_chat_model! {
    /// A Fireworks chat model, for example
    /// `accounts/fireworks/models/llama-v3p1-70b-instruct`.
    ChatFireworks
}

tokio::task_local! {
    /// Python's `_PROMPT_CACHE_AFFINITY` context variable.
    static PROMPT_CACHE_AFFINITY: Option<String>;
}

/// The name of the affinity header.
const AFFINITY_HEADER: &str = "x-session-affinity";

/// Runs `future` with `affinity` as the default prompt-cache session
/// affinity of the [`ChatFireworks`] calls in it, Python's
/// `_PROMPT_CACHE_AFFINITY.set(affinity)` (as `FireworksPromptCachingMiddleware`
/// does around a model call). `None` sets no affinity.
pub async fn with_prompt_cache_affinity<F: Future>(
    affinity: Option<String>,
    future: F,
) -> F::Output {
    PROMPT_CACHE_AFFINITY.scope(affinity, future).await
}

/// Python's truthiness of a body field.
fn truthy(value: Option<&serde_json::Value>) -> bool {
    match value {
        None | Some(serde_json::Value::Null | serde_json::Value::Bool(false)) => false,
        Some(serde_json::Value::String(text)) => !text.is_empty(),
        Some(serde_json::Value::Number(number)) => number.as_f64() != Some(0.0),
        Some(serde_json::Value::Array(items)) => !items.is_empty(),
        Some(serde_json::Value::Object(fields)) => !fields.is_empty(),
        Some(serde_json::Value::Bool(true)) => true,
    }
}

/// LangChain's `_PROFILES` table as JSON, unchanged:
/// `libs/partners/fireworks/langchain_fireworks/data/_profiles.py` of
/// langchain-ai/langchain at commit `d614981` (2026-12-09), generated by the
/// `langchain-profiles` CLI from [models.dev](https://github.com/sst/models.dev)
/// (MIT License).
static PROFILES: ModelProfileRegistry =
    ModelProfileRegistry::from_json(include_str!("data/fireworks.json"));

/// The profile of `model`, matched exactly by name as LangChain's
/// `_get_default_model_profile` does.
fn profile_of(model: &str) -> Option<ModelProfile> {
    PROFILES.get(model)
}

#[async_trait]
impl ChatModel for ChatFireworks {
    fn provider(&self) -> &str {
        self.0.provider()
    }

    fn model_name(&self) -> &str {
        self.0.model_name()
    }

    fn profile(&self) -> Option<ModelProfile> {
        self.0.profile()
    }

    fn supports_native_structured_output(&self) -> bool {
        self.0.supports_native_structured_output()
    }

    fn structured_output_style(
        &self,
        request: &ChatRequest,
    ) -> langchain_core::language_models::StructuredOutputStyle {
        self.0.structured_output_style(request)
    }

    fn supports_media(&self, media_type: &str) -> bool {
        self.0.supports_media(media_type)
    }

    /// `ChatFireworks`'; `None` with default headers (which Python's has
    /// not), for a schema without a title or description, for `strict` on the
    /// one tool that must be called (whose form depends on where it came
    /// from), and while the LangSmith gateway is on.
    fn llm_string(&self, call: &ChatRequest, settings: &ChatRequest) -> Option<String> {
        let arguments: Arguments = self.0.constructor_arguments(settings)?;
        if arguments.get("default_headers").is_some() {
            return None;
        }
        let mut arguments = arguments
            .base_url("fireworks_api_base", BASE_URL, &["FIREWORKS_API_BASE"], None, &process_env)?
            .or_env("output_version", "LC_OUTPUT_VERSION", &process_env)
            .or("stream_usage", true)
            .or("n", 1);
        // `_set_default_max_tokens`
        if arguments.get("max_tokens").is_none()
            && let Some(tokens) = self.0.profile().and_then(|p| p.max_output_tokens)
        {
            arguments = arguments.set("max_tokens", tokens);
        }
        let model = arguments
            .declare(FIELDS)
            .serialized(&["langchain", "chat_models", "fireworks"], "ChatFireworks")
            .secret("fireworks_api_key", API_KEY_VARIABLE);
        BINDING.serialized(model, call, COMPAT.provider)
    }

    async fn generate(&self, request: &ChatRequest) -> Result<AiMessage> {
        let affine = self.with_affinity()?;
        let model = affine.as_ref().unwrap_or(&self.0);
        match self.with_default_max_tokens(request) {
            Some(request) => model.generate(&request).await,
            None => model.generate(request).await,
        }
    }

    async fn stream(&self, request: &ChatRequest) -> Result<ChunkStream> {
        let affine = self.with_affinity()?;
        let model = affine.as_ref().unwrap_or(&self.0);
        match self.with_default_max_tokens(request) {
            Some(request) => model.stream(&request).await,
            None => model.stream(request).await,
        }
    }
}

impl ChatFireworks {
    /// Creates a model with default settings.
    pub fn new(model: impl Into<String>, api_key: &SecretString) -> Result<Self> {
        Self::with_config(model, api_key, HttpConfig::new(BASE_URL))
    }

    /// Creates a model with the key from `FIREWORKS_API_KEY`.
    pub fn from_env(model: impl Into<String>) -> Result<Self> {
        Self::new(model, &SecretString::from_env(API_KEY_VARIABLE)?)
    }

    /// Creates a model with a custom endpoint or limits.
    pub fn with_config(
        model: impl Into<String>,
        api_key: &SecretString,
        config: HttpConfig,
    ) -> Result<Self> {
        ChatOpenAi::compatible(model, api_key, config, COMPAT)
            .map(|model| Self(model.with_profile_lookup(profile_of)))
    }

    /// Sets `reasoning_effort`, such as `low` or `high`, for reasoning models.
    pub fn with_reasoning_effort(self, effort: &str) -> Result<Self> {
        self.with_body_field("reasoning_effort", effort.into())
    }

    /// Python's `_apply_prompt_cache_affinity`: the model sending the
    /// affinity of [`with_prompt_cache_affinity`], if one is set and the
    /// model sets neither `user`, `prompt_cache_key`, nor the header.
    fn with_affinity(&self) -> Result<Option<ChatOpenAi>> {
        let Some(affinity) = PROMPT_CACHE_AFFINITY.try_with(Clone::clone).ok().flatten() else {
            return Ok(None);
        };
        if ["user", "prompt_cache_key"].iter().any(|key| truthy(self.0.body_field(key)))
            || self.0.has_header(AFFINITY_HEADER)
        {
            return Ok(None);
        }
        let model = self
            .0
            .clone()
            .with_body_field("prompt_cache_key", affinity.clone().into())?
            .with_header(AFFINITY_HEADER, &affinity)?;
        Ok(Some(model))
    }

    /// The request with the profile's `max_output_tokens` as `max_tokens`
    /// when it sets none, as LangChain's `ChatFireworks` defaults
    /// `max_tokens` from its profile (one set with `with_profile` too).
    fn with_default_max_tokens(&self, request: &ChatRequest) -> Option<ChatRequest> {
        if request.max_tokens.is_some() {
            return None;
        }
        let tokens = self.0.profile()?.max_output_tokens?;
        let max_tokens = Some(u32::try_from(tokens).unwrap_or(u32::MAX));
        Some(ChatRequest { max_tokens, ..request.clone() })
    }
}
