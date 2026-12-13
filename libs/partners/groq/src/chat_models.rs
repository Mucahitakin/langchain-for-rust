//! Chat completions.

use async_trait::async_trait;
use langchain_core::language_models::ModelProfile;
use langchain_core::{AiMessage, ChatModel, ChatRequest, ChunkStream, Result, SecretString};
use langchain_openai::llm_string::{Binding, Env, SchemaFormat, Strict, process_env};
use langchain_openai::{ChatOpenAi, HttpConfig};
use serde_json::Value;

use crate::{API_KEY_VARIABLE, BASE_URL, COMPAT, profiles};

/// `ChatGroq`'s fields, without the API key and `model_kwargs`.
const FIELDS: &[&str] = &[
    "model_name",
    "temperature",
    "stop",
    "reasoning_format",
    "reasoning_effort",
    "groq_api_base",
    "groq_proxy",
    "request_timeout",
    "max_retries",
    "streaming",
    "n",
    "max_tokens",
    "service_tier",
    "default_headers",
    "default_query",
    "output_version",
];

/// How `ChatGroq` binds the keyword arguments of a call.
const BINDING: Binding =
    Binding { strict: Strict::Dropped, schema: SchemaFormat::Named, ..Binding::KEYWORDS };

/// How reasoning models other than GPT-OSS return their reasoning.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ReasoningFormat {
    /// Inside `<think>` tags in the text (Groq's default for these models).
    Raw,
    /// In a separate field, which becomes a reasoning block.
    Parsed,
    /// Not at all.
    Hidden,
}

impl ReasoningFormat {
    fn as_str(self) -> &'static str {
        match self {
            Self::Raw => "raw",
            Self::Parsed => "parsed",
            Self::Hidden => "hidden",
        }
    }
}

/// Models whose JSON schema output takes `strict`, LangChain's
/// `_STRICT_STRUCTURED_OUTPUT_MODELS`.
const STRICT_STRUCTURED_OUTPUT_MODELS: [&str; 2] = ["openai/gpt-oss-20b", "openai/gpt-oss-120b"];

/// A Groq chat model, for example `llama-3.3-70b-versatile` or
/// `openai/gpt-oss-120b`.
#[derive(Clone)]
pub struct ChatGroq(ChatOpenAi);

impl ChatGroq {
    /// Creates a model with default settings.
    pub fn new(model: impl Into<String>, api_key: &SecretString) -> Result<Self> {
        Self::with_config(
            model,
            api_key,
            // `Groq(timeout=None)`: no timeout, and the `groq` SDK's retries,
            // whose `Retry-After` limit is 60 seconds.
            HttpConfig {
                retry: langchain_core::utils::RetryPolicy::stainless_sdk(),
                ..langchain_openai::sdk_http_config(BASE_URL)
            },
        )
    }

    /// Creates a model with the key from `GROQ_API_KEY`.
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
            .map(|model| Self(model.with_profile_lookup(profiles::lookup)))
    }

    /// Replaces the model's [profile](ChatModel::profile), LangChain's
    /// `profile=` argument. Without it, the profile is LangChain's data for
    /// the model name.
    #[must_use]
    pub fn with_profile(self, profile: ModelProfile) -> Self {
        Self(self.0.with_profile(profile))
    }

    /// Sets `reasoning_format`. GPT-OSS models do not accept it.
    pub fn with_reasoning_format(self, format: ReasoningFormat) -> Result<Self> {
        self.with_body_field("reasoning_format", format.as_str().into())
    }

    /// Sets `reasoning_effort`, for models that have it.
    pub fn with_reasoning_effort(self, effort: &str) -> Result<Self> {
        self.with_body_field("reasoning_effort", effort.into())
    }

    /// See [`ChatOpenAi::with_constructor_argument`].
    #[must_use]
    pub fn with_constructor_argument(self, name: impl Into<String>, value: Value) -> Self {
        Self(self.0.with_constructor_argument(name, value))
    }

    /// `llm_string` in the environment `env`.
    fn string(&self, call: &ChatRequest, settings: &ChatRequest, env: Env<'_>) -> Option<String> {
        let mut arguments = self
            .0
            .constructor_arguments(settings)?
            .base_url("groq_api_base", BASE_URL, &["GROQ_API_BASE"], None, env)?
            .or_env("groq_proxy", "GROQ_PROXY", env)
            .or_env("output_version", "LC_OUTPUT_VERSION", env)
            .or("temperature", 0.7)
            .or("n", 1)
            .or("service_tier", "on_demand")
            .declare(FIELDS);
        // `validate_environment`
        if arguments.get("temperature").and_then(Value::as_f64) == Some(0.0) {
            arguments = arguments.set("temperature", 1e-8);
        }
        let model = arguments
            .serialized(&["langchain_groq", "chat_models"], "ChatGroq")
            .secret("groq_api_key", API_KEY_VARIABLE);
        BINDING.serialized(model, call, COMPAT.provider)
    }

    /// See [`ChatOpenAi::with_body_field`].
    pub fn with_body_field(self, name: impl Into<String>, value: Value) -> Result<Self> {
        self.0.with_body_field(name, value).map(Self)
    }
}

#[async_trait]
impl ChatModel for ChatGroq {
    fn provider(&self) -> &str {
        COMPAT.provider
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

    /// `ChatGroq`'s style; JSON schema ignores `strict=true` (an explicit
    /// `false` is kept) outside LangChain's `_STRICT_STRUCTURED_OUTPUT_MODELS`.
    fn structured_output_style(
        &self,
        request: &ChatRequest,
    ) -> langchain_core::language_models::StructuredOutputStyle {
        let mut style = self.0.structured_output_style(request);
        style.strict_true_ignored = !STRICT_STRUCTURED_OUTPUT_MODELS.contains(&self.0.model_name());
        style
    }

    /// `ChatGroq`'s; `None` for a schema without a title or description, for
    /// an explicit `strict` on the one tool that must be called (Python drops
    /// it, unless it belongs to the schema), and while the LangSmith gateway
    /// is on.
    fn llm_string(&self, call: &ChatRequest, settings: &ChatRequest) -> Option<String> {
        self.string(call, settings, &process_env)
    }

    fn supports_media(&self, media_type: &str) -> bool {
        self.0.supports_media(media_type)
    }

    async fn generate(&self, request: &ChatRequest) -> Result<AiMessage> {
        self.0.generate(request).await
    }

    async fn stream(&self, request: &ChatRequest) -> Result<ChunkStream> {
        self.0.stream(request).await
    }
}
