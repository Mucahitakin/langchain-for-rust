//! Chat completions.

use async_trait::async_trait;
use langchain_core::language_models::ModelProfile;
use langchain_core::{AiMessage, ChatModel, ChatRequest, ChunkStream, Result, SecretString};
use langchain_openai::{ChatOpenAi, HttpConfig};
use serde_json::Value;

use crate::{API_KEY_VARIABLE, BASE_URL, COMPAT, profiles};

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
