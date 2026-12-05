//! Chat completions.

use async_trait::async_trait;
use langchain_core::{AiMessage, ChatModel, ChatRequest, ChunkStream, Result, SecretString};
use langchain_openai::{ChatOpenAi, HttpConfig};
use serde_json::Value;

use crate::{API_KEY_VARIABLE, BASE_URL, COMPAT};

/// An xAI chat model, for example `grok-4`.
#[derive(Clone)]
pub struct ChatXai(ChatOpenAi);

impl ChatXai {
    /// Creates a model with default settings.
    pub fn new(model: impl Into<String>, api_key: &SecretString) -> Result<Self> {
        Self::with_config(model, api_key, HttpConfig::new(BASE_URL))
    }

    /// Creates a model with the key from `XAI_API_KEY`.
    pub fn from_env(model: impl Into<String>) -> Result<Self> {
        Self::new(model, &SecretString::from_env(API_KEY_VARIABLE)?)
    }

    /// Creates a model with a custom endpoint or limits.
    pub fn with_config(
        model: impl Into<String>,
        api_key: &SecretString,
        config: HttpConfig,
    ) -> Result<Self> {
        ChatOpenAi::compatible(model, api_key, config, COMPAT).map(Self)
    }

    /// Sets `reasoning_effort`, such as `low` or `high`, for models that
    /// have it.
    pub fn with_reasoning_effort(self, effort: &str) -> Result<Self> {
        self.with_body_field("reasoning_effort", effort.into())
    }

    /// See [`ChatOpenAi::with_body_field`].
    pub fn with_body_field(self, name: impl Into<String>, value: Value) -> Result<Self> {
        self.0.with_body_field(name, value).map(Self)
    }
}

#[async_trait]
impl ChatModel for ChatXai {
    fn provider(&self) -> &str {
        COMPAT.provider
    }

    fn model_name(&self) -> &str {
        self.0.model_name()
    }

    fn supports_native_structured_output(&self) -> bool {
        self.0.supports_native_structured_output()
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
