//! Chat completions.

use async_trait::async_trait;
use langchain_core::{AiMessage, ChatModel, ChatRequest, ChunkStream, Result, SecretString};
use langchain_openai::{ChatOpenAi, HttpConfig};
use serde_json::{Value, json};

use crate::{API_KEY_VARIABLE, BASE_URL, COMPAT};

/// A DeepSeek chat model, for example `deepseek-chat` or `deepseek-reasoner`.
#[derive(Clone)]
pub struct ChatDeepSeek(ChatOpenAi);

impl ChatDeepSeek {
    /// Creates a model with default settings.
    pub fn new(model: impl Into<String>, api_key: &SecretString) -> Result<Self> {
        Self::with_config(model, api_key, HttpConfig::new(BASE_URL))
    }

    /// Creates a model with the key from `DEEPSEEK_API_KEY`.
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

    /// Turns thinking on or off (`thinking: {"type": "enabled"}`), for
    /// models that have both modes. In thinking mode DeepSeek rejects
    /// `tool_choice` values that force a tool.
    pub fn with_thinking(self, enabled: bool) -> Result<Self> {
        let kind = if enabled { "enabled" } else { "disabled" };
        self.with_body_field("thinking", json!({"type": kind}))
    }

    /// Sets `reasoning_effort`, such as `low` or `high`.
    pub fn with_reasoning_effort(self, effort: &str) -> Result<Self> {
        self.with_body_field("reasoning_effort", effort.into())
    }

    /// See [`ChatOpenAi::with_body_field`].
    pub fn with_body_field(self, name: impl Into<String>, value: Value) -> Result<Self> {
        self.0.with_body_field(name, value).map(Self)
    }
}

#[async_trait]
impl ChatModel for ChatDeepSeek {
    fn provider(&self) -> &str {
        COMPAT.provider
    }

    fn model_name(&self) -> &str {
        self.0.model_name()
    }

    fn supports_native_structured_output(&self) -> bool {
        self.0.supports_native_structured_output()
    }

    /// DeepSeek's API takes text only.
    fn supports_media(&self, _media_type: &str) -> bool {
        false
    }

    async fn generate(&self, request: &ChatRequest) -> Result<AiMessage> {
        self.0.generate(request).await
    }

    async fn stream(&self, request: &ChatRequest) -> Result<ChunkStream> {
        self.0.stream(request).await
    }
}
