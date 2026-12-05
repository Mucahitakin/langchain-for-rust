//! Chat completions.

use async_trait::async_trait;
use langchain_core::{AiMessage, ChatModel, ChatRequest, ChunkStream, Result, SecretString};
use langchain_openai::{ChatOpenAi, HttpConfig};

use crate::{API_KEY_VARIABLE, BASE_URL, COMPAT};

/// A Mistral AI chat model, for example `mistral-large-latest`.
#[derive(Clone)]
pub struct ChatMistralAi(ChatOpenAi);

impl ChatMistralAi {
    /// Creates a model with default settings.
    pub fn new(model: impl Into<String>, api_key: &SecretString) -> Result<Self> {
        Self::with_config(model, api_key, HttpConfig::new(BASE_URL))
    }

    /// Creates a model with the key from `MISTRAL_API_KEY`.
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
}

#[async_trait]
impl ChatModel for ChatMistralAi {
    fn provider(&self) -> &str {
        COMPAT.provider
    }

    fn model_name(&self) -> &str {
        self.0.model_name()
    }

    async fn generate(&self, request: &ChatRequest) -> Result<AiMessage> {
        self.0.generate(request).await
    }

    async fn stream(&self, request: &ChatRequest) -> Result<ChunkStream> {
        self.0.stream(request).await
    }
}
