//! Fireworks AI embeddings, from `https://api.fireworks.ai/inference/v1/embeddings`
//! with the key from `FIREWORKS_API_KEY`.

use langchain_core::{Result, SecretString};
use langchain_openai::{HttpConfig, OpenAiEmbeddings};

use crate::chat_models::fireworks::{API_KEY_VARIABLE, BASE_URL, COMPAT};
use crate::compat::openai_embeddings;

openai_embeddings! {
    /// Fireworks embeddings, for example `nomic-ai/nomic-embed-text-v1.5`.
    /// Large inputs are sent in concurrent batches.
    FireworksEmbeddings
}

impl FireworksEmbeddings {
    /// Creates embeddings with default settings.
    pub fn new(model: impl Into<String>, api_key: &SecretString) -> Result<Self> {
        Self::with_config(model, api_key, HttpConfig::new(BASE_URL))
    }

    /// Creates embeddings with the key from `FIREWORKS_API_KEY`.
    pub fn from_env(model: impl Into<String>) -> Result<Self> {
        Self::new(model, &SecretString::from_env(API_KEY_VARIABLE)?)
    }

    /// Creates embeddings with a custom endpoint or limits.
    pub fn with_config(
        model: impl Into<String>,
        api_key: &SecretString,
        config: HttpConfig,
    ) -> Result<Self> {
        OpenAiEmbeddings::compatible(model, api_key, config, COMPAT).map(Self)
    }

    /// Asks for shorter vectors (`dimensions`), for models trained to allow
    /// it, such as `nomic-ai/nomic-embed-text-v1.5`.
    #[must_use]
    pub fn with_dimensions(self, dimensions: u32) -> Self {
        Self(self.0.with_dimensions(dimensions))
    }
}
