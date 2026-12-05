//! DeepInfra embeddings, from `https://api.deepinfra.com/v1/openai/embeddings`
//! with the token from `DEEPINFRA_API_TOKEN`.

use langchain_core::{Result, SecretString};
use langchain_openai::{HttpConfig, OpenAiEmbeddings};

use crate::chat_models::deepinfra::{API_KEY_VARIABLE, BASE_URL, COMPAT};
use crate::compat::openai_embeddings;

openai_embeddings! {
    /// DeepInfra embeddings, for example `BAAI/bge-m3`. Large inputs are sent
    /// in concurrent batches.
    DeepInfraEmbeddings
}

impl DeepInfraEmbeddings {
    /// Creates embeddings with default settings.
    pub fn new(model: impl Into<String>, api_token: &SecretString) -> Result<Self> {
        Self::with_config(model, api_token, HttpConfig::new(BASE_URL))
    }

    /// Creates embeddings with the token from `DEEPINFRA_API_TOKEN`.
    pub fn from_env(model: impl Into<String>) -> Result<Self> {
        Self::new(model, &SecretString::from_env(API_KEY_VARIABLE)?)
    }

    /// Creates embeddings with a custom endpoint or limits.
    pub fn with_config(
        model: impl Into<String>,
        api_token: &SecretString,
        config: HttpConfig,
    ) -> Result<Self> {
        OpenAiEmbeddings::compatible(model, api_token, config, COMPAT).map(Self)
    }
}
