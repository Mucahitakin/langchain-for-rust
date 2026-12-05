//! Together AI embeddings, from `https://api.together.xyz/v1/embeddings`
//! with the key from `TOGETHER_API_KEY`.

use langchain_core::{Result, SecretString};
use langchain_openai::{HttpConfig, OpenAiEmbeddings};

use crate::chat_models::together::{API_KEY_VARIABLE, BASE_URL, COMPAT};
use crate::compat::openai_embeddings;

openai_embeddings! {
    /// Together AI embeddings, for example
    /// `togethercomputer/m2-bert-80M-8k-retrieval`. Large inputs are sent in
    /// concurrent batches.
    TogetherAiEmbeddings
}

impl TogetherAiEmbeddings {
    /// Creates embeddings with default settings.
    pub fn new(model: impl Into<String>, api_key: &SecretString) -> Result<Self> {
        Self::with_config(model, api_key, HttpConfig::new(BASE_URL))
    }

    /// Creates embeddings with the key from `TOGETHER_API_KEY`.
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
}
