//! Embeddings.

use async_trait::async_trait;
use langchain_core::{Embeddings, Result, SecretString};
use langchain_openai::{HttpConfig, OpenAiEmbeddings};

use crate::{API_KEY_VARIABLE, BASE_URL, COMPAT};

/// Mistral AI embeddings, for example `mistral-embed`. Large inputs are sent
/// in concurrent batches.
#[derive(Clone)]
pub struct MistralAiEmbeddings(OpenAiEmbeddings);

impl MistralAiEmbeddings {
    /// Creates embeddings with default settings.
    pub fn new(model: impl Into<String>, api_key: &SecretString) -> Result<Self> {
        Self::with_config(model, api_key, Self::http_config(BASE_URL))
    }

    /// The client settings of `MistralAIEmbeddings`: `timeout=120` for every
    /// phase, and its tenacity retry
    /// ([`RetryPolicy::mistral_embeddings`](langchain_core::utils::RetryPolicy::mistral_embeddings)).
    pub fn http_config(base_url: impl Into<String>) -> HttpConfig {
        let timeout = std::time::Duration::from_secs(120);
        HttpConfig {
            timeout,
            connect_timeout: timeout,
            stream_idle_timeout: timeout,
            retry: langchain_core::utils::RetryPolicy::mistral_embeddings(),
            ..HttpConfig::new(base_url)
        }
    }

    /// Creates embeddings with the key from `MISTRAL_API_KEY`.
    pub fn from_env(model: impl Into<String>) -> Result<Self> {
        Self::new(model, &SecretString::from_env(API_KEY_VARIABLE)?)
    }

    /// Creates embeddings with a custom endpoint or limits.
    pub fn with_config(
        model: impl Into<String>,
        api_key: &SecretString,
        config: HttpConfig,
    ) -> Result<Self> {
        // `dimensions` is never set: Mistral calls it `output_dimension`.
        OpenAiEmbeddings::compatible(model, api_key, config, COMPAT).map(Self)
    }
}

#[async_trait]
impl Embeddings for MistralAiEmbeddings {
    async fn embed_documents(&self, texts: &[String]) -> Result<Vec<Vec<f32>>> {
        self.0.embed_documents(texts).await
    }

    async fn embed_query(&self, text: &str) -> Result<Vec<f32>> {
        self.0.embed_query(text).await
    }
}
