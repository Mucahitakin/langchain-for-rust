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
        Self::with_config(model, api_key, HttpConfig::new(BASE_URL))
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
