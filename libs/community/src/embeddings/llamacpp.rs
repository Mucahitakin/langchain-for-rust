//! Embeddings served by llama.cpp's `llama-server`, started with
//! `--embeddings`. The server needs no key unless it was started with
//! `--api-key`.

use langchain_core::{Result, SecretString};
use langchain_openai::{HttpConfig, OpenAiEmbeddings};

use crate::chat_models::llamacpp::{COMPAT, DEFAULT_BASE_URL, key_or_empty};
use crate::compat::openai_embeddings;

openai_embeddings! {
    /// Embeddings from `llama-server`. Large inputs are sent in concurrent
    /// batches.
    LlamaCppEmbeddings
}

impl LlamaCppEmbeddings {
    /// Creates embeddings for a server at [`DEFAULT_BASE_URL`] without a key.
    pub fn new(model: impl Into<String>) -> Result<Self> {
        Self::with_config(model, None, HttpConfig::new(DEFAULT_BASE_URL))
    }

    /// Creates embeddings for a server at another address, or one that needs
    /// a key. The base URL includes `/v1`.
    pub fn with_config(
        model: impl Into<String>,
        api_key: Option<&SecretString>,
        config: HttpConfig,
    ) -> Result<Self> {
        OpenAiEmbeddings::compatible(model, &key_or_empty(api_key), config, COMPAT).map(Self)
    }
}
