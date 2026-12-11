//! Embeddings.

use async_trait::async_trait;
use langchain_core::{Embeddings, Error, Result};
use langchain_http::{HttpClient, HttpConfig};
use serde::{Deserialize, Serialize};

use crate::{BASE_URL, PROVIDER};

/// Requests run one after another because the local model is the bottleneck.
const BATCH_SIZE: usize = 64;

/// Embeddings served by Ollama. Text longer than the model's context is an
/// error instead of being silently cut.
#[derive(Clone)]
pub struct OllamaEmbeddings {
    http: HttpClient,
    model: String,
}

#[derive(Serialize)]
struct WireRequest<'a> {
    model: &'a str,
    input: &'a [String],
    truncate: bool,
}

#[derive(Deserialize)]
struct WireResponse {
    embeddings: Vec<Vec<f32>>,
}

impl OllamaEmbeddings {
    /// Creates embeddings served on this machine's default port.
    pub fn new(model: impl Into<String>) -> Result<Self> {
        Self::with_config(model, crate::http_config(BASE_URL))
    }

    /// Creates embeddings with a custom endpoint or limits.
    pub fn with_config(model: impl Into<String>, config: HttpConfig) -> Result<Self> {
        Ok(Self { http: HttpClient::new(PROVIDER, config)?, model: model.into() })
    }
}

#[async_trait]
impl Embeddings for OllamaEmbeddings {
    async fn embed_documents(&self, texts: &[String]) -> Result<Vec<Vec<f32>>> {
        let mut vectors = Vec::with_capacity(texts.len());
        for input in texts.chunks(BATCH_SIZE) {
            let body = WireRequest { model: &self.model, input, truncate: false };
            let response: WireResponse = self.http.post_json("/api/embed", &body).await?;
            if response.embeddings.len() != input.len() {
                return Err(Error::Parse("the response does not cover every input".into()));
            }
            vectors.extend(response.embeddings);
        }
        Ok(vectors)
    }
}
