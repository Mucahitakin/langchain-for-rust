//! Embeddings.

use async_trait::async_trait;
use futures::{StreamExt, TryStreamExt, stream};
use langchain_core::{Embeddings, Error, Result, SecretString};
use langchain_http::{HttpClient, HttpConfig};
use serde::{Deserialize, Serialize};

use crate::{API_KEY_VARIABLE, BASE_URL, Compatibility, client};

pub(crate) const PATH: &str = "/embeddings";
const BATCH_SIZE: usize = 256;
const MAX_CONCURRENCY: usize = 4;

/// OpenAI embeddings, or those of a server with the same `/embeddings` API.
/// Large inputs are sent in concurrent batches.
#[derive(Clone)]
pub struct OpenAiEmbeddings {
    http: HttpClient,
    model: String,
    dimensions: Option<u32>,
    /// Path after the base URL, with any query.
    path: String,
}

#[derive(Serialize)]
struct WireRequest<'a> {
    model: &'a str,
    input: &'a [String],
    encoding_format: &'static str,
    #[serde(skip_serializing_if = "Option::is_none")]
    dimensions: Option<u32>,
}

#[derive(Deserialize)]
struct WireResponse {
    data: Vec<Item>,
}

#[derive(Deserialize)]
struct Item {
    index: usize,
    embedding: Vec<f32>,
}

impl OpenAiEmbeddings {
    /// Creates embeddings with default settings.
    pub fn new(model: impl Into<String>, api_key: &SecretString) -> Result<Self> {
        Self::with_config(model, api_key, HttpConfig::new(BASE_URL))
    }

    /// Creates embeddings with the key from `OPENAI_API_KEY`.
    pub fn from_env(model: impl Into<String>) -> Result<Self> {
        Self::new(model, &SecretString::from_env(API_KEY_VARIABLE)?)
    }

    /// Creates embeddings with a custom endpoint or limits.
    pub fn with_config(
        model: impl Into<String>,
        api_key: &SecretString,
        config: HttpConfig,
    ) -> Result<Self> {
        Self::compatible(model, api_key, config, Compatibility::openai())
    }

    /// Creates embeddings for a compatible server. Only
    /// [`Compatibility::provider`] applies here; it names the provider in errors.
    pub fn compatible(
        model: impl Into<String>,
        api_key: &SecretString,
        config: HttpConfig,
        compat: Compatibility,
    ) -> Result<Self> {
        let http = client(compat.provider, api_key, config)?;
        Ok(Self::from_parts(http, model.into(), PATH.to_owned()))
    }

    pub(crate) fn from_parts(http: HttpClient, model: String, path: String) -> Self {
        Self { http, model, dimensions: None, path }
    }

    /// Asks for shorter vectors, if the model supports it.
    #[must_use]
    pub fn with_dimensions(mut self, dimensions: u32) -> Self {
        self.dimensions = Some(dimensions);
        self
    }

    async fn embed_batch(&self, input: &[String]) -> Result<Vec<Vec<f32>>> {
        let body = WireRequest {
            model: &self.model,
            input,
            encoding_format: "float",
            dimensions: self.dimensions,
        };
        let mut response: WireResponse = self.http.post_json(&self.path, &body).await?;
        response.data.sort_by_key(|item| item.index);
        if !response.data.iter().map(|item| item.index).eq(0..input.len()) {
            return Err(Error::Parse("the response does not cover every input".into()));
        }
        Ok(response.data.into_iter().map(|item| item.embedding).collect())
    }
}

#[async_trait]
impl Embeddings for OpenAiEmbeddings {
    async fn embed_documents(&self, texts: &[String]) -> Result<Vec<Vec<f32>>> {
        let batches: Vec<_> = texts.chunks(BATCH_SIZE).map(|b| self.embed_batch(b)).collect();
        let vectors: Vec<_> = stream::iter(batches).buffered(MAX_CONCURRENCY).try_collect().await?;
        Ok(vectors.into_iter().flatten().collect())
    }
}
