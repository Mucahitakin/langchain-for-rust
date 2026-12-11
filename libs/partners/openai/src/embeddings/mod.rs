//! Embeddings.

use async_trait::async_trait;
use futures::{StreamExt, TryStreamExt, stream};
use langchain_core::{Embeddings, Error, Result, SecretString};
use langchain_http::{HttpClient, HttpConfig};
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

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
    /// More body fields, LangChain's `model_kwargs`.
    extra: Map<String, Value>,
    /// Path after the base URL, with any query.
    path: String,
}

/// The body fields set by [`OpenAiEmbeddings`] itself.
const OWN_FIELDS: [&str; 4] = ["model", "input", "encoding_format", "dimensions"];

#[derive(Serialize)]
struct WireRequest<'a> {
    model: &'a str,
    input: &'a [String],
    encoding_format: &'static str,
    #[serde(skip_serializing_if = "Option::is_none")]
    dimensions: Option<u32>,
    #[serde(flatten)]
    extra: &'a Map<String, Value>,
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
        Self::with_config(model, api_key, crate::sdk_http_config(BASE_URL))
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
        Self { http, model, dimensions: None, extra: Map::new(), path }
    }

    /// Asks for shorter vectors, if the model supports it.
    #[must_use]
    pub fn with_dimensions(mut self, dimensions: u32) -> Self {
        self.dimensions = Some(dimensions);
        self
    }

    /// Adds a field to every request body, as LangChain's `model_kwargs`
    /// does, such as `user`. Fields set here are refused, as are
    /// `dimensions` (use [`with_dimensions`](Self::with_dimensions)).
    pub fn with_body_field(mut self, name: impl Into<String>, value: Value) -> Result<Self> {
        let name = name.into();
        if OWN_FIELDS.contains(&name.as_str()) {
            return Err(Error::InvalidInput(format!(
                "Parameters {{'{name}'}} should be specified explicitly. Instead they were passed in as part of `model_kwargs` parameter."
            )));
        }
        self.extra.insert(name, value);
        Ok(self)
    }

    async fn embed_batch(&self, input: &[String]) -> Result<Vec<Vec<f32>>> {
        let body = WireRequest {
            model: &self.model,
            input,
            encoding_format: "float",
            dimensions: self.dimensions,
            extra: &self.extra,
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
