//! Voyage AI embeddings, from `https://api.voyageai.com/v1/embeddings` with
//! the key from `VOYAGE_API_KEY`.
//!
//! Voyage's API is its own, not OpenAI's. Documents are embedded with
//! `input_type: document` and queries with `input_type: query`, which makes
//! the service prepend a retrieval prompt suited to each.

use async_trait::async_trait;
use langchain_core::{Embeddings, Error, Result, SecretString};
use langchain_http::{HttpClient, HttpConfig};
use serde::Serialize;

use crate::native::{EmbeddingList, client, in_batches};

pub(crate) const PROVIDER: &str = "voyageai";
pub(crate) const API_KEY_VARIABLE: &str = "VOYAGE_API_KEY";
pub(crate) const BASE_URL: &str = "https://api.voyageai.com/v1";
const PATH: &str = "/embeddings";
const DEFAULT_BATCH_SIZE: usize = 128;

/// Voyage AI embeddings, for example `voyage-3.5` or `voyage-code-3`. Texts
/// are sent 128 per request by default, several requests at a time.
#[derive(Clone)]
pub struct VoyageEmbeddings {
    http: HttpClient,
    model: String,
    output_dimension: Option<u32>,
    truncation: Option<bool>,
    batch_size: usize,
}

#[derive(Serialize)]
struct WireRequest<'a> {
    input: &'a [String],
    model: &'a str,
    input_type: &'static str,
    #[serde(skip_serializing_if = "Option::is_none")]
    output_dimension: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    truncation: Option<bool>,
}

impl VoyageEmbeddings {
    /// Creates embeddings with default settings.
    pub fn new(model: impl Into<String>, api_key: &SecretString) -> Result<Self> {
        Self::with_config(model, api_key, HttpConfig::new(BASE_URL))
    }

    /// Creates embeddings with the key from `VOYAGE_API_KEY`.
    pub fn from_env(model: impl Into<String>) -> Result<Self> {
        Self::new(model, &SecretString::from_env(API_KEY_VARIABLE)?)
    }

    /// Creates embeddings with a custom endpoint or limits.
    pub fn with_config(
        model: impl Into<String>,
        api_key: &SecretString,
        config: HttpConfig,
    ) -> Result<Self> {
        Ok(Self {
            http: client(PROVIDER, api_key, config)?,
            model: model.into(),
            output_dimension: None,
            truncation: None,
            batch_size: DEFAULT_BATCH_SIZE,
        })
    }

    /// Asks for vectors of this size (256, 512, 1024 or 2048) on models
    /// that offer several.
    #[must_use]
    pub fn with_output_dimension(mut self, dimension: u32) -> Self {
        self.output_dimension = Some(dimension);
        self
    }

    /// Whether too long texts are shortened (the service default) or fail.
    #[must_use]
    pub fn with_truncation(mut self, truncation: bool) -> Self {
        self.truncation = Some(truncation);
        self
    }

    /// Sends at most this many texts per request (at most 1000; the
    /// service also limits the tokens of a request).
    #[must_use]
    pub fn with_batch_size(mut self, batch_size: usize) -> Self {
        self.batch_size = batch_size.clamp(1, 1000);
        self
    }

    async fn embed(&self, input: &[String], input_type: &'static str) -> Result<Vec<Vec<f32>>> {
        let body = WireRequest {
            input,
            model: &self.model,
            input_type,
            output_dimension: self.output_dimension,
            truncation: self.truncation,
        };
        let response: EmbeddingList = self.http.post_json(PATH, &body).await?;
        response.into_vectors(input.len())
    }
}

#[async_trait]
impl Embeddings for VoyageEmbeddings {
    async fn embed_documents(&self, texts: &[String]) -> Result<Vec<Vec<f32>>> {
        in_batches(texts, self.batch_size, |batch| self.embed(batch, "document")).await
    }

    async fn embed_query(&self, text: &str) -> Result<Vec<f32>> {
        self.embed(&[text.to_owned()], "query")
            .await?
            .pop()
            .ok_or_else(|| Error::Parse("embedding provider returned no vector".into()))
    }
}
