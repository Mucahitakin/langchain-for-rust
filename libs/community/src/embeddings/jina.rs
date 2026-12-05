//! Jina AI embeddings, from `https://api.jina.ai/v1/embeddings` with the key
//! from `JINA_API_KEY`.
//!
//! The request has Jina's own fields. With models that take a task, such as
//! `jina-embeddings-v3`, documents are embedded with `task:
//! retrieval.passage` and queries with `task: retrieval.query`; use
//! [`JinaEmbeddings::with_task`] or [`JinaEmbeddings::without_task`] for
//! other models and uses.

use async_trait::async_trait;
use langchain_core::{Embeddings, Error, Result, SecretString};
use langchain_http::{HttpClient, HttpConfig};
use serde::Serialize;

use crate::native::{EmbeddingList, client, in_batches};

pub(crate) const PROVIDER: &str = "jina";
pub(crate) const API_KEY_VARIABLE: &str = "JINA_API_KEY";
pub(crate) const BASE_URL: &str = "https://api.jina.ai/v1";
const PATH: &str = "/embeddings";
const DEFAULT_BATCH_SIZE: usize = 128;

#[derive(Debug, Clone)]
enum Task {
    /// `retrieval.passage` for documents and `retrieval.query` for queries.
    Retrieval,
    Fixed(String),
    Off,
}

/// Jina AI embeddings, for example `jina-embeddings-v3`. Texts are sent 128
/// per request by default, several requests at a time.
#[derive(Clone)]
pub struct JinaEmbeddings {
    http: HttpClient,
    model: String,
    task: Task,
    dimensions: Option<u32>,
    late_chunking: Option<bool>,
    normalized: Option<bool>,
    batch_size: usize,
}

#[derive(Serialize)]
struct WireRequest<'a> {
    model: &'a str,
    input: &'a [String],
    embedding_type: &'static str,
    #[serde(skip_serializing_if = "Option::is_none")]
    task: Option<&'a str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    dimensions: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    late_chunking: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    normalized: Option<bool>,
}

impl JinaEmbeddings {
    /// Creates embeddings with default settings.
    pub fn new(model: impl Into<String>, api_key: &SecretString) -> Result<Self> {
        Self::with_config(model, api_key, HttpConfig::new(BASE_URL))
    }

    /// Creates embeddings with the key from `JINA_API_KEY`.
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
            task: Task::Retrieval,
            dimensions: None,
            late_chunking: None,
            normalized: None,
            batch_size: DEFAULT_BATCH_SIZE,
        })
    }

    /// Uses one task for documents and queries alike, such as
    /// `text-matching`, `classification` or `separation`.
    #[must_use]
    pub fn with_task(mut self, task: impl Into<String>) -> Self {
        self.task = Task::Fixed(task.into());
        self
    }

    /// Sends no task, for models that do not take one.
    #[must_use]
    pub fn without_task(mut self) -> Self {
        self.task = Task::Off;
        self
    }

    /// Asks for shorter vectors, on models trained for it (down to 32).
    #[must_use]
    pub fn with_dimensions(mut self, dimensions: u32) -> Self {
        self.dimensions = Some(dimensions);
        self
    }

    /// Embeds the texts of a request as chunks of one long text, so each
    /// vector also reflects its neighbors. The texts of one request then
    /// share the model's context window; keep batches small enough.
    #[must_use]
    pub fn with_late_chunking(mut self, late_chunking: bool) -> Self {
        self.late_chunking = Some(late_chunking);
        self
    }

    /// Whether vectors are scaled to length 1.
    #[must_use]
    pub fn with_normalized(mut self, normalized: bool) -> Self {
        self.normalized = Some(normalized);
        self
    }

    /// Sends at most this many texts per request.
    #[must_use]
    pub fn with_batch_size(mut self, batch_size: usize) -> Self {
        self.batch_size = batch_size.max(1);
        self
    }

    async fn embed(&self, input: &[String], retrieval_task: &'static str) -> Result<Vec<Vec<f32>>> {
        let task = match &self.task {
            Task::Retrieval => Some(retrieval_task),
            Task::Fixed(task) => Some(task.as_str()),
            Task::Off => None,
        };
        let body = WireRequest {
            model: &self.model,
            input,
            embedding_type: "float",
            task,
            dimensions: self.dimensions,
            late_chunking: self.late_chunking,
            normalized: self.normalized,
        };
        let response: EmbeddingList = self.http.post_json(PATH, &body).await?;
        response.into_vectors(input.len())
    }
}

#[async_trait]
impl Embeddings for JinaEmbeddings {
    async fn embed_documents(&self, texts: &[String]) -> Result<Vec<Vec<f32>>> {
        in_batches(texts, self.batch_size, |batch| self.embed(batch, "retrieval.passage")).await
    }

    async fn embed_query(&self, text: &str) -> Result<Vec<f32>> {
        self.embed(&[text.to_owned()], "retrieval.query")
            .await?
            .pop()
            .ok_or_else(|| Error::Parse("embedding provider returned no vector".into()))
    }
}
