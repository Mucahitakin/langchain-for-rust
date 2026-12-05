//! Embed API v2.

use async_trait::async_trait;
use futures::{StreamExt, TryStreamExt, stream};
use langchain_core::{Embeddings, Error, Result, SecretString};
use langchain_http::{HttpClient, HttpConfig};
use serde::{Deserialize, Serialize};

use crate::{BASE_URL, api_key_from_env, client};

const PATH: &str = "/v2/embed";
/// The API takes at most 96 texts per call.
const BATCH_SIZE: usize = 96;
const MAX_CONCURRENCY: usize = 4;

/// What the vectors are for. Models from v3 on embed text differently for
/// each purpose.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum InputType {
    /// Documents to search in; used by `embed_documents` by default.
    SearchDocument,
    /// Search queries; used by `embed_query` by default.
    SearchQuery,
    /// Texts for a classifier.
    Classification,
    /// Texts to cluster.
    Clustering,
}

/// What the service does with a text longer than the model accepts.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "UPPERCASE")]
#[non_exhaustive]
pub enum Truncate {
    /// Fail the request.
    None,
    /// Drop the beginning.
    Start,
    /// Drop the end (the service default).
    End,
}

/// Cohere embeddings, such as `embed-v4.0` or `embed-english-v3.0`.
///
/// [`Embeddings::embed_documents`] sends `input_type: search_document` and
/// [`Embeddings::embed_query`] sends `search_query`, unless
/// [`with_input_type`](Self::with_input_type) fixes one for both. Texts are
/// sent 96 per request, several requests at a time.
#[derive(Clone)]
pub struct CohereEmbeddings {
    http: HttpClient,
    model: String,
    input_type: Option<InputType>,
    truncate: Option<Truncate>,
    output_dimension: Option<u32>,
}

#[derive(Serialize)]
struct WireRequest<'a> {
    model: &'a str,
    texts: &'a [String],
    input_type: InputType,
    embedding_types: [&'static str; 1],
    #[serde(skip_serializing_if = "Option::is_none")]
    truncate: Option<Truncate>,
    #[serde(skip_serializing_if = "Option::is_none")]
    output_dimension: Option<u32>,
}

#[derive(Deserialize)]
struct WireResponse {
    embeddings: Vectors,
}

#[derive(Deserialize)]
struct Vectors {
    float: Option<Vec<Vec<f32>>>,
}

impl CohereEmbeddings {
    /// Creates embeddings with default settings.
    pub fn new(model: impl Into<String>, api_key: &SecretString) -> Result<Self> {
        Self::with_config(model, api_key, HttpConfig::new(BASE_URL))
    }

    /// Creates embeddings with the key from `CO_API_KEY` or `COHERE_API_KEY`.
    pub fn from_env(model: impl Into<String>) -> Result<Self> {
        Self::new(model, &api_key_from_env()?)
    }

    /// Creates embeddings with a custom endpoint or limits.
    pub fn with_config(
        model: impl Into<String>,
        api_key: &SecretString,
        config: HttpConfig,
    ) -> Result<Self> {
        Ok(Self {
            http: client(config, api_key)?,
            model: model.into(),
            input_type: None,
            truncate: None,
            output_dimension: None,
        })
    }

    /// Uses one input type for documents and queries alike, for example
    /// [`InputType::Clustering`].
    #[must_use]
    pub fn with_input_type(mut self, input_type: InputType) -> Self {
        self.input_type = Some(input_type);
        self
    }

    /// Sets what happens to texts that are too long.
    #[must_use]
    pub fn with_truncate(mut self, truncate: Truncate) -> Self {
        self.truncate = Some(truncate);
        self
    }

    /// Asks for shorter vectors (256, 512, 1024 or 1536), on `embed-v4.0`
    /// and later.
    #[must_use]
    pub fn with_output_dimension(mut self, dimension: u32) -> Self {
        self.output_dimension = Some(dimension);
        self
    }

    async fn embed_batch(&self, texts: &[String], input_type: InputType) -> Result<Vec<Vec<f32>>> {
        let body = WireRequest {
            model: &self.model,
            texts,
            input_type: self.input_type.unwrap_or(input_type),
            embedding_types: ["float"],
            truncate: self.truncate,
            output_dimension: self.output_dimension,
        };
        let response: WireResponse = self.http.post_json(PATH, &body).await?;
        match response.embeddings.float {
            Some(vectors) if vectors.len() == texts.len() => Ok(vectors),
            _ => Err(Error::Parse("the response does not cover every input".into())),
        }
    }

    async fn embed(&self, texts: &[String], input_type: InputType) -> Result<Vec<Vec<f32>>> {
        let batches: Vec<_> =
            texts.chunks(BATCH_SIZE).map(|b| self.embed_batch(b, input_type)).collect();
        let vectors: Vec<_> = stream::iter(batches).buffered(MAX_CONCURRENCY).try_collect().await?;
        Ok(vectors.into_iter().flatten().collect())
    }
}

#[async_trait]
impl Embeddings for CohereEmbeddings {
    async fn embed_documents(&self, texts: &[String]) -> Result<Vec<Vec<f32>>> {
        self.embed(texts, InputType::SearchDocument).await
    }

    async fn embed_query(&self, text: &str) -> Result<Vec<f32>> {
        self.embed(&[text.to_owned()], InputType::SearchQuery)
            .await?
            .pop()
            .ok_or_else(|| Error::Parse("embedding provider returned no vector".into()))
    }
}
