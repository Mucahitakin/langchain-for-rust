//! `batchEmbedContents`.

use async_trait::async_trait;
use futures::{StreamExt, TryStreamExt, stream};
use langchain_core::{Embeddings, Error, Result, SecretString};
use langchain_http::{HttpClient, HttpConfig};
use serde::{Deserialize, Serialize};

use crate::{BASE_URL, api_key_from_env, client, model_name};

/// The API's limit on requests per batch.
const BATCH_SIZE: usize = 100;
const MAX_CONCURRENCY: usize = 4;

/// What the vectors will be used for; the model tunes them to it.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "SCREAMING_SNAKE_CASE")]
#[non_exhaustive]
pub enum TaskType {
    /// A search query matched against documents.
    RetrievalQuery,
    /// A document to be found by search.
    RetrievalDocument,
    /// Comparing texts with each other.
    SemanticSimilarity,
    /// Input to a classifier.
    Classification,
    /// Grouping texts by similarity.
    Clustering,
    /// A question to be matched against answers.
    QuestionAnswering,
    /// A statement to be matched against evidence.
    FactVerification,
    /// A natural-language query matched against code.
    CodeRetrievalQuery,
}

/// Gemini embeddings, for example `gemini-embedding-001`. Large inputs are
/// sent in concurrent batches.
///
/// Without [`with_task_type`](Self::with_task_type), documents are embedded
/// for retrieval and [`Embeddings::embed_query`] embeds a retrieval query.
#[derive(Clone)]
pub struct GoogleGenerativeAiEmbeddings {
    http: HttpClient,
    model: String,
    task_type: Option<TaskType>,
    dimensions: Option<u32>,
}

#[derive(Serialize)]
struct WireRequest<'a> {
    requests: Vec<EmbedRequest<'a>>,
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct EmbedRequest<'a> {
    model: &'a str,
    content: Content<'a>,
    task_type: TaskType,
    #[serde(skip_serializing_if = "Option::is_none")]
    output_dimensionality: Option<u32>,
}

#[derive(Serialize)]
struct Content<'a> {
    parts: [Part<'a>; 1],
}

#[derive(Serialize)]
struct Part<'a> {
    text: &'a str,
}

#[derive(Deserialize)]
struct WireResponse {
    #[serde(default)]
    embeddings: Vec<Item>,
}

#[derive(Deserialize)]
struct Item {
    values: Vec<f32>,
}

impl GoogleGenerativeAiEmbeddings {
    /// Creates embeddings with default settings. A `models/` prefix is accepted.
    pub fn new(model: impl Into<String>, api_key: &SecretString) -> Result<Self> {
        Self::with_config(model, api_key, HttpConfig::new(BASE_URL))
    }

    /// Creates embeddings with the key from `GOOGLE_API_KEY`, or else `GEMINI_API_KEY`.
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
            http: client(api_key, config)?,
            model: model_name(model)?,
            task_type: None,
            dimensions: None,
        })
    }

    /// Uses one task type for documents and queries alike, except that
    /// [`TaskType::RetrievalDocument`] still embeds queries as queries.
    #[must_use]
    pub fn with_task_type(mut self, task_type: TaskType) -> Self {
        self.task_type = Some(task_type);
        self
    }

    /// Asks for shorter vectors, if the model supports it.
    #[must_use]
    pub fn with_dimensions(mut self, dimensions: u32) -> Self {
        self.dimensions = Some(dimensions);
        self
    }

    async fn embed_batch(&self, texts: &[String], task_type: TaskType) -> Result<Vec<Vec<f32>>> {
        let model = format!("models/{}", self.model);
        let requests = texts
            .iter()
            .map(|text| EmbedRequest {
                model: &model,
                content: Content { parts: [Part { text }] },
                task_type,
                output_dimensionality: self.dimensions,
            })
            .collect();
        let path = format!("/{model}:batchEmbedContents");
        let response: WireResponse = self.http.post_json(&path, &WireRequest { requests }).await?;
        if response.embeddings.len() != texts.len() {
            return Err(Error::Parse("the response does not cover every input".into()));
        }
        Ok(response.embeddings.into_iter().map(|item| item.values).collect())
    }

    async fn embed(&self, texts: &[String], task_type: TaskType) -> Result<Vec<Vec<f32>>> {
        let batches: Vec<_> =
            texts.chunks(BATCH_SIZE).map(|b| self.embed_batch(b, task_type)).collect();
        let vectors: Vec<_> = stream::iter(batches).buffered(MAX_CONCURRENCY).try_collect().await?;
        Ok(vectors.into_iter().flatten().collect())
    }
}

#[async_trait]
impl Embeddings for GoogleGenerativeAiEmbeddings {
    async fn embed_documents(&self, texts: &[String]) -> Result<Vec<Vec<f32>>> {
        self.embed(texts, self.task_type.unwrap_or(TaskType::RetrievalDocument)).await
    }

    async fn embed_query(&self, text: &str) -> Result<Vec<f32>> {
        let task_type = match self.task_type {
            None | Some(TaskType::RetrievalDocument) => TaskType::RetrievalQuery,
            Some(other) => other,
        };
        self.embed(&[text.to_owned()], task_type)
            .await?
            .pop()
            .ok_or_else(|| Error::Parse("embedding provider returned no vector".into()))
    }
}
