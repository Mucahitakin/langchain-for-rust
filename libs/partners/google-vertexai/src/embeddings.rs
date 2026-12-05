//! `predict` for text embedding models.

use async_trait::async_trait;
use futures::{StreamExt, TryStreamExt, stream};
use langchain_core::{Embeddings, Error, Result};
use langchain_google_genai::TaskType;
use langchain_http::{HttpClient, HttpConfig};
use serde::{Deserialize, Serialize};

use crate::{GoogleCredentials, Target, endpoint};

const DEFAULT_BATCH_SIZE: usize = 32;
const MAX_CONCURRENCY: usize = 4;

/// Text embeddings on Vertex AI, for example `text-embedding-005` or
/// `gemini-embedding-001`.
///
/// Texts are sent 32 per request (one for `gemini-embedding-*` models, which
/// take a single input), a few requests at a time; change it with
/// [`with_batch_size`](Self::with_batch_size). Without
/// [`with_task_type`](Self::with_task_type), documents are embedded with
/// `RETRIEVAL_DOCUMENT` and queries with `RETRIEVAL_QUERY`.
#[derive(Clone)]
pub struct VertexAiEmbeddings {
    http: HttpClient,
    model: String,
    resource: String,
    task_type: Option<TaskType>,
    dimensions: Option<u32>,
    auto_truncate: Option<bool>,
    batch_size: usize,
}

#[derive(Serialize)]
struct WireRequest<'a> {
    instances: Vec<Instance<'a>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    parameters: Option<Parameters>,
}

#[derive(Serialize)]
struct Instance<'a> {
    content: &'a str,
    task_type: TaskType,
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct Parameters {
    #[serde(skip_serializing_if = "Option::is_none")]
    output_dimensionality: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    auto_truncate: Option<bool>,
}

#[derive(Deserialize)]
struct WireResponse {
    #[serde(default)]
    predictions: Vec<Prediction>,
}

#[derive(Deserialize)]
struct Prediction {
    embeddings: Values,
}

#[derive(Deserialize)]
struct Values {
    values: Vec<f32>,
}

impl VertexAiEmbeddings {
    /// Creates embeddings in `project` at `location`.
    pub fn new(
        model: impl Into<String>,
        project: &str,
        location: &str,
        credentials: &GoogleCredentials,
    ) -> Result<Self> {
        let config = HttpConfig::new(endpoint(location)?);
        Self::with_config(model, project, location, credentials, config)
    }

    /// Creates embeddings from the environment, as
    /// [`ChatVertexAi::from_env`](crate::ChatVertexAi::from_env) does.
    pub fn from_env(model: impl Into<String>) -> Result<Self> {
        Ok(Self::from_target(Target::from_env(model.into())?))
    }

    /// Creates embeddings with custom limits or endpoint; see
    /// [`ChatVertexAi::with_config`](crate::ChatVertexAi::with_config).
    pub fn with_config(
        model: impl Into<String>,
        project: &str,
        location: &str,
        credentials: &GoogleCredentials,
        config: HttpConfig,
    ) -> Result<Self> {
        let target = Target::new(model.into(), project, location, credentials, config)?;
        Ok(Self::from_target(target))
    }

    fn from_target(target: Target) -> Self {
        let batch_size =
            if target.model.starts_with("gemini-embedding") { 1 } else { DEFAULT_BATCH_SIZE };
        Self {
            http: target.http,
            model: target.model,
            resource: target.resource,
            task_type: None,
            dimensions: None,
            auto_truncate: None,
            batch_size,
        }
    }

    /// Uses one task type for documents and queries alike, except that
    /// [`TaskType::RetrievalDocument`] still embeds queries as queries.
    #[must_use]
    pub fn with_task_type(mut self, task_type: TaskType) -> Self {
        self.task_type = Some(task_type);
        self
    }

    /// Asks for shorter vectors (`outputDimensionality`).
    #[must_use]
    pub fn with_dimensions(mut self, dimensions: u32) -> Self {
        self.dimensions = Some(dimensions);
        self
    }

    /// Whether texts over the model's input limit are cut (`autoTruncate`,
    /// on by default at the API) or rejected.
    #[must_use]
    pub fn with_auto_truncate(mut self, auto_truncate: bool) -> Self {
        self.auto_truncate = Some(auto_truncate);
        self
    }

    /// Sends at most this many texts per request.
    #[must_use]
    pub fn with_batch_size(mut self, batch_size: usize) -> Self {
        self.batch_size = batch_size.max(1);
        self
    }

    /// The model name.
    pub fn model_name(&self) -> &str {
        &self.model
    }

    async fn embed_batch(&self, texts: &[String], task_type: TaskType) -> Result<Vec<Vec<f32>>> {
        let instances = texts.iter().map(|content| Instance { content, task_type }).collect();
        let parameters =
            (self.dimensions.is_some() || self.auto_truncate.is_some()).then_some(Parameters {
                output_dimensionality: self.dimensions,
                auto_truncate: self.auto_truncate,
            });
        let path = format!("{}:predict", self.resource);
        let response: WireResponse =
            self.http.post_json(&path, &WireRequest { instances, parameters }).await?;
        if response.predictions.len() != texts.len() {
            return Err(Error::Parse("the response does not cover every input".into()));
        }
        Ok(response.predictions.into_iter().map(|p| p.embeddings.values).collect())
    }

    async fn embed(&self, texts: &[String], task_type: TaskType) -> Result<Vec<Vec<f32>>> {
        let batches: Vec<_> =
            texts.chunks(self.batch_size).map(|b| self.embed_batch(b, task_type)).collect();
        let vectors: Vec<_> = stream::iter(batches).buffered(MAX_CONCURRENCY).try_collect().await?;
        Ok(vectors.into_iter().flatten().collect())
    }
}

#[async_trait]
impl Embeddings for VertexAiEmbeddings {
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
