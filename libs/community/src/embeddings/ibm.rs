//! IBM watsonx.ai embeddings, from `{service_url}/ml/v1/text/embeddings?version=…`.
//!
//! The body is `{"inputs": [...], "model_id": ..., "project_id": ...}` and
//! the reply `{"results": [{"embedding": [...]}, ...]}` in input order.
//! Authentication, scope and version work as for
//! [`ChatWatsonx`](crate::chat_models::ChatWatsonx).

use async_trait::async_trait;
use langchain_core::{Embeddings, Error, Result};
use langchain_http::{HttpClient, HttpConfig};
use serde::{Deserialize, Serialize};

use crate::chat_models::ibm::{DEFAULT_VERSION, checked_version, service_url_from_env};
pub use crate::chat_models::ibm::{WatsonxAuth, WatsonxScope};
use crate::native::in_batches;

const PATH: &str = "/ml/v1/text/embeddings";
const DEFAULT_BATCH_SIZE: usize = 100;

/// watsonx.ai embeddings, for example `ibm/slate-125m-english-rtrvr-v2`.
/// Texts are sent 100 per request by default, a few requests at a time.
#[derive(Clone)]
pub struct WatsonxEmbeddings {
    http: HttpClient,
    model: String,
    scope: WatsonxScope,
    version: String,
    truncate_input_tokens: Option<u32>,
    batch_size: usize,
}

#[derive(Serialize)]
struct WireRequest<'a> {
    inputs: &'a [String],
    model_id: &'a str,
    #[serde(skip_serializing_if = "Option::is_none")]
    project_id: Option<&'a str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    space_id: Option<&'a str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    parameters: Option<Parameters>,
}

#[derive(Serialize)]
struct Parameters {
    truncate_input_tokens: u32,
}

#[derive(Deserialize)]
struct WireResponse {
    results: Vec<Item>,
}

#[derive(Deserialize)]
struct Item {
    embedding: Vec<f32>,
}

impl WatsonxEmbeddings {
    /// Creates embeddings at the region's `service_url`.
    pub fn new(
        model: impl Into<String>,
        service_url: &str,
        scope: WatsonxScope,
        auth: &WatsonxAuth,
    ) -> Result<Self> {
        Self::with_config(model, scope, auth, HttpConfig::new(service_url))
    }

    /// Creates embeddings from the same variables as
    /// [`ChatWatsonx::from_env`](crate::chat_models::ChatWatsonx::from_env).
    pub fn from_env(model: impl Into<String>) -> Result<Self> {
        let url = service_url_from_env()?;
        Self::new(model, &url, WatsonxScope::from_env()?, &WatsonxAuth::from_env()?)
    }

    /// Creates embeddings with custom limits; `config.base_url` is the service URL.
    pub fn with_config(
        model: impl Into<String>,
        scope: WatsonxScope,
        auth: &WatsonxAuth,
        config: HttpConfig,
    ) -> Result<Self> {
        scope.field()?;
        Ok(Self {
            http: auth.client(config)?,
            model: model.into(),
            scope,
            version: DEFAULT_VERSION.to_owned(),
            truncate_input_tokens: None,
            batch_size: DEFAULT_BATCH_SIZE,
        })
    }

    /// Uses another API version date, in `YYYY-MM-DD` form.
    pub fn with_version(mut self, version: &str) -> Result<Self> {
        self.version = checked_version(version)?.to_owned();
        Ok(self)
    }

    /// Cuts each text to this many tokens instead of failing on long ones.
    #[must_use]
    pub fn with_truncate_input_tokens(mut self, tokens: u32) -> Self {
        self.truncate_input_tokens = Some(tokens);
        self
    }

    /// Sends at most this many texts per request.
    #[must_use]
    pub fn with_batch_size(mut self, batch_size: usize) -> Self {
        self.batch_size = batch_size.max(1);
        self
    }

    async fn embed(&self, inputs: &[String]) -> Result<Vec<Vec<f32>>> {
        let (project_id, space_id) = match &self.scope {
            WatsonxScope::Project(id) => (Some(id.as_str()), None),
            WatsonxScope::Space(id) => (None, Some(id.as_str())),
        };
        let body = WireRequest {
            inputs,
            model_id: &self.model,
            project_id,
            space_id,
            parameters: self
                .truncate_input_tokens
                .map(|truncate_input_tokens| Parameters { truncate_input_tokens }),
        };
        let path = format!("{PATH}?version={}", self.version);
        let response: WireResponse = self.http.post_json(&path, &body).await?;
        if response.results.len() != inputs.len() {
            return Err(Error::Parse("the response does not cover every input".into()));
        }
        Ok(response.results.into_iter().map(|item| item.embedding).collect())
    }
}

#[async_trait]
impl Embeddings for WatsonxEmbeddings {
    async fn embed_documents(&self, texts: &[String]) -> Result<Vec<Vec<f32>>> {
        in_batches(texts, self.batch_size, |batch| self.embed(batch)).await
    }

    async fn embed_query(&self, text: &str) -> Result<Vec<f32>> {
        self.embed(&[text.to_owned()])
            .await?
            .pop()
            .ok_or_else(|| Error::Parse("embedding provider returned no vector".into()))
    }
}
