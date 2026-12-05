//! Rerank API v2.

use async_trait::async_trait;
use langchain_core::documents::{RerankResult, Reranker};
use langchain_core::{Result, SecretString};
use langchain_http::{HttpClient, HttpConfig};
use serde::{Deserialize, Serialize};

use crate::{BASE_URL, api_key_from_env, client};

const PATH: &str = "/v2/rerank";
const DEFAULT_MODEL: &str = "rerank-v3.5";
const DEFAULT_TOP_N: usize = 3;

/// Reranks documents with a Cohere model, `rerank-v3.5` unless set otherwise,
/// keeping the best 3 by default.
///
/// As a [`DocumentCompressor`](langchain_core::DocumentCompressor) it returns
/// the kept documents with their score in the metadata under
/// [`RELEVANCE_SCORE`](langchain_core::documents::RELEVANCE_SCORE).
#[derive(Clone)]
pub struct CohereRerank {
    http: HttpClient,
    model: String,
    top_n: Option<usize>,
    max_tokens_per_doc: Option<u32>,
}

#[derive(Serialize)]
struct WireRequest<'a> {
    model: &'a str,
    query: &'a str,
    documents: &'a [&'a str],
    #[serde(skip_serializing_if = "Option::is_none")]
    top_n: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    max_tokens_per_doc: Option<u32>,
}

#[derive(Deserialize)]
struct WireResponse {
    results: Vec<WireResult>,
}

#[derive(Deserialize)]
struct WireResult {
    index: usize,
    relevance_score: f64,
}

impl CohereRerank {
    /// Creates a reranker with default settings.
    pub fn new(api_key: &SecretString) -> Result<Self> {
        Self::with_config(api_key, HttpConfig::new(BASE_URL))
    }

    /// Creates a reranker with the key from `CO_API_KEY` or `COHERE_API_KEY`.
    pub fn from_env() -> Result<Self> {
        Self::new(&api_key_from_env()?)
    }

    /// Creates a reranker with a custom endpoint or limits.
    pub fn with_config(api_key: &SecretString, config: HttpConfig) -> Result<Self> {
        Ok(Self {
            http: client(config, api_key)?,
            model: DEFAULT_MODEL.into(),
            top_n: Some(DEFAULT_TOP_N),
            max_tokens_per_doc: None,
        })
    }

    /// Uses another model, such as `rerank-multilingual-v3.0`.
    #[must_use]
    pub fn with_model(mut self, model: impl Into<String>) -> Self {
        self.model = model.into();
        self
    }

    /// Keeps the best `top_n` documents; `None` keeps them all, reordered.
    #[must_use]
    pub fn with_top_n(mut self, top_n: Option<usize>) -> Self {
        self.top_n = top_n;
        self
    }

    /// Truncates each document to this many tokens (the service default is 4096).
    #[must_use]
    pub fn with_max_tokens_per_doc(mut self, max_tokens: u32) -> Self {
        self.max_tokens_per_doc = Some(max_tokens);
        self
    }
}

#[async_trait]
impl Reranker for CohereRerank {
    async fn rerank(&self, query: &str, documents: &[&str]) -> Result<Vec<RerankResult>> {
        let body = WireRequest {
            model: &self.model,
            query,
            documents,
            top_n: self.top_n,
            max_tokens_per_doc: self.max_tokens_per_doc,
        };
        let response: WireResponse = self.http.post_json(PATH, &body).await?;
        Ok(response
            .results
            .into_iter()
            .map(|r| RerankResult { index: r.index, relevance_score: r.relevance_score })
            .collect())
    }
}
