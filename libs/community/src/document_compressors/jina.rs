//! Jina AI reranking, from `https://api.jina.ai/v1/rerank` with the key from
//! `JINA_API_KEY`.

use async_trait::async_trait;
use langchain_core::documents::{RerankResult, Reranker};
use langchain_core::{Result, SecretString};
use langchain_http::{HttpClient, HttpConfig};
use serde::{Deserialize, Serialize};

use crate::embeddings::jina::{API_KEY_VARIABLE, BASE_URL, PROVIDER};
use crate::native::{Ranked, client};

const PATH: &str = "/rerank";
const DEFAULT_MODEL: &str = "jina-reranker-v2-base-multilingual";
const DEFAULT_TOP_N: usize = 3;

/// Reranks documents with a Jina AI model,
/// `jina-reranker-v2-base-multilingual` unless set otherwise, keeping the
/// best 3 by default.
///
/// As a [`DocumentCompressor`](langchain_core::DocumentCompressor) it returns
/// the kept documents with their score in the metadata under
/// [`RELEVANCE_SCORE`](langchain_core::documents::RELEVANCE_SCORE).
#[derive(Clone)]
pub struct JinaRerank {
    http: HttpClient,
    model: String,
    top_n: Option<usize>,
}

#[derive(Serialize)]
struct WireRequest<'a> {
    model: &'a str,
    query: &'a str,
    documents: &'a [&'a str],
    #[serde(skip_serializing_if = "Option::is_none")]
    top_n: Option<usize>,
    return_documents: bool,
}

#[derive(Deserialize)]
struct WireResponse {
    results: Vec<Ranked>,
}

impl JinaRerank {
    /// Creates a reranker with default settings.
    pub fn new(api_key: &SecretString) -> Result<Self> {
        Self::with_config(api_key, HttpConfig::new(BASE_URL))
    }

    /// Creates a reranker with the key from `JINA_API_KEY`.
    pub fn from_env() -> Result<Self> {
        Self::new(&SecretString::from_env(API_KEY_VARIABLE)?)
    }

    /// Creates a reranker with a custom endpoint or limits.
    pub fn with_config(api_key: &SecretString, config: HttpConfig) -> Result<Self> {
        Ok(Self {
            http: client(PROVIDER, api_key, config)?,
            model: DEFAULT_MODEL.into(),
            top_n: Some(DEFAULT_TOP_N),
        })
    }

    /// Uses another model, such as `jina-reranker-m0`.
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
}

#[async_trait]
impl Reranker for JinaRerank {
    async fn rerank(&self, query: &str, documents: &[&str]) -> Result<Vec<RerankResult>> {
        let body = WireRequest {
            model: &self.model,
            query,
            documents,
            top_n: self.top_n,
            return_documents: false,
        };
        let response: WireResponse = self.http.post_json(PATH, &body).await?;
        Ok(response.results.into_iter().map(RerankResult::from).collect())
    }
}
