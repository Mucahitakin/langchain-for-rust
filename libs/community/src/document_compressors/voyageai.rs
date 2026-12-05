//! Voyage AI reranking, from `https://api.voyageai.com/v1/rerank` with the
//! key from `VOYAGE_API_KEY`.

use async_trait::async_trait;
use langchain_core::documents::{RerankResult, Reranker};
use langchain_core::{Result, SecretString};
use langchain_http::{HttpClient, HttpConfig};
use serde::{Deserialize, Serialize};

use crate::embeddings::voyageai::{API_KEY_VARIABLE, BASE_URL, PROVIDER};
use crate::native::{Ranked, client};

const PATH: &str = "/rerank";
const DEFAULT_MODEL: &str = "rerank-2.5";

/// Reranks documents with a Voyage AI model, `rerank-2.5` unless set
/// otherwise. All documents are kept, reordered, unless
/// [`with_top_k`](Self::with_top_k) limits them.
///
/// As a [`DocumentCompressor`](langchain_core::DocumentCompressor) it returns
/// the kept documents with their score in the metadata under
/// [`RELEVANCE_SCORE`](langchain_core::documents::RELEVANCE_SCORE).
#[derive(Clone)]
pub struct VoyageRerank {
    http: HttpClient,
    model: String,
    top_k: Option<usize>,
    truncation: Option<bool>,
}

#[derive(Serialize)]
struct WireRequest<'a> {
    query: &'a str,
    documents: &'a [&'a str],
    model: &'a str,
    #[serde(skip_serializing_if = "Option::is_none")]
    top_k: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    truncation: Option<bool>,
}

#[derive(Deserialize)]
struct WireResponse {
    data: Vec<Ranked>,
}

impl VoyageRerank {
    /// Creates a reranker with default settings.
    pub fn new(api_key: &SecretString) -> Result<Self> {
        Self::with_config(api_key, HttpConfig::new(BASE_URL))
    }

    /// Creates a reranker with the key from `VOYAGE_API_KEY`.
    pub fn from_env() -> Result<Self> {
        Self::new(&SecretString::from_env(API_KEY_VARIABLE)?)
    }

    /// Creates a reranker with a custom endpoint or limits.
    pub fn with_config(api_key: &SecretString, config: HttpConfig) -> Result<Self> {
        Ok(Self {
            http: client(PROVIDER, api_key, config)?,
            model: DEFAULT_MODEL.into(),
            top_k: None,
            truncation: None,
        })
    }

    /// Uses another model, such as `rerank-2.5-lite`.
    #[must_use]
    pub fn with_model(mut self, model: impl Into<String>) -> Self {
        self.model = model.into();
        self
    }

    /// Keeps the best `top_k` documents; `None` keeps them all.
    #[must_use]
    pub fn with_top_k(mut self, top_k: Option<usize>) -> Self {
        self.top_k = top_k;
        self
    }

    /// Whether too long inputs are shortened (the service default) or fail.
    #[must_use]
    pub fn with_truncation(mut self, truncation: bool) -> Self {
        self.truncation = Some(truncation);
        self
    }
}

#[async_trait]
impl Reranker for VoyageRerank {
    async fn rerank(&self, query: &str, documents: &[&str]) -> Result<Vec<RerankResult>> {
        let body = WireRequest {
            query,
            documents,
            model: &self.model,
            top_k: self.top_k,
            truncation: self.truncation,
        };
        let response: WireResponse = self.http.post_json(PATH, &body).await?;
        Ok(response.data.into_iter().map(RerankResult::from).collect())
    }
}
