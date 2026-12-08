//! Workers AI reranker, like Python's `CloudflareWorkersAIReranker`.
//!
//! `POST /accounts/{account_id}/ai/run/{model}` with `{"query", "contexts":
//! [{"text"}], "top_k"?}`; the reply's `result.response` lists `{"id",
//! "score"}`, which come back sorted by score, highest first. As a
//! [`DocumentCompressor`](langchain_core::DocumentCompressor) (through
//! [`Reranker`]) the documents also get their score as `relevance_score`
//! metadata.

use std::fmt;
use std::time::Duration;

use async_trait::async_trait;
use langchain_core::documents::RerankResult;
use langchain_core::{Error, Reranker, Result, SecretString};
use langchain_http::{HttpClient, HttpConfig};
use serde_json::{Map, Value, json};

use crate::common::{
    account_from_env, apply_reject_if_busy, check_account_id, check_model, check_token, env,
    envelope_result,
};
use crate::{AI_API_TOKEN_VARIABLE, AI_GATEWAY_VARIABLE, API_BASE_URL};

const PROVIDER: &str = "cloudflare";
const DEFAULT_MODEL: &str = "@cf/baai/bge-reranker-base";

/// Reranks texts for a query with a Workers AI model
/// (`@cf/baai/bge-reranker-base` by default).
#[derive(Clone)]
pub struct CloudflareWorkersAIReranker {
    http: HttpClient,
    account_id: String,
    model: String,
    top_k: Option<usize>,
    reject_if_busy: bool,
}

impl fmt::Debug for CloudflareWorkersAIReranker {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("CloudflareWorkersAIReranker")
            .field("account_id", &self.account_id)
            .field("model", &self.model)
            .field("top_k", &self.top_k)
            .finish_non_exhaustive()
    }
}

impl CloudflareWorkersAIReranker {
    /// A reranker of the account `account_id`, with a 60 second deadline as
    /// in Python.
    pub fn new(account_id: &str, api_token: &SecretString) -> Result<Self> {
        let mut config = HttpConfig::new(API_BASE_URL);
        config.timeout = Duration::from_secs(60);
        Self::with_config(account_id, api_token, config)
    }

    /// Reads `CF_ACCOUNT_ID`, `CF_AI_API_TOKEN` and, when set, `AI_GATEWAY`.
    pub fn from_env() -> Result<Self> {
        let token = SecretString::from_env(AI_API_TOKEN_VARIABLE)?;
        let reranker = Self::new(&account_from_env()?, &token)?;
        match env(AI_GATEWAY_VARIABLE) {
            Some(id) => reranker.with_ai_gateway(&id),
            None => Ok(reranker),
        }
    }

    /// Uses another API root (`config.base_url`) or other limits.
    pub fn with_config(
        account_id: &str,
        api_token: &SecretString,
        config: HttpConfig,
    ) -> Result<Self> {
        let token = check_token(
            api_token,
            "a Cloudflare API token must be given, or set in CF_AI_API_TOKEN",
        )?;
        let http =
            HttpClient::new(PROVIDER, config)?.with_secret("authorization", "Bearer ", &token)?;
        Ok(Self {
            http,
            account_id: check_account_id(account_id)?,
            model: DEFAULT_MODEL.to_owned(),
            top_k: None,
            reject_if_busy: false,
        })
    }

    /// Uses another reranking model.
    pub fn with_model(mut self, model: &str) -> Result<Self> {
        self.model = check_model(model)?;
        Ok(self)
    }

    /// Returns at most `top_k` results (all by default).
    #[must_use]
    pub fn with_top_k(mut self, top_k: usize) -> Self {
        self.top_k = Some(top_k);
        self
    }

    /// Asks Workers AI to reject requests with HTTP 429 instead of queueing
    /// them (`options.rejectIfBusy`).
    #[must_use]
    pub fn with_reject_if_busy(mut self, reject: bool) -> Self {
        self.reject_if_busy = reject;
        self
    }

    /// Routes requests through an AI Gateway (`cf-aig-gateway-id`).
    pub fn with_ai_gateway(mut self, gateway_id: &str) -> Result<Self> {
        self.http = self.http.with_header("cf-aig-gateway-id", gateway_id)?;
        Ok(self)
    }

    /// Ranks `documents` for `query`, keeping at most `top_k`, highest score
    /// first; `relevance_score` holds the model's `score`.
    pub async fn rerank_top_k(
        &self,
        query: &str,
        documents: &[&str],
        top_k: Option<usize>,
    ) -> Result<Vec<RerankResult>> {
        if documents.is_empty() {
            return Ok(Vec::new());
        }
        let contexts: Vec<Value> = documents.iter().map(|text| json!({"text": text})).collect();
        let mut body = Map::new();
        body.insert("query".into(), json!(query));
        body.insert("contexts".into(), Value::Array(contexts));
        if let Some(top_k) = top_k {
            body.insert("top_k".into(), json!(top_k));
        }
        apply_reject_if_busy(&mut body, self.reject_if_busy);
        let path = format!("/accounts/{}/ai/run/{}", self.account_id, self.model);
        let reply: Value = self.http.post_json(&path, &Value::Object(body)).await?;
        // Python's `_extract_response_data`.
        let result = if reply.get("result").is_some() {
            envelope_result(PROVIDER, reply.clone())?
        } else {
            reply.clone()
        };
        let items = match result.get("response") {
            Some(response) => response.clone(),
            None => reply.get("response").cloned().unwrap_or(result),
        };
        let items = items
            .as_array()
            .ok_or_else(|| Error::Parse("the Workers AI reply has no ranking".into()))?;
        let mut results = items
            .iter()
            .map(|item| {
                let index = item.get("id").and_then(Value::as_u64);
                let score = item.get("score").and_then(Value::as_f64);
                match (index, score) {
                    (Some(index), Some(score)) => Ok(RerankResult {
                        index: usize::try_from(index).unwrap_or(usize::MAX),
                        relevance_score: score,
                    }),
                    _ => Err(Error::Parse(format!("unexpected ranking item: {item}"))),
                }
            })
            .collect::<Result<Vec<_>>>()?;
        results.sort_by(|a, b| b.relevance_score.total_cmp(&a.relevance_score));
        Ok(results)
    }
}

#[async_trait]
impl Reranker for CloudflareWorkersAIReranker {
    async fn rerank(&self, query: &str, documents: &[&str]) -> Result<Vec<RerankResult>> {
        self.rerank_top_k(query, documents, self.top_k).await
    }
}
