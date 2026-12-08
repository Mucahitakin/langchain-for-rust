//! AI Search (formerly AutoRAG) retriever, like Python's
//! `CloudflareAISearchRetriever`.
//!
//! `POST /accounts/{account_id}/ai-search/instances/{instance}/search`, or
//! `.../ai-search/namespaces/{namespace}/instances/{instance}/search` for a
//! namespace other than `default`, with `{"query", "ai_search_options"?}`.
//! Each returned chunk becomes a document whose metadata is the item's own
//! metadata plus `id`, `score`, `type`, `filename`, `timestamp`,
//! `scoring_details` and `instance_id`.

use std::fmt;

use async_trait::async_trait;
use langchain_core::{Document, Error, Result, Retriever, SecretString};
use langchain_http::{HttpClient, HttpConfig};
use serde_json::{Map, Value, json};

use crate::common::{
    account_from_env, check_account_id, check_segment, check_token, env, envelope_result,
};
use crate::{API_BASE_URL, API_TOKEN_VARIABLE};

const PROVIDER: &str = "cloudflare";
/// Results returned unless set otherwise.
pub const AI_SEARCH_DEFAULT_K: usize = 10;
/// Most results one search returns.
pub const AI_SEARCH_MAX_NUM_RESULTS: usize = 50;
const TOKEN_VARIABLE: &str = "CF_AI_SEARCH_API_TOKEN";
const INSTANCE_VARIABLE: &str = "CF_AI_SEARCH_INSTANCE_NAME";
const NAMESPACE_VARIABLE: &str = "CF_AI_SEARCH_NAMESPACE";

/// Search settings, sent in `ai_search_options` when set.
#[derive(Debug, Clone, PartialEq)]
pub struct AiSearchOptions {
    /// Results to return, 1 to 50 (`retrieval.max_num_results`).
    pub k: usize,
    /// `retrieval.retrieval_type`: `vector`, `keyword` or `hybrid`.
    pub retrieval_type: Option<String>,
    /// `retrieval.match_threshold`.
    pub match_threshold: Option<f64>,
    /// `retrieval.filters`.
    pub filters: Option<Value>,
    /// `retrieval.boost_by`.
    pub boost_by: Option<Value>,
    /// `retrieval.fusion_method`: `max` or `rrf`.
    pub fusion_method: Option<String>,
    /// `retrieval.keyword_match_mode`: `and` or `or`.
    pub keyword_match_mode: Option<String>,
    /// `retrieval.context_expansion`.
    pub context_expansion: Option<u32>,
    /// `retrieval.return_on_failure`.
    pub return_on_failure: Option<bool>,
    /// `query_rewrite.enabled`.
    pub rewrite_query: Option<bool>,
    /// `query_rewrite.model`.
    pub rewrite_model: Option<String>,
    /// `query_rewrite.rewrite_prompt`.
    pub rewrite_prompt: Option<String>,
    /// `reranking.enabled`.
    pub reranking: Option<bool>,
    /// `reranking.model`.
    pub rerank_model: Option<String>,
    /// `reranking.match_threshold`.
    pub rerank_match_threshold: Option<f64>,
    /// `cache.enabled`.
    pub cache: Option<bool>,
    /// `cache.cache_threshold`, such as `close_enough`.
    pub cache_threshold: Option<String>,
    /// Raw options merged (deeply) over the ones above.
    pub extra: Map<String, Value>,
}

impl Default for AiSearchOptions {
    fn default() -> Self {
        Self {
            k: AI_SEARCH_DEFAULT_K,
            retrieval_type: None,
            match_threshold: None,
            filters: None,
            boost_by: None,
            fusion_method: None,
            keyword_match_mode: None,
            context_expansion: None,
            return_on_failure: None,
            rewrite_query: None,
            rewrite_model: None,
            rewrite_prompt: None,
            reranking: None,
            rerank_model: None,
            rerank_match_threshold: None,
            cache: None,
            cache_threshold: None,
            extra: Map::new(),
        }
    }
}

fn section(fields: Vec<(&str, Option<Value>)>) -> Option<Value> {
    let map: Map<String, Value> =
        fields.into_iter().filter_map(|(k, v)| Some((k.to_owned(), v?))).collect();
    (!map.is_empty()).then_some(Value::Object(map))
}

fn deep_merge(base: &mut Map<String, Value>, other: &Map<String, Value>) {
    for (key, value) in other {
        match (base.get_mut(key), value) {
            (Some(Value::Object(existing)), Value::Object(value)) => deep_merge(existing, value),
            _ => {
                base.insert(key.clone(), value.clone());
            }
        }
    }
}

impl AiSearchOptions {
    fn to_json(&self) -> Map<String, Value> {
        let k = self.k.clamp(1, AI_SEARCH_MAX_NUM_RESULTS);
        let text = |v: &Option<String>| v.as_ref().map(|v| json!(v));
        let mut options = Map::new();
        let sections = [
            (
                "retrieval",
                section(vec![
                    ("max_num_results", Some(json!(k))),
                    ("match_threshold", self.match_threshold.map(|v| json!(v))),
                    ("filters", self.filters.clone()),
                    ("retrieval_type", text(&self.retrieval_type)),
                    ("fusion_method", text(&self.fusion_method)),
                    ("keyword_match_mode", text(&self.keyword_match_mode)),
                    ("boost_by", self.boost_by.clone()),
                    ("context_expansion", self.context_expansion.map(|v| json!(v))),
                    ("return_on_failure", self.return_on_failure.map(|v| json!(v))),
                ]),
            ),
            (
                "query_rewrite",
                section(vec![
                    ("enabled", self.rewrite_query.map(|v| json!(v))),
                    ("model", text(&self.rewrite_model)),
                    ("rewrite_prompt", text(&self.rewrite_prompt)),
                ]),
            ),
            (
                "reranking",
                section(vec![
                    ("enabled", self.reranking.map(|v| json!(v))),
                    ("match_threshold", self.rerank_match_threshold.map(|v| json!(v))),
                    ("model", text(&self.rerank_model)),
                ]),
            ),
            (
                "cache",
                section(vec![
                    ("enabled", self.cache.map(|v| json!(v))),
                    ("cache_threshold", text(&self.cache_threshold)),
                ]),
            ),
        ];
        for (name, body) in sections {
            if let Some(body) = body {
                options.insert(name.to_owned(), body);
            }
        }
        deep_merge(&mut options, &self.extra);
        options
    }
}

/// Searches an AI Search instance.
#[derive(Clone)]
pub struct CloudflareAISearchRetriever {
    http: HttpClient,
    path: String,
    instance_name: String,
    options: AiSearchOptions,
}

impl fmt::Debug for CloudflareAISearchRetriever {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("CloudflareAISearchRetriever")
            .field("path", &self.path)
            .field("options", &self.options)
            .finish_non_exhaustive()
    }
}

impl CloudflareAISearchRetriever {
    /// Searches `instance_name` in the namespace `namespace` (`default` is
    /// the bare instance endpoint).
    pub fn new(
        account_id: &str,
        api_token: &SecretString,
        instance_name: &str,
        namespace: &str,
    ) -> Result<Self> {
        Self::with_config(
            account_id,
            api_token,
            instance_name,
            namespace,
            HttpConfig::new(API_BASE_URL),
        )
    }

    /// Reads `CF_ACCOUNT_ID`, `CF_AI_SEARCH_API_TOKEN` (else `CF_API_TOKEN`),
    /// `CF_AI_SEARCH_INSTANCE_NAME` and `CF_AI_SEARCH_NAMESPACE` (`default`
    /// when unset).
    pub fn from_env() -> Result<Self> {
        let token = env(TOKEN_VARIABLE).or_else(|| env(API_TOKEN_VARIABLE)).ok_or_else(|| {
            Error::Config(
                "an AI Search token must be set in CF_AI_SEARCH_API_TOKEN or CF_API_TOKEN".into(),
            )
        })?;
        let instance = env(INSTANCE_VARIABLE).ok_or_else(|| {
            Error::Config("an AI Search instance must be set in CF_AI_SEARCH_INSTANCE_NAME".into())
        })?;
        let namespace = env(NAMESPACE_VARIABLE).unwrap_or_else(|| "default".into());
        Self::new(&account_from_env()?, &SecretString::new(token), &instance, &namespace)
    }

    /// Uses another API root (`config.base_url`) or other limits.
    pub fn with_config(
        account_id: &str,
        api_token: &SecretString,
        instance_name: &str,
        namespace: &str,
        config: HttpConfig,
    ) -> Result<Self> {
        let account_id = check_account_id(account_id)?;
        let token = check_token(api_token, "an AI Search API token must be given")?;
        if instance_name.trim().is_empty() {
            return Err(Error::Config("an AI Search instance name must be given".into()));
        }
        let instance = check_segment("instance name", instance_name).map_err(config_error)?;
        let path = if namespace.is_empty() || namespace == "default" {
            format!("/accounts/{account_id}/ai-search/instances/{instance}/search")
        } else {
            let namespace = check_segment("namespace", namespace).map_err(config_error)?;
            format!(
                "/accounts/{account_id}/ai-search/namespaces/{namespace}/instances/{instance}/search"
            )
        };
        let http =
            HttpClient::new(PROVIDER, config)?.with_secret("authorization", "Bearer ", &token)?;
        Ok(Self { http, path, instance_name: instance, options: AiSearchOptions::default() })
    }

    /// Replaces the search settings.
    #[must_use]
    pub fn with_options(mut self, options: AiSearchOptions) -> Self {
        self.options = options;
        self
    }

    /// Searches with `k` results instead of the configured number.
    pub async fn retrieve_k(&self, query: &str, k: usize) -> Result<Vec<Document>> {
        let options = AiSearchOptions { k, ..self.options.clone() };
        self.search(query, &options).await
    }

    async fn search(&self, query: &str, options: &AiSearchOptions) -> Result<Vec<Document>> {
        let mut body = Map::new();
        body.insert("query".into(), json!(query));
        let options = options.to_json();
        if !options.is_empty() {
            body.insert("ai_search_options".into(), Value::Object(options));
        }
        let reply: Value = self.http.post_json(&self.path, &Value::Object(body)).await?;
        let chunks = if reply.get("result").is_some() {
            envelope_result(PROVIDER, reply)?.get("chunks").cloned()
        } else {
            reply.get("chunks").cloned()
        };
        let chunks = match chunks {
            Some(Value::Array(chunks)) => chunks,
            _ => Vec::new(),
        };
        Ok(chunks.iter().map(|chunk| self.document(chunk)).collect())
    }

    fn document(&self, chunk: &Value) -> Document {
        let item = chunk.get("item").filter(|i| i.is_object());
        let field = |value: Option<&Value>| value.cloned().unwrap_or(Value::Null);
        let mut metadata = item
            .and_then(|i| i.get("metadata"))
            .and_then(Value::as_object)
            .cloned()
            .unwrap_or_default();
        for (key, value) in [
            ("id", field(chunk.get("id"))),
            ("score", field(chunk.get("score"))),
            ("type", field(chunk.get("type"))),
            ("filename", field(item.and_then(|i| i.get("key")))),
            ("timestamp", field(item.and_then(|i| i.get("timestamp")))),
            ("scoring_details", field(chunk.get("scoring_details"))),
            ("instance_id", json!(self.instance_name)),
        ] {
            metadata.insert(key.to_owned(), value);
        }
        Document {
            id: None,
            page_content: chunk.get("text").and_then(Value::as_str).unwrap_or_default().to_owned(),
            metadata,
        }
    }
}

fn config_error(error: Error) -> Error {
    match error {
        Error::InvalidInput(message) => Error::Config(message),
        other => other,
    }
}

#[async_trait]
impl Retriever for CloudflareAISearchRetriever {
    async fn retrieve(&self, query: &str) -> Result<Vec<Document>> {
        self.search(query, &self.options).await
    }
}
