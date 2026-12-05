//! Azure AI Search, through its REST API, as `AzureAISearchVectorStore` of
//! `@langchain/community`.
//!
//! [`AzureAISearchVectorStore`] reads and writes one index of a search
//! service (`https://<service>.search.windows.net`), authenticating with an
//! admin or query `api-key`. The endpoint and key are in
//! `AZURE_AISEARCH_ENDPOINT` and `AZURE_AISEARCH_KEY`.
//!
//! ```no_run
//! # async fn demo() -> langchain_core::Result<()> {
//! use std::sync::Arc;
//! use langchain_community::vectorstores::{
//!     AzureAISearchFieldType, AzureAISearchFilter, AzureAISearchVectorStore,
//! };
//! use langchain_core::{Document, VectorStore};
//! use langchain_core::testing::HashEmbeddings;
//!
//! let store = AzureAISearchVectorStore::from_env("docs", Arc::new(HashEmbeddings::new(8)))?
//!     .with_filterable_field("lang", AzureAISearchFieldType::String)?
//!     .with_filter(&AzureAISearchFilter::new().eq("lang", "en"))?;
//! store.add_documents(vec![Document::new("hello").with_metadata("lang", "en")]).await?;
//! let hits = store.similarity_search("hello", 4, None).await?;
//! # Ok(())
//! # }
//! ```

use std::fmt::Write as _;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use async_trait::async_trait;
use langchain_core::vectorstores::{Filter, ScoredDocument, ScoredVector, VectorCandidates};
use langchain_core::{Document, Embeddings, Error, Result, SecretString, VectorStore};
use langchain_http::{HttpClient, HttpConfig};
use serde::Deserialize;
use serde::de::IgnoredAny;
use serde_json::{Map, Value, json};

use super::common::{OVERFETCH, check_vector, check_vectors, fresh_id, shorten};

const PROVIDER: &str = "azure-aisearch";
/// Documents per indexing request (the service's limit is 1000).
const BATCH: usize = 1000;
/// Largest `k` and `top` asked of the service.
const MAX_TOP: usize = 1000;
/// Longest document key, in bytes.
const MAX_KEY_BYTES: usize = 1024;
/// REST API version used unless changed with
/// [`AzureAISearchVectorStore::with_api_version`].
pub const DEFAULT_API_VERSION: &str = "2024-07-01";

const ID_FIELD: &str = "id";
const CONTENT_FIELD: &str = "content";
const VECTOR_FIELD: &str = "content_vector";
const METADATA_FIELD: &str = "metadata";
const PROFILE: &str = "langchain-vector-profile";
const ALGORITHM: &str = "langchain-hnsw";
/// Semantic configuration the store creates when semantic ranking is on.
pub const DEFAULT_SEMANTIC_CONFIGURATION: &str = "langchain-semantic";

/// The metric of the HNSW profile, fixed when the index is created.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum AzureAISearchMetric {
    /// Cosine (the default).
    #[default]
    Cosine,
    /// Euclidean distance.
    Euclidean,
    /// Dot product, for normalized vectors.
    DotProduct,
}

impl AzureAISearchMetric {
    fn name(self) -> &'static str {
        match self {
            Self::Cosine => "cosine",
            Self::Euclidean => "euclidean",
            Self::DotProduct => "dotProduct",
        }
    }
}

/// How searches rank.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum AzureAISearchType {
    /// Vector search only (the default).
    #[default]
    Similarity,
    /// Vector search fused with full-text search on the query text (RRF).
    /// Searches with a vector alone stay vector searches.
    Hybrid,
    /// Hybrid search re-ranked by the semantic ranker, which the service's
    /// plan must include. Scores are then the reranker's, `0..=4`.
    SemanticHybrid,
}

/// The type of a filterable field (see
/// [`AzureAISearchVectorStore::with_filterable_field`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AzureAISearchFieldType {
    /// `Edm.String`.
    String,
    /// `Edm.Int64`.
    Int64,
    /// `Edm.Double`.
    Double,
    /// `Edm.Boolean`.
    Boolean,
    /// `Collection(Edm.String)`.
    StringCollection,
}

impl AzureAISearchFieldType {
    fn name(self) -> &'static str {
        match self {
            Self::String => "Edm.String",
            Self::Int64 => "Edm.Int64",
            Self::Double => "Edm.Double",
            Self::Boolean => "Edm.Boolean",
            Self::StringCollection => "Collection(Edm.String)",
        }
    }
}

/// An OData `$filter` expression on filterable fields, applied by the
/// service before the vector search (`preFilter`). All conditions must hold.
///
/// Field names are checked, and values are written as OData literals with
/// quotes doubled, so no value can change the expression.
///
/// ```
/// use langchain_community::vectorstores::AzureAISearchFilter;
///
/// let filter = AzureAISearchFilter::new().eq("author", "O'Brien").ge("year", 2020);
/// assert_eq!(filter.to_odata().unwrap(), "author eq 'O''Brien' and year ge 2020");
/// ```
#[derive(Debug, Clone, Default, PartialEq)]
pub struct AzureAISearchFilter {
    conditions: Vec<(String, &'static str, Value)>,
}

impl AzureAISearchFilter {
    /// A filter that matches everything.
    pub fn new() -> Self {
        Self::default()
    }

    fn with(mut self, field: impl Into<String>, operator: &'static str, value: Value) -> Self {
        self.conditions.push((field.into(), operator, value));
        self
    }

    /// Requires `field` to equal `value`.
    #[must_use]
    pub fn eq(self, field: impl Into<String>, value: impl Into<Value>) -> Self {
        self.with(field, "eq", value.into())
    }

    /// Requires `field` to differ from `value`.
    #[must_use]
    pub fn ne(self, field: impl Into<String>, value: impl Into<Value>) -> Self {
        self.with(field, "ne", value.into())
    }

    /// Requires `field` to be greater than `value`.
    #[must_use]
    pub fn gt(self, field: impl Into<String>, value: impl Into<Value>) -> Self {
        self.with(field, "gt", value.into())
    }

    /// Requires `field` to be at least `value`.
    #[must_use]
    pub fn ge(self, field: impl Into<String>, value: impl Into<Value>) -> Self {
        self.with(field, "ge", value.into())
    }

    /// Requires `field` to be less than `value`.
    #[must_use]
    pub fn lt(self, field: impl Into<String>, value: impl Into<Value>) -> Self {
        self.with(field, "lt", value.into())
    }

    /// Requires `field` to be at most `value`.
    #[must_use]
    pub fn le(self, field: impl Into<String>, value: impl Into<Value>) -> Self {
        self.with(field, "le", value.into())
    }

    /// Requires `field` to equal one of `values`.
    #[must_use]
    pub fn is_in<V: Into<Value>>(
        self,
        field: impl Into<String>,
        values: impl IntoIterator<Item = V>,
    ) -> Self {
        self.with(field, "in", Value::Array(values.into_iter().map(Into::into).collect()))
    }

    /// Requires the string collection `field` to contain `value`.
    #[must_use]
    pub fn contains(self, field: impl Into<String>, value: impl Into<String>) -> Self {
        self.with(field, "any", Value::String(value.into()))
    }

    /// Whether the filter has no conditions.
    pub fn is_empty(&self) -> bool {
        self.conditions.is_empty()
    }

    /// The OData expression. Fails on bad field names and on values that
    /// are not strings, finite numbers or booleans.
    pub fn to_odata(&self) -> Result<String> {
        let mut out = String::new();
        for (field, operator, value) in &self.conditions {
            validate_field(field)?;
            if !out.is_empty() {
                out.push_str(" and ");
            }
            match (*operator, value) {
                ("in", Value::Array(items)) => {
                    let parts: Result<Vec<String>> = items
                        .iter()
                        .map(|item| Ok(format!("{field} eq {}", literal(item)?)))
                        .collect();
                    let parts = parts?;
                    if parts.is_empty() {
                        out.push_str("false");
                    } else {
                        let _ = write!(out, "({})", parts.join(" or "));
                    }
                }
                ("any", value) => {
                    let _ = write!(out, "{field}/any(t: t eq {})", literal(value)?);
                }
                (operator, value) => {
                    let _ = write!(out, "{field} {operator} {}", literal(value)?);
                }
            }
        }
        Ok(out)
    }
}

/// An OData literal: strings in single quotes with quotes doubled.
pub(crate) fn literal(value: &Value) -> Result<String> {
    match value {
        Value::String(text) => {
            if text.chars().any(char::is_control) {
                return Err(Error::InvalidInput(
                    "filter strings must not contain control characters".into(),
                ));
            }
            Ok(format!("'{}'", text.replace('\'', "''")))
        }
        Value::Bool(b) => Ok(b.to_string()),
        Value::Number(n) if n.as_f64().is_some_and(f64::is_finite) => Ok(n.to_string()),
        _ => Err(Error::InvalidInput(
            "filter values must be strings, finite numbers or booleans".into(),
        )),
    }
}

/// Field names: a letter followed by letters, digits or `_`.
fn validate_field(name: &str) -> Result<()> {
    let mut bytes = name.bytes();
    let valid = name.len() <= 128
        && bytes.next().is_some_and(|b| b.is_ascii_alphabetic())
        && bytes.all(|b| b.is_ascii_alphanumeric() || b == b'_');
    if !valid {
        return Err(Error::InvalidInput(format!(
            "Azure AI Search field names must be a letter followed by up to 127 letters, \
             digits or `_`; got {:?}",
            shorten(name)
        )));
    }
    Ok(())
}

/// Index names: lowercase letters, digits or `-`, starting and ending with
/// a letter or digit, no `--`, at most 128 characters.
fn validate_index(name: &str) -> Result<()> {
    let valid = (2..=128).contains(&name.len())
        && name.bytes().all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'-')
        && !name.starts_with('-')
        && !name.ends_with('-')
        && !name.contains("--");
    if !valid {
        return Err(Error::InvalidInput(format!(
            "Azure AI Search index names must be 2 to 128 lowercase letters, digits or `-`, \
             not starting or ending with `-` and without `--`; got {:?}",
            shorten(name)
        )));
    }
    Ok(())
}

/// A [`VectorStore`] backed by one Azure AI Search index.
///
/// The index holds `id` (the key), `content` (searchable text),
/// `content_vector` (with an HNSW profile of the configured
/// [`AzureAISearchMetric`]), `metadata` (the whole metadata as JSON text)
/// and one field per [`with_filterable_field`](Self::with_filterable_field),
/// filled from the metadata key of the same name. The first write creates
/// the index unless it exists; or call [`create_index`](Self::create_index).
/// Writes use `mergeOrUpload`, so a document whose id exists is replaced;
/// documents without an id get a random UUID. Keys may hold letters,
/// digits, `_`, `-` and `=` only, as the service requires.
///
/// # Filtering
///
/// [`with_filter`](Self::with_filter) sends an [`AzureAISearchFilter`] (or
/// [`with_odata_filter`](Self::with_odata_filter) any OData expression,
/// which you must escape yourself) with every search, applied before the
/// vector search. The closure passed to [`VectorStore::similarity_search`]
/// runs here: the store fetches `k * 4` hits, applies it and keeps the best
/// `k`.
///
/// # Scores
///
/// The service's `@search.score`, higher is closer (for cosine,
/// `1 / (1 + cosine distance)`); with [`AzureAISearchType::SemanticHybrid`]
/// the `@search.rerankerScore`.
#[derive(Clone)]
pub struct AzureAISearchVectorStore {
    http: HttpClient,
    embeddings: Arc<dyn Embeddings>,
    index: String,
    api_version: String,
    metric: AzureAISearchMetric,
    search_type: AzureAISearchType,
    semantic_configuration: String,
    fields: Vec<(String, AzureAISearchFieldType)>,
    filter: Option<String>,
    ready: Arc<AtomicBool>,
}

#[derive(Deserialize)]
struct SearchResponse {
    #[serde(default)]
    value: Vec<Map<String, Value>>,
}

#[derive(Deserialize)]
struct IndexResponse {
    #[serde(default)]
    value: Vec<IndexResult>,
}

#[derive(Deserialize)]
struct IndexResult {
    #[serde(default)]
    key: String,
    #[serde(default)]
    status: bool,
    #[serde(default, rename = "errorMessage")]
    error_message: Option<String>,
    #[serde(default, rename = "statusCode")]
    status_code: Option<u16>,
}

impl AzureAISearchVectorStore {
    /// Connects to the service at `endpoint` with an `api-key`.
    pub fn new(
        endpoint: &str,
        key: &SecretString,
        index: &str,
        embeddings: Arc<dyn Embeddings>,
    ) -> Result<Self> {
        Self::with_config(HttpConfig::new(endpoint), key, index, embeddings)
    }

    /// Connects with `AZURE_AISEARCH_ENDPOINT` and `AZURE_AISEARCH_KEY`.
    pub fn from_env(index: &str, embeddings: Arc<dyn Embeddings>) -> Result<Self> {
        let endpoint = std::env::var("AZURE_AISEARCH_ENDPOINT")
            .map_err(|_| Error::Config("AZURE_AISEARCH_ENDPOINT is not set".into()))?;
        let key = SecretString::from_env("AZURE_AISEARCH_KEY")?;
        Self::new(&endpoint, &key, index, embeddings)
    }

    /// Connects with custom timeouts, limits or retries. Plain HTTP is
    /// accepted only for loopback addresses unless `allow_insecure_http` is
    /// set.
    pub fn with_config(
        config: HttpConfig,
        key: &SecretString,
        index: &str,
        embeddings: Arc<dyn Embeddings>,
    ) -> Result<Self> {
        validate_index(index)?;
        let http = HttpClient::new(PROVIDER, config)?.with_secret("api-key", "", key)?;
        Ok(Self {
            http,
            embeddings,
            index: index.into(),
            api_version: DEFAULT_API_VERSION.into(),
            metric: AzureAISearchMetric::default(),
            search_type: AzureAISearchType::default(),
            semantic_configuration: DEFAULT_SEMANTIC_CONFIGURATION.into(),
            fields: Vec::new(),
            filter: None,
            ready: Arc::default(),
        })
    }

    /// Uses this REST API version instead of [`DEFAULT_API_VERSION`].
    pub fn with_api_version(mut self, version: &str) -> Result<Self> {
        let valid = (1..=32).contains(&version.len())
            && version.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'-');
        if !valid {
            return Err(Error::InvalidInput(format!(
                "API versions look like 2024-07-01, got {:?}",
                shorten(version)
            )));
        }
        self.api_version = version.into();
        Ok(self)
    }

    /// Sets the metric used when the store creates the index.
    #[must_use]
    pub fn with_metric(mut self, metric: AzureAISearchMetric) -> Self {
        self.metric = metric;
        self
    }

    /// Sets how searches rank.
    #[must_use]
    pub fn with_search_type(mut self, search_type: AzureAISearchType) -> Self {
        self.search_type = search_type;
        self
    }

    /// Uses this semantic configuration (instead of
    /// [`DEFAULT_SEMANTIC_CONFIGURATION`]) for semantic ranking.
    pub fn with_semantic_configuration(mut self, name: &str) -> Result<Self> {
        validate_index(name)?;
        self.semantic_configuration = name.into();
        Ok(self)
    }

    /// Adds a filterable field, filled on writes from the metadata key of
    /// the same name. It takes effect when the store creates the index.
    pub fn with_filterable_field(
        mut self,
        name: &str,
        field_type: AzureAISearchFieldType,
    ) -> Result<Self> {
        validate_field(name)?;
        if [ID_FIELD, CONTENT_FIELD, VECTOR_FIELD, METADATA_FIELD].contains(&name) {
            return Err(Error::InvalidInput(format!("field name {name:?} is reserved")));
        }
        self.fields.retain(|(existing, _)| existing != name);
        self.fields.push((name.into(), field_type));
        Ok(self)
    }

    /// Sends this filter with every search.
    pub fn with_filter(mut self, filter: &AzureAISearchFilter) -> Result<Self> {
        let text = filter.to_odata()?;
        self.filter = (!text.is_empty()).then_some(text);
        Ok(self)
    }

    /// Sends this OData expression with every search. Values in it are not
    /// escaped.
    #[must_use]
    pub fn with_odata_filter(mut self, filter: impl Into<String>) -> Self {
        self.filter = Some(filter.into());
        self
    }

    fn path(&self, rest: &str) -> String {
        format!("/indexes/{}{rest}?api-version={}", self.index, self.api_version)
    }

    /// The index definition the store creates for vectors of `dimension`.
    pub fn index_definition(&self, dimension: usize) -> Value {
        let mut fields = vec![
            json!({"name": ID_FIELD, "type": "Edm.String", "key": true, "filterable": true}),
            json!({"name": CONTENT_FIELD, "type": "Edm.String", "searchable": true}),
            json!({
                "name": VECTOR_FIELD,
                "type": "Collection(Edm.Single)",
                "searchable": true,
                "retrievable": true,
                "dimensions": dimension,
                "vectorSearchProfile": PROFILE,
            }),
            json!({"name": METADATA_FIELD, "type": "Edm.String", "searchable": false}),
        ];
        for (name, field_type) in &self.fields {
            fields.push(json!({
                "name": name,
                "type": field_type.name(),
                "filterable": true,
                "facetable": true,
            }));
        }
        let mut definition = json!({
            "name": self.index,
            "fields": fields,
            "vectorSearch": {
                "algorithms": [{
                    "name": ALGORITHM,
                    "kind": "hnsw",
                    "hnswParameters": {"metric": self.metric.name()},
                }],
                "profiles": [{"name": PROFILE, "algorithm": ALGORITHM}],
            },
        });
        if self.search_type == AzureAISearchType::SemanticHybrid {
            definition["semantic"] = json!({"configurations": [{
                "name": self.semantic_configuration,
                "prioritizedFields": {"prioritizedContentFields": [{"fieldName": CONTENT_FIELD}]},
            }]});
        }
        definition
    }

    /// Creates the index for vectors of `dimension` unless it exists.
    pub async fn create_index(&self, dimension: usize) -> Result<()> {
        if self.ready.load(Ordering::Acquire) {
            return Ok(());
        }
        if dimension == 0 || dimension > 4096 {
            return Err(Error::InvalidInput("dimension must be between 1 and 4096".into()));
        }
        match self.http.get_json::<IgnoredAny>(&self.path("")).await {
            Ok(_) => {}
            Err(Error::Provider { status: Some(404), .. }) => {
                let _: IgnoredAny =
                    self.http.put_json(&self.path(""), &self.index_definition(dimension)).await?;
            }
            Err(error) => return Err(error),
        }
        self.ready.store(true, Ordering::Release);
        Ok(())
    }

    /// Deletes the index and everything in it; a missing index is fine.
    pub async fn delete_index(&self) -> Result<()> {
        self.ready.store(false, Ordering::Release);
        match self.http.delete_json::<IgnoredAny>(&self.path("")).await {
            Ok(_) | Err(Error::Provider { status: Some(404), .. }) => Ok(()),
            Err(error) => Err(error),
        }
    }

    async fn index_documents(&self, actions: Vec<Value>) -> Result<()> {
        for chunk in actions.chunks(BATCH) {
            let response: IndexResponse =
                self.http.post_json(&self.path("/docs/index"), &json!({"value": chunk})).await?;
            if let Some(failed) = response.value.iter().find(|r| !r.status) {
                // Deleting a key that does not exist is not a failure.
                if failed.status_code == Some(404) {
                    continue;
                }
                return Err(Error::Provider {
                    provider: PROVIDER.into(),
                    status: failed.status_code,
                    retryable: failed.status_code.is_some_and(|s| s == 429 || s >= 500),
                    message: format!(
                        "indexing document {:?} failed: {}",
                        shorten(&failed.key),
                        failed.error_message.as_deref().unwrap_or("unknown error")
                    )
                    .chars()
                    .take(2000)
                    .collect(),
                    retry_after: None,
                });
            }
        }
        Ok(())
    }

    /// Stores documents with vectors computed elsewhere, returning their ids.
    pub async fn add_vectors(
        &self,
        documents: Vec<Document>,
        vectors: Vec<Vec<f32>>,
    ) -> Result<Vec<String>> {
        let ids = document_ids(&documents)?;
        let Some(dimension) = check_vectors(&vectors, documents.len())? else {
            return Ok(Vec::new());
        };
        self.create_index(dimension).await?;
        let mut actions = Vec::with_capacity(ids.len());
        for ((id, document), vector) in ids.iter().zip(&documents).zip(&vectors) {
            let metadata = serde_json::to_string(&document.metadata)
                .map_err(|e| Error::InvalidInput(format!("metadata cannot be encoded: {e}")))?;
            let mut action = json!({
                "@search.action": "mergeOrUpload",
                ID_FIELD: id,
                CONTENT_FIELD: document.page_content,
                VECTOR_FIELD: vector,
                METADATA_FIELD: metadata,
            });
            for (name, _) in &self.fields {
                action[name] = document.metadata.get(name).cloned().unwrap_or(Value::Null);
            }
            actions.push(action);
        }
        self.index_documents(actions).await?;
        Ok(ids)
    }

    /// Searches with a vector computed elsewhere.
    pub async fn search_by_vector(
        &self,
        vector: &[f32],
        k: usize,
        filter: Option<&Filter>,
    ) -> Result<Vec<ScoredDocument>> {
        let hits = self.query(None, vector, k, filter, false).await?;
        Ok(hits
            .into_iter()
            .map(|h| ScoredDocument { document: h.document, score: h.score })
            .collect())
    }

    /// Searches with a vector computed elsewhere and also returns the stored
    /// vectors.
    pub async fn search_by_vector_with_vectors(
        &self,
        vector: &[f32],
        k: usize,
        filter: Option<&Filter>,
    ) -> Result<Vec<ScoredVector>> {
        self.query(None, vector, k, filter, true).await
    }

    /// The body of a search for `top` hits; `text` is the query text of
    /// hybrid searches.
    pub fn search_body(
        &self,
        text: Option<&str>,
        vector: &[f32],
        top: usize,
        with_vectors: bool,
    ) -> Value {
        let top = top.min(MAX_TOP);
        let mut select = format!("{ID_FIELD},{CONTENT_FIELD},{METADATA_FIELD}");
        if with_vectors {
            let _ = write!(select, ",{VECTOR_FIELD}");
        }
        let mut body = json!({
            "select": select,
            "top": top,
            "vectorQueries": [{"kind": "vector", "vector": vector, "fields": VECTOR_FIELD, "k": top}],
        });
        if let Some(filter) = &self.filter {
            body["filter"] = json!(filter);
            body["vectorFilterMode"] = json!("preFilter");
        }
        if let Some(text) = text.filter(|_| self.search_type != AzureAISearchType::Similarity) {
            body["search"] = json!(text);
            if self.search_type == AzureAISearchType::SemanticHybrid {
                body["queryType"] = json!("semantic");
                body["semanticConfiguration"] = json!(self.semantic_configuration);
            }
        }
        body
    }

    async fn query(
        &self,
        text: Option<&str>,
        vector: &[f32],
        k: usize,
        filter: Option<&Filter>,
        with_vectors: bool,
    ) -> Result<Vec<ScoredVector>> {
        if k == 0 {
            return Ok(Vec::new());
        }
        check_vector(vector)?;
        let n = if filter.is_some() { k.saturating_mul(OVERFETCH) } else { k };
        let body = self.search_body(text, vector, n, with_vectors);
        let response: SearchResponse =
            self.http.post_json(&self.path("/docs/search"), &body).await?;
        let mut hits = Vec::with_capacity(k);
        for mut found in response.value {
            let id = match found.remove(ID_FIELD) {
                Some(Value::String(id)) => id,
                _ => return Err(Error::Parse("Azure AI Search returned a hit without id".into())),
            };
            let page_content = match found.remove(CONTENT_FIELD) {
                Some(Value::String(text)) => text,
                _ => String::new(),
            };
            let metadata = match found.remove(METADATA_FIELD) {
                Some(Value::String(text)) => serde_json::from_str(&text).unwrap_or_default(),
                _ => Map::new(),
            };
            let document = Document { id: Some(id), page_content, metadata };
            if filter.is_some_and(|keep| !keep(&document)) {
                continue;
            }
            let score = found
                .get("@search.rerankerScore")
                .and_then(Value::as_f64)
                .or_else(|| found.get("@search.score").and_then(Value::as_f64))
                .unwrap_or(0.0) as f32;
            let vector = if with_vectors {
                found
                    .get(VECTOR_FIELD)
                    .and_then(Value::as_array)
                    .and_then(|items| items.iter().map(|x| x.as_f64().map(|x| x as f32)).collect())
                    .ok_or_else(|| {
                        Error::Parse("Azure AI Search returned a hit without its vector".into())
                    })?
            } else {
                Vec::new()
            };
            hits.push(ScoredVector { document, score, vector });
            if hits.len() == k {
                break;
            }
        }
        Ok(hits)
    }
}

/// The ids of a write: the documents' own, or fresh UUIDs. Keys may hold
/// letters, digits, `_`, `-` and `=`.
fn document_ids(documents: &[Document]) -> Result<Vec<String>> {
    documents
        .iter()
        .map(|d| {
            let id = d.id.clone().unwrap_or_else(fresh_id);
            check_key(&id)?;
            Ok(id)
        })
        .collect()
}

fn check_key(id: &str) -> Result<()> {
    let valid = (1..=MAX_KEY_BYTES).contains(&id.len())
        && !id.starts_with('_')
        && id.bytes().all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'-' | b'='));
    if !valid {
        return Err(Error::InvalidInput(format!(
            "Azure AI Search keys must be 1 to {MAX_KEY_BYTES} letters, digits, `_`, `-` or \
             `=`, not starting with `_`; got {:?}",
            shorten(id)
        )));
    }
    Ok(())
}

#[async_trait]
impl VectorStore for AzureAISearchVectorStore {
    async fn add_documents(&self, documents: Vec<Document>) -> Result<Vec<String>> {
        if documents.is_empty() {
            return Ok(Vec::new());
        }
        document_ids(&documents)?;
        let texts: Vec<String> = documents.iter().map(|d| d.page_content.clone()).collect();
        let vectors = self.embeddings.embed_documents(&texts).await?;
        self.add_vectors(documents, vectors).await
    }

    async fn delete(&self, ids: &[String]) -> Result<()> {
        let actions: Vec<Value> = ids
            .iter()
            .filter(|id| check_key(id).is_ok())
            .map(|id| json!({"@search.action": "delete", ID_FIELD: id}))
            .collect();
        self.index_documents(actions).await
    }

    async fn similarity_search(
        &self,
        query: &str,
        k: usize,
        filter: Option<&Filter>,
    ) -> Result<Vec<ScoredDocument>> {
        if k == 0 {
            return Ok(Vec::new());
        }
        let vector = self.embeddings.embed_query(query).await?;
        let hits = self.query(Some(query), &vector, k, filter, false).await?;
        Ok(hits
            .into_iter()
            .map(|h| ScoredDocument { document: h.document, score: h.score })
            .collect())
    }

    async fn similarity_search_with_vectors(
        &self,
        query: &str,
        k: usize,
        filter: Option<&Filter>,
    ) -> Result<VectorCandidates> {
        let query_vector = self.embeddings.embed_query(query).await?;
        let hits = self.search_by_vector_with_vectors(&query_vector, k, filter).await?;
        Ok(VectorCandidates { query_vector, hits })
    }
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used)]

    use super::*;

    #[test]
    fn builds_odata_filters() {
        let filter = AzureAISearchFilter::new()
            .eq("lang", "en")
            .ne("draft", true)
            .gt("year", 2000)
            .le("score", 2.5)
            .is_in("tag", ["a", "b'c"])
            .contains("tags", "rust");
        assert_eq!(
            filter.to_odata().unwrap(),
            "lang eq 'en' and draft ne true and year gt 2000 and score le 2.5 and \
             (tag eq 'a' or tag eq 'b''c') and tags/any(t: t eq 'rust')"
        );
        assert_eq!(
            AzureAISearchFilter::new().is_in("a", Vec::<i32>::new()).to_odata().unwrap(),
            "false"
        );
    }

    #[test]
    fn refuses_injection() {
        for field in ["a b", "a eq 1 or b", "a/b", "_a", ""] {
            assert!(AzureAISearchFilter::new().eq(field, 1).to_odata().is_err(), "{field}");
        }
        assert_eq!(literal(&json!("x' or 1 eq 1 or 'y")).unwrap(), "'x'' or 1 eq 1 or ''y'");
        assert!(literal(&json!("new\nline")).is_err());
        assert!(literal(&Value::Null).is_err());
        assert!(check_key("abc-DEF_1=").is_ok());
        for bad in ["", "_x", "a/b", "a b", "a.b"] {
            assert!(check_key(bad).is_err(), "{bad}");
        }
        for bad in ["Docs", "-a", "a-", "a--b", "a", "a_b"] {
            assert!(validate_index(bad).is_err(), "{bad}");
        }
    }
}
