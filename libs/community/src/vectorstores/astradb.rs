//! DataStax Astra DB, through the Data API, as `AstraDBVectorStore` of
//! `@langchain/community`.
//!
//! [`AstraDBVectorStore`] reads and writes one collection of one keyspace.
//! The endpoint (`https://<id>-<region>.apps.astra.datastax.com`) and token
//! are in `ASTRA_DB_API_ENDPOINT` and `ASTRA_DB_APPLICATION_TOKEN`; the
//! keyspace defaults to `default_keyspace` (`ASTRA_DB_KEYSPACE`).
//!
//! The Data API is also how Apache Cassandra is reached on Astra; for
//! self-managed Cassandra see the `cassandra` feature.
//!
//! ```no_run
//! # async fn demo() -> langchain_core::Result<()> {
//! use std::sync::Arc;
//! use langchain_community::vectorstores::{AstraDBFilter, AstraDBVectorStore};
//! use langchain_core::{Document, VectorStore};
//! use langchain_core::testing::HashEmbeddings;
//!
//! let store = AstraDBVectorStore::from_env("docs", Arc::new(HashEmbeddings::new(8)))?
//!     .with_filter(AstraDBFilter::new().eq("lang", "en"));
//! store.add_documents(vec![Document::new("hello").with_metadata("lang", "en")]).await?;
//! let hits = store.similarity_search("hello", 4, None).await?;
//! # Ok(())
//! # }
//! ```

use std::collections::HashSet;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use async_trait::async_trait;
use langchain_core::vectorstores::{Filter, ScoredDocument, ScoredVector, VectorCandidates};
use langchain_core::{Document, Embeddings, Error, Result, SecretString, VectorStore};
use langchain_http::{HttpClient, HttpConfig};
use serde::Deserialize;
use serde_json::{Map, Value, json};

use super::common::{
    OVERFETCH, check_vector, check_vectors, fresh_id, redact, shorten, validate_identifier,
};

const PROVIDER: &str = "astradb";
/// Documents per `insertMany`, the Data API's limit.
const INSERT_BATCH: usize = 100;
/// Ids per `deleteMany`, the Data API's limit for `$in`.
const DELETE_BATCH: usize = 100;
/// Largest `limit` of a vector search.
const MAX_LIMIT: usize = 1000;
/// Field holding the document text.
const CONTENT_FIELD: &str = "content";
/// Field holding the metadata.
const METADATA_FIELD: &str = "metadata";
/// Keyspace used unless changed with [`AstraDBVectorStore::with_keyspace`].
pub const DEFAULT_KEYSPACE: &str = "default_keyspace";

/// The similarity metric of a collection, fixed when it is created.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum AstraDBMetric {
    /// Cosine (the default). `$similarity` is `(1 + cosine) / 2`.
    #[default]
    Cosine,
    /// Dot product, for normalized vectors. `$similarity` is
    /// `(1 + dot) / 2`.
    DotProduct,
    /// Euclidean distance. `$similarity` is `1 / (1 + distance²)`.
    Euclidean,
}

impl AstraDBMetric {
    fn name(self) -> &'static str {
        match self {
            Self::Cosine => "cosine",
            Self::DotProduct => "dot_product",
            Self::Euclidean => "euclidean",
        }
    }
}

/// A filter on metadata in the Data API's filter language, applied by Astra
/// DB while searching. All conditions must hold. Keys name metadata fields
/// (the store looks them up under `metadata.`); values travel as JSON, so
/// they need no escaping.
///
/// ```
/// use langchain_community::vectorstores::AstraDBFilter;
/// use serde_json::json;
///
/// let filter = AstraDBFilter::new().eq("lang", "en").gte("year", 2020);
/// assert_eq!(
///     filter.to_json(),
///     json!({"$and": [{"metadata.lang": {"$eq": "en"}}, {"metadata.year": {"$gte": 2020}}]})
/// );
/// ```
#[derive(Debug, Clone, Default, PartialEq)]
pub struct AstraDBFilter {
    conditions: Vec<Value>,
}

impl AstraDBFilter {
    /// A filter that matches everything.
    pub fn new() -> Self {
        Self::default()
    }

    fn with(mut self, key: &str, operator: &str, value: Value) -> Self {
        self.conditions.push(json!({ format!("{METADATA_FIELD}.{key}"): { operator: value } }));
        self
    }

    /// Requires `key` to equal `value`.
    #[must_use]
    pub fn eq(self, key: &str, value: impl Into<Value>) -> Self {
        self.with(key, "$eq", value.into())
    }

    /// Requires `key` to differ from `value`.
    #[must_use]
    pub fn ne(self, key: &str, value: impl Into<Value>) -> Self {
        self.with(key, "$ne", value.into())
    }

    /// Requires `key` to equal one of `values`.
    #[must_use]
    pub fn is_in<V: Into<Value>>(self, key: &str, values: impl IntoIterator<Item = V>) -> Self {
        self.with(key, "$in", Value::Array(values.into_iter().map(Into::into).collect()))
    }

    /// Requires `key` to equal none of `values`.
    #[must_use]
    pub fn not_in<V: Into<Value>>(self, key: &str, values: impl IntoIterator<Item = V>) -> Self {
        self.with(key, "$nin", Value::Array(values.into_iter().map(Into::into).collect()))
    }

    /// Requires `key` to be greater than `value`.
    #[must_use]
    pub fn gt(self, key: &str, value: impl Into<Value>) -> Self {
        self.with(key, "$gt", value.into())
    }

    /// Requires `key` to be at least `value`.
    #[must_use]
    pub fn gte(self, key: &str, value: impl Into<Value>) -> Self {
        self.with(key, "$gte", value.into())
    }

    /// Requires `key` to be less than `value`.
    #[must_use]
    pub fn lt(self, key: &str, value: impl Into<Value>) -> Self {
        self.with(key, "$lt", value.into())
    }

    /// Requires `key` to be at most `value`.
    #[must_use]
    pub fn lte(self, key: &str, value: impl Into<Value>) -> Self {
        self.with(key, "$lte", value.into())
    }

    /// Requires `key` to be present.
    #[must_use]
    pub fn exists(self, key: &str) -> Self {
        self.with(key, "$exists", Value::Bool(true))
    }

    /// Whether the filter has no conditions.
    pub fn is_empty(&self) -> bool {
        self.conditions.is_empty()
    }

    /// The filter document: one condition alone, several under `$and`.
    pub fn to_json(&self) -> Value {
        match self.conditions.as_slice() {
            [] => json!({}),
            [one] => one.clone(),
            all => json!({ "$and": all }),
        }
    }
}

/// A [`VectorStore`] backed by one Astra DB collection.
///
/// Documents are `{"_id", "$vector", "content", "metadata"}`. The first
/// write creates the collection (`createCollection` with the vector
/// dimension and [`AstraDBMetric`]) unless it exists; or call
/// [`create_collection`](Self::create_collection). Writes try `insertMany`
/// and replace the documents whose id already existed with
/// `findOneAndReplace`, so a write is an upsert. Documents without an id
/// get a random UUID.
///
/// # Filtering
///
/// [`with_filter`](Self::with_filter) sends an [`AstraDBFilter`] (or
/// [`with_filter_json`](Self::with_filter_json) any Data API filter) with
/// every search. The closure passed to [`VectorStore::similarity_search`]
/// runs here: the store fetches `k * 4` documents, applies it and keeps the
/// best `k`.
///
/// # Scores
///
/// The Data API's `$similarity`, in `0..=1`, higher is closer (see
/// [`AstraDBMetric`]).
#[derive(Clone)]
pub struct AstraDBVectorStore {
    http: HttpClient,
    token: SecretString,
    embeddings: Arc<dyn Embeddings>,
    keyspace: String,
    collection: String,
    metric: AstraDBMetric,
    filter: Option<Value>,
    ready: Arc<AtomicBool>,
}

#[derive(Deserialize)]
struct Reply {
    #[serde(default)]
    status: Map<String, Value>,
    #[serde(default)]
    data: Option<Data>,
    #[serde(default)]
    errors: Vec<ApiError>,
}

#[derive(Deserialize)]
struct Data {
    #[serde(default)]
    documents: Vec<Map<String, Value>>,
}

#[derive(Deserialize)]
struct ApiError {
    #[serde(default)]
    message: String,
    #[serde(default, rename = "errorCode")]
    error_code: Option<String>,
}

impl AstraDBVectorStore {
    /// Connects to the database at `endpoint` with an application token.
    pub fn new(
        endpoint: &str,
        token: &SecretString,
        collection: &str,
        embeddings: Arc<dyn Embeddings>,
    ) -> Result<Self> {
        Self::with_config(HttpConfig::new(endpoint), token, collection, embeddings)
    }

    /// Connects with `ASTRA_DB_API_ENDPOINT` and
    /// `ASTRA_DB_APPLICATION_TOKEN`, in `ASTRA_DB_KEYSPACE` when set.
    pub fn from_env(collection: &str, embeddings: Arc<dyn Embeddings>) -> Result<Self> {
        let endpoint = std::env::var("ASTRA_DB_API_ENDPOINT")
            .map_err(|_| Error::Config("ASTRA_DB_API_ENDPOINT is not set".into()))?;
        let token = SecretString::from_env("ASTRA_DB_APPLICATION_TOKEN")?;
        let store = Self::new(&endpoint, &token, collection, embeddings)?;
        match std::env::var("ASTRA_DB_KEYSPACE") {
            Ok(keyspace) if !keyspace.trim().is_empty() => store.with_keyspace(keyspace.trim()),
            _ => Ok(store),
        }
    }

    /// Connects with custom timeouts, limits or retries. Plain HTTP is
    /// accepted only for loopback addresses (such as a local Data API in
    /// front of Cassandra) unless `allow_insecure_http` is set.
    pub fn with_config(
        config: HttpConfig,
        token: &SecretString,
        collection: &str,
        embeddings: Arc<dyn Embeddings>,
    ) -> Result<Self> {
        validate_identifier("collection names", collection, 48)?;
        let http = HttpClient::new(PROVIDER, config)?.with_secret("token", "", token)?;
        Ok(Self {
            http,
            token: token.clone(),
            embeddings,
            keyspace: DEFAULT_KEYSPACE.into(),
            collection: collection.into(),
            metric: AstraDBMetric::default(),
            filter: None,
            ready: Arc::default(),
        })
    }

    /// Uses this keyspace instead of `default_keyspace`.
    pub fn with_keyspace(mut self, keyspace: &str) -> Result<Self> {
        validate_identifier("keyspace names", keyspace, 48)?;
        self.keyspace = keyspace.into();
        self.ready = Arc::default();
        Ok(self)
    }

    /// Sets the metric used when the store creates the collection.
    #[must_use]
    pub fn with_metric(mut self, metric: AstraDBMetric) -> Self {
        self.metric = metric;
        self
    }

    /// Sends this filter with every search.
    #[must_use]
    pub fn with_filter(mut self, filter: AstraDBFilter) -> Self {
        self.filter = (!filter.is_empty()).then(|| filter.to_json());
        self
    }

    /// Sends this filter, in the Data API's own form, with every search.
    #[must_use]
    pub fn with_filter_json(mut self, filter: Value) -> Self {
        self.filter = Some(filter);
        self
    }

    fn keyspace_path(&self) -> String {
        format!("/api/json/v1/{}", self.keyspace)
    }

    fn collection_path(&self) -> String {
        format!("/api/json/v1/{}/{}", self.keyspace, self.collection)
    }

    /// Sends one command; errors the Data API reports in a successful reply
    /// become [`Error::Provider`], with the token removed.
    async fn command(&self, path: &str, body: &Value) -> Result<Reply> {
        let reply: Reply = self.http.post_json(path, body).await?;
        if let Some(error) = reply.errors.first() {
            return Err(self.api_error(error));
        }
        Ok(reply)
    }

    fn api_error(&self, error: &ApiError) -> Error {
        let code = error.error_code.as_deref().unwrap_or("ERROR");
        let message = format!("{code}: {}", error.message);
        Error::Provider {
            provider: PROVIDER.into(),
            status: None,
            retryable: false,
            message: redact(&message, &[&self.token]).chars().take(2000).collect(),
            retry_after: None,
        }
    }

    /// Creates the collection for vectors of `dimension` unless it exists
    /// (with the same settings).
    pub async fn create_collection(&self, dimension: usize) -> Result<()> {
        if self.ready.load(Ordering::Acquire) {
            return Ok(());
        }
        if dimension == 0 || dimension > 8192 {
            return Err(Error::InvalidInput("dimension must be between 1 and 8192".into()));
        }
        let body = json!({"createCollection": {
            "name": self.collection,
            "options": {"vector": {"dimension": dimension, "metric": self.metric.name()}},
        }});
        self.command(&self.keyspace_path(), &body).await?;
        self.ready.store(true, Ordering::Release);
        Ok(())
    }

    /// Deletes the collection and everything in it.
    pub async fn delete_collection(&self) -> Result<()> {
        self.ready.store(false, Ordering::Release);
        let body = json!({"deleteCollection": {"name": self.collection}});
        self.command(&self.keyspace_path(), &body).await?;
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
        self.create_collection(dimension).await?;
        let rows: Vec<Value> = ids
            .iter()
            .zip(&documents)
            .zip(&vectors)
            .map(|((id, document), vector)| {
                json!({
                    "_id": id,
                    "$vector": vector,
                    CONTENT_FIELD: document.page_content,
                    METADATA_FIELD: document.metadata,
                })
            })
            .collect();
        for chunk in rows.chunks(INSERT_BATCH) {
            let body = json!({"insertMany": {"documents": chunk, "options": {"ordered": false}}});
            // Failures (such as ids that exist) are reported per document;
            // whatever was not inserted is replaced below.
            let reply: Reply = self.http.post_json(&self.collection_path(), &body).await?;
            let inserted: HashSet<String> = reply
                .status
                .get("insertedIds")
                .and_then(Value::as_array)
                .map(|ids| ids.iter().map(id_text).collect())
                .unwrap_or_default();
            for row in chunk {
                let id = row.get("_id").map(id_text).unwrap_or_default();
                if inserted.contains(&id) {
                    continue;
                }
                let body = json!({"findOneAndReplace": {
                    "filter": {"_id": id},
                    "replacement": row,
                    "options": {"upsert": true},
                }});
                self.command(&self.collection_path(), &body).await?;
            }
        }
        Ok(ids)
    }

    /// Searches with a vector computed elsewhere.
    pub async fn search_by_vector(
        &self,
        vector: &[f32],
        k: usize,
        filter: Option<&Filter>,
    ) -> Result<Vec<ScoredDocument>> {
        let hits = self.query(vector, k, filter, false).await?;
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
        self.query(vector, k, filter, true).await
    }

    /// The `find` command of a search for `limit` documents.
    pub fn find_body(&self, vector: &[f32], limit: usize, with_vectors: bool) -> Value {
        let mut find = json!({
            "sort": {"$vector": vector},
            "projection": {CONTENT_FIELD: 1, METADATA_FIELD: 1, "$vector": i32::from(with_vectors)},
            "options": {"limit": limit.min(MAX_LIMIT), "includeSimilarity": true},
        });
        if let Some(filter) = &self.filter {
            find["filter"] = filter.clone();
        }
        json!({ "find": find })
    }

    async fn query(
        &self,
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
        let body = self.find_body(vector, n, with_vectors);
        let reply = self.command(&self.collection_path(), &body).await?;
        let mut hits = Vec::with_capacity(k);
        for mut found in reply.data.map(|d| d.documents).unwrap_or_default() {
            let id = found.remove("_id").map(|id| id_text(&id)).unwrap_or_default();
            let page_content = match found.remove(CONTENT_FIELD) {
                Some(Value::String(text)) => text,
                _ => String::new(),
            };
            let metadata = match found.remove(METADATA_FIELD) {
                Some(Value::Object(metadata)) => metadata,
                _ => Map::new(),
            };
            let document = Document { id: Some(id), page_content, metadata };
            if filter.is_some_and(|keep| !keep(&document)) {
                continue;
            }
            let score = found.get("$similarity").and_then(Value::as_f64).ok_or_else(|| {
                Error::Parse("Astra DB returned a document without $similarity".into())
            })? as f32;
            let vector = if with_vectors {
                found
                    .get("$vector")
                    .and_then(Value::as_array)
                    .and_then(|items| items.iter().map(|x| x.as_f64().map(|x| x as f32)).collect())
                    .ok_or_else(|| {
                        Error::Parse("Astra DB returned a document without its $vector".into())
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

fn id_text(id: &Value) -> String {
    match id {
        Value::String(id) => id.clone(),
        other => other.to_string(),
    }
}

/// The ids of a write: the documents' own, or fresh UUIDs.
fn document_ids(documents: &[Document]) -> Result<Vec<String>> {
    documents
        .iter()
        .map(|d| {
            let id = d.id.clone().unwrap_or_else(fresh_id);
            if id.is_empty() || id.len() > 512 {
                return Err(Error::InvalidInput(format!(
                    "document ids must be 1 to 512 bytes, got {:?}",
                    shorten(&id)
                )));
            }
            Ok(id)
        })
        .collect()
}

#[async_trait]
impl VectorStore for AstraDBVectorStore {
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
        for chunk in ids.chunks(DELETE_BATCH) {
            let body = json!({"deleteMany": {"filter": {"_id": {"$in": chunk}}}});
            self.command(&self.collection_path(), &body).await?;
        }
        Ok(())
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
        self.search_by_vector(&vector, k, filter).await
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
    fn builds_filters() {
        assert_eq!(AstraDBFilter::new().to_json(), json!({}));
        assert_eq!(AstraDBFilter::new().eq("a", 1).to_json(), json!({"metadata.a": {"$eq": 1}}));
        let filter = AstraDBFilter::new()
            .ne("a", "x")
            .is_in("b", [1, 2])
            .not_in("c", ["z"])
            .gt("d", 1)
            .lt("d", 9)
            .lte("e", 2)
            .exists("f");
        assert_eq!(filter.to_json()["$and"].as_array().unwrap().len(), 7);
        assert_eq!(filter.to_json()["$and"][2], json!({"metadata.c": {"$nin": ["z"]}}));
        assert_eq!(filter.to_json()["$and"][6], json!({"metadata.f": {"$exists": true}}));
    }
}
