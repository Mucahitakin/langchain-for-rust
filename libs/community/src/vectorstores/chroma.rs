//! Chroma, through its HTTP API v2.
//!
//! [`ChromaVectorStore`] reads and writes one collection of one tenant and
//! database on a Chroma server (`chroma run`, default
//! `http://localhost:8000`) or on Chroma Cloud ([`CHROMA_CLOUD_URL`]).
//!
//! ```no_run
//! # async fn demo() -> langchain_core::Result<()> {
//! use std::sync::Arc;
//! use langchain_community::vectorstores::{ChromaFilter, ChromaVectorStore};
//! use langchain_core::{Document, VectorStore};
//! use langchain_core::testing::HashEmbeddings;
//!
//! let store = ChromaVectorStore::new("http://localhost:8000", "docs", Arc::new(HashEmbeddings::new(8)))?
//!     .with_filter(ChromaFilter::new().eq("lang", "en"));
//! store.add_documents(vec![Document::new("hello").with_metadata("lang", "en")]).await?;
//! let hits = store.similarity_search("hello", 4, None).await?;
//! # Ok(())
//! # }
//! ```

use std::sync::{Arc, Mutex, PoisonError};

use async_trait::async_trait;
use langchain_core::vectorstores::{Filter, ScoredDocument, ScoredVector, VectorCandidates};
use langchain_core::{Document, Embeddings, Error, Result, SecretString, VectorStore};
use langchain_http::{HttpClient, HttpConfig};
use serde::Deserialize;
use serde::de::IgnoredAny;
use serde_json::{Map, Value, json};

use super::common::{OVERFETCH, check_vector, check_vectors, fresh_id, shorten, validate_segment};

const PROVIDER: &str = "chroma";
/// Records sent per upsert or delete request.
const BATCH: usize = 1000;
/// Largest `n_results` asked of Chroma.
const MAX_RESULTS: usize = 10_000;

/// Chroma Cloud's API endpoint.
pub const CHROMA_CLOUD_URL: &str = "https://api.trychroma.com";
/// Tenant used unless changed with [`ChromaVectorStore::with_tenant`].
pub const DEFAULT_TENANT: &str = "default_tenant";
/// Database used unless changed with [`ChromaVectorStore::with_database`].
pub const DEFAULT_DATABASE: &str = "default_database";

/// The distance a Chroma collection ranks by (`hnsw:space`), fixed when it
/// is created.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ChromaDistance {
    /// Cosine distance (the default here). Scores are `1 - distance`, the
    /// cosine similarity.
    #[default]
    Cosine,
    /// Squared Euclidean distance (Chroma's own default). Scores are
    /// `1 / (1 + distance)`.
    L2,
    /// Inner product; Chroma reports `1 - dot`. Scores are `1 - distance`,
    /// the dot product.
    InnerProduct,
}

impl ChromaDistance {
    fn name(self) -> &'static str {
        match self {
            Self::Cosine => "cosine",
            Self::L2 => "l2",
            Self::InnerProduct => "ip",
        }
    }

    fn score(self, distance: f32) -> f32 {
        match self {
            Self::Cosine | Self::InnerProduct => 1.0 - distance,
            Self::L2 => 1.0 / (1.0 + distance.max(0.0)),
        }
    }
}

/// How requests authenticate.
#[derive(Clone)]
pub enum ChromaAuth {
    /// The `x-chroma-token` header, as Chroma Cloud and token auth expect.
    Token(SecretString),
    /// An `Authorization: Bearer` header.
    Bearer(SecretString),
}

/// A `where` filter on metadata, applied by Chroma before ranking. All
/// conditions must hold.
///
/// ```
/// use langchain_community::vectorstores::ChromaFilter;
///
/// let filter = ChromaFilter::new().eq("lang", "en").gte("year", 2020);
/// assert_eq!(filter.to_json()["$and"][0]["lang"]["$eq"], "en");
/// ```
#[derive(Debug, Clone, Default, PartialEq)]
pub struct ChromaFilter {
    conditions: Vec<(String, &'static str, Value)>,
}

impl ChromaFilter {
    /// A filter that matches everything.
    pub fn new() -> Self {
        Self::default()
    }

    fn with(mut self, key: impl Into<String>, operator: &'static str, value: Value) -> Self {
        self.conditions.push((key.into(), operator, value));
        self
    }

    /// Requires `key` to equal `value`.
    #[must_use]
    pub fn eq(self, key: impl Into<String>, value: impl Into<Value>) -> Self {
        self.with(key, "$eq", value.into())
    }

    /// Requires `key` to differ from `value`.
    #[must_use]
    pub fn ne(self, key: impl Into<String>, value: impl Into<Value>) -> Self {
        self.with(key, "$ne", value.into())
    }

    /// Requires `key` to equal one of `values`.
    #[must_use]
    pub fn is_in<V: Into<Value>>(
        self,
        key: impl Into<String>,
        values: impl IntoIterator<Item = V>,
    ) -> Self {
        self.with(key, "$in", Value::Array(values.into_iter().map(Into::into).collect()))
    }

    /// Requires `key` to equal none of `values`.
    #[must_use]
    pub fn not_in<V: Into<Value>>(
        self,
        key: impl Into<String>,
        values: impl IntoIterator<Item = V>,
    ) -> Self {
        self.with(key, "$nin", Value::Array(values.into_iter().map(Into::into).collect()))
    }

    /// Requires the number at `key` to be at least `value`.
    #[must_use]
    pub fn gte(self, key: impl Into<String>, value: impl Into<Value>) -> Self {
        self.with(key, "$gte", value.into())
    }

    /// Requires the number at `key` to be at most `value`.
    #[must_use]
    pub fn lte(self, key: impl Into<String>, value: impl Into<Value>) -> Self {
        self.with(key, "$lte", value.into())
    }

    /// Whether the filter has no conditions.
    pub fn is_empty(&self) -> bool {
        self.conditions.is_empty()
    }

    /// The filter in Chroma's `where` form: one condition alone, several
    /// under `$and`.
    pub fn to_json(&self) -> Value {
        let mut conditions: Vec<Value> = self
            .conditions
            .iter()
            .map(|(key, operator, value)| json!({ key: { *operator: value } }))
            .collect();
        match conditions.len() {
            0 => json!({}),
            1 => conditions.remove(0),
            _ => json!({ "$and": conditions }),
        }
    }
}

/// A [`VectorStore`] backed by one Chroma collection.
///
/// The collection is looked up (and created with the configured
/// [`ChromaDistance`] if missing) on first use. Writes use Chroma's upsert,
/// so a document whose id exists replaces it; documents without an id get a
/// random UUID.
///
/// Metadata values must be strings, finite numbers, booleans, or lists of
/// those; `null` and nested objects are refused rather than dropped.
///
/// # Filtering
///
/// [`with_filter`](Self::with_filter) sends a [`ChromaFilter`] (or
/// [`with_where`](Self::with_where) any `where` document) with every query;
/// Chroma applies it before ranking. The closure passed to
/// [`VectorStore::similarity_search`] runs here: the store fetches `k * 4`
/// results, applies it and keeps the best `k`, so a selective closure can
/// return fewer than `k`.
///
/// # Scores
///
/// Higher is closer: `1 - distance` for cosine and inner product, and
/// `1 / (1 + distance)` for L2.
#[derive(Clone)]
pub struct ChromaVectorStore {
    http: HttpClient,
    embeddings: Arc<dyn Embeddings>,
    tenant: String,
    database: String,
    collection: String,
    distance: ChromaDistance,
    filter: Option<Value>,
    collection_id: Arc<Mutex<Option<String>>>,
}

#[derive(Deserialize)]
struct Collection {
    id: String,
}

/// One list per query embedding, one entry per hit; entries may be null.
type PerQuery<T> = Option<Vec<Vec<Option<T>>>>;

#[derive(Deserialize)]
struct QueryResponse {
    #[serde(default)]
    ids: Vec<Vec<String>>,
    #[serde(default)]
    documents: PerQuery<String>,
    #[serde(default)]
    metadatas: PerQuery<Map<String, Value>>,
    #[serde(default)]
    distances: PerQuery<f32>,
    #[serde(default)]
    embeddings: PerQuery<Vec<f32>>,
}

impl ChromaVectorStore {
    /// Connects without credentials to `url`, such as
    /// `http://localhost:8000`.
    pub fn new(url: &str, collection: &str, embeddings: Arc<dyn Embeddings>) -> Result<Self> {
        Self::with_config(HttpConfig::new(url), None, collection, embeddings)
    }

    /// Connects to Chroma Cloud with an API key, sent as `x-chroma-token`.
    pub fn cloud(
        api_key: &SecretString,
        tenant: &str,
        database: &str,
        collection: &str,
        embeddings: Arc<dyn Embeddings>,
    ) -> Result<Self> {
        let auth = ChromaAuth::Token(api_key.clone());
        Self::with_config(HttpConfig::new(CHROMA_CLOUD_URL), Some(auth), collection, embeddings)?
            .with_tenant(tenant)?
            .with_database(database)
    }

    /// Connects to Chroma Cloud with `CHROMA_API_KEY`, `CHROMA_TENANT` and
    /// `CHROMA_DATABASE`.
    pub fn cloud_from_env(collection: &str, embeddings: Arc<dyn Embeddings>) -> Result<Self> {
        let key = SecretString::from_env("CHROMA_API_KEY")?;
        let var = |name: &str| {
            std::env::var(name).map_err(|_| Error::Config(format!("{name} is not set")))
        };
        Self::cloud(&key, &var("CHROMA_TENANT")?, &var("CHROMA_DATABASE")?, collection, embeddings)
    }

    /// Connects with custom timeouts, limits or retries and optional
    /// credentials. Plain HTTP is accepted only for loopback addresses unless
    /// `allow_insecure_http` is set.
    pub fn with_config(
        config: HttpConfig,
        auth: Option<ChromaAuth>,
        collection: &str,
        embeddings: Arc<dyn Embeddings>,
    ) -> Result<Self> {
        validate_segment("collection names", collection, 512)?;
        let mut http = HttpClient::new(PROVIDER, config)?;
        match &auth {
            Some(ChromaAuth::Token(token)) => {
                http = http.with_secret("x-chroma-token", "", token)?
            }
            Some(ChromaAuth::Bearer(token)) => {
                http = http.with_secret("authorization", "Bearer ", token)?;
            }
            None => {}
        }
        Ok(Self {
            http,
            embeddings,
            tenant: DEFAULT_TENANT.into(),
            database: DEFAULT_DATABASE.into(),
            collection: collection.into(),
            distance: ChromaDistance::default(),
            filter: None,
            collection_id: Arc::default(),
        })
    }

    /// Uses this tenant instead of `default_tenant`.
    pub fn with_tenant(mut self, tenant: &str) -> Result<Self> {
        validate_segment("tenant names", tenant, 255)?;
        self.tenant = tenant.into();
        self.collection_id = Arc::default();
        Ok(self)
    }

    /// Uses this database instead of `default_database`.
    pub fn with_database(mut self, database: &str) -> Result<Self> {
        validate_segment("database names", database, 255)?;
        self.database = database.into();
        self.collection_id = Arc::default();
        Ok(self)
    }

    /// Sets the distance used when the store creates the collection, and to
    /// turn distances into scores. It must match an existing collection's.
    #[must_use]
    pub fn with_distance(mut self, distance: ChromaDistance) -> Self {
        self.distance = distance;
        self
    }

    /// Sends this filter with every query.
    #[must_use]
    pub fn with_filter(mut self, filter: ChromaFilter) -> Self {
        self.filter = (!filter.is_empty()).then(|| filter.to_json());
        self
    }

    /// Sends this `where` document, in Chroma's own form, with every query.
    #[must_use]
    pub fn with_where(mut self, filter: Value) -> Self {
        self.filter = Some(filter);
        self
    }

    fn collections_path(&self) -> String {
        format!("/api/v2/tenants/{}/databases/{}/collections", self.tenant, self.database)
    }

    /// Gets or creates the collection and returns its id.
    pub async fn ensure_collection(&self) -> Result<String> {
        if let Some(id) = self.collection_id.lock().unwrap_or_else(PoisonError::into_inner).clone()
        {
            return Ok(id);
        }
        let body = json!({
            "name": self.collection,
            "metadata": {"hnsw:space": self.distance.name()},
            "get_or_create": true,
        });
        let collection: Collection = self.http.post_json(&self.collections_path(), &body).await?;
        validate_segment("collection ids from Chroma", &collection.id, 64)?;
        *self.collection_id.lock().unwrap_or_else(PoisonError::into_inner) =
            Some(collection.id.clone());
        Ok(collection.id)
    }

    /// Deletes the collection and everything in it.
    pub async fn delete_collection(&self) -> Result<()> {
        let path = format!("{}/{}", self.collections_path(), self.collection);
        let _: IgnoredAny = self.http.delete_json(&path).await?;
        *self.collection_id.lock().unwrap_or_else(PoisonError::into_inner) = None;
        Ok(())
    }

    async fn post<T: for<'de> Deserialize<'de>>(&self, action: &str, body: &Value) -> Result<T> {
        let id = self.ensure_collection().await?;
        let path = format!("{}/{id}/{action}", self.collections_path());
        self.http.post_json(&path, body).await
    }

    /// Stores documents with vectors computed elsewhere, returning their ids.
    pub async fn add_vectors(
        &self,
        documents: Vec<Document>,
        vectors: Vec<Vec<f32>>,
    ) -> Result<Vec<String>> {
        check_metadata(&documents)?;
        self.upsert(documents, vectors).await
    }

    async fn upsert(
        &self,
        documents: Vec<Document>,
        vectors: Vec<Vec<f32>>,
    ) -> Result<Vec<String>> {
        if check_vectors(&vectors, documents.len())?.is_none() {
            return Ok(Vec::new());
        }
        let ids: Vec<String> =
            documents.iter().map(|d| d.id.clone().unwrap_or_else(fresh_id)).collect();
        if let Some(empty) = ids.iter().find(|id| id.is_empty()) {
            return Err(Error::InvalidInput(format!("document ids must not be empty: {empty:?}")));
        }
        let texts: Vec<&str> = documents.iter().map(|d| d.page_content.as_str()).collect();
        // Chroma refuses empty metadata objects; send null for those.
        let metadatas: Vec<Value> = documents
            .iter()
            .map(|d| {
                if d.metadata.is_empty() { Value::Null } else { Value::Object(d.metadata.clone()) }
            })
            .collect();
        for start in (0..ids.len()).step_by(BATCH) {
            let end = (start + BATCH).min(ids.len());
            let body = json!({
                "ids": ids[start..end],
                "embeddings": vectors[start..end],
                "documents": texts[start..end],
                "metadatas": metadatas[start..end],
            });
            let _: IgnoredAny = self.post("upsert", &body).await?;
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
            .map(|hit| ScoredDocument { document: hit.document, score: hit.score })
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
        let mut include = vec!["documents", "metadatas", "distances"];
        if with_vectors {
            include.push("embeddings");
        }
        let mut body = json!({
            "query_embeddings": [vector],
            "n_results": n.min(MAX_RESULTS),
            "include": include,
        });
        if let Some(filter) = &self.filter {
            body["where"] = filter.clone();
        }
        let response: QueryResponse = self.post("query", &body).await?;
        let ids = response.ids.into_iter().next().unwrap_or_default();
        let mut texts = first(response.documents);
        let mut metadatas = first(response.metadatas);
        let mut distances = first(response.distances);
        let mut embeddings = first(response.embeddings);
        let mut hits = Vec::with_capacity(k);
        for id in ids {
            let document = Document {
                id: Some(id),
                page_content: texts.next().flatten().unwrap_or_default(),
                metadata: metadatas.next().flatten().unwrap_or_default(),
            };
            let distance = distances.next().flatten();
            let stored = embeddings.next().flatten();
            if filter.is_some_and(|keep| !keep(&document)) {
                continue;
            }
            let distance = distance.ok_or_else(|| {
                Error::Parse("Chroma returned a result without a distance".into())
            })?;
            let vector = match stored {
                Some(stored) => stored,
                None if with_vectors => {
                    return Err(Error::Parse(
                        "Chroma returned a result without its embedding".into(),
                    ));
                }
                None => Vec::new(),
            };
            hits.push(ScoredVector { document, score: self.distance.score(distance), vector });
            if hits.len() == k {
                break;
            }
        }
        Ok(hits)
    }
}

#[async_trait]
impl VectorStore for ChromaVectorStore {
    async fn add_documents(&self, documents: Vec<Document>) -> Result<Vec<String>> {
        if documents.is_empty() {
            return Ok(Vec::new());
        }
        check_metadata(&documents)?;
        let texts: Vec<String> = documents.iter().map(|d| d.page_content.clone()).collect();
        let vectors = self.embeddings.embed_documents(&texts).await?;
        self.upsert(documents, vectors).await
    }

    async fn delete(&self, ids: &[String]) -> Result<()> {
        for chunk in ids.chunks(BATCH) {
            let _: IgnoredAny = self.post("delete", &json!({ "ids": chunk })).await?;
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

/// The results of the first (only) query of a reply, one per hit.
fn first<T>(lists: PerQuery<T>) -> std::vec::IntoIter<Option<T>> {
    lists.and_then(|l| l.into_iter().next()).unwrap_or_default().into_iter()
}

/// Chroma stores flat metadata: scalars, or lists of scalars.
fn check_metadata(documents: &[Document]) -> Result<()> {
    let scalar = |value: &Value| match value {
        Value::String(_) | Value::Bool(_) => true,
        Value::Number(n) => n.as_f64().is_some_and(f64::is_finite),
        _ => false,
    };
    for document in documents {
        for (key, value) in &document.metadata {
            let fine = match value {
                Value::Array(items) => !items.is_empty() && items.iter().all(scalar),
                other => scalar(other),
            };
            if !fine {
                return Err(Error::InvalidInput(format!(
                    "metadata key {:?} cannot be stored in Chroma: values must be strings, \
                     numbers, booleans or non-empty lists of those",
                    shorten(key)
                )));
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used)]

    use super::*;

    #[test]
    fn builds_where_filters() {
        assert_eq!(ChromaFilter::new().to_json(), json!({}));
        assert_eq!(ChromaFilter::new().eq("a", 1).to_json(), json!({"a": {"$eq": 1}}));
        let filter = ChromaFilter::new()
            .eq("lang", "en")
            .ne("draft", true)
            .is_in("tag", ["x", "y"])
            .not_in("tag", ["z"])
            .gte("year", 2020)
            .lte("year", 2025);
        assert_eq!(
            filter.to_json(),
            json!({"$and": [
                {"lang": {"$eq": "en"}},
                {"draft": {"$ne": true}},
                {"tag": {"$in": ["x", "y"]}},
                {"tag": {"$nin": ["z"]}},
                {"year": {"$gte": 2020}},
                {"year": {"$lte": 2025}}
            ]})
        );
    }

    #[test]
    fn scores_are_higher_for_closer() {
        assert_eq!(ChromaDistance::Cosine.score(0.25), 0.75);
        assert_eq!(ChromaDistance::InnerProduct.score(-1.0), 2.0);
        assert!(ChromaDistance::L2.score(0.1) > ChromaDistance::L2.score(2.0));
    }

    #[test]
    fn refuses_metadata_chroma_cannot_store() {
        let ok = Document::new("x").with_metadata("a", 1).with_metadata("b", json!(["x", 2]));
        assert!(check_metadata(&[ok]).is_ok());
        for bad in [Value::Null, json!({"n": 1}), json!([]), json!([null])] {
            let doc = Document::new("x").with_metadata("k", bad);
            assert!(check_metadata(&[doc]).is_err());
        }
    }
}
