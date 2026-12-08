//! The vector store.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use async_trait::async_trait;
use langchain_core::vectorstores::{Filter, ScoredDocument, ScoredVector, VectorCandidates};
use langchain_core::{Document, Embeddings, Error, Result, SecretString, VectorStore};
use langchain_http::{HttpClient, HttpConfig};
use serde::de::IgnoredAny;
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value, json};
use url::Url;

use crate::filter::QdrantFilter;
use crate::{API_KEY_VARIABLE, DEFAULT_CONTENT_KEY, DEFAULT_METADATA_KEY, URL_VARIABLE};

const PROVIDER: &str = "qdrant";
/// Points sent per upsert request.
const BATCH: usize = 256;
/// Largest `limit` asked of Qdrant.
const MAX_LIMIT: usize = 10_000;
/// How many more points to fetch when a closure filter will discard some.
const OVERFETCH: usize = 4;

/// How Qdrant compares vectors; fixed when the collection is created.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Distance {
    /// Cosine similarity (the default). Scores are the similarity.
    #[default]
    Cosine,
    /// Euclidean distance. Scores are `1 / (1 + distance)`.
    Euclid,
    /// Dot product. Scores are the dot product.
    Dot,
    /// Manhattan distance. Scores are `1 / (1 + distance)`.
    Manhattan,
}

impl Distance {
    fn name(self) -> &'static str {
        match self {
            Self::Cosine => "Cosine",
            Self::Euclid => "Euclid",
            Self::Dot => "Dot",
            Self::Manhattan => "Manhattan",
        }
    }

    /// Turns Qdrant's score into one where higher is closer.
    fn score(self, raw: f32) -> f32 {
        match self {
            Self::Cosine | Self::Dot => raw,
            Self::Euclid | Self::Manhattan => 1.0 / (1.0 + raw.max(0.0)),
        }
    }
}

#[derive(Clone)]
enum ServerFilter {
    Typed(QdrantFilter),
    Raw(Value),
}

/// A [`VectorStore`] backed by one Qdrant collection.
///
/// # Identifiers
///
/// Qdrant point ids are unsigned integers or UUIDs. Document ids must be one
/// of the two (an integer is sent as a number); documents without an id get
/// a random UUID. Other ids are refused by [`add_documents`](VectorStore::add_documents)
/// and ignored by [`delete`](VectorStore::delete), since no such point can exist.
///
/// # Collection
///
/// The first write checks that the collection exists and creates it with
/// the dimension of the first vector and the configured [`Distance`] if not.
/// [`create_collection`](Self::create_collection) does the same explicitly.
///
/// # Filtering
///
/// [`with_filter`](Self::with_filter) sends a [`QdrantFilter`] (or
/// [`with_raw_filter`](Self::with_raw_filter) any Qdrant filter) with every
/// search; Qdrant applies it before ranking. The closure passed to
/// [`VectorStore::similarity_search`] runs here instead: the store fetches
/// `k * 4` points (at most 10 000), applies it, and keeps the best `k`, so a
/// selective closure can return fewer than `k`.
///
/// # Scores
///
/// Higher is closer: cosine similarity, dot product, or `1 / (1 + d)` for
/// the Euclidean and Manhattan distances.
#[derive(Clone)]
pub struct QdrantVectorStore {
    http: HttpClient,
    embeddings: Arc<dyn Embeddings>,
    collection: String,
    vector_name: Option<String>,
    distance: Distance,
    content_key: String,
    metadata_key: String,
    filter: Option<ServerFilter>,
    exists: Arc<AtomicBool>,
}

/// A point id, the document id, its text and its metadata.
type Prepared = (Value, String, String, Map<String, Value>);

#[derive(Serialize)]
struct Point {
    id: Value,
    vector: Value,
    payload: Map<String, Value>,
}

#[derive(Deserialize)]
struct Reply<T> {
    result: T,
}

#[derive(Deserialize)]
struct Exists {
    exists: bool,
}

#[derive(Deserialize)]
struct QueryResult {
    #[serde(default)]
    points: Vec<ScoredPoint>,
}

#[derive(Deserialize)]
struct ScoredPoint {
    id: Value,
    score: f32,
    #[serde(default)]
    payload: Option<Map<String, Value>>,
    #[serde(default)]
    vector: Option<Value>,
}

impl QdrantVectorStore {
    /// Connects without an API key to `url`, such as `http://localhost:6333`.
    pub fn new(url: &str, collection: &str, embeddings: Arc<dyn Embeddings>) -> Result<Self> {
        Self::with_config(HttpConfig::new(url), None, collection, embeddings)
    }

    /// Connects with the URL in `QDRANT_URL` and, if set, the key in
    /// `QDRANT_API_KEY`.
    pub fn from_env(collection: &str, embeddings: Arc<dyn Embeddings>) -> Result<Self> {
        let url = std::env::var(URL_VARIABLE)
            .map_err(|_| Error::Config(format!("{URL_VARIABLE} is not set")))?;
        let key = SecretString::from_env(API_KEY_VARIABLE).ok();
        Self::with_config(HttpConfig::new(url), key.as_ref(), collection, embeddings)
    }

    /// Connects with custom timeouts, limits or retries, sending `api_key`
    /// in the `api-key` header when given. Plain HTTP is accepted only for
    /// loopback addresses unless `allow_insecure_http` is set.
    pub fn with_config(
        mut config: HttpConfig,
        api_key: Option<&SecretString>,
        collection: &str,
        embeddings: Arc<dyn Embeddings>,
    ) -> Result<Self> {
        validate_collection(collection)?;
        config.base_url = base_url(&config.base_url)?;
        let mut http = HttpClient::new(PROVIDER, config)?;
        if let Some(key) = api_key {
            http = http.with_secret("api-key", "", key)?;
        }
        Ok(Self {
            http,
            embeddings,
            collection: collection.to_owned(),
            vector_name: None,
            distance: Distance::default(),
            content_key: DEFAULT_CONTENT_KEY.to_owned(),
            metadata_key: DEFAULT_METADATA_KEY.to_owned(),
            filter: None,
            exists: Arc::new(AtomicBool::new(false)),
        })
    }

    /// Uses this named vector of the collection instead of the default one.
    pub fn with_vector_name(mut self, name: impl Into<String>) -> Result<Self> {
        let name = name.into();
        if name.is_empty() || name.len() > 255 || name.chars().any(char::is_control) {
            return Err(Error::InvalidInput(
                "vector names must be 1 to 255 printable characters".into(),
            ));
        }
        self.vector_name = Some(name);
        Ok(self)
    }

    /// Sets the distance used to create the collection and to read scores.
    /// It must match the collection's own if it already exists.
    #[must_use]
    pub fn with_distance(mut self, distance: Distance) -> Self {
        self.distance = distance;
        self
    }

    /// Stores the document text under this payload key instead of `content`.
    #[must_use]
    pub fn with_content_payload_key(mut self, key: impl Into<String>) -> Self {
        self.content_key = key.into();
        self
    }

    /// Stores the metadata under this payload key instead of `metadata`. An
    /// empty key stores metadata fields at the top level of the payload.
    #[must_use]
    pub fn with_metadata_payload_key(mut self, key: impl Into<String>) -> Self {
        self.metadata_key = key.into();
        self
    }

    /// Sends this filter with every search, so Qdrant applies it before
    /// ranking.
    #[must_use]
    pub fn with_filter(mut self, filter: QdrantFilter) -> Self {
        self.filter = (!filter.is_empty()).then_some(ServerFilter::Typed(filter));
        self
    }

    /// Sends this filter, in Qdrant's own JSON form, with every search. Keys
    /// are payload paths, so metadata fields are `metadata.<key>`.
    #[must_use]
    pub fn with_raw_filter(mut self, filter: Value) -> Self {
        self.filter = Some(ServerFilter::Raw(filter));
        self
    }

    /// The collection name.
    pub fn collection(&self) -> &str {
        &self.collection
    }

    /// The payload key that holds the metadata.
    pub fn metadata_payload_key(&self) -> &str {
        &self.metadata_key
    }

    /// Whether the collection exists.
    pub async fn collection_exists(&self) -> Result<bool> {
        let path = format!("/collections/{}/exists", self.collection);
        let reply: Reply<Exists> = self.http.get_json(&path).await.map_err(readable)?;
        if reply.result.exists {
            self.exists.store(true, Ordering::Relaxed);
        }
        Ok(reply.result.exists)
    }

    /// Creates the collection for vectors of `dimension` with the configured
    /// distance (and vector name), unless it exists already.
    pub async fn create_collection(&self, dimension: usize) -> Result<()> {
        if dimension == 0 {
            return Err(Error::InvalidInput("the dimension must be at least 1".into()));
        }
        if self.collection_exists().await? {
            return Ok(());
        }
        let params = json!({"size": dimension, "distance": self.distance.name()});
        let vectors = match &self.vector_name {
            Some(name) => json!({ name: params }),
            None => params,
        };
        let path = format!("/collections/{}", self.collection);
        let created: Result<Reply<IgnoredAny>> =
            self.http.put_json(&path, &json!({"vectors": vectors})).await.map_err(readable);
        // Another process may have created it in the meantime.
        if let Err(error) = created
            && !self.collection_exists().await.unwrap_or(false)
        {
            return Err(error);
        }
        self.exists.store(true, Ordering::Relaxed);
        Ok(())
    }

    /// Deletes the collection and every point in it.
    pub async fn delete_collection(&self) -> Result<()> {
        let path = format!("/collections/{}", self.collection);
        let _: Reply<IgnoredAny> = self.http.delete_json(&path).await.map_err(readable)?;
        self.exists.store(false, Ordering::Relaxed);
        Ok(())
    }

    /// Stores documents with vectors computed elsewhere, returning their ids.
    pub async fn add_vectors(
        &self,
        documents: Vec<Document>,
        vectors: Vec<Vec<f32>>,
    ) -> Result<Vec<String>> {
        let prepared = self.prepare(documents)?;
        self.upsert(prepared, vectors).await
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
    /// vectors (normalized to unit length by Qdrant for cosine collections).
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
        let limit = if filter.is_some() { k.saturating_mul(OVERFETCH) } else { k };
        let mut body = json!({
            "query": vector,
            "limit": limit.min(MAX_LIMIT),
            "with_payload": true,
            "with_vector": with_vectors,
        });
        if let Some(name) = &self.vector_name {
            body["using"] = json!(name);
            if with_vectors {
                body["with_vector"] = json!([name]);
            }
        }
        match &self.filter {
            Some(ServerFilter::Typed(f)) => body["filter"] = f.to_json(&self.metadata_key),
            Some(ServerFilter::Raw(f)) => body["filter"] = f.clone(),
            None => {}
        }
        let path = format!("/collections/{}/points/query", self.collection);
        let reply: Reply<QueryResult> =
            self.http.post_json(&path, &body).await.map_err(readable)?;
        let mut hits = Vec::with_capacity(k);
        for point in reply.result.points {
            let document = self.to_document(&point.id, point.payload.unwrap_or_default());
            if filter.is_some_and(|keep| !keep(&document)) {
                continue;
            }
            let vector = match point.vector {
                Some(found) if with_vectors => self.read_vector(found)?,
                _ => Vec::new(),
            };
            hits.push(ScoredVector { document, score: self.distance.score(point.score), vector });
            if hits.len() == k {
                break;
            }
        }
        Ok(hits)
    }

    /// Converts documents into point ids and payloads before any network call.
    fn prepare(&self, documents: Vec<Document>) -> Result<Vec<Prepared>> {
        documents
            .into_iter()
            .map(|document| {
                let id = document.id.unwrap_or_else(fresh_uuid);
                let point_id = point_id(&id).ok_or_else(|| {
                    Error::InvalidInput(format!(
                        "Qdrant point ids must be unsigned integers or UUIDs, got {:?}",
                        id.chars().take(64).collect::<String>()
                    ))
                })?;
                Ok((point_id, id, document.page_content, document.metadata))
            })
            .collect()
    }

    async fn upsert(&self, prepared: Vec<Prepared>, vectors: Vec<Vec<f32>>) -> Result<Vec<String>> {
        if prepared.len() != vectors.len() {
            return Err(Error::InvalidInput(format!(
                "got {} vectors for {} documents",
                vectors.len(),
                prepared.len()
            )));
        }
        let Some(dimension) = vectors.first().map(Vec::len) else { return Ok(Vec::new()) };
        for vector in &vectors {
            check_vector(vector)?;
            if vector.len() != dimension {
                return Err(Error::InvalidInput(format!(
                    "vectors have different dimensions: {dimension} and {}",
                    vector.len()
                )));
            }
        }
        if !self.exists.load(Ordering::Relaxed) {
            self.create_collection(dimension).await?;
        }
        let mut ids = Vec::with_capacity(prepared.len());
        let mut points = Vec::with_capacity(prepared.len());
        for ((point_id, id, content, metadata), vector) in prepared.into_iter().zip(vectors) {
            let vector = match &self.vector_name {
                Some(name) => json!({ name: vector }),
                None => json!(vector),
            };
            points.push(Point { id: point_id, vector, payload: self.payload(content, metadata) });
            ids.push(id);
        }
        let path = format!("/collections/{}/points?wait=true", self.collection);
        for chunk in points.chunks(BATCH) {
            let _: Reply<IgnoredAny> =
                self.http.put_json(&path, &json!({"points": chunk})).await.map_err(readable)?;
        }
        Ok(ids)
    }

    fn payload(&self, content: String, metadata: Map<String, Value>) -> Map<String, Value> {
        let mut payload = Map::new();
        if self.metadata_key.is_empty() {
            payload.extend(metadata);
        } else {
            payload.insert(self.metadata_key.clone(), Value::Object(metadata));
        }
        payload.insert(self.content_key.clone(), Value::String(content));
        payload
    }

    fn to_document(&self, id: &Value, mut payload: Map<String, Value>) -> Document {
        let page_content = match payload.remove(&self.content_key) {
            Some(Value::String(text)) => text,
            Some(Value::Null) | None => String::new(),
            Some(other) => other.to_string(),
        };
        let metadata = if self.metadata_key.is_empty() {
            payload
        } else {
            match payload.remove(&self.metadata_key) {
                Some(Value::Object(metadata)) => metadata,
                _ => Map::new(),
            }
        };
        let id = match id {
            Value::String(id) => id.clone(),
            other => other.to_string(),
        };
        Document { id: Some(id), page_content, metadata }
    }

    /// Reads a stored vector: a plain list, or a map of named vectors.
    fn read_vector(&self, found: Value) -> Result<Vec<f32>> {
        let found = match (found, &self.vector_name) {
            (Value::Object(mut named), Some(name)) => named.remove(name).unwrap_or(Value::Null),
            (Value::Object(mut named), None) => named.remove("").unwrap_or(Value::Null),
            (other, _) => other,
        };
        serde_json::from_value(found)
            .map_err(|e| Error::Parse(format!("unexpected vector in a Qdrant reply: {e}")))
    }
}

#[async_trait]
impl VectorStore for QdrantVectorStore {
    async fn add_documents(&self, documents: Vec<Document>) -> Result<Vec<String>> {
        if documents.is_empty() {
            return Ok(Vec::new());
        }
        let texts: Vec<String> = documents.iter().map(|d| d.page_content.clone()).collect();
        // Check ids first so a bad one does not cost an embedding call.
        let prepared = self.prepare(documents)?;
        let vectors = self.embeddings.embed_documents(&texts).await?;
        self.upsert(prepared, vectors).await
    }

    async fn delete(&self, ids: &[String]) -> Result<()> {
        let points: Vec<Value> = ids.iter().filter_map(|id| point_id(id)).collect();
        if points.is_empty() {
            return Ok(());
        }
        let path = format!("/collections/{}/points/delete?wait=true", self.collection);
        for chunk in points.chunks(BATCH * 4) {
            let _: Reply<IgnoredAny> =
                self.http.post_json(&path, &json!({"points": chunk})).await.map_err(readable)?;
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

/// The point id for a document id: a number for unsigned integers, the
/// UUID itself for UUIDs, `None` for anything else.
fn point_id(id: &str) -> Option<Value> {
    if !id.is_empty() && id.bytes().all(|b| b.is_ascii_digit()) {
        return id.parse::<u64>().ok().filter(|n| n.to_string() == id).map(Value::from);
    }
    is_uuid(id).then(|| Value::String(id.to_owned()))
}

/// The hyphenated 8-4-4-4-12 form, any case.
fn is_uuid(id: &str) -> bool {
    let groups: Vec<&str> = id.split('-').collect();
    groups.len() == 5
        && groups
            .iter()
            .zip([8, 4, 4, 4, 12])
            .all(|(group, len)| group.len() == len && group.bytes().all(|b| b.is_ascii_hexdigit()))
}

/// A random version 4 UUID.
fn fresh_uuid() -> String {
    let bits = fastrand::u128(..) & !(0xF << 76) & !(0x3 << 62) | (0x4 << 76) | (0x2 << 62);
    let hex = format!("{bits:032x}");
    format!("{}-{}-{}-{}-{}", &hex[..8], &hex[8..12], &hex[12..16], &hex[16..20], &hex[20..])
}

/// Collection names become a path segment: keep them to a safe alphabet.
fn validate_collection(name: &str) -> Result<()> {
    let valid = (1..=255).contains(&name.len())
        && name != "."
        && name != ".."
        && name.bytes().all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'-' | b'.'));
    if !valid {
        return Err(Error::InvalidInput(
            "collection names must be 1 to 255 ASCII letters, digits, `_`, `-` or `.`".into(),
        ));
    }
    Ok(())
}

fn base_url(url: &str) -> Result<String> {
    let url = url.trim().trim_end_matches('/');
    let parsed =
        Url::parse(url).map_err(|e| Error::Config(format!("the Qdrant URL is not valid: {e}")))?;
    if parsed.query().is_some() {
        return Err(Error::Config("the Qdrant URL must not contain a query".into()));
    }
    Ok(url.to_owned())
}

fn check_vector(vector: &[f32]) -> Result<()> {
    // JSON has no NaN or infinity; serde_json would silently send null.
    if vector.is_empty() || !vector.iter().all(|x| x.is_finite()) {
        return Err(Error::InvalidInput("vector is empty or not finite".into()));
    }
    Ok(())
}

/// Qdrant errors look like `{"status":{"error":"..."},"time":0.1}`; show
/// the message alone.
fn readable(error: Error) -> Error {
    match error {
        Error::Provider { provider, status, message, retryable, retry_after } => {
            let parsed = serde_json::from_str::<Value>(&message).ok();
            let message = parsed
                .as_ref()
                .and_then(|v| v.get("status")?.get("error")?.as_str())
                .map(str::to_owned)
                .unwrap_or(message);
            Error::Provider { provider, status, message, retryable, retry_after }
        }
        other => other,
    }
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used)]

    use super::*;

    #[test]
    fn maps_ids() {
        assert_eq!(point_id("42"), Some(json!(42)));
        assert_eq!(point_id("042"), None);
        assert_eq!(point_id("99999999999999999999"), None);
        let uuid = "550e8400-e29b-41d4-a716-446655440000";
        assert_eq!(point_id(uuid), Some(json!(uuid)));
        for bad in [
            "",
            "doc-1",
            "550e8400e29b41d4a716446655440000",
            "550e8400-e29b-41d4-a716-44665544000g",
        ] {
            assert_eq!(point_id(bad), None, "{bad}");
        }
        let fresh = fresh_uuid();
        assert!(is_uuid(&fresh), "{fresh}");
        assert_eq!(&fresh[14..15], "4");
        assert!(matches!(&fresh[19..20], "8" | "9" | "a" | "b"), "{fresh}");
        assert_ne!(fresh, fresh_uuid());
    }

    #[test]
    fn validates_collections_and_urls() {
        for good in ["docs", "my_docs-2.v1"] {
            assert!(validate_collection(good).is_ok());
        }
        for bad in ["", ".", "..", "a/b", "a b", "a?x", "a%2f", &"x".repeat(256)] {
            assert!(validate_collection(bad).is_err(), "{bad}");
        }
        assert_eq!(base_url("http://localhost:6333/").unwrap(), "http://localhost:6333");
        assert!(base_url("http://localhost:6333?x=1").is_err());
    }

    #[test]
    fn converts_scores_to_higher_is_closer() {
        assert_eq!(Distance::Cosine.score(0.5), 0.5);
        assert_eq!(Distance::Dot.score(3.0), 3.0);
        assert!(Distance::Euclid.score(0.0) > Distance::Euclid.score(1.0));
        assert_eq!(Distance::Manhattan.score(1.0), 0.5);
    }

    #[test]
    fn unwraps_errors() {
        let error = Error::Provider {
            provider: PROVIDER.into(),
            status: Some(400),
            message: r#"{"status":{"error":"Wrong input: bad dim"},"time":0.1}"#.into(),
            retryable: false,
            retry_after: None,
        };
        let text = readable(error).to_string();
        assert!(text.contains("Wrong input: bad dim") && !text.contains("time"), "{text}");
    }
}
