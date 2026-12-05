//! turbopuffer, through its REST API v2, as `TurbopufferVectorStore` of
//! `@langchain/community`.
//!
//! [`TurbopufferVectorStore`] reads and writes one namespace. Namespaces
//! are created by their first write. The API key is in
//! `TURBOPUFFER_API_KEY`; the endpoint is regional,
//! `https://{region}.turbopuffer.com` (see [`turbopuffer_region_url`]).
//!
//! ```no_run
//! # async fn demo() -> langchain_core::Result<()> {
//! use std::sync::Arc;
//! use langchain_community::vectorstores::{TurbopufferFilter, TurbopufferVectorStore};
//! use langchain_core::{Document, VectorStore};
//! use langchain_core::testing::HashEmbeddings;
//!
//! let store = TurbopufferVectorStore::from_env("docs", Arc::new(HashEmbeddings::new(8)))?
//!     .with_filter(TurbopufferFilter::new().eq("lang", "en"));
//! store.add_documents(vec![Document::new("hello").with_metadata("lang", "en")]).await?;
//! let hits = store.similarity_search("hello", 4, None).await?;
//! # Ok(())
//! # }
//! ```

use std::sync::Arc;

use async_trait::async_trait;
use langchain_core::vectorstores::{Filter, ScoredDocument, ScoredVector, VectorCandidates};
use langchain_core::{Document, Embeddings, Error, Result, SecretString, VectorStore};
use langchain_http::{HttpClient, HttpConfig};
use serde::Deserialize;
use serde::de::IgnoredAny;
use serde_json::{Map, Value, json};

use super::common::{OVERFETCH, check_vector, check_vectors, fresh_id, shorten, validate_segment};

const PROVIDER: &str = "turbopuffer";
/// Rows sent per write request, and ids per delete request.
const BATCH: usize = 1000;
/// Largest `top_k` turbopuffer accepts.
const MAX_TOP_K: usize = 10_000;
/// Longest string id turbopuffer accepts, in bytes.
const MAX_ID_BYTES: usize = 64;
/// Attribute holding the document text.
const TEXT_ATTRIBUTE: &str = "text";
/// Attribute holding the whole metadata as JSON text.
const METADATA_ATTRIBUTE: &str = "metadata";
/// Region used by [`TurbopufferVectorStore::from_env`] unless
/// `TURBOPUFFER_REGION` says otherwise.
pub const DEFAULT_TURBOPUFFER_REGION: &str = "gcp-us-central1";

/// The endpoint of a turbopuffer region, such as `gcp-us-central1` or
/// `aws-us-east-1`.
pub fn turbopuffer_region_url(region: &str) -> Result<String> {
    let valid = (1..=64).contains(&region.len())
        && region.bytes().all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'-');
    if !valid {
        return Err(Error::InvalidInput(format!(
            "turbopuffer regions are lowercase letters, digits and `-`, got {:?}",
            shorten(region)
        )));
    }
    Ok(format!("https://{region}.turbopuffer.com"))
}

/// The distance a namespace ranks by, set by its first write.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum TurbopufferDistance {
    /// Cosine distance (the default). Scores are `1 - distance`, the cosine
    /// similarity.
    #[default]
    Cosine,
    /// Squared Euclidean distance. Scores are `1 / (1 + distance)`.
    EuclideanSquared,
}

impl TurbopufferDistance {
    fn name(self) -> &'static str {
        match self {
            Self::Cosine => "cosine_distance",
            Self::EuclideanSquared => "euclidean_squared",
        }
    }

    fn score(self, distance: f32) -> f32 {
        match self {
            Self::Cosine => 1.0 - distance,
            Self::EuclideanSquared => 1.0 / (1.0 + distance.max(0.0)),
        }
    }
}

/// A filter on attributes in turbopuffer's JSON form, applied by
/// turbopuffer while searching. All conditions must hold.
///
/// Keys name top-level metadata keys, which the store also writes as
/// attributes of their own (see [`TurbopufferVectorStore`]). Values travel
/// as JSON, so they need no escaping.
///
/// ```
/// use langchain_community::vectorstores::TurbopufferFilter;
/// use serde_json::json;
///
/// let filter = TurbopufferFilter::new().eq("lang", "en").gte("year", 2020);
/// assert_eq!(filter.to_json(), json!(["And", [["lang", "Eq", "en"], ["year", "Gte", 2020]]]));
/// ```
#[derive(Debug, Clone, Default, PartialEq)]
pub struct TurbopufferFilter {
    conditions: Vec<Value>,
}

impl TurbopufferFilter {
    /// A filter that matches everything.
    pub fn new() -> Self {
        Self::default()
    }

    fn with(mut self, key: &str, operator: &str, value: Value) -> Self {
        self.conditions.push(json!([key, operator, value]));
        self
    }

    /// Requires `key` to equal `value`.
    #[must_use]
    pub fn eq(self, key: &str, value: impl Into<Value>) -> Self {
        self.with(key, "Eq", value.into())
    }

    /// Requires `key` to differ from `value`.
    #[must_use]
    pub fn not_eq(self, key: &str, value: impl Into<Value>) -> Self {
        self.with(key, "NotEq", value.into())
    }

    /// Requires `key` to equal one of `values`.
    #[must_use]
    pub fn is_in<V: Into<Value>>(self, key: &str, values: impl IntoIterator<Item = V>) -> Self {
        self.with(key, "In", Value::Array(values.into_iter().map(Into::into).collect()))
    }

    /// Requires `key` to equal none of `values`.
    #[must_use]
    pub fn not_in<V: Into<Value>>(self, key: &str, values: impl IntoIterator<Item = V>) -> Self {
        self.with(key, "NotIn", Value::Array(values.into_iter().map(Into::into).collect()))
    }

    /// Requires `key` to be greater than `value`.
    #[must_use]
    pub fn gt(self, key: &str, value: impl Into<Value>) -> Self {
        self.with(key, "Gt", value.into())
    }

    /// Requires `key` to be at least `value`.
    #[must_use]
    pub fn gte(self, key: &str, value: impl Into<Value>) -> Self {
        self.with(key, "Gte", value.into())
    }

    /// Requires `key` to be less than `value`.
    #[must_use]
    pub fn lt(self, key: &str, value: impl Into<Value>) -> Self {
        self.with(key, "Lt", value.into())
    }

    /// Requires `key` to be at most `value`.
    #[must_use]
    pub fn lte(self, key: &str, value: impl Into<Value>) -> Self {
        self.with(key, "Lte", value.into())
    }

    /// Requires the string at `key` to match a glob pattern.
    #[must_use]
    pub fn glob(self, key: &str, pattern: impl Into<String>) -> Self {
        self.with(key, "Glob", Value::String(pattern.into()))
    }

    /// Requires the array at `key` to contain `value`.
    #[must_use]
    pub fn contains(self, key: &str, value: impl Into<Value>) -> Self {
        self.with(key, "Contains", value.into())
    }

    /// Whether the filter has no conditions.
    pub fn is_empty(&self) -> bool {
        self.conditions.is_empty()
    }

    /// The filter in turbopuffer's form: one condition alone, several under
    /// `And`.
    pub fn to_json(&self) -> Value {
        match self.conditions.as_slice() {
            [] => Value::Null,
            [one] => one.clone(),
            all => json!(["And", all]),
        }
    }
}

/// A [`VectorStore`] backed by one turbopuffer namespace.
///
/// Each row holds the id, the `vector`, the text in `text` and the whole
/// metadata as JSON text in `metadata`. Top-level metadata values that
/// turbopuffer can hold as attributes (strings, numbers, booleans and
/// non-empty lists of strings or numbers) under keys that are plain
/// identifiers (other than `id`, `vector`, `text` and `metadata`) are also
/// written as attributes of their own, so they can be filtered on. Keep one
/// type per key across documents, as turbopuffer requires.
///
/// Writes are upserts; documents without an id get a random UUID. Ids are
/// strings of at most 64 bytes.
///
/// # Filtering
///
/// [`with_filter`](Self::with_filter) sends a [`TurbopufferFilter`] (or
/// [`with_filters_json`](Self::with_filters_json) any filter in
/// turbopuffer's form) with every query; turbopuffer applies it while
/// searching. The closure passed to [`VectorStore::similarity_search`] runs
/// here: the store fetches `k * 4` rows, applies it and keeps the best `k`.
///
/// # Scores
///
/// Higher is closer: `1 - distance` for cosine, `1 / (1 + distance)` for
/// squared Euclidean.
#[derive(Clone)]
pub struct TurbopufferVectorStore {
    http: HttpClient,
    embeddings: Arc<dyn Embeddings>,
    namespace: String,
    distance: TurbopufferDistance,
    filter: Option<Value>,
}

#[derive(Deserialize)]
struct QueryResponse {
    #[serde(default)]
    rows: Vec<Map<String, Value>>,
}

impl TurbopufferVectorStore {
    /// Connects to `url` (see [`turbopuffer_region_url`]) with an API key.
    pub fn new(
        url: &str,
        api_key: &SecretString,
        namespace: &str,
        embeddings: Arc<dyn Embeddings>,
    ) -> Result<Self> {
        Self::with_config(HttpConfig::new(url), api_key, namespace, embeddings)
    }

    /// Connects with `TURBOPUFFER_API_KEY`, to `TURBOPUFFER_BASE_URL` if set,
    /// else to the region in `TURBOPUFFER_REGION` (default
    /// [`DEFAULT_TURBOPUFFER_REGION`]).
    pub fn from_env(namespace: &str, embeddings: Arc<dyn Embeddings>) -> Result<Self> {
        let key = SecretString::from_env("TURBOPUFFER_API_KEY")?;
        let var = |name: &str| std::env::var(name).ok().filter(|v| !v.trim().is_empty());
        let url = match var("TURBOPUFFER_BASE_URL") {
            Some(url) => url,
            None => turbopuffer_region_url(
                &var("TURBOPUFFER_REGION").unwrap_or_else(|| DEFAULT_TURBOPUFFER_REGION.into()),
            )?,
        };
        Self::new(&url, &key, namespace, embeddings)
    }

    /// Connects with custom timeouts, limits or retries. Plain HTTP is
    /// accepted only for loopback addresses unless `allow_insecure_http` is
    /// set.
    pub fn with_config(
        config: HttpConfig,
        api_key: &SecretString,
        namespace: &str,
        embeddings: Arc<dyn Embeddings>,
    ) -> Result<Self> {
        validate_segment("namespaces", namespace, 128)?;
        let http =
            HttpClient::new(PROVIDER, config)?.with_secret("authorization", "Bearer ", api_key)?;
        Ok(Self {
            http,
            embeddings,
            namespace: namespace.into(),
            distance: TurbopufferDistance::default(),
            filter: None,
        })
    }

    /// Sets the distance sent with writes and used to turn distances into
    /// scores. It must match the namespace's.
    #[must_use]
    pub fn with_distance(mut self, distance: TurbopufferDistance) -> Self {
        self.distance = distance;
        self
    }

    /// Sends this filter with every query.
    #[must_use]
    pub fn with_filter(mut self, filter: TurbopufferFilter) -> Self {
        self.filter = (!filter.is_empty()).then(|| filter.to_json());
        self
    }

    /// Sends this filter, in turbopuffer's own JSON form, with every query.
    #[must_use]
    pub fn with_filters_json(mut self, filters: Value) -> Self {
        self.filter = Some(filters);
        self
    }

    fn path(&self) -> String {
        format!("/v2/namespaces/{}", self.namespace)
    }

    /// Deletes the namespace and everything in it; a missing one is fine.
    pub async fn delete_namespace(&self) -> Result<()> {
        match self.http.delete_json::<IgnoredAny>(&self.path()).await {
            Ok(_) | Err(Error::Provider { status: Some(404), .. }) => Ok(()),
            Err(error) => Err(error),
        }
    }

    /// The row written for one document.
    pub fn row(&self, id: &str, document: &Document, vector: &[f32]) -> Result<Value> {
        let mut row = Map::new();
        for (key, value) in &document.metadata {
            if is_attribute_name(key) && is_attribute_value(value) {
                row.insert(key.clone(), value.clone());
            }
        }
        let metadata = serde_json::to_string(&document.metadata)
            .map_err(|e| Error::InvalidInput(format!("metadata cannot be encoded: {e}")))?;
        row.insert("id".into(), json!(id));
        row.insert("vector".into(), json!(vector));
        row.insert(TEXT_ATTRIBUTE.into(), json!(document.page_content));
        row.insert(METADATA_ATTRIBUTE.into(), json!(metadata));
        Ok(Value::Object(row))
    }

    /// Stores documents with vectors computed elsewhere, returning their ids.
    pub async fn add_vectors(
        &self,
        documents: Vec<Document>,
        vectors: Vec<Vec<f32>>,
    ) -> Result<Vec<String>> {
        let ids = document_ids(&documents)?;
        if check_vectors(&vectors, documents.len())?.is_none() {
            return Ok(Vec::new());
        }
        let rows: Vec<Value> = ids
            .iter()
            .zip(&documents)
            .zip(&vectors)
            .map(|((id, document), vector)| self.row(id, document, vector))
            .collect::<Result<_>>()?;
        for chunk in rows.chunks(BATCH) {
            let body = json!({"upsert_rows": chunk, "distance_metric": self.distance.name()});
            let _: IgnoredAny = self.http.post_json(&self.path(), &body).await?;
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

    /// The body of a query for `top_k` rows.
    pub fn query_body(&self, vector: &[f32], top_k: usize, with_vectors: bool) -> Value {
        let mut attributes = vec![TEXT_ATTRIBUTE, METADATA_ATTRIBUTE];
        if with_vectors {
            attributes.push("vector");
        }
        let mut body = json!({
            "rank_by": ["vector", "ANN", vector],
            "top_k": top_k.min(MAX_TOP_K),
            "include_attributes": attributes,
        });
        if let Some(filter) = &self.filter {
            body["filters"] = filter.clone();
        }
        body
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
        let body = self.query_body(vector, n, with_vectors);
        let response: QueryResponse =
            self.http.post_json(&format!("{}/query", self.path()), &body).await?;
        let mut hits = Vec::with_capacity(k);
        for mut row in response.rows {
            let id = match row.remove("id") {
                Some(Value::String(id)) => id,
                Some(other) => other.to_string(),
                None => return Err(Error::Parse("turbopuffer returned a row without id".into())),
            };
            let distance = row
                .get("$dist")
                .and_then(Value::as_f64)
                .ok_or_else(|| Error::Parse("turbopuffer returned a row without $dist".into()))?;
            let page_content = match row.remove(TEXT_ATTRIBUTE) {
                Some(Value::String(text)) => text,
                _ => String::new(),
            };
            let metadata = match row.remove(METADATA_ATTRIBUTE) {
                Some(Value::String(text)) => serde_json::from_str(&text).unwrap_or_default(),
                _ => Map::new(),
            };
            let document = Document { id: Some(id), page_content, metadata };
            if filter.is_some_and(|keep| !keep(&document)) {
                continue;
            }
            let vector = if with_vectors {
                row.get("vector").and_then(read_vector).ok_or_else(|| {
                    Error::Parse("turbopuffer returned a row without its vector".into())
                })?
            } else {
                Vec::new()
            };
            let score = self.distance.score(distance as f32);
            hits.push(ScoredVector { document, score, vector });
            if hits.len() == k {
                break;
            }
        }
        Ok(hits)
    }
}

fn read_vector(value: &Value) -> Option<Vec<f32>> {
    value.as_array()?.iter().map(|x| x.as_f64().map(|x| x as f32)).collect()
}

/// Metadata keys that become attributes: plain identifiers, not reserved.
fn is_attribute_name(key: &str) -> bool {
    let mut bytes = key.bytes();
    key.len() <= 128
        && bytes.next().is_some_and(|b| b.is_ascii_alphabetic() || b == b'_')
        && bytes.all(|b| b.is_ascii_alphanumeric() || b == b'_')
        && !matches!(key, "id" | "vector" | TEXT_ATTRIBUTE | METADATA_ATTRIBUTE)
}

/// Values turbopuffer stores as attributes: scalars, or non-empty lists of
/// strings or of numbers.
fn is_attribute_value(value: &Value) -> bool {
    match value {
        Value::String(_) | Value::Bool(_) => true,
        Value::Number(n) => n.as_f64().is_some_and(f64::is_finite),
        Value::Array(items) => {
            !items.is_empty()
                && (items.iter().all(Value::is_string)
                    || items.iter().all(|x| x.as_f64().is_some_and(f64::is_finite)))
        }
        _ => false,
    }
}

/// The ids of a write: the documents' own, or fresh UUIDs.
fn document_ids(documents: &[Document]) -> Result<Vec<String>> {
    documents
        .iter()
        .map(|d| {
            let id = d.id.clone().unwrap_or_else(fresh_id);
            if id.is_empty() || id.len() > MAX_ID_BYTES {
                return Err(Error::InvalidInput(format!(
                    "turbopuffer ids must be 1 to {MAX_ID_BYTES} bytes, got {:?}",
                    shorten(&id)
                )));
            }
            Ok(id)
        })
        .collect()
}

#[async_trait]
impl VectorStore for TurbopufferVectorStore {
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
        for chunk in ids.chunks(BATCH) {
            let _: IgnoredAny =
                self.http.post_json(&self.path(), &json!({"deletes": chunk})).await?;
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
        assert_eq!(TurbopufferFilter::new().to_json(), Value::Null);
        assert_eq!(TurbopufferFilter::new().eq("a", 1).to_json(), json!(["a", "Eq", 1]));
        let filter = TurbopufferFilter::new()
            .not_eq("a", "x")
            .is_in("b", [1, 2])
            .not_in("c", ["z"])
            .gt("d", 1)
            .lt("d", 9)
            .lte("e", 2)
            .glob("f", "a*")
            .contains("g", "t");
        assert_eq!(
            filter.to_json(),
            json!([
                "And",
                [
                    ["a", "NotEq", "x"],
                    ["b", "In", [1, 2]],
                    ["c", "NotIn", ["z"]],
                    ["d", "Gt", 1],
                    ["d", "Lt", 9],
                    ["e", "Lte", 2],
                    ["f", "Glob", "a*"],
                    ["g", "Contains", "t"]
                ]
            ])
        );
    }

    #[test]
    fn picks_attribute_metadata_and_scores() {
        assert!(is_attribute_name("lang"));
        for bad in ["id", "vector", "text", "metadata", "a-b", "$dist", ""] {
            assert!(!is_attribute_name(bad), "{bad}");
        }
        assert!(is_attribute_value(&json!(["a", "b"])));
        for bad in [json!(null), json!({"a": 1}), json!([]), json!(["a", 1])] {
            assert!(!is_attribute_value(&bad), "{bad}");
        }
        assert_eq!(TurbopufferDistance::Cosine.score(0.25), 0.75);
        assert!(
            TurbopufferDistance::EuclideanSquared.score(0.1)
                > TurbopufferDistance::EuclideanSquared.score(2.0)
        );
        assert_eq!(
            turbopuffer_region_url("aws-us-east-1").unwrap(),
            "https://aws-us-east-1.turbopuffer.com"
        );
        assert!(turbopuffer_region_url("evil.com/x").is_err());
    }
}
