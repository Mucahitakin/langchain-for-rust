//! Upstash Vector, through its REST API, as `UpstashVectorStore` of
//! `@langchain/community`.
//!
//! [`UpstashVectorStore`] reads and writes one namespace of an Upstash
//! Vector index. The index (and its dimension and similarity function) is
//! created in the Upstash console; the store only upserts, queries and
//! deletes. The REST URL and token are in `UPSTASH_VECTOR_REST_URL` and
//! `UPSTASH_VECTOR_REST_TOKEN`.
//!
//! ```no_run
//! # async fn demo() -> langchain_core::Result<()> {
//! use std::sync::Arc;
//! use langchain_community::vectorstores::{UpstashFilter, UpstashVectorStore};
//! use langchain_core::{Document, VectorStore};
//! use langchain_core::testing::HashEmbeddings;
//!
//! let store = UpstashVectorStore::from_env(Arc::new(HashEmbeddings::new(8)))?
//!     .with_namespace("docs")?
//!     .with_filter(&UpstashFilter::new().eq("lang", "en"))?;
//! store.add_documents(vec![Document::new("hello").with_metadata("lang", "en")]).await?;
//! let hits = store.similarity_search("hello", 4, None).await?;
//! # Ok(())
//! # }
//! ```

use std::fmt::Write as _;
use std::sync::Arc;

use async_trait::async_trait;
use langchain_core::vectorstores::{Filter, ScoredDocument, ScoredVector, VectorCandidates};
use langchain_core::{Document, Embeddings, Error, Result, SecretString, VectorStore};
use langchain_http::{HttpClient, HttpConfig};
use serde::Deserialize;
use serde::de::IgnoredAny;
use serde_json::{Map, Value, json};

use super::common::{OVERFETCH, check_vector, check_vectors, fresh_id, shorten, validate_segment};

const PROVIDER: &str = "upstash";
/// Vectors sent per upsert request, and ids per delete request.
const BATCH: usize = 1000;
/// Largest `topK` Upstash accepts.
const MAX_TOP_K: usize = 1000;
/// Longest id accepted, in bytes.
const MAX_ID_BYTES: usize = 512;

/// Environment variable read by [`UpstashVectorStore::from_env`] for the URL.
pub const UPSTASH_URL_VARIABLE: &str = "UPSTASH_VECTOR_REST_URL";
/// Environment variable read by [`UpstashVectorStore::from_env`] for the
/// token.
pub const UPSTASH_TOKEN_VARIABLE: &str = "UPSTASH_VECTOR_REST_TOKEN";

/// A metadata filter in Upstash's SQL-like filter language, applied by
/// Upstash before ranking. All conditions must hold.
///
/// Keys are metadata paths (`a.b`, `tags[0]`, `tags[#-1]`), checked against
/// Upstash's identifier syntax. String values are written as quoted
/// literals; since the filter language documents no escape sequence, a
/// string that contains both `'` and `"`, a backslash or a control character
/// is refused instead of being escaped, so no value can change the
/// expression.
///
/// ```
/// use langchain_community::vectorstores::UpstashFilter;
///
/// let filter = UpstashFilter::new().eq("lang", "it's").gte("year", 2020);
/// assert_eq!(filter.to_filter_string().unwrap(), r#"lang = "it's" AND year >= 2020"#);
/// ```
#[derive(Debug, Clone, Default, PartialEq)]
pub struct UpstashFilter {
    conditions: Vec<(String, &'static str, Option<Value>)>,
}

impl UpstashFilter {
    /// A filter that matches everything.
    pub fn new() -> Self {
        Self::default()
    }

    fn with(
        mut self,
        key: impl Into<String>,
        operator: &'static str,
        value: Option<Value>,
    ) -> Self {
        self.conditions.push((key.into(), operator, value));
        self
    }

    /// Requires `key` to equal `value` (a string, number or boolean).
    #[must_use]
    pub fn eq(self, key: impl Into<String>, value: impl Into<Value>) -> Self {
        self.with(key, "=", Some(value.into()))
    }

    /// Requires `key` to differ from `value`.
    #[must_use]
    pub fn ne(self, key: impl Into<String>, value: impl Into<Value>) -> Self {
        self.with(key, "!=", Some(value.into()))
    }

    /// Requires the number at `key` to be greater than `value`.
    #[must_use]
    pub fn gt(self, key: impl Into<String>, value: impl Into<Value>) -> Self {
        self.with(key, ">", Some(value.into()))
    }

    /// Requires the number at `key` to be at least `value`.
    #[must_use]
    pub fn gte(self, key: impl Into<String>, value: impl Into<Value>) -> Self {
        self.with(key, ">=", Some(value.into()))
    }

    /// Requires the number at `key` to be less than `value`.
    #[must_use]
    pub fn lt(self, key: impl Into<String>, value: impl Into<Value>) -> Self {
        self.with(key, "<", Some(value.into()))
    }

    /// Requires the number at `key` to be at most `value`.
    #[must_use]
    pub fn lte(self, key: impl Into<String>, value: impl Into<Value>) -> Self {
        self.with(key, "<=", Some(value.into()))
    }

    /// Requires `key` to equal one of `values`.
    #[must_use]
    pub fn is_in<V: Into<Value>>(
        self,
        key: impl Into<String>,
        values: impl IntoIterator<Item = V>,
    ) -> Self {
        let values = Value::Array(values.into_iter().map(Into::into).collect());
        self.with(key, "IN", Some(values))
    }

    /// Requires `key` to equal none of `values`.
    #[must_use]
    pub fn not_in<V: Into<Value>>(
        self,
        key: impl Into<String>,
        values: impl IntoIterator<Item = V>,
    ) -> Self {
        let values = Value::Array(values.into_iter().map(Into::into).collect());
        self.with(key, "NOT IN", Some(values))
    }

    /// Requires the string at `key` to match a UNIX glob (`*`, `?`,
    /// `[a-z]`), case-sensitively.
    #[must_use]
    pub fn glob(self, key: impl Into<String>, pattern: impl Into<String>) -> Self {
        self.with(key, "GLOB", Some(Value::String(pattern.into())))
    }

    /// Requires the array at `key` to contain `value`.
    #[must_use]
    pub fn contains(self, key: impl Into<String>, value: impl Into<Value>) -> Self {
        self.with(key, "CONTAINS", Some(value.into()))
    }

    /// Requires the metadata to have `key`.
    #[must_use]
    pub fn has_field(self, key: impl Into<String>) -> Self {
        self.with(key, "HAS FIELD", None)
    }

    /// Whether the filter has no conditions.
    pub fn is_empty(&self) -> bool {
        self.conditions.is_empty()
    }

    /// The filter string, its conditions joined with `AND`. Fails on keys
    /// that are not Upstash identifiers and on values that cannot be written
    /// safely (see the type's documentation).
    pub fn to_filter_string(&self) -> Result<String> {
        let mut out = String::new();
        for (key, operator, value) in &self.conditions {
            validate_key(key)?;
            if !out.is_empty() {
                out.push_str(" AND ");
            }
            match value {
                None => {
                    let _ = write!(out, "{operator} {key}");
                }
                Some(Value::Array(items)) => {
                    let items: Result<Vec<String>> = items.iter().map(literal).collect();
                    let _ = write!(out, "{key} {operator} ({})", items?.join(", "));
                }
                Some(value) => {
                    let _ = write!(out, "{key} {operator} {}", literal(value)?);
                }
            }
        }
        Ok(out)
    }
}

/// Keys follow `[a-zA-Z_][a-zA-Z_0-9.\[\]#-]*`.
fn validate_key(key: &str) -> Result<()> {
    let mut bytes = key.bytes();
    let valid = key.len() <= 256
        && bytes.next().is_some_and(|b| b.is_ascii_alphabetic() || b == b'_')
        && bytes.all(|b| b.is_ascii_alphanumeric() || b"_.[]#-".contains(&b));
    if !valid {
        return Err(Error::InvalidInput(format!(
            "Upstash filter keys must start with a letter or `_` and hold only letters, \
             digits, `_`, `.`, `[`, `]`, `#` or `-`; got {:?}",
            shorten(key)
        )));
    }
    Ok(())
}

/// A string literal in whichever quote it does not contain.
pub(crate) fn quote(text: &str) -> Result<String> {
    if text.chars().any(|c| c == '\\' || c.is_control()) {
        return Err(Error::InvalidInput(
            "Upstash filter strings must not contain backslashes or control characters".into(),
        ));
    }
    if !text.contains('\'') {
        Ok(format!("'{text}'"))
    } else if !text.contains('"') {
        Ok(format!("\"{text}\""))
    } else {
        Err(Error::InvalidInput("Upstash filter strings must not contain both `'` and `\"`".into()))
    }
}

fn literal(value: &Value) -> Result<String> {
    match value {
        Value::String(text) => quote(text),
        Value::Bool(b) => Ok(b.to_string()),
        Value::Number(n) if n.as_f64().is_some_and(f64::is_finite) => Ok(n.to_string()),
        _ => Err(Error::InvalidInput(
            "Upstash filter values must be strings, finite numbers or booleans".into(),
        )),
    }
}

/// A [`VectorStore`] backed by one namespace of an Upstash Vector index.
///
/// Each vector carries the document text as its `data` and the metadata as
/// its `metadata`. Writes are upserts: a document whose id exists replaces
/// it, and documents without an id get a random UUID.
///
/// # Filtering
///
/// [`with_filter`](Self::with_filter) sends an [`UpstashFilter`] (or
/// [`with_filter_string`](Self::with_filter_string) any filter string, which
/// you must escape yourself) with every query; Upstash applies it while
/// searching. The closure passed to [`VectorStore::similarity_search`] runs
/// here: the store fetches `k * 4` results, applies it and keeps the best
/// `k`.
///
/// # Scores
///
/// Upstash's own scores of dense indexes, normalized to `0..=1` whatever
/// the similarity function; higher is closer.
#[derive(Clone)]
pub struct UpstashVectorStore {
    http: HttpClient,
    embeddings: Arc<dyn Embeddings>,
    namespace: String,
    filter: Option<String>,
}

#[derive(Deserialize)]
struct Envelope<T> {
    result: T,
}

#[derive(Deserialize)]
struct Hit {
    id: Value,
    score: f32,
    #[serde(default)]
    vector: Option<Vec<f32>>,
    #[serde(default)]
    metadata: Option<Map<String, Value>>,
    #[serde(default)]
    data: Option<String>,
}

impl UpstashVectorStore {
    /// Connects to the index at `url` with its REST token.
    pub fn new(url: &str, token: &SecretString, embeddings: Arc<dyn Embeddings>) -> Result<Self> {
        Self::with_config(HttpConfig::new(url), token, embeddings)
    }

    /// Connects with `UPSTASH_VECTOR_REST_URL` and
    /// `UPSTASH_VECTOR_REST_TOKEN`.
    pub fn from_env(embeddings: Arc<dyn Embeddings>) -> Result<Self> {
        let url = std::env::var(UPSTASH_URL_VARIABLE)
            .map_err(|_| Error::Config(format!("{UPSTASH_URL_VARIABLE} is not set")))?;
        let token = SecretString::from_env(UPSTASH_TOKEN_VARIABLE)?;
        Self::new(&url, &token, embeddings)
    }

    /// Connects with custom timeouts, limits or retries. Plain HTTP is
    /// accepted only for loopback addresses unless `allow_insecure_http` is
    /// set.
    pub fn with_config(
        config: HttpConfig,
        token: &SecretString,
        embeddings: Arc<dyn Embeddings>,
    ) -> Result<Self> {
        let http =
            HttpClient::new(PROVIDER, config)?.with_secret("authorization", "Bearer ", token)?;
        Ok(Self { http, embeddings, namespace: String::new(), filter: None })
    }

    /// Uses this namespace instead of the default (empty) one.
    pub fn with_namespace(mut self, namespace: &str) -> Result<Self> {
        validate_segment("namespaces", namespace, 255)?;
        self.namespace = namespace.into();
        Ok(self)
    }

    /// Sends this filter with every query.
    pub fn with_filter(mut self, filter: &UpstashFilter) -> Result<Self> {
        let text = filter.to_filter_string()?;
        self.filter = (!text.is_empty()).then_some(text);
        Ok(self)
    }

    /// Sends this filter string, in Upstash's own syntax, with every query.
    /// Values in it are not escaped.
    #[must_use]
    pub fn with_filter_string(mut self, filter: impl Into<String>) -> Self {
        self.filter = Some(filter.into());
        self
    }

    fn path(&self, action: &str) -> String {
        if self.namespace.is_empty() {
            format!("/{action}")
        } else {
            format!("/{action}/{}", self.namespace)
        }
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
            .map(|((id, document), vector)| {
                json!({
                    "id": id,
                    "vector": vector,
                    "metadata": document.metadata,
                    "data": document.page_content,
                })
            })
            .collect();
        for chunk in rows.chunks(BATCH) {
            let _: IgnoredAny = self.http.post_json(&self.path("upsert"), &chunk).await?;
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

    /// The body of a query for `top_k` results.
    pub fn query_body(&self, vector: &[f32], top_k: usize, with_vectors: bool) -> Value {
        json!({
            "vector": vector,
            "topK": top_k.min(MAX_TOP_K),
            "includeMetadata": true,
            "includeData": true,
            "includeVectors": with_vectors,
            "filter": self.filter.as_deref().unwrap_or_default(),
        })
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
        let response: Envelope<Vec<Hit>> = self.http.post_json(&self.path("query"), &body).await?;
        let mut hits = Vec::with_capacity(k);
        for hit in response.result {
            let id = match hit.id {
                Value::String(id) => id,
                other => other.to_string(),
            };
            let document = Document {
                id: Some(id),
                page_content: hit.data.unwrap_or_default(),
                metadata: hit.metadata.unwrap_or_default(),
            };
            if filter.is_some_and(|keep| !keep(&document)) {
                continue;
            }
            let vector = match hit.vector {
                Some(vector) => vector,
                None if with_vectors => {
                    return Err(Error::Parse(
                        "Upstash returned a result without its vector".into(),
                    ));
                }
                None => Vec::new(),
            };
            hits.push(ScoredVector { document, score: hit.score, vector });
            if hits.len() == k {
                break;
            }
        }
        Ok(hits)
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
                    "document ids must be 1 to {MAX_ID_BYTES} bytes, got {:?}",
                    shorten(&id)
                )));
            }
            Ok(id)
        })
        .collect()
}

#[async_trait]
impl VectorStore for UpstashVectorStore {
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
                self.http.post_json(&self.path("delete"), &json!({ "ids": chunk })).await?;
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
    fn builds_filter_strings() {
        assert_eq!(UpstashFilter::new().to_filter_string().unwrap(), "");
        let filter = UpstashFilter::new()
            .eq("lang", "en")
            .ne("draft", true)
            .gt("a.b", 1)
            .lte("tags[#-1]", 2.5)
            .is_in("tag", ["x", "y"])
            .not_in("n", [1, 2])
            .glob("title", "Intro*")
            .contains("tags", "rust")
            .has_field("source");
        assert_eq!(
            filter.to_filter_string().unwrap(),
            "lang = 'en' AND draft != true AND a.b > 1 AND tags[#-1] <= 2.5 AND \
             tag IN ('x', 'y') AND n NOT IN (1, 2) AND title GLOB 'Intro*' AND \
             tags CONTAINS 'rust' AND HAS FIELD source"
        );
    }

    #[test]
    fn refuses_values_and_keys_that_could_escape() {
        assert_eq!(quote("it's").unwrap(), "\"it's\"");
        assert_eq!(quote("say \"hi\"").unwrap(), "'say \"hi\"'");
        for bad in ["both ' and \"", "back\\slash", "new\nline"] {
            assert!(quote(bad).is_err(), "{bad}");
        }
        for key in ["a b", "a'b", "1a", "a)OR(b", ""] {
            assert!(UpstashFilter::new().eq(key, 1).to_filter_string().is_err(), "{key}");
        }
        let null = UpstashFilter::new().eq("a", Value::Null);
        assert!(null.to_filter_string().is_err());
        let nested = UpstashFilter::new().is_in("a", [json!([1])]);
        assert!(nested.to_filter_string().is_err());
    }
}
