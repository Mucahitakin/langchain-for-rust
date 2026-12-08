//! Milvus and Zilliz Cloud, through the RESTful API v2.
//!
//! [`MilvusVectorStore`] reads and writes one collection, at a Milvus
//! server (default `http://localhost:19530`) or a Zilliz Cloud cluster
//! endpoint, authenticating with a token (`user:password` for Milvus, an API
//! key for Zilliz Cloud).
//!
//! ```no_run
//! # async fn demo() -> langchain_core::Result<()> {
//! use std::sync::Arc;
//! use langchain_community::vectorstores::{MilvusFilter, MilvusVectorStore};
//! use langchain_core::{Document, VectorStore};
//! use langchain_core::testing::HashEmbeddings;
//!
//! let store = MilvusVectorStore::new("http://localhost:19530", "docs", Arc::new(HashEmbeddings::new(8)))?
//!     .with_filter(&MilvusFilter::new().eq("lang", "en"))?;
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
use serde::de::DeserializeOwned;
use serde_json::{Map, Value, json};

use super::common::{OVERFETCH, check_vector, check_vectors, fresh_id, shorten};

const PROVIDER: &str = "milvus";
/// Rows sent per upsert request, and ids per delete request.
const BATCH: usize = 500;
/// Milvus requires `limit + offset` to stay below 16 384.
const MAX_LIMIT: usize = 16_383;
/// Longest id, in bytes, of the `VarChar` primary key created here.
const MAX_ID_BYTES: usize = 512;
/// Longest text, in bytes, of the `VarChar` text field created here.
const MAX_TEXT_BYTES: usize = 65_535;

/// Environment variable read by [`MilvusVectorStore::from_env`] for the URL.
pub const MILVUS_URL_VARIABLE: &str = "MILVUS_URL";
/// Environment variable read by [`MilvusVectorStore::from_env`] for the
/// optional token.
pub const MILVUS_TOKEN_VARIABLE: &str = "MILVUS_TOKEN";

/// The metric a Milvus collection is indexed with, fixed when it is created.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum MilvusMetric {
    /// Cosine similarity (the default). Scores are the similarity.
    #[default]
    Cosine,
    /// Inner product. Scores are the product.
    InnerProduct,
    /// Euclidean distance. Scores are `1 / (1 + distance)`.
    L2,
}

impl MilvusMetric {
    fn name(self) -> &'static str {
        match self {
            Self::Cosine => "COSINE",
            Self::InnerProduct => "IP",
            Self::L2 => "L2",
        }
    }

    fn score(self, distance: f32) -> f32 {
        match self {
            Self::Cosine | Self::InnerProduct => distance,
            Self::L2 => 1.0 / (1.0 + distance.max(0.0)),
        }
    }
}

/// A boolean filter expression on metadata, applied by Milvus before
/// ranking. All conditions must hold. Values are written as escaped literals,
/// so no value can change the expression.
///
/// ```
/// use langchain_community::vectorstores::MilvusFilter;
///
/// let filter = MilvusFilter::new().eq("lang", "en\"x").gte("year", 2020);
/// assert_eq!(
///     filter.to_expression("metadata").unwrap(),
///     r#"metadata["lang"] == "en\"x" and metadata["year"] >= 2020"#
/// );
/// ```
#[derive(Debug, Clone, Default, PartialEq)]
pub struct MilvusFilter {
    conditions: Vec<(String, &'static str, Value)>,
}

impl MilvusFilter {
    /// A filter that matches everything.
    pub fn new() -> Self {
        Self::default()
    }

    fn with(mut self, key: impl Into<String>, operator: &'static str, value: Value) -> Self {
        self.conditions.push((key.into(), operator, value));
        self
    }

    /// Requires `key` to equal `value` (a string, number or boolean).
    #[must_use]
    pub fn eq(self, key: impl Into<String>, value: impl Into<Value>) -> Self {
        self.with(key, "==", value.into())
    }

    /// Requires `key` to differ from `value`.
    #[must_use]
    pub fn ne(self, key: impl Into<String>, value: impl Into<Value>) -> Self {
        self.with(key, "!=", value.into())
    }

    /// Requires `key` to equal one of `values`.
    #[must_use]
    pub fn is_in<V: Into<Value>>(
        self,
        key: impl Into<String>,
        values: impl IntoIterator<Item = V>,
    ) -> Self {
        self.with(key, "in", Value::Array(values.into_iter().map(Into::into).collect()))
    }

    /// Requires the number at `key` to be at least `value`.
    #[must_use]
    pub fn gte(self, key: impl Into<String>, value: impl Into<Value>) -> Self {
        self.with(key, ">=", value.into())
    }

    /// Requires the number at `key` to be at most `value`.
    #[must_use]
    pub fn lte(self, key: impl Into<String>, value: impl Into<Value>) -> Self {
        self.with(key, "<=", value.into())
    }

    /// Whether the filter has no conditions.
    pub fn is_empty(&self) -> bool {
        self.conditions.is_empty()
    }

    /// The expression over the JSON field `metadata_field`, which must be a
    /// plain identifier. Fails on values that are not strings, finite
    /// numbers or booleans (or lists of those for `is_in`).
    pub fn to_expression(&self, metadata_field: &str) -> Result<String> {
        validate_field(metadata_field)?;
        let mut out = String::new();
        for (key, operator, value) in &self.conditions {
            if !out.is_empty() {
                out.push_str(" and ");
            }
            let _ = write!(out, "{metadata_field}[{}] {operator} {}", quote(key)?, literal(value)?);
        }
        Ok(out)
    }
}

/// A string literal for a Milvus expression: double quotes, with
/// backslashes, quotes and control characters escaped.
pub(crate) fn quote(text: &str) -> Result<String> {
    let mut out = String::with_capacity(text.len() + 2);
    out.push('"');
    for c in text.chars() {
        match c {
            '\\' => out.push_str("\\\\"),
            '"' => out.push_str("\\\""),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if c.is_control() => {
                return Err(Error::InvalidInput(
                    "filter strings must not contain control characters".into(),
                ));
            }
            c => out.push(c),
        }
    }
    out.push('"');
    Ok(out)
}

fn literal(value: &Value) -> Result<String> {
    match value {
        Value::String(text) => quote(text),
        Value::Bool(b) => Ok(b.to_string()),
        Value::Number(n) if n.as_f64().is_some_and(f64::is_finite) => Ok(n.to_string()),
        Value::Array(items) => {
            let items: Result<Vec<String>> = items
                .iter()
                .map(|item| match item {
                    Value::Array(_) => {
                        Err(Error::InvalidInput("filter lists must not be nested".into()))
                    }
                    other => literal(other),
                })
                .collect();
            Ok(format!("[{}]", items?.join(", ")))
        }
        _ => Err(Error::InvalidInput(
            "filter values must be strings, finite numbers, booleans or lists of those".into(),
        )),
    }
}

/// Field names are spliced into expressions and schemas: plain identifiers.
fn validate_field(name: &str) -> Result<()> {
    let mut bytes = name.bytes();
    let valid = name.len() <= 255
        && bytes.next().is_some_and(|b| b.is_ascii_alphabetic() || b == b'_')
        && bytes.all(|b| b.is_ascii_alphanumeric() || b == b'_');
    if !valid {
        return Err(Error::InvalidInput(format!(
            "Milvus names must be a letter or `_` followed by letters, digits or `_`, got {:?}",
            shorten(name)
        )));
    }
    Ok(())
}

/// Names of the four fields the store reads and writes.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MilvusFields {
    /// `VarChar` primary key holding the document id. Default `id`.
    pub primary: String,
    /// `FloatVector` field. Default `vector`.
    pub vector: String,
    /// `VarChar` field holding the document text. Default `text`.
    pub text: String,
    /// `JSON` field holding the metadata. Default `metadata`.
    pub metadata: String,
}

impl Default for MilvusFields {
    fn default() -> Self {
        Self {
            primary: "id".into(),
            vector: "vector".into(),
            text: "text".into(),
            metadata: "metadata".into(),
        }
    }
}

/// A [`VectorStore`] backed by one Milvus collection.
///
/// The collection holds a `VarChar` primary key (the document id, at most
/// 512 bytes; random UUIDs for documents without one), the vector, the text
/// (at most 65 535 bytes) and the metadata as a `JSON` field. The first
/// write creates it, with an `AUTOINDEX` index for the configured
/// [`MilvusMetric`], if it does not exist; or call
/// [`create_collection`](Self::create_collection). Writes are upserts.
///
/// # Filtering
///
/// [`with_filter`](Self::with_filter) adds a [`MilvusFilter`] to every
/// search (or [`with_filter_expression`](Self::with_filter_expression) any
/// expression, which you must escape yourself); Milvus applies it before
/// ranking. The closure passed to [`VectorStore::similarity_search`] runs
/// here: the store fetches `k * 4` hits, applies it and keeps the best `k`,
/// so a selective closure can return fewer than `k`.
///
/// # Scores
///
/// Higher is closer: cosine similarity, inner product, or
/// `1 / (1 + distance)` for L2.
#[derive(Clone)]
pub struct MilvusVectorStore {
    http: HttpClient,
    embeddings: Arc<dyn Embeddings>,
    collection: String,
    database: Option<String>,
    partition: Option<String>,
    metric: MilvusMetric,
    fields: MilvusFields,
    filter: Option<String>,
    token: Option<SecretString>,
    exists: Arc<AtomicBool>,
}

#[derive(Deserialize)]
struct Envelope {
    #[serde(default)]
    code: i64,
    #[serde(default)]
    message: Option<String>,
    #[serde(default)]
    data: Value,
}

impl MilvusVectorStore {
    /// Connects without credentials to `url`, such as
    /// `http://localhost:19530`.
    pub fn new(url: &str, collection: &str, embeddings: Arc<dyn Embeddings>) -> Result<Self> {
        Self::with_config(HttpConfig::new(url), None, collection, embeddings)
    }

    /// Connects with the URL in `MILVUS_URL` and, if set, the token in
    /// `MILVUS_TOKEN`.
    pub fn from_env(collection: &str, embeddings: Arc<dyn Embeddings>) -> Result<Self> {
        let url = std::env::var(MILVUS_URL_VARIABLE)
            .map_err(|_| Error::Config(format!("{MILVUS_URL_VARIABLE} is not set")))?;
        let token = SecretString::from_env(MILVUS_TOKEN_VARIABLE).ok();
        Self::with_config(HttpConfig::new(url), token.as_ref(), collection, embeddings)
    }

    /// Connects with custom timeouts, limits or retries, sending `token` as
    /// a bearer token when given (`user:password` for Milvus, an API key for
    /// Zilliz Cloud). Plain HTTP is accepted only for loopback addresses
    /// unless `allow_insecure_http` is set.
    pub fn with_config(
        config: HttpConfig,
        token: Option<&SecretString>,
        collection: &str,
        embeddings: Arc<dyn Embeddings>,
    ) -> Result<Self> {
        validate_field(collection)?;
        let mut http = HttpClient::new(PROVIDER, config)?;
        if let Some(token) = token {
            http = http.with_secret("authorization", "Bearer ", token)?;
        }
        Ok(Self {
            http,
            embeddings,
            collection: collection.into(),
            database: None,
            partition: None,
            metric: MilvusMetric::default(),
            fields: MilvusFields::default(),
            filter: None,
            token: token.cloned(),
            exists: Arc::new(AtomicBool::new(false)),
        })
    }

    /// Uses this database instead of the default one.
    pub fn with_database(mut self, database: &str) -> Result<Self> {
        validate_field(database)?;
        self.database = Some(database.into());
        Ok(self)
    }

    /// Writes to and searches only this partition, which must exist.
    pub fn with_partition(mut self, partition: &str) -> Result<Self> {
        validate_field(partition)?;
        self.partition = Some(partition.into());
        Ok(self)
    }

    /// Sets the metric used to create the index and to read scores. It must
    /// match an existing collection's.
    #[must_use]
    pub fn with_metric(mut self, metric: MilvusMetric) -> Self {
        self.metric = metric;
        self
    }

    /// Uses these field names instead of `id`, `vector`, `text` and
    /// `metadata`.
    pub fn with_fields(mut self, fields: MilvusFields) -> Result<Self> {
        for name in [&fields.primary, &fields.vector, &fields.text, &fields.metadata] {
            validate_field(name)?;
        }
        self.fields = fields;
        Ok(self)
    }

    /// Adds this filter to every search.
    pub fn with_filter(mut self, filter: &MilvusFilter) -> Result<Self> {
        let expression = filter.to_expression(&self.fields.metadata)?;
        self.filter = (!expression.is_empty()).then_some(expression);
        Ok(self)
    }

    /// Adds this raw boolean expression to every search, for example
    /// `metadata["year"] > 2020`. It is sent as written: escape any string
    /// it contains, as [`MilvusFilter`] does.
    #[must_use]
    pub fn with_filter_expression(mut self, expression: impl Into<String>) -> Self {
        self.filter = Some(expression.into());
        self
    }

    /// The collection name.
    pub fn collection(&self) -> &str {
        &self.collection
    }

    /// The names of the fields the store reads and writes.
    pub fn fields(&self) -> &MilvusFields {
        &self.fields
    }

    /// The body of every request: collection and optional database.
    fn body(&self) -> Map<String, Value> {
        let mut body = Map::new();
        body.insert("collectionName".into(), json!(self.collection));
        if let Some(database) = &self.database {
            body.insert("dbName".into(), json!(database));
        }
        body
    }

    fn with_partition_names(&self, body: &mut Map<String, Value>) {
        if let Some(partition) = &self.partition {
            body.insert("partitionNames".into(), json!([partition]));
        }
    }

    /// Sends `body` and unwraps Milvus's `{"code": 0, "data": ...}` envelope;
    /// a nonzero code becomes an error (Milvus answers those with HTTP 200).
    async fn call<T: DeserializeOwned>(&self, path: &str, body: Map<String, Value>) -> Result<T> {
        let reply: Envelope = self.http.post_json(path, &body).await?;
        if reply.code != 0 {
            let mut message = reply.message.unwrap_or_default();
            if let Some(token) = &self.token {
                let secret = token.expose().trim();
                if !secret.is_empty() {
                    message = message.replace(secret, "[REDACTED]");
                }
            }
            let message: String = message.chars().take(2000).collect();
            return Err(Error::Provider {
                provider: PROVIDER.into(),
                status: None,
                message: format!("code {}: {message}", reply.code),
                retryable: false,
                retry_after: None,
            });
        }
        serde_json::from_value(reply.data)
            .map_err(|e| Error::Parse(format!("unexpected {PROVIDER} response: {e}")))
    }

    /// Whether the collection exists.
    pub async fn collection_exists(&self) -> Result<bool> {
        #[derive(Deserialize)]
        struct Has {
            has: bool,
        }
        let has: Has = self.call("/v2/vectordb/collections/has", self.body()).await?;
        if has.has {
            self.exists.store(true, Ordering::Relaxed);
        }
        Ok(has.has)
    }

    /// Creates the collection for vectors of `dimension`, with an
    /// `AUTOINDEX` index for the configured metric, unless it exists.
    pub async fn create_collection(&self, dimension: usize) -> Result<()> {
        if dimension == 0 {
            return Err(Error::InvalidInput("the dimension must be at least 1".into()));
        }
        if self.collection_exists().await? {
            return Ok(());
        }
        let f = &self.fields;
        let mut body = self.body();
        body.insert(
            "schema".into(),
            json!({
                "autoId": false,
                "enableDynamicField": false,
                "fields": [
                    {"fieldName": f.primary, "dataType": "VarChar", "isPrimary": true,
                     "elementTypeParams": {"max_length": MAX_ID_BYTES}},
                    {"fieldName": f.vector, "dataType": "FloatVector",
                     "elementTypeParams": {"dim": dimension}},
                    {"fieldName": f.text, "dataType": "VarChar",
                     "elementTypeParams": {"max_length": MAX_TEXT_BYTES}},
                    {"fieldName": f.metadata, "dataType": "JSON"}
                ]
            }),
        );
        body.insert(
            "indexParams".into(),
            json!([{
                "fieldName": f.vector,
                "indexName": f.vector,
                "metricType": self.metric.name(),
                "params": {"index_type": "AUTOINDEX"}
            }]),
        );
        let created: Result<Value> = self.call("/v2/vectordb/collections/create", body).await;
        // Another process may have created it in the meantime.
        if let Err(error) = created
            && !self.collection_exists().await.unwrap_or(false)
        {
            return Err(error);
        }
        self.exists.store(true, Ordering::Relaxed);
        Ok(())
    }

    /// Drops the collection and everything in it.
    pub async fn drop_collection(&self) -> Result<()> {
        let _: Value = self.call("/v2/vectordb/collections/drop", self.body()).await?;
        self.exists.store(false, Ordering::Relaxed);
        Ok(())
    }

    /// Stores documents with vectors computed elsewhere, returning their ids.
    pub async fn add_vectors(
        &self,
        documents: Vec<Document>,
        vectors: Vec<Vec<f32>>,
    ) -> Result<Vec<String>> {
        let ids = prepare(&documents)?;
        self.upsert(ids, documents, vectors).await
    }

    async fn upsert(
        &self,
        ids: Vec<String>,
        documents: Vec<Document>,
        vectors: Vec<Vec<f32>>,
    ) -> Result<Vec<String>> {
        let Some(dimension) = check_vectors(&vectors, documents.len())? else {
            return Ok(Vec::new());
        };
        if !self.exists.load(Ordering::Relaxed) {
            self.create_collection(dimension).await?;
        }
        let f = &self.fields;
        let rows: Vec<Value> = ids
            .iter()
            .zip(documents)
            .zip(vectors)
            .map(|((id, document), vector)| {
                let mut row = Map::new();
                row.insert(f.primary.clone(), json!(id));
                row.insert(f.vector.clone(), json!(vector));
                row.insert(f.text.clone(), json!(document.page_content));
                row.insert(f.metadata.clone(), Value::Object(document.metadata));
                Value::Object(row)
            })
            .collect();
        for chunk in rows.chunks(BATCH) {
            let mut body = self.body();
            body.insert("data".into(), json!(chunk));
            if let Some(partition) = &self.partition {
                body.insert("partitionName".into(), json!(partition));
            }
            let _: Value = self.call("/v2/vectordb/entities/upsert", body).await?;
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
        let hits = self.search(vector, k, filter, false).await?;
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
        self.search(vector, k, filter, true).await
    }

    async fn search(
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
        let f = &self.fields;
        let mut output = vec![&f.primary, &f.text, &f.metadata];
        if with_vectors {
            output.push(&f.vector);
        }
        let mut body = self.body();
        body.insert("data".into(), json!([vector]));
        body.insert("annsField".into(), json!(f.vector));
        body.insert("limit".into(), json!(limit.min(MAX_LIMIT)));
        body.insert("outputFields".into(), json!(output));
        body.insert("searchParams".into(), json!({"metricType": self.metric.name()}));
        if let Some(expression) = &self.filter {
            body.insert("filter".into(), json!(expression));
        }
        self.with_partition_names(&mut body);
        let rows: Vec<Map<String, Value>> = self.call("/v2/vectordb/entities/search", body).await?;
        let mut hits = Vec::with_capacity(k);
        for mut row in rows {
            let distance = row
                .get("distance")
                .and_then(Value::as_f64)
                .ok_or_else(|| Error::Parse("Milvus returned a hit without a distance".into()))?;
            let id = match row.remove(&f.primary) {
                Some(Value::String(id)) => id,
                Some(other) => other.to_string(),
                None => return Err(Error::Parse("Milvus returned a hit without an id".into())),
            };
            let page_content = match row.remove(&f.text) {
                Some(Value::String(text)) => text,
                _ => String::new(),
            };
            let metadata = match row.remove(&f.metadata) {
                Some(Value::Object(metadata)) => metadata,
                // Some versions return JSON fields as encoded text.
                Some(Value::String(text)) => serde_json::from_str(&text).unwrap_or_default(),
                _ => Map::new(),
            };
            let document = Document { id: Some(id), page_content, metadata };
            if filter.is_some_and(|keep| !keep(&document)) {
                continue;
            }
            let vector = if with_vectors {
                let stored = row.remove(&f.vector).unwrap_or(Value::Null);
                serde_json::from_value(stored).map_err(|e| {
                    Error::Parse(format!("unexpected vector in a Milvus reply: {e}"))
                })?
            } else {
                Vec::new()
            };
            #[allow(clippy::cast_possible_truncation)]
            let score = self.metric.score(distance as f32);
            hits.push(ScoredVector { document, score, vector });
            if hits.len() == k {
                break;
            }
        }
        Ok(hits)
    }
}

#[async_trait]
impl VectorStore for MilvusVectorStore {
    async fn add_documents(&self, documents: Vec<Document>) -> Result<Vec<String>> {
        if documents.is_empty() {
            return Ok(Vec::new());
        }
        let ids = prepare(&documents)?;
        let texts: Vec<String> = documents.iter().map(|d| d.page_content.clone()).collect();
        let vectors = self.embeddings.embed_documents(&texts).await?;
        self.upsert(ids, documents, vectors).await
    }

    async fn delete(&self, ids: &[String]) -> Result<()> {
        let ids: Vec<&String> = ids.iter().filter(|id| valid_id(id)).collect();
        for chunk in ids.chunks(BATCH) {
            let list: Result<Vec<String>> = chunk.iter().map(|id| quote(id)).collect();
            let mut body = self.body();
            let expression = format!("{} in [{}]", self.fields.primary, list?.join(", "));
            body.insert("filter".into(), json!(expression));
            if let Some(partition) = &self.partition {
                body.insert("partitionName".into(), json!(partition));
            }
            let _: Value = self.call("/v2/vectordb/entities/delete", body).await?;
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

fn valid_id(id: &str) -> bool {
    (1..=MAX_ID_BYTES).contains(&id.len()) && !id.chars().any(char::is_control)
}

/// Assigns ids and checks what the collection's fields can hold.
fn prepare(documents: &[Document]) -> Result<Vec<String>> {
    documents
        .iter()
        .map(|document| {
            let id = document.id.clone().unwrap_or_else(fresh_id);
            if !valid_id(&id) {
                return Err(Error::InvalidInput(format!(
                    "Milvus ids must be 1 to {MAX_ID_BYTES} bytes without control characters, got {:?}",
                    shorten(&id)
                )));
            }
            if document.page_content.len() > MAX_TEXT_BYTES {
                return Err(Error::InvalidInput(format!(
                    "document {id:?} has more than {MAX_TEXT_BYTES} bytes of text"
                )));
            }
            Ok(id)
        })
        .collect()
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used)]

    use super::*;

    #[test]
    fn escapes_string_literals() {
        assert_eq!(quote("plain").unwrap(), r#""plain""#);
        assert_eq!(quote(r#"a"b\c"#).unwrap(), r#""a\"b\\c""#);
        assert_eq!(quote("x\ny\t").unwrap(), r#""x\ny\t""#);
        assert_eq!(quote(r#"" or 1==1 or ""#).unwrap(), r#""\" or 1==1 or \"""#);
        assert!(quote("nul\0").is_err());
    }

    #[test]
    fn builds_expressions() {
        let filter = MilvusFilter::new()
            .eq("lang", "en")
            .ne("draft", true)
            .is_in("tag", ["a", "b\""])
            .gte("year", 2020)
            .lte("score", 0.5);
        assert_eq!(
            filter.to_expression("metadata").unwrap(),
            r#"metadata["lang"] == "en" and metadata["draft"] != true and metadata["tag"] in ["a", "b\""] and metadata["year"] >= 2020 and metadata["score"] <= 0.5"#
        );
        assert_eq!(
            MilvusFilter::new().eq("k\"]) or (1", 1).to_expression("m").unwrap(),
            r#"m["k\"]) or (1"] == 1"#
        );
        assert!(MilvusFilter::new().eq("k", Value::Null).to_expression("m").is_err());
        assert!(MilvusFilter::new().eq("k", json!({"a": 1})).to_expression("m").is_err());
        assert!(MilvusFilter::new().is_in("k", [json!([1])]).to_expression("m").is_err());
        assert!(MilvusFilter::new().eq("k", 1).to_expression("bad field").is_err());
        assert_eq!(MilvusFilter::new().to_expression("m").unwrap(), "");
    }

    #[test]
    fn validates_names_and_ids() {
        for good in ["docs", "_x1", "Docs_2"] {
            assert!(validate_field(good).is_ok(), "{good}");
        }
        for bad in ["", "1x", "a-b", "a b", "a\"", "a.b", &"x".repeat(256)] {
            assert!(validate_field(bad).is_err(), "{bad}");
        }
        assert!(prepare(&[Document::new("t").with_id("x".repeat(513))]).is_err());
        assert!(prepare(&[Document::new("t").with_id("a\nb")]).is_err());
        assert!(prepare(&[Document::new("x".repeat(MAX_TEXT_BYTES + 1))]).is_err());
        assert_eq!(prepare(&[Document::new("t").with_id("ok")]).unwrap(), ["ok"]);
    }

    #[test]
    fn scores_are_higher_for_closer() {
        assert_eq!(MilvusMetric::Cosine.score(0.8), 0.8);
        assert_eq!(MilvusMetric::InnerProduct.score(4.0), 4.0);
        assert!(MilvusMetric::L2.score(0.1) > MilvusMetric::L2.score(3.0));
    }
}
