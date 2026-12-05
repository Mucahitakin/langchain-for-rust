//! ClickHouse, through its HTTP interface, as `ClickHouseStore` of
//! `@langchain/community`.
//!
//! [`ClickHouseStore`] keeps documents in one table of a ClickHouse server
//! (default port 8123, or ClickHouse Cloud on 8443) and ranks them with
//! `cosineDistance` or `L2Distance`. Every value travels as a query
//! parameter (`{name:Type}` in the SQL, `param_name` in the URL); only
//! validated database, table and setting names are spliced into SQL.
//!
//! ```no_run
//! # async fn demo() -> langchain_core::Result<()> {
//! use std::sync::Arc;
//! use langchain_community::vectorstores::{ClickHouseFilter, ClickHouseStore};
//! use langchain_core::{Document, VectorStore};
//! use langchain_core::testing::HashEmbeddings;
//!
//! let store = ClickHouseStore::new("http://localhost:8123", "docs", Arc::new(HashEmbeddings::new(8)))?
//!     .with_filter(ClickHouseFilter::new().eq("lang", "en"))?;
//! store.add_documents(vec![Document::new("hello").with_metadata("lang", "en")]).await?;
//! let hits = store.similarity_search("hello", 4, None).await?;
//! # Ok(())
//! # }
//! ```

use std::collections::BTreeMap;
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

use super::common::{
    OVERFETCH, basic_credentials, check_vector, check_vectors, fresh_id, percent_encode, shorten,
    validate_identifier,
};

const PROVIDER: &str = "clickhouse";
/// Rows sent per insert request.
const BATCH: usize = 1000;
/// Ids per delete statement.
const DELETE_BATCH: usize = 1000;
/// Database used unless changed with [`ClickHouseStore::with_database`].
pub const DEFAULT_DATABASE: &str = "default";

/// The distance searches rank by.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ClickHouseMetric {
    /// `cosineDistance` (the default). Scores are `1 - distance`, the cosine
    /// similarity.
    #[default]
    Cosine,
    /// `L2Distance`. Scores are `1 / (1 + distance)`.
    L2,
}

impl ClickHouseMetric {
    fn function(self) -> &'static str {
        match self {
            Self::Cosine => "cosineDistance",
            Self::L2 => "L2Distance",
        }
    }

    fn score(self, distance: f32) -> f32 {
        match self {
            Self::Cosine => 1.0 - distance,
            Self::L2 => 1.0 / (1.0 + distance.max(0.0)),
        }
    }
}

/// A condition on the JSON metadata, applied by ClickHouse in `WHERE`
/// before ranking. All conditions must hold. Keys and values are bound as
/// query parameters, never spliced into the SQL.
///
/// ```
/// use langchain_community::vectorstores::ClickHouseFilter;
///
/// let filter = ClickHouseFilter::new().eq("lang", "en").gte("year", 2020);
/// let (sql, params) = filter.to_sql().unwrap();
/// assert_eq!(
///     sql,
///     "JSONExtractString(metadata, {f0k:String}) = {f0v:String} AND \
///      JSONExtractFloat(metadata, {f1k:String}) >= {f1v:Float64}"
/// );
/// assert_eq!(params["f0v"], "en");
/// ```
#[derive(Debug, Clone, Default, PartialEq)]
pub struct ClickHouseFilter {
    conditions: Vec<(String, &'static str, Value)>,
}

impl ClickHouseFilter {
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
        self.with(key, "=", value.into())
    }

    /// Requires `key` to differ from `value`.
    #[must_use]
    pub fn ne(self, key: impl Into<String>, value: impl Into<Value>) -> Self {
        self.with(key, "!=", value.into())
    }

    /// Requires the number at `key` to be greater than `value`.
    #[must_use]
    pub fn gt(self, key: impl Into<String>, value: impl Into<f64>) -> Self {
        self.with(key, ">", json!(value.into()))
    }

    /// Requires the number at `key` to be at least `value`.
    #[must_use]
    pub fn gte(self, key: impl Into<String>, value: impl Into<f64>) -> Self {
        self.with(key, ">=", json!(value.into()))
    }

    /// Requires the number at `key` to be less than `value`.
    #[must_use]
    pub fn lt(self, key: impl Into<String>, value: impl Into<f64>) -> Self {
        self.with(key, "<", json!(value.into()))
    }

    /// Requires the number at `key` to be at most `value`.
    #[must_use]
    pub fn lte(self, key: impl Into<String>, value: impl Into<f64>) -> Self {
        self.with(key, "<=", json!(value.into()))
    }

    /// Requires the string at `key` to equal one of `values`.
    #[must_use]
    pub fn is_in<S: Into<String>>(
        self,
        key: impl Into<String>,
        values: impl IntoIterator<Item = S>,
    ) -> Self {
        let values = values.into_iter().map(|v| Value::String(v.into())).collect();
        self.with(key, "IN", Value::Array(values))
    }

    /// Whether the filter has no conditions.
    pub fn is_empty(&self) -> bool {
        self.conditions.is_empty()
    }

    /// The `WHERE` condition and its parameters, named `f{n}k` and `f{n}v`.
    pub fn to_sql(&self) -> Result<(String, BTreeMap<String, String>)> {
        let mut sql = String::new();
        let mut params = BTreeMap::new();
        for (n, (key, operator, value)) in self.conditions.iter().enumerate() {
            if !sql.is_empty() {
                sql.push_str(" AND ");
            }
            let (k, v) = (format!("f{n}k"), format!("f{n}v"));
            params.insert(k.clone(), escape_param(key)?);
            let (extract, ty, text) = match value {
                Value::String(text) => ("JSONExtractString", "String", escape_param(text)?),
                Value::Bool(b) => ("JSONExtractBool", "Bool", b.to_string()),
                Value::Number(number) if number.as_f64().is_some_and(f64::is_finite) => {
                    ("JSONExtractFloat", "Float64", number.to_string())
                }
                Value::Array(items) if *operator == "IN" => {
                    let items: Result<Vec<String>> = items
                        .iter()
                        .map(|item| match item {
                            Value::String(text) => array_string(text),
                            _ => Err(Error::InvalidInput("IN takes strings".into())),
                        })
                        .collect();
                    params.insert(v.clone(), format!("[{}]", items?.join(",")));
                    let _ = write!(
                        sql,
                        "has({{{v}:Array(String)}}, JSONExtractString(metadata, {{{k}:String}}))"
                    );
                    continue;
                }
                _ => {
                    return Err(Error::InvalidInput(
                        "filter values must be strings, finite numbers or booleans".into(),
                    ));
                }
            };
            params.insert(v.clone(), text);
            let _ = write!(sql, "{extract}(metadata, {{{k}:String}}) {operator} {{{v}:{ty}}}");
        }
        Ok((sql, params))
    }
}

/// A raw `WHERE` condition with its own parameters (`{name:Type}` in the
/// SQL), for conditions [`ClickHouseFilter`] cannot express. Parameter
/// values are bound, but the SQL text is used as written: never build it
/// from untrusted input.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct ClickHouseWhere {
    /// The condition, such as `JSONHas(metadata, {key:String})`.
    pub sql: String,
    /// Parameter names (letters, digits, `_`) and their values, written as
    /// ClickHouse parses them (`[1,2]` for arrays, plain text for strings).
    pub params: BTreeMap<String, String>,
}

/// Escapes a parameter value in ClickHouse's "escaped" format, which the
/// HTTP interface parses parameters with.
pub(crate) fn escape_param(text: &str) -> Result<String> {
    let mut out = String::with_capacity(text.len());
    for c in text.chars() {
        match c {
            '\\' => out.push_str("\\\\"),
            '\t' => out.push_str("\\t"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\0' => out.push_str("\\0"),
            c => out.push(c),
        }
    }
    Ok(out)
}

/// A string element of an array parameter: single-quoted, with `\` and `'`
/// escaped.
fn array_string(text: &str) -> Result<String> {
    let mut out = String::with_capacity(text.len() + 2);
    out.push('\'');
    for c in text.chars() {
        match c {
            '\\' => out.push_str("\\\\"),
            '\'' => out.push_str("\\'"),
            '\t' => out.push_str("\\t"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\0' => out.push_str("\\0"),
            c => out.push(c),
        }
    }
    out.push('\'');
    Ok(out)
}

/// A [`VectorStore`] backed by one ClickHouse table.
///
/// The table holds `id String`, `text String`, `metadata String` (JSON
/// text) and `vector Array(Float32)`, with a check that every vector has
/// the dimension given at creation. It uses `ReplacingMergeTree` ordered by
/// `id`, and searches read it with `FINAL`, so a document added again with
/// the same id replaces the old one; documents without an id get a random
/// UUID. Deletes are lightweight `DELETE FROM`. The first write creates the
/// table (and the database) unless they exist; or call
/// [`create_table`](Self::create_table).
///
/// [`with_vector_index`](Self::with_vector_index) adds an HNSW
/// `vector_similarity` index at creation, which needs ClickHouse 25.1 or
/// later; it is used by queries without `FINAL`, so turn on
/// [`with_final`](Self::with_final)`(false)` too if ids are never reused.
///
/// # Filtering
///
/// [`with_filter`](Self::with_filter) adds a [`ClickHouseFilter`] (or
/// [`with_where`](Self::with_where) a raw [`ClickHouseWhere`]) to every
/// search. The closure passed to [`VectorStore::similarity_search`] runs
/// here: the store fetches `k * 4` rows, applies it and keeps the best `k`.
///
/// # Scores
///
/// Higher is closer: `1 - cosineDistance`, or `1 / (1 + L2Distance)`.
#[derive(Clone)]
pub struct ClickHouseStore {
    http: HttpClient,
    embeddings: Arc<dyn Embeddings>,
    database: String,
    table: String,
    metric: ClickHouseMetric,
    vector_index: bool,
    final_read: bool,
    filter: Option<ClickHouseWhere>,
    ready: Arc<AtomicBool>,
}

#[derive(Deserialize)]
struct JsonReply {
    #[serde(default)]
    data: Vec<Map<String, Value>>,
}

impl ClickHouseStore {
    /// Connects as the `default` user without a password to `url`, such as
    /// `http://localhost:8123`.
    pub fn new(url: &str, table: &str, embeddings: Arc<dyn Embeddings>) -> Result<Self> {
        Self::with_config(HttpConfig::new(url), None, table, embeddings)
    }

    /// Connects with `CLICKHOUSE_URL`, and with `CLICKHOUSE_USER` and
    /// `CLICKHOUSE_PASSWORD` when set.
    pub fn from_env(table: &str, embeddings: Arc<dyn Embeddings>) -> Result<Self> {
        let var = |name: &str| std::env::var(name).ok().filter(|v| !v.trim().is_empty());
        let url = var("CLICKHOUSE_URL")
            .ok_or_else(|| Error::Config("CLICKHOUSE_URL is not set".into()))?;
        let credentials = match var("CLICKHOUSE_USER") {
            Some(user) => Some((user, SecretString::from_env("CLICKHOUSE_PASSWORD")?)),
            None => None,
        };
        let credentials = credentials.as_ref().map(|(user, password)| (user.as_str(), password));
        Self::with_config(HttpConfig::new(url), credentials, table, embeddings)
    }

    /// Connects with custom timeouts, limits or retries and optional HTTP
    /// basic credentials (`user`, `password`). Plain HTTP is accepted only
    /// for loopback addresses unless `allow_insecure_http` is set.
    pub fn with_config(
        config: HttpConfig,
        credentials: Option<(&str, &SecretString)>,
        table: &str,
        embeddings: Arc<dyn Embeddings>,
    ) -> Result<Self> {
        validate_identifier("table names", table, 128)?;
        let mut http = HttpClient::new(PROVIDER, config)?;
        if let Some((user, password)) = credentials {
            if user.contains(':') {
                return Err(Error::InvalidInput("user names must not contain `:`".into()));
            }
            let encoded = basic_credentials(user, password);
            http = http.with_secret("authorization", "Basic ", &encoded)?.with_redacted(password);
        }
        Ok(Self {
            http,
            embeddings,
            database: DEFAULT_DATABASE.into(),
            table: table.into(),
            metric: ClickHouseMetric::default(),
            vector_index: false,
            final_read: true,
            filter: None,
            ready: Arc::default(),
        })
    }

    /// Uses this database instead of `default`.
    pub fn with_database(mut self, database: &str) -> Result<Self> {
        validate_identifier("database names", database, 128)?;
        self.database = database.into();
        self.ready = Arc::default();
        Ok(self)
    }

    /// Sets the distance searches rank by (and the vector index's).
    #[must_use]
    pub fn with_metric(mut self, metric: ClickHouseMetric) -> Self {
        self.metric = metric;
        self
    }

    /// Adds an HNSW `vector_similarity` index when the store creates the
    /// table.
    #[must_use]
    pub fn with_vector_index(mut self, on: bool) -> Self {
        self.vector_index = on;
        self
    }

    /// Whether searches read with `FINAL` (the default), which hides rows
    /// replaced by a later write with the same id.
    #[must_use]
    pub fn with_final(mut self, on: bool) -> Self {
        self.final_read = on;
        self
    }

    /// Adds this filter to every search. Fails on values it cannot bind.
    pub fn with_filter(mut self, filter: ClickHouseFilter) -> Result<Self> {
        self.filter = if filter.is_empty() {
            None
        } else {
            let (sql, params) = filter.to_sql()?;
            Some(ClickHouseWhere { sql, params })
        };
        Ok(self)
    }

    /// Adds this raw condition to every search. Parameter names must be
    /// letters, digits or `_` and must not start with `q_`.
    pub fn with_where(mut self, condition: ClickHouseWhere) -> Result<Self> {
        for name in condition.params.keys() {
            validate_identifier("parameter names", name, 64)?;
            if name.starts_with("q_") {
                return Err(Error::InvalidInput(
                    "parameter names starting with `q_` are reserved".into(),
                ));
            }
        }
        self.filter = Some(condition);
        Ok(self)
    }

    fn qualified(&self) -> String {
        format!("`{}`.`{}`", self.database, self.table)
    }

    /// Runs `sql` with `params`, returning the body as JSON (`null` when
    /// empty).
    async fn run<R: for<'de> Deserialize<'de>>(
        &self,
        sql: String,
        params: &BTreeMap<String, String>,
        settings: &[(&str, &str)],
    ) -> Result<R> {
        let mut path = String::from("/?wait_end_of_query=1");
        for (name, value) in settings {
            let _ = write!(path, "&{name}={}", percent_encode(value));
        }
        for (name, value) in params {
            let _ = write!(path, "&param_{name}={}", percent_encode(value));
        }
        self.http.post_bytes(&path, "text/plain; charset=utf-8", sql).await
    }

    /// The `CREATE TABLE` statement for vectors of `dimension`.
    pub fn create_table_sql(&self, dimension: usize) -> String {
        let index = if self.vector_index {
            format!(
                ",\n  INDEX vector_index vector TYPE vector_similarity('hnsw', '{}', {dimension})",
                self.metric.function()
            )
        } else {
            String::new()
        };
        format!(
            "CREATE TABLE IF NOT EXISTS {} (\n  id String,\n  text String,\n  metadata String,\n  \
             vector Array(Float32),\n  CONSTRAINT vector_dimension CHECK length(vector) = \
             {dimension}{index}\n) ENGINE = ReplacingMergeTree ORDER BY id",
            self.qualified()
        )
    }

    /// Creates the database and the table for vectors of `dimension` unless
    /// they exist.
    pub async fn create_table(&self, dimension: usize) -> Result<()> {
        if self.ready.load(Ordering::Acquire) {
            return Ok(());
        }
        if dimension == 0 || dimension > 65_536 {
            return Err(Error::InvalidInput("dimension must be between 1 and 65536".into()));
        }
        let none = BTreeMap::new();
        let sql = format!("CREATE DATABASE IF NOT EXISTS `{}`", self.database);
        let _: IgnoredAny = self.run(sql, &none, &[]).await?;
        let settings: &[(&str, &str)] = if self.vector_index {
            &[("allow_experimental_vector_similarity_index", "1")]
        } else {
            &[]
        };
        let _: IgnoredAny = self.run(self.create_table_sql(dimension), &none, settings).await?;
        self.ready.store(true, Ordering::Release);
        Ok(())
    }

    /// Drops the table and everything in it.
    pub async fn drop_table(&self) -> Result<()> {
        self.ready.store(false, Ordering::Release);
        let sql = format!("DROP TABLE IF EXISTS {}", self.qualified());
        let _: IgnoredAny = self.run(sql, &BTreeMap::new(), &[]).await?;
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
        self.create_table(dimension).await?;
        let rows: Vec<_> = ids.iter().zip(&documents).zip(&vectors).collect();
        let insert = format!("INSERT INTO {} FORMAT JSONEachRow", self.qualified());
        for chunk in rows.chunks(BATCH) {
            let mut body = String::new();
            for ((id, document), vector) in chunk {
                let metadata = serde_json::to_string(&document.metadata)
                    .map_err(|e| Error::InvalidInput(format!("metadata cannot be encoded: {e}")))?;
                let row = json!({
                    "id": id,
                    "text": document.page_content,
                    "metadata": metadata,
                    "vector": vector,
                });
                body.push_str(&row.to_string());
                body.push('\n');
            }
            let path = format!("/?query={}&wait_end_of_query=1", percent_encode(&insert));
            let _: IgnoredAny = self.http.post_bytes(&path, "application/x-ndjson", body).await?;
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

    /// The search statement and its parameters for `limit` rows.
    pub fn search_sql(
        &self,
        vector: &[f32],
        limit: usize,
        with_vectors: bool,
    ) -> (String, BTreeMap<String, String>) {
        let mut params = self.filter.as_ref().map(|f| f.params.clone()).unwrap_or_default();
        let values: Vec<String> = vector.iter().map(|x| format!("{x:?}")).collect();
        params.insert("q_vector".into(), format!("[{}]", values.join(",")));
        params.insert("q_limit".into(), limit.to_string());
        let columns =
            if with_vectors { "id, text, metadata, vector" } else { "id, text, metadata" };
        let final_read = if self.final_read { " FINAL" } else { "" };
        let condition = match &self.filter {
            Some(filter) => format!(" WHERE {}", filter.sql),
            None => String::new(),
        };
        let sql = format!(
            "SELECT {columns}, {}(vector, {{q_vector:Array(Float32)}}) AS distance FROM {}{final_read}\
             {condition} ORDER BY distance ASC LIMIT {{q_limit:UInt32}} FORMAT JSON",
            self.metric.function(),
            self.qualified(),
        );
        (sql, params)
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
        let (sql, params) = self.search_sql(vector, n.min(u32::MAX as usize), with_vectors);
        let reply: JsonReply = self.run(sql, &params, &[]).await?;
        let mut hits = Vec::with_capacity(k);
        for mut row in reply.data {
            let text = |value: Option<Value>| match value {
                Some(Value::String(text)) => text,
                _ => String::new(),
            };
            let id = text(row.remove("id"));
            let page_content = text(row.remove("text"));
            let metadata = serde_json::from_str(&text(row.remove("metadata"))).unwrap_or_default();
            let document = Document { id: Some(id), page_content, metadata };
            if filter.is_some_and(|keep| !keep(&document)) {
                continue;
            }
            let distance = row
                .get("distance")
                .and_then(number)
                .ok_or_else(|| Error::Parse("ClickHouse returned a row without distance".into()))?;
            let vector = if with_vectors {
                row.get("vector")
                    .and_then(Value::as_array)
                    .and_then(|items| items.iter().map(|x| number(x).map(|x| x as f32)).collect())
                    .ok_or_else(|| {
                        Error::Parse("ClickHouse returned a row without vector".into())
                    })?
            } else {
                Vec::new()
            };
            hits.push(ScoredVector { document, score: self.metric.score(distance as f32), vector });
            if hits.len() == k {
                break;
            }
        }
        Ok(hits)
    }
}

/// A number as ClickHouse's JSON writes it: a JSON number, or a string for
/// `nan` and `inf`.
fn number(value: &Value) -> Option<f64> {
    match value {
        Value::Number(n) => n.as_f64(),
        Value::String(text) => text.parse().ok(),
        _ => None,
    }
}

/// The ids of a write: the documents' own, or fresh UUIDs.
fn document_ids(documents: &[Document]) -> Result<Vec<String>> {
    documents
        .iter()
        .map(|d| {
            let id = d.id.clone().unwrap_or_else(fresh_id);
            if id.is_empty() || id.len() > 1024 {
                return Err(Error::InvalidInput(format!(
                    "document ids must be 1 to 1024 bytes, got {:?}",
                    shorten(&id)
                )));
            }
            Ok(id)
        })
        .collect()
}

#[async_trait]
impl VectorStore for ClickHouseStore {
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
            let items: Result<Vec<String>> = chunk.iter().map(|id| array_string(id)).collect();
            let mut params = BTreeMap::new();
            params.insert("q_ids".to_owned(), format!("[{}]", items?.join(",")));
            let sql =
                format!("DELETE FROM {} WHERE id IN {{q_ids:Array(String)}}", self.qualified());
            let _: IgnoredAny = self.run(sql, &params, &[]).await?;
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
    fn builds_parameterized_filters() {
        let filter = ClickHouseFilter::new()
            .eq("lang", "it's\\")
            .ne("draft", true)
            .lt("year", 2000)
            .is_in("tag", ["a", "b'c"]);
        let (sql, params) = filter.to_sql().unwrap();
        assert_eq!(
            sql,
            "JSONExtractString(metadata, {f0k:String}) = {f0v:String} AND \
             JSONExtractBool(metadata, {f1k:String}) != {f1v:Bool} AND \
             JSONExtractFloat(metadata, {f2k:String}) < {f2v:Float64} AND \
             has({f3v:Array(String)}, JSONExtractString(metadata, {f3k:String}))"
        );
        assert_eq!(params["f0v"], "it's\\\\");
        assert_eq!(params["f1v"], "true");
        assert_eq!(params["f2v"], "2000.0");
        assert_eq!(params["f3v"], "['a','b\\'c']");
        assert!(ClickHouseFilter::new().eq("a", Value::Null).to_sql().is_err());
    }

    #[test]
    fn escapes_parameters() {
        assert_eq!(escape_param("a\tb\nc\\").unwrap(), "a\\tb\\nc\\\\");
        assert_eq!(array_string("x'); DROP").unwrap(), "'x\\'); DROP'");
    }
}
