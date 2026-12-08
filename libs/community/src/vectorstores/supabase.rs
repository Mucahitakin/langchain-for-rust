//! Supabase (PostgreSQL with `pgvector`), through PostgREST, as
//! `SupabaseVectorStore` of `@langchain/community`.
//!
//! [`SupabaseVectorStore`] writes rows to a table through the REST API and
//! searches by calling a SQL function through `/rest/v1/rpc`. PostgREST
//! cannot create tables or functions, so run this SQL once (in the Supabase
//! SQL editor), with your embedding dimension in place of `1536`:
//!
//! ```sql
//! create extension if not exists vector;
//!
//! create table documents (
//!   id text primary key,
//!   content text,
//!   metadata jsonb,
//!   embedding vector(1536)
//! );
//!
//! create function match_documents (
//!   query_embedding vector(1536),
//!   match_count int default null,
//!   filter jsonb default '{}'
//! ) returns table (
//!   id text,
//!   content text,
//!   metadata jsonb,
//!   embedding jsonb,
//!   similarity float
//! )
//! language plpgsql
//! as $$
//! #variable_conflict use_column
//! begin
//!   return query
//!   select
//!     id,
//!     content,
//!     metadata,
//!     (embedding::text)::jsonb as embedding,
//!     1 - (documents.embedding <=> query_embedding) as similarity
//!   from documents
//!   where metadata @> filter
//!   order by documents.embedding <=> query_embedding
//!   limit match_count;
//! end;
//! $$;
//! ```
//!
//! This is the setup of the JavaScript integration, with a `text` id (so
//! UUIDs and your own ids fit; a `bigint` id works too if every document
//! you add has a numeric id) and the `embedding` returned for maximal
//! marginal relevance. Add an HNSW index for large tables:
//! `create index on documents using hnsw (embedding vector_cosine_ops);`.
//!
//! ```no_run
//! # async fn demo() -> langchain_core::Result<()> {
//! use std::sync::Arc;
//! use langchain_community::vectorstores::{SupabaseFilter, SupabaseVectorStore};
//! use langchain_core::{Document, VectorStore};
//! use langchain_core::testing::HashEmbeddings;
//!
//! let store = SupabaseVectorStore::from_env(Arc::new(HashEmbeddings::new(8)))?
//!     .with_filter(SupabaseFilter::new().eq("lang", "en"));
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

use super::common::{OVERFETCH, check_vector, check_vectors, fresh_id, percent_encode, shorten};

const PROVIDER: &str = "supabase";
/// Rows sent per upsert request.
const BATCH: usize = 500;
/// Ids per delete request, which travel in the URL.
const DELETE_BATCH: usize = 100;
/// Table used unless changed with [`SupabaseVectorStore::with_table`].
pub const DEFAULT_TABLE: &str = "documents";
/// Function used unless changed with
/// [`SupabaseVectorStore::with_query_name`].
pub const DEFAULT_QUERY_NAME: &str = "match_documents";

/// A metadata filter for the match function's `filter` argument, which the
/// function above applies as `metadata @> filter` (JSON containment) before
/// ranking. All conditions must hold. Values travel as JSON, so they need
/// no escaping.
///
/// ```
/// use langchain_community::vectorstores::SupabaseFilter;
/// use serde_json::json;
///
/// let filter = SupabaseFilter::new().eq("lang", "en").contains("tags", ["rust"]);
/// assert_eq!(filter.to_json(), json!({"lang": "en", "tags": ["rust"]}));
/// ```
#[derive(Debug, Clone, Default, PartialEq)]
pub struct SupabaseFilter {
    fields: Map<String, Value>,
}

impl SupabaseFilter {
    /// A filter that matches everything.
    pub fn new() -> Self {
        Self::default()
    }

    /// Requires `key` to equal `value` (or, for objects, to contain it).
    #[must_use]
    pub fn eq(mut self, key: impl Into<String>, value: impl Into<Value>) -> Self {
        self.fields.insert(key.into(), value.into());
        self
    }

    /// Requires the array at `key` to contain all of `values`.
    #[must_use]
    pub fn contains<V: Into<Value>>(
        mut self,
        key: impl Into<String>,
        values: impl IntoIterator<Item = V>,
    ) -> Self {
        let values = Value::Array(values.into_iter().map(Into::into).collect());
        self.fields.insert(key.into(), values);
        self
    }

    /// Whether the filter has no conditions.
    pub fn is_empty(&self) -> bool {
        self.fields.is_empty()
    }

    /// The JSON object passed as `filter`.
    pub fn to_json(&self) -> Value {
        Value::Object(self.fields.clone())
    }
}

/// A [`VectorStore`] backed by a Supabase table and match function.
///
/// Writes go to `POST /rest/v1/{table}` as upserts on `id`, so a document
/// whose id exists replaces it; documents without an id get a random UUID.
/// Searches call `POST /rest/v1/rpc/{query_name}` with `query_embedding`,
/// `match_count` and `filter`. Deletes are `DELETE /rest/v1/{table}` with an
/// `id=in.(...)` condition.
///
/// The key is sent as both `apikey` and a bearer token. Use the service role
/// key on servers; with the anon key, row level security decides what the
/// store can see and change.
///
/// # Filtering
///
/// [`with_filter`](Self::with_filter) passes a [`SupabaseFilter`] (or
/// [`with_filter_json`](Self::with_filter_json) any JSON value your
/// function understands) as the function's `filter` argument. The closure
/// passed to [`VectorStore::similarity_search`] runs here: the store
/// fetches `k * 4` rows, applies it and keeps the best `k`.
///
/// # Scores
///
/// The function's `similarity`, `1 - cosine distance` in the SQL above, so
/// higher is closer.
#[derive(Clone)]
pub struct SupabaseVectorStore {
    http: HttpClient,
    embeddings: Arc<dyn Embeddings>,
    table: String,
    query_name: String,
    filter: Value,
    postgrest_filter: Option<String>,
}

#[derive(Deserialize)]
struct Row {
    id: Value,
    #[serde(default)]
    content: Option<String>,
    #[serde(default)]
    metadata: Option<Map<String, Value>>,
    #[serde(default)]
    embedding: Option<Value>,
    #[serde(default)]
    similarity: Option<f64>,
}

impl SupabaseVectorStore {
    /// Connects to the project at `url` (`https://<ref>.supabase.co`) with
    /// a service role or anon key.
    pub fn new(url: &str, key: &SecretString, embeddings: Arc<dyn Embeddings>) -> Result<Self> {
        Self::with_config(HttpConfig::new(url), key, embeddings)
    }

    /// Connects with `SUPABASE_URL` and `SUPABASE_SERVICE_ROLE_KEY`, or
    /// `SUPABASE_ANON_KEY` when no service role key is set.
    pub fn from_env(embeddings: Arc<dyn Embeddings>) -> Result<Self> {
        let url = std::env::var("SUPABASE_URL")
            .map_err(|_| Error::Config("SUPABASE_URL is not set".into()))?;
        let key = SecretString::from_env("SUPABASE_SERVICE_ROLE_KEY")
            .or_else(|_| SecretString::from_env("SUPABASE_ANON_KEY"))?;
        Self::new(&url, &key, embeddings)
    }

    /// Connects with custom timeouts, limits or retries. Plain HTTP is
    /// accepted only for loopback addresses (such as `supabase start`'s
    /// `http://127.0.0.1:54321`) unless `allow_insecure_http` is set.
    pub fn with_config(
        config: HttpConfig,
        key: &SecretString,
        embeddings: Arc<dyn Embeddings>,
    ) -> Result<Self> {
        let http = HttpClient::new(PROVIDER, config)?.with_secret("apikey", "", key)?.with_secret(
            "authorization",
            "Bearer ",
            key,
        )?;
        Ok(Self {
            http,
            embeddings,
            table: DEFAULT_TABLE.into(),
            query_name: DEFAULT_QUERY_NAME.into(),
            filter: json!({}),
            postgrest_filter: None,
        })
    }

    /// Uses this table instead of `documents`.
    pub fn with_table(mut self, table: &str) -> Result<Self> {
        validate_name(table)?;
        self.table = table.into();
        Ok(self)
    }

    /// Calls this function instead of `match_documents`.
    pub fn with_query_name(mut self, query_name: &str) -> Result<Self> {
        validate_name(query_name)?;
        self.query_name = query_name.into();
        Ok(self)
    }

    /// Passes this filter to every search.
    #[must_use]
    pub fn with_filter(mut self, filter: SupabaseFilter) -> Self {
        self.filter = filter.to_json();
        self
    }

    /// Passes this JSON value as the function's `filter` argument.
    #[must_use]
    pub fn with_filter_json(mut self, filter: Value) -> Self {
        self.filter = filter;
        self
    }

    /// Adds this PostgREST logical filter, such as
    /// `metadata->>lang.eq.en,metadata->year.gt.2020`, to every search as the
    /// `and=(...)` query parameter of the match function call, as Python's
    /// `postgrest_filter` argument does. PostgREST applies it to the rows the
    /// function returns, so a selective filter can return fewer than `k`.
    #[must_use]
    pub fn with_postgrest_filter(mut self, filter: impl Into<String>) -> Self {
        self.postgrest_filter = Some(filter.into());
        self
    }

    /// The path of the match function call, with the PostgREST filter.
    fn rpc_path(&self) -> String {
        let path = format!("/rest/v1/rpc/{}", self.query_name);
        match &self.postgrest_filter {
            Some(filter) => format!("{path}?and={}", percent_encode(&format!("({filter})"))),
            None => path,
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
                    "content": document.page_content,
                    "metadata": document.metadata,
                    "embedding": vector,
                })
            })
            .collect();
        let http = self
            .http
            .clone()
            .with_header("prefer", "resolution=merge-duplicates,return=minimal")?;
        let path = format!("/rest/v1/{}?on_conflict=id", self.table);
        for chunk in rows.chunks(BATCH) {
            let _: IgnoredAny = http.post_json(&path, &chunk).await?;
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
    /// vectors, which the function must return as `embedding`.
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
        let body = json!({
            "query_embedding": vector,
            "match_count": n,
            "filter": self.filter,
        });
        let rows: Vec<Row> = self.http.post_json(&self.rpc_path(), &body).await?;
        let mut hits = Vec::with_capacity(k);
        for row in rows {
            let id = match row.id {
                Value::String(id) => id,
                other => other.to_string(),
            };
            let document = Document {
                id: Some(id),
                page_content: row.content.unwrap_or_default(),
                metadata: row.metadata.unwrap_or_default(),
            };
            if filter.is_some_and(|keep| !keep(&document)) {
                continue;
            }
            let score = row.similarity.ok_or_else(|| {
                Error::Parse("the match function returned a row without `similarity`".into())
            })? as f32;
            let vector = if with_vectors {
                row.embedding.as_ref().and_then(read_vector).ok_or_else(|| {
                    Error::Parse(
                        "the match function returned a row without `embedding`, which \
                         maximal marginal relevance needs"
                            .into(),
                    )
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

/// Reads an embedding returned as a JSON array or as pgvector's text form,
/// `"[1,2,3]"`.
fn read_vector(value: &Value) -> Option<Vec<f32>> {
    match value {
        Value::Array(items) => items.iter().map(|x| x.as_f64().map(|x| x as f32)).collect(),
        Value::String(text) => match serde_json::from_str::<Value>(text) {
            Ok(Value::Array(items)) => items.iter().map(|x| x.as_f64().map(|x| x as f32)).collect(),
            _ => None,
        },
        _ => None,
    }
}

/// Table and function names become URL path segments: lowercase PostgreSQL
/// identifiers.
fn validate_name(name: &str) -> Result<()> {
    let mut bytes = name.bytes();
    let valid = name.len() <= 63
        && bytes.next().is_some_and(|b| b.is_ascii_lowercase() || b == b'_')
        && bytes.all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'_');
    if !valid {
        return Err(Error::InvalidInput(format!(
            "Supabase table and function names must be 1 to 63 lowercase letters, digits or \
             `_`, not starting with a digit; got {:?}",
            shorten(name)
        )));
    }
    Ok(())
}

/// The ids of a write: the documents' own, or fresh UUIDs.
fn document_ids(documents: &[Document]) -> Result<Vec<String>> {
    documents
        .iter()
        .map(|d| {
            let id = d.id.clone().unwrap_or_else(fresh_id);
            if id.is_empty() {
                return Err(Error::InvalidInput("document ids must not be empty".into()));
            }
            Ok(id)
        })
        .collect()
}

/// A PostgREST `in.(...)` list: every value double-quoted, with `"` and `\`
/// escaped, then percent-encoded for the URL.
pub(crate) fn in_list(ids: &[String]) -> String {
    let quoted: Vec<String> = ids
        .iter()
        .map(|id| format!("\"{}\"", id.replace('\\', "\\\\").replace('"', "\\\"")))
        .collect();
    percent_encode(&format!("in.({})", quoted.join(",")))
}

#[async_trait]
impl VectorStore for SupabaseVectorStore {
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
        let http = self.http.clone().with_header("prefer", "return=minimal")?;
        for chunk in ids.chunks(DELETE_BATCH) {
            let path = format!("/rest/v1/{}?id={}", self.table, in_list(chunk));
            let _: IgnoredAny = http.delete_json(&path).await?;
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
    fn quotes_ids_for_postgrest() {
        let ids = ["a".to_owned(), "b,\"c)".to_owned(), "d\\".to_owned()];
        assert_eq!(in_list(&ids), percent_encode(r#"in.("a","b,\"c)","d\\")"#));
        assert!(!in_list(&ids).contains(','));
    }

    #[test]
    fn reads_vectors_in_both_forms() {
        assert_eq!(read_vector(&json!([1.0, 2.0])).unwrap(), [1.0, 2.0]);
        assert_eq!(read_vector(&json!("[1,2.5]")).unwrap(), [1.0, 2.5]);
        assert!(read_vector(&json!("nope")).is_none());
        assert!(validate_name("my_docs2").is_ok());
        for bad in ["", "Docs", "2x", "a-b", "a/b", "a;drop"] {
            assert!(validate_name(bad).is_err(), "{bad}");
        }
    }
}
