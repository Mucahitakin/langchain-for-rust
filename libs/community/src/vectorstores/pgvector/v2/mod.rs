//! langchain-postgres v2: `PGEngine` and `PGVectorStore`
//! (`AsyncPGVectorStore`), on the table layout and SQL of
//! `langchain_postgres.v2`.
//!
//! The table has an id column (`langchain_id UUID` by default), a content
//! column, a `vector(n)` embedding column, optional typed metadata columns
//! and a `JSON` column (`langchain_metadata`) for the rest of the metadata.
//! [`PGEngine::init_vectorstore_table`] creates it and
//! [`PGVectorStore::create`] checks it, as Python does.
//!
//! ```no_run
//! # async fn demo() -> langchain_core::Result<()> {
//! use std::sync::Arc;
//! use langchain_community::vectorstores::pgvector::ConnectOptions;
//! use langchain_community::vectorstores::pgvector::v2::{
//!     PGEngine, PGVectorStore, StoreOptions, TableOptions,
//! };
//! use langchain_core::testing::HashEmbeddings;
//!
//! let url = std::env::var("DATABASE_URL").unwrap_or_default();
//! let engine = PGEngine::from_connection_string(&url, &ConnectOptions::default()).await?;
//! engine.init_vectorstore_table("docs", 8, &TableOptions::default(), None).await?;
//! let store = PGVectorStore::create(
//!     &engine,
//!     Arc::new(HashEmbeddings::new(8)),
//!     "docs",
//!     StoreOptions::default(),
//! )
//! .await?;
//! let hits = store.similarity_search_with_score("hello", None, None).await?;
//! # Ok(())
//! # }
//! ```
//!
//! Differences from Python: query values are bound as text parameters
//! that PostgreSQL parses with the type it infers for each placeholder,
//! as psycopg does for strings; metadata columns hold
//! asyncpg's values, with what JSON lacks in text form (a `datetime` is its
//! `isoformat()`, a `timedelta` its `str()`, `bytes` base64); an [`InlineEmbeddings`] given with
//! [`PGVectorStore::with_inline_embeddings`] stands for an embedding
//! service with `embed_query_inline_template` (texts and queries embedded
//! in the SQL); the per-call `hybrid_search_config` / `fts_query` keyword
//! arguments are [`HybridSearchKwargs`], and a custom fusion function is
//! [`FusionFunction::Custom`].

mod filter;
mod hybrid;
mod indexes;
mod param;
mod values;

use std::collections::HashSet;
use std::sync::{Arc, Mutex};

use async_trait::async_trait;
use langchain_core::vectorstores::{Filter, ScoredDocument, maximal_marginal_relevance};
use langchain_core::{Document, Embeddings, Error, Result, VectorStore};
use serde_json::{Map, Value};
use tokio_postgres::types::ToSql;

pub use hybrid::{CustomFusionFn, FusionFunction, FusionRow, HybridSearchConfig};

/// The keyword arguments of a search that change its hybrid search:
/// `hybrid_search_config` (instead of the store's) and `fts_query` (used
/// when the configuration's is empty).
#[derive(Debug, Clone, Default, PartialEq)]
pub struct HybridSearchKwargs {
    /// `hybrid_search_config`.
    pub hybrid_search_config: Option<HybridSearchConfig>,
    /// `fts_query`.
    pub fts_query: Option<String>,
}
pub use indexes::{
    DEFAULT_INDEX_NAME_SUFFIX, DistanceStrategy, ExactNearestNeighbor, HNSWIndex, HNSWQueryOptions,
    IVFFlatIndex, IVFFlatQueryOptions, IndexBase, QueryOptions, VectorIndex, validate_identifier,
};

pub(crate) use filter::{Bind, FilterColumns, create_filter_clause};
#[cfg(feature = "alloydb")]
pub(crate) use indexes::validate_index as validate_index_pub;
pub(crate) use param::PyParam;

use super::{ConnectOptions, Pool, connect_pool};
use crate::postgres::{database, pool_error};
use crate::vectorstores::common::fresh_id;

/// A column of the table, langchain-postgres's `Column`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Column {
    /// The column name.
    pub name: String,
    /// The SQL type, written into `CREATE TABLE` as given.
    pub data_type: String,
    /// Whether the column may be `NULL` (true).
    pub nullable: bool,
}

impl Column {
    /// A nullable column.
    pub fn new(name: impl Into<String>, data_type: impl Into<String>) -> Self {
        Self { name: name.into(), data_type: data_type.into(), nullable: true }
    }

    /// Sets whether the column may be `NULL`.
    #[must_use]
    pub fn with_nullable(mut self, nullable: bool) -> Self {
        self.nullable = nullable;
        self
    }
}

/// The keyword arguments of `init_vectorstore_table`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TableOptions {
    /// `schema_name` (`public`).
    pub schema_name: String,
    /// `content_column` (`content`).
    pub content_column: String,
    /// `embedding_column` (`embedding`).
    pub embedding_column: String,
    /// `metadata_columns`.
    pub metadata_columns: Vec<Column>,
    /// `metadata_json_column` (`langchain_metadata`).
    pub metadata_json_column: String,
    /// `id_column` (`langchain_id` of type `UUID`).
    pub id_column: Column,
    /// `overwrite_existing`: drop the table first.
    pub overwrite_existing: bool,
    /// `store_metadata` (true): add the JSON metadata column.
    pub store_metadata: bool,
}

impl Default for TableOptions {
    fn default() -> Self {
        Self {
            schema_name: "public".into(),
            content_column: "content".into(),
            embedding_column: "embedding".into(),
            metadata_columns: Vec::new(),
            metadata_json_column: "langchain_metadata".into(),
            id_column: Column::new("langchain_id", "UUID"),
            overwrite_existing: false,
            store_metadata: true,
        }
    }
}

/// Doubles `"` as `PGEngine._escape_postgres_identifier` does.
fn escape(name: &str) -> String {
    name.replace('"', "\"\"")
}

/// The `CREATE TABLE` statement of `_ainit_vectorstore_table`; sets
/// `tsv_column` of the hybrid configuration as Python does.
pub(crate) fn create_table_sql(
    table_name: &str,
    vector_size: usize,
    options: &TableOptions,
    hybrid: Option<&mut HybridSearchConfig>,
) -> String {
    let schema = escape(&options.schema_name);
    let table = escape(table_name);
    let default_tsv = format!("{}_tsv", options.content_column);
    let content = escape(&options.content_column);
    let embedding = escape(&options.embedding_column);
    let id = escape(&options.id_column.name);
    let hybrid_column = match hybrid {
        Some(config) => {
            let name =
                if config.tsv_column.is_empty() { default_tsv } else { config.tsv_column.clone() };
            let name = escape(&name);
            config.tsv_column.clone_from(&name);
            format!(",\"{}\" TSVECTOR NOT NULL", escape(&name))
        }
        None => String::new(),
    };
    let mut query = format!(
        "CREATE TABLE \"{schema}\".\"{table}\"(\n            \"{id}\" {} PRIMARY KEY,\n            \
         \"{content}\" TEXT NOT NULL,\n            \"{embedding}\" vector({vector_size}) NOT NULL\n            \
         {hybrid_column}",
        options.id_column.data_type
    );
    for column in &options.metadata_columns {
        let nullable = if column.nullable { "" } else { "NOT NULL" };
        query.push_str(&format!(",\n\"{}\" {} {nullable}", escape(&column.name), column.data_type));
    }
    if options.store_metadata {
        query.push_str(&format!(",\n\"{}\" JSON", options.metadata_json_column));
    }
    query.push_str("\n);");
    query
}

/// Connections to PostgreSQL, langchain-postgres's `PGEngine`.
#[derive(Clone)]
pub struct PGEngine {
    pool: Pool,
}

impl std::fmt::Debug for PGEngine {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PGEngine").finish_non_exhaustive()
    }
}

impl PGEngine {
    /// `from_engine`: an engine on an existing pool.
    pub fn from_pool(pool: Pool) -> Self {
        Self { pool }
    }

    /// `from_connection_string`: opens a pool with [`connect_pool`]. The
    /// URL is a libpq URL or key/value string (no SQLAlchemy driver name).
    pub async fn from_connection_string(url: &str, options: &ConnectOptions) -> Result<Self> {
        Ok(Self { pool: connect_pool(url, options).await? })
    }

    /// The connection pool.
    pub fn pool(&self) -> &Pool {
        &self.pool
    }

    /// `close`: closes the pool.
    pub fn close(&self) {
        self.pool.close();
    }

    pub(crate) async fn execute(&self, sql: &str) -> Result<()> {
        let client = self.pool.get().await.map_err(pool_error)?;
        client.batch_execute(sql).await.map_err(database)
    }

    /// `ainit_vectorstore_table`: creates the `vector` extension and the
    /// table (dropping it first with `overwrite_existing`). With a hybrid
    /// configuration, adds a `TSVECTOR NOT NULL` column named by its
    /// `tsv_column` (default `<content>_tsv`) and writes that name back
    /// into it, as Python does. Fails if the table exists.
    pub async fn init_vectorstore_table(
        &self,
        table_name: &str,
        vector_size: usize,
        options: &TableOptions,
        hybrid_search_config: Option<&mut HybridSearchConfig>,
    ) -> Result<()> {
        let query = create_table_sql(table_name, vector_size, options, hybrid_search_config);
        self.execute("CREATE EXTENSION IF NOT EXISTS vector").await?;
        if options.overwrite_existing {
            self.execute(&format!(
                "DROP TABLE IF EXISTS \"{}\".\"{}\"",
                escape(&options.schema_name),
                escape(table_name)
            ))
            .await?;
        }
        self.execute(&query).await
    }

    /// `adrop_table`.
    pub async fn drop_table(&self, table_name: &str, schema_name: &str) -> Result<()> {
        self.execute(&format!("DROP TABLE IF EXISTS \"{schema_name}\".\"{table_name}\";")).await
    }
}

/// The keyword arguments of `AsyncPGVectorStore.create`.
#[derive(Debug, Clone)]
pub struct StoreOptions {
    /// `schema_name` (`public`).
    pub schema_name: String,
    /// `content_column` (`content`).
    pub content_column: String,
    /// `embedding_column` (`embedding`).
    pub embedding_column: String,
    /// `metadata_columns`.
    pub metadata_columns: Vec<String>,
    /// `ignore_metadata_columns`: every other column becomes a metadata
    /// column. Not with `metadata_columns`.
    pub ignore_metadata_columns: Vec<String>,
    /// `id_column` (`langchain_id`).
    pub id_column: String,
    /// `metadata_json_column` (`langchain_metadata`); dropped when the
    /// table has no such column.
    pub metadata_json_column: Option<String>,
    /// `distance_strategy` (cosine distance).
    pub distance_strategy: DistanceStrategy,
    /// `k` (4).
    pub k: usize,
    /// `fetch_k` (20).
    pub fetch_k: usize,
    /// `lambda_mult` (0.5).
    pub lambda_mult: f32,
    /// `index_query_options`.
    pub index_query_options: Option<Arc<dyn QueryOptions>>,
    /// `hybrid_search_config`.
    pub hybrid_search_config: Option<HybridSearchConfig>,
}

impl Default for StoreOptions {
    fn default() -> Self {
        Self {
            schema_name: "public".into(),
            content_column: "content".into(),
            embedding_column: "embedding".into(),
            metadata_columns: Vec::new(),
            ignore_metadata_columns: Vec::new(),
            id_column: "langchain_id".into(),
            metadata_json_column: Some("langchain_metadata".into()),
            distance_strategy: DistanceStrategy::default(),
            k: 4,
            fetch_k: 20,
            lambda_mult: 0.5,
            index_query_options: None,
            hybrid_search_config: None,
        }
    }
}

/// The result of [`PGVectorStore::get`], Python's dict of lists: only the
/// fields asked for in `include` are `Some`.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct GetResult {
    /// `ids`.
    pub ids: Vec<String>,
    /// `metadatas`.
    pub metadatas: Option<Vec<Map<String, Value>>>,
    /// `documents`.
    pub documents: Option<Vec<String>>,
    /// `embeddings`: pgvector's text form, as the driver returns it to
    /// Python.
    pub embeddings: Option<Vec<String>>,
}

/// A row of a search: the document, its embedding text and `distance`.
#[derive(Debug, Clone)]
pub(crate) struct Hit {
    pub(crate) document: Document,
    pub(crate) embedding: String,
}

/// How a selected column is read back.
#[derive(Clone, Copy)]
enum Kind {
    Text,
    Json,
}

/// A vector store on a langchain-postgres v2 table, `PGVectorStore` /
/// `AsyncPGVectorStore`.
///
/// Scores are what Python returns with `similarity_search_with_score`: the
/// `distance` column, `cosine_distance` / `l2_distance` (lower is closer)
/// or `inner_product` (higher is closer), or the fused value with hybrid
/// search. [`VectorStore::relevance_score`] is Python's
/// `_select_relevance_score_fn`.
pub struct PGVectorStore {
    pool: Pool,
    embeddings: Arc<dyn Embeddings>,
    table_name: String,
    schema_name: String,
    content_column: String,
    embedding_column: String,
    metadata_columns: Vec<String>,
    id_column: String,
    metadata_json_column: Option<String>,
    distance_strategy: DistanceStrategy,
    k: usize,
    fetch_k: usize,
    lambda_mult: f32,
    index_query_options: Option<Arc<dyn QueryOptions>>,
    /// Python mutates the caller's configuration: the first query fills an
    /// empty `fts_query` and it stays.
    hybrid_search_config: Mutex<Option<HybridSearchConfig>>,
    inline: Option<Arc<dyn InlineEmbeddings>>,
}

/// An embedding service with `embed_query_inline_template`: the SQL
/// expression that embeds the bind parameter `param_name` (such as
/// `:content`) in the database.
pub trait InlineEmbeddings: Send + Sync {
    /// The SQL expression for `param_name`.
    fn embed_query_inline_template(&self, param_name: &str) -> Result<String>;
}

impl std::fmt::Debug for PGVectorStore {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PGVectorStore")
            .field("table_name", &self.table_name)
            .field("schema_name", &self.schema_name)
            .finish_non_exhaustive()
    }
}

impl PGVectorStore {
    /// `create`: reads the table's columns from `information_schema` and
    /// checks them as Python does.
    pub async fn create(
        engine: &PGEngine,
        embedding_service: Arc<dyn Embeddings>,
        table_name: &str,
        options: StoreOptions,
    ) -> Result<Self> {
        let StoreOptions {
            schema_name,
            content_column,
            embedding_column,
            mut metadata_columns,
            ignore_metadata_columns,
            id_column,
            metadata_json_column,
            distance_strategy,
            k,
            fetch_k,
            lambda_mult,
            index_query_options,
            mut hybrid_search_config,
        } = options;
        if !metadata_columns.is_empty() && !ignore_metadata_columns.is_empty() {
            return Err(Error::InvalidInput(
                "Can not use both metadata_columns and ignore_metadata_columns.".into(),
            ));
        }
        let client = engine.pool.get().await.map_err(pool_error)?;
        let rows = client
            .query(
                "SELECT column_name::text, data_type::text FROM information_schema.columns \
                 WHERE table_name = $1 AND table_schema = $2",
                &[&table_name, &schema_name],
            )
            .await
            .map_err(database)?;
        drop(client);
        let mut columns: Vec<(String, String)> = Vec::with_capacity(rows.len());
        for row in rows {
            let name: String = row.try_get(0).map_err(database)?;
            let data_type: String = row.try_get(1).map_err(database)?;
            match columns.iter_mut().find(|(n, _)| *n == name) {
                Some(entry) => entry.1 = data_type,
                None => columns.push((name, data_type)),
            }
        }
        Self::check_columns(
            &mut columns,
            &content_column,
            &embedding_column,
            &id_column,
            &mut metadata_columns,
            &ignore_metadata_columns,
            hybrid_search_config.as_mut(),
        )?;
        let metadata_json_column =
            metadata_json_column.filter(|c| columns.iter().any(|(n, _)| n == c));
        Ok(Self {
            pool: engine.pool.clone(),
            embeddings: embedding_service,
            table_name: table_name.to_owned(),
            schema_name,
            content_column,
            embedding_column,
            metadata_columns,
            id_column,
            metadata_json_column,
            distance_strategy,
            k,
            fetch_k,
            lambda_mult,
            index_query_options,
            hybrid_search_config: Mutex::new(hybrid_search_config),
            inline: None,
        })
    }

    fn check_columns(
        columns: &mut Vec<(String, String)>,
        content_column: &str,
        embedding_column: &str,
        id_column: &str,
        metadata_columns: &mut Vec<String>,
        ignore_metadata_columns: &[String],
        hybrid: Option<&mut HybridSearchConfig>,
    ) -> Result<()> {
        let lookup = |columns: &[(String, String)], name: &str| {
            columns.iter().find(|(n, _)| n == name).map(|(_, t)| t.clone())
        };
        if lookup(columns, id_column).is_none() {
            return Err(Error::InvalidInput(format!("Id column, {id_column}, does not exist.")));
        }
        let Some(content_type) = lookup(columns, content_column) else {
            return Err(Error::InvalidInput(format!(
                "Content column, {content_column}, does not exist."
            )));
        };
        if content_type != "text" && !content_type.contains("char") {
            return Err(Error::InvalidInput(format!(
                "Content column, {content_column}, is type, {content_type}. It must be a type \
                 of character string."
            )));
        }
        if let Some(config) = hybrid {
            let tsv = if config.tsv_column.is_empty() {
                format!("{content_column}_tsv")
            } else {
                config.tsv_column.clone()
            };
            if lookup(columns, &tsv).as_deref() != Some("tsvector") {
                config.tsv_column = String::new();
            }
        }
        let Some(embedding_type) = lookup(columns, embedding_column) else {
            return Err(Error::InvalidInput(format!(
                "Embedding column, {embedding_column}, does not exist."
            )));
        };
        if embedding_type != "USER-DEFINED" && embedding_type != "vector" {
            return Err(Error::InvalidInput(format!(
                "Embedding column, {embedding_column}, is not type Vector."
            )));
        }
        for column in metadata_columns.iter() {
            if lookup(columns, column).is_none() {
                return Err(Error::InvalidInput(format!(
                    "Metadata column, {column}, does not exist."
                )));
            }
        }
        if !ignore_metadata_columns.is_empty() {
            let mut remove = |name: &str| -> Result<()> {
                let at = columns
                    .iter()
                    .position(|(n, _)| n == name)
                    .ok_or_else(|| Error::InvalidInput(format!("KeyError: '{name}'")))?;
                columns.remove(at);
                Ok(())
            };
            for column in ignore_metadata_columns {
                remove(column)?;
            }
            remove(id_column)?;
            remove(content_column)?;
            remove(embedding_column)?;
            *metadata_columns = columns.iter().map(|(n, _)| n.clone()).collect();
        }
        Ok(())
    }

    /// `afrom_texts`: [`create`](Self::create), then
    /// [`add_texts_with_ids`](Self::add_texts_with_ids).
    pub async fn from_texts(
        texts: Vec<String>,
        embedding: Arc<dyn Embeddings>,
        engine: &PGEngine,
        table_name: &str,
        metadatas: Option<Vec<Map<String, Value>>>,
        ids: Option<Vec<Option<String>>>,
        options: StoreOptions,
    ) -> Result<Self> {
        let store = Self::create(engine, embedding, table_name, options).await?;
        store.add_texts_with_ids(texts, metadatas, ids).await?;
        Ok(store)
    }

    /// `afrom_documents`.
    pub async fn from_documents(
        documents: Vec<Document>,
        embedding: Arc<dyn Embeddings>,
        engine: &PGEngine,
        table_name: &str,
        ids: Option<Vec<Option<String>>>,
        options: StoreOptions,
    ) -> Result<Self> {
        let store = Self::create(engine, embedding, table_name, options).await?;
        let (texts, metadatas) =
            documents.into_iter().map(|d| (d.page_content, d.metadata)).unzip();
        store.add_texts_with_ids(texts, Some(metadatas), ids).await?;
        Ok(store)
    }

    /// The connection pool.
    pub fn pool(&self) -> &Pool {
        &self.pool
    }

    /// The store with an embedding service that has
    /// `embed_query_inline_template`: `add_texts` stores empty embeddings
    /// and inserts the template of `:content`, and similarity searches
    /// (not MMR) match the template of `:query_text`.
    pub fn with_inline_embeddings(mut self, inline: Arc<dyn InlineEmbeddings>) -> Self {
        self.inline = Some(inline);
        self
    }

    /// The embedding model.
    pub fn embeddings(&self) -> &Arc<dyn Embeddings> {
        &self.embeddings
    }

    /// `get_table_name`.
    pub fn get_table_name(&self) -> &str {
        &self.table_name
    }

    /// The schema name.
    pub fn schema_name(&self) -> &str {
        &self.schema_name
    }

    /// The default `k`, `fetch_k` and `lambda_mult`. As in Python, the
    /// stored `fetch_k` does not change the rows an MMR search fetches.
    pub fn search_defaults(&self) -> (usize, usize, f32) {
        (self.k, self.fetch_k, self.lambda_mult)
    }

    /// The embedding column.
    pub fn embedding_column(&self) -> &str {
        &self.embedding_column
    }

    /// The metadata columns, after `create` resolved them.
    pub fn metadata_columns(&self) -> &[String] {
        &self.metadata_columns
    }

    /// The JSON metadata column, if the table has it.
    pub fn metadata_json_column(&self) -> Option<&str> {
        self.metadata_json_column.as_deref()
    }

    /// The current hybrid search configuration.
    pub fn hybrid_search_config(&self) -> Option<HybridSearchConfig> {
        self.hybrid_config()
    }

    fn hybrid_config(&self) -> Option<HybridSearchConfig> {
        self.hybrid_search_config
            .lock()
            .map(|c| c.clone())
            .unwrap_or_else(|e| e.into_inner().clone())
    }

    fn table(&self) -> String {
        format!("\"{}\".\"{}\"", self.schema_name, self.table_name)
    }

    fn filter_columns(&self) -> FilterColumns<'_> {
        FilterColumns {
            id: &self.id_column,
            content: &self.content_column,
            embedding: &self.embedding_column,
            metadata: &self.metadata_columns,
            metadata_json: self.metadata_json_column.as_deref(),
        }
    }

    pub(crate) async fn execute(&self, sql: &str, params: &[PyParam]) -> Result<u64> {
        let refs: Vec<&(dyn ToSql + Sync)> =
            params.iter().map(|p| p as &(dyn ToSql + Sync)).collect();
        let client = self.pool.get().await.map_err(pool_error)?;
        client.execute(sql, &refs).await.map_err(database)
    }

    /// The `INSERT ... ON CONFLICT` statement of one row of
    /// `aadd_embeddings`, with its parameters.
    fn insert_sql(
        &self,
        id: String,
        content: String,
        embedding: &[f32],
        metadata: &Map<String, Value>,
        hybrid: Option<&HybridSearchConfig>,
    ) -> Result<(String, Vec<PyParam>)> {
        let metadata_col_names = if self.metadata_columns.is_empty() {
            String::new()
        } else {
            let names: Vec<String> =
                self.metadata_columns.iter().map(|c| format!("\"{c}\"")).collect();
            format!(", {}", names.join(", "))
        };
        let tsv = hybrid.map(|h| h.tsv_column.as_str()).filter(|t| !t.is_empty());
        let hybrid_column = tsv.map(|t| format!(", \"{t}\"")).unwrap_or_default();
        let mut insert = format!(
            "INSERT INTO {}(\"{}\", \"{}\", \"{}\"{hybrid_column}{metadata_col_names}",
            self.table(),
            self.id_column,
            self.content_column,
            self.embedding_column
        );
        let mut bind = Bind::default();
        let p_id = bind.push(Value::String(id));
        let p_content = bind.push(Value::String(content.clone()));
        let mut values = match self.inline.as_ref().filter(|_| embedding.is_empty()) {
            Some(inline) => {
                let template = inline.embed_query_inline_template(":content")?;
                format!("VALUES ({p_id}, {p_content}, {}", template.replace(":content", &p_content))
            }
            None => {
                let p_embedding = bind.push(Value::String(python_list(embedding)));
                format!("VALUES ({p_id}, {p_content}, {p_embedding}")
            }
        };
        if let (Some(h), Some(_)) = (hybrid, tsv) {
            let p = bind.push(Value::String(content));
            values.push_str(&format!(", to_tsvector({} {p})", h.lang_prefix()));
        }
        let mut extra = metadata.clone();
        for column in &self.metadata_columns {
            match metadata.get(column) {
                Some(value) => {
                    let p = bind.push(value.clone());
                    values.push_str(&format!(", {p}"));
                    extra.shift_remove(column);
                }
                None => values.push_str(",null"),
            }
        }
        match &self.metadata_json_column {
            Some(json) => {
                insert.push_str(&format!(", \"{json}\")"));
                let p = bind.push(Value::String(langchain_core::messages::python_json_dumps(
                    &Value::Object(extra),
                )));
                values.push_str(&format!(", {p})"));
            }
            None => {
                insert.push(')');
                values.push(')');
            }
        }
        let mut upsert = format!(
            " ON CONFLICT (\"{id}\") DO UPDATE SET \"{c}\" = EXCLUDED.\"{c}\", \"{e}\" = EXCLUDED.\"{e}\"",
            id = self.id_column,
            c = self.content_column,
            e = self.embedding_column
        );
        if let Some(t) = tsv {
            upsert.push_str(&format!(", \"{t}\" = EXCLUDED.\"{t}\""));
        }
        if let Some(json) = &self.metadata_json_column {
            upsert.push_str(&format!(", \"{json}\" = EXCLUDED.\"{json}\""));
        }
        for column in &self.metadata_columns {
            upsert.push_str(&format!(", \"{column}\" = EXCLUDED.\"{column}\""));
        }
        upsert.push(';');
        Ok((format!("{insert}{values}{upsert}"), bind.params))
    }

    /// `aadd_embeddings`: one upsert per row, each committed on its own.
    /// Missing ids get a random UUID; rows stop at the shortest of the
    /// lists, as Python's `zip`.
    pub async fn add_embeddings(
        &self,
        texts: Vec<String>,
        embeddings: Vec<Vec<f32>>,
        metadatas: Option<Vec<Map<String, Value>>>,
        ids: Option<Vec<Option<String>>>,
    ) -> Result<Vec<String>> {
        let ids: Vec<String> = match ids.filter(|ids| !ids.is_empty()) {
            None => texts.iter().map(|_| fresh_id()).collect(),
            Some(ids) => ids.into_iter().map(|id| id.unwrap_or_else(fresh_id)).collect(),
        };
        let metadatas = metadatas
            .filter(|m| !m.is_empty())
            .unwrap_or_else(|| texts.iter().map(|_| Map::new()).collect());
        let hybrid = self.hybrid_config();
        for (((id, content), embedding), metadata) in
            ids.iter().zip(texts).zip(&embeddings).zip(&metadatas)
        {
            let (sql, params) =
                self.insert_sql(id.clone(), content, embedding, metadata, hybrid.as_ref())?;
            self.execute(&sql, &params).await?;
        }
        Ok(ids)
    }

    /// `aadd_texts`: embeds the texts, then
    /// [`add_embeddings`](Self::add_embeddings).
    pub async fn add_texts_with_ids(
        &self,
        texts: Vec<String>,
        metadatas: Option<Vec<Map<String, Value>>>,
        ids: Option<Vec<Option<String>>>,
    ) -> Result<Vec<String>> {
        let embeddings = if self.inline.is_some() {
            vec![Vec::new(); texts.len()]
        } else {
            self.embeddings.embed_documents(&texts).await?
        };
        self.add_embeddings(texts, embeddings, metadatas, ids).await
    }

    /// `adelete`: rows with these ids and/or matching the filter. Returns
    /// false, deleting nothing, when both are empty.
    pub async fn delete_where(&self, ids: &[String], filter: Option<&Value>) -> Result<bool> {
        let filter = filter.filter(|f| !is_empty_filter(f));
        if ids.is_empty() && filter.is_none() {
            return Ok(false);
        }
        let mut bind = Bind::default();
        let mut clauses = Vec::new();
        if !ids.is_empty() {
            let placeholders: Vec<String> =
                ids.iter().map(|id| bind.push(Value::String(id.clone()))).collect();
            clauses.push(format!("{} in ({})", self.id_column, placeholders.join(", ")));
        }
        if let Some(filter) = filter {
            clauses.push(create_filter_clause(filter, &self.filter_columns(), &mut bind)?);
        }
        let sql = format!("DELETE FROM {} WHERE {}", self.table(), clauses.join(" AND "));
        self.execute(&sql, &bind.params).await?;
        Ok(true)
    }

    /// The columns of a search, with how to read them.
    fn search_columns(&self) -> Vec<(String, Kind)> {
        let mut columns = vec![
            (self.id_column.clone(), Kind::Text),
            (self.content_column.clone(), Kind::Text),
            (self.embedding_column.clone(), Kind::Text),
        ];
        columns.extend(self.metadata_columns.iter().map(|c| (c.clone(), Kind::Json)));
        if let Some(json) = &self.metadata_json_column {
            columns.push((json.clone(), Kind::Json));
        }
        columns
    }

    fn select_list(columns: &[(String, Kind)]) -> String {
        columns
            .iter()
            .map(|(name, kind)| match kind {
                Kind::Text => format!("\"{name}\"::text AS \"{name}\""),
                Kind::Json => values::select(name),
            })
            .collect::<Vec<_>>()
            .join(", ")
    }

    /// The dense query of `__query_collection` with its parameters.
    pub(crate) fn dense_sql(
        &self,
        embedding: &[f32],
        limit: i64,
        filter: Option<&Value>,
        query_text: Option<&str>,
    ) -> Result<(String, Vec<PyParam>)> {
        let mut bind = Bind::default();
        let inline = self.inline.as_ref().filter(|_| embedding.is_empty());
        let p_embedding = match (inline, query_text) {
            (Some(inline), Some(query)) => {
                let p = bind.push(Value::String(query.to_owned()));
                inline.embed_query_inline_template(":query_text")?.replace(":query_text", &p)
            }
            _ => bind.push(Value::String(python_list(embedding))),
        };
        let p_limit = bind.push(Value::from(limit));
        let safe_filter = match filter {
            Some(f @ Value::Object(_)) => {
                create_filter_clause(f, &self.filter_columns(), &mut bind)?
            }
            _ => String::new(),
        };
        let where_filters =
            if safe_filter.is_empty() { String::new() } else { format!("WHERE {safe_filter}") };
        let sql = format!(
            "SELECT {}, {}(\"{e}\", {p_embedding}) as distance\n        FROM {} {where_filters} \
             ORDER BY \"{e}\" {} {p_embedding} LIMIT {p_limit};\n        ",
            Self::select_list(&self.search_columns()),
            self.distance_strategy.search_function(),
            self.table(),
            self.distance_strategy.operator(),
            e = self.embedding_column,
        );
        Ok((sql, bind.params))
    }

    /// The full-text query of a hybrid search with its parameters.
    pub(crate) fn sparse_sql(
        &self,
        hybrid: &HybridSearchConfig,
        fts_query: &str,
        filter: Option<&Value>,
    ) -> Result<(String, Vec<PyParam>)> {
        let mut bind = Bind::default();
        let lang = hybrid.lang_prefix();
        let p_query = bind.push(Value::String(fts_query.to_owned()));
        let query_tsv = format!("plainto_tsquery({lang} {p_query})");
        let content_tsv = if hybrid.tsv_column.is_empty() {
            format!("to_tsvector({lang} \"{}\")", self.content_column)
        } else {
            format!("\"{}\"", hybrid.tsv_column)
        };
        let safe_filter = match filter {
            Some(f @ Value::Object(_)) => {
                create_filter_clause(f, &self.filter_columns(), &mut bind)?
            }
            _ => String::new(),
        };
        let and_filters =
            if safe_filter.is_empty() { String::new() } else { format!("AND ({safe_filter})") };
        let sql = format!(
            "SELECT {}, ts_rank_cd({content_tsv}, {query_tsv}) as distance FROM {} WHERE \
             {content_tsv} @@ {query_tsv} {and_filters}  ORDER BY distance desc LIMIT {};",
            Self::select_list(&self.search_columns()),
            self.table(),
            hybrid.secondary_top_k
        );
        Ok((sql, bind.params))
    }

    async fn fetch(
        &self,
        sql: &str,
        params: &[PyParam],
        set_options: bool,
    ) -> Result<Vec<tokio_postgres::Row>> {
        let refs: Vec<&(dyn ToSql + Sync)> =
            params.iter().map(|p| p as &(dyn ToSql + Sync)).collect();
        let mut client = self.pool.get().await.map_err(pool_error)?;
        match (&self.index_query_options, set_options) {
            (Some(options), true) => {
                // SQLAlchemy's autobegun transaction, rolled back at the end.
                let transaction = client.transaction().await.map_err(database)?;
                for option in options.to_parameter() {
                    transaction
                        .batch_execute(&format!("SET LOCAL {option};"))
                        .await
                        .map_err(database)?;
                }
                let rows = transaction.query(sql, &refs).await.map_err(database)?;
                transaction.rollback().await.map_err(database)?;
                Ok(rows)
            }
            _ => client.query(sql, &refs).await.map_err(database),
        }
    }

    fn hit(&self, row: &tokio_postgres::Row, with_distance: bool) -> Result<(Hit, f64)> {
        let columns = self.search_columns();
        let mut values = Vec::with_capacity(columns.len());
        for (i, (_, kind)) in columns.iter().enumerate() {
            let value = match kind {
                Kind::Text => row
                    .try_get::<_, Option<String>>(i)
                    .map_err(database)?
                    .map_or(Value::Null, Value::String),
                Kind::Json => row
                    .try_get::<_, Option<Value>>(i)
                    .map_err(database)?
                    .map_or(Value::Null, |v| values::read(&v)),
            };
            values.push(value);
        }
        let distance = if with_distance { read_float(row, columns.len())? } else { 0.0 };
        let text = |v: &Value| v.as_str().map(str::to_owned).unwrap_or_default();
        let mut metadata = match &self.metadata_json_column {
            Some(_) => match values.last() {
                Some(Value::Object(map)) => map.clone(),
                _ => Map::new(),
            },
            None => Map::new(),
        };
        for (i, column) in self.metadata_columns.iter().enumerate() {
            metadata.insert(column.clone(), values[3 + i].clone());
        }
        let document =
            Document { id: Some(text(&values[0])), page_content: text(&values[1]), metadata };
        Ok((Hit { document, embedding: text(&values[2]) }, distance))
    }

    /// `__query_collection`: the dense search, fused with the full-text
    /// search when hybrid search is configured and has a query.
    async fn query_collection(
        &self,
        embedding: &[f32],
        k: Option<usize>,
        filter: Option<&Value>,
        query: Option<&str>,
        kwargs: &HybridSearchKwargs,
    ) -> Result<Vec<(Hit, f64)>> {
        let hybrid = kwargs.hybrid_search_config.clone().or_else(|| self.hybrid_config());
        let final_k = k.unwrap_or(self.k);
        let dense_limit = match &hybrid {
            Some(h) => h.primary_top_k,
            None => i64::try_from(final_k).unwrap_or(i64::MAX),
        };
        let (sql, params) = self.dense_sql(embedding, dense_limit, filter, query)?;
        let mut dense = Vec::new();
        for row in self.fetch(&sql, &params, true).await? {
            dense.push(self.hit(&row, true)?);
        }
        let Some(hybrid) = hybrid else { return Ok(dense) };
        let fts_query = if hybrid.fts_query.is_empty() {
            kwargs.fts_query.clone().unwrap_or_default()
        } else {
            hybrid.fts_query.clone()
        };
        if fts_query.is_empty() {
            return Ok(dense);
        }
        let (sql, params) = self.sparse_sql(&hybrid, &fts_query, filter)?;
        let mut sparse = Vec::new();
        for row in self.fetch(&sql, &params, false).await? {
            sparse.push(self.hit(&row, true)?);
        }
        if let FusionFunction::Custom { function, parameters } = &hybrid.fusion_function {
            let mut parameters = parameters.clone();
            parameters.insert("fetch_top_k".into(), Value::from(final_k));
            let row = |(hit, distance): (Hit, f64)| FusionRow {
                document: hit.document,
                distance,
                embedding: hit.embedding,
            };
            let rows = function(
                dense.into_iter().map(row).collect(),
                sparse.into_iter().map(row).collect(),
                &parameters,
                self.distance_strategy,
            );
            return Ok(rows
                .into_iter()
                .map(|r| (Hit { document: r.document, embedding: r.embedding }, r.distance))
                .collect());
        }
        Ok(hybrid::fuse(
            &hybrid.fusion_function,
            dense,
            sparse,
            final_k,
            self.distance_strategy == DistanceStrategy::InnerProduct,
            |hit: &Hit| hit.document.id.clone().unwrap_or_default(),
        ))
    }

    /// Python's `asimilarity_search*` step that fills an empty `fts_query`
    /// of the store's configuration with the query, for good.
    fn fill_fts_query(&self, query: &str) {
        let mut guard = match self.hybrid_search_config.lock() {
            Ok(guard) => guard,
            Err(poisoned) => poisoned.into_inner(),
        };
        if let Some(config) = guard.as_mut()
            && config.fts_query.is_empty()
        {
            config.fts_query = query.to_owned();
        }
    }

    /// `asimilarity_search_with_score`: documents and their `distance`.
    pub async fn similarity_search_with_score(
        &self,
        query: &str,
        k: Option<usize>,
        filter: Option<&Value>,
    ) -> Result<Vec<(Document, f64)>> {
        self.similarity_search_with_score_kwargs(query, k, filter, HybridSearchKwargs::default())
            .await
    }

    /// `asimilarity_search_with_score(..., hybrid_search_config=...,
    /// fts_query=...)`: a given configuration with an empty `fts_query`
    /// gets the query (the store's keeps it, as in Python).
    pub async fn similarity_search_with_score_kwargs(
        &self,
        query: &str,
        k: Option<usize>,
        filter: Option<&Value>,
        mut kwargs: HybridSearchKwargs,
    ) -> Result<Vec<(Document, f64)>> {
        let embedding = if self.inline.is_some() {
            Vec::new()
        } else {
            self.embeddings.embed_query(query).await?
        };
        match kwargs.hybrid_search_config.as_mut() {
            Some(config) if config.fts_query.is_empty() => config.fts_query = query.to_owned(),
            Some(_) => {}
            None => self.fill_fts_query(query),
        }
        Ok(self
            .query_collection(&embedding, k, filter, Some(query), &kwargs)
            .await?
            .into_iter()
            .map(|(hit, d)| (hit.document, d))
            .collect())
    }

    /// `asimilarity_search_with_score_by_vector`.
    pub async fn similarity_search_with_score_by_vector(
        &self,
        embedding: &[f32],
        k: Option<usize>,
        filter: Option<&Value>,
    ) -> Result<Vec<(Document, f64)>> {
        Ok(self
            .query_collection(embedding, k, filter, None, &HybridSearchKwargs::default())
            .await?
            .into_iter()
            .map(|(hit, d)| (hit.document, d))
            .collect())
    }

    /// `amax_marginal_relevance_search_with_score_by_vector`. As in Python,
    /// the query fetches `fetch_k` rows (the store's `k` when `None`), and
    /// zero `k`, `fetch_k` or `lambda_mult` mean the store's values. The
    /// picked rows keep their rank order.
    pub async fn max_marginal_relevance_search_with_score_by_vector(
        &self,
        embedding: &[f32],
        k: Option<usize>,
        fetch_k: Option<usize>,
        lambda_mult: Option<f32>,
        filter: Option<&Value>,
    ) -> Result<Vec<(Document, f64)>> {
        self.max_marginal_relevance_search_with_score_by_vector_kwargs(
            embedding,
            k,
            fetch_k,
            lambda_mult,
            filter,
            &HybridSearchKwargs::default(),
        )
        .await
    }

    /// `amax_marginal_relevance_search_with_score_by_vector` with the
    /// hybrid keyword arguments passed through to the query.
    pub async fn max_marginal_relevance_search_with_score_by_vector_kwargs(
        &self,
        embedding: &[f32],
        k: Option<usize>,
        fetch_k: Option<usize>,
        lambda_mult: Option<f32>,
        filter: Option<&Value>,
        kwargs: &HybridSearchKwargs,
    ) -> Result<Vec<(Document, f64)>> {
        let results = self.query_collection(embedding, fetch_k, filter, None, kwargs).await?;
        let k = k.filter(|k| *k != 0).unwrap_or(self.k);
        let lambda_mult = lambda_mult.filter(|l| *l != 0.0).unwrap_or(self.lambda_mult);
        let embedding_list = results
            .iter()
            .map(|(hit, _)| parse_vector(&hit.embedding))
            .collect::<Result<Vec<_>>>()?;
        let selected: HashSet<usize> =
            maximal_marginal_relevance(embedding, &embedding_list, k, lambda_mult)
                .into_iter()
                .collect();
        Ok(results
            .into_iter()
            .enumerate()
            .filter(|(i, _)| selected.contains(i))
            .map(|(_, (hit, d))| (hit.document, d))
            .collect())
    }

    /// `amax_marginal_relevance_search`.
    pub async fn max_marginal_relevance_search_with_score(
        &self,
        query: &str,
        k: Option<usize>,
        fetch_k: Option<usize>,
        lambda_mult: Option<f32>,
        filter: Option<&Value>,
    ) -> Result<Vec<(Document, f64)>> {
        let embedding = self.embeddings.embed_query(query).await?;
        self.max_marginal_relevance_search_with_score_by_vector(
            &embedding,
            k,
            fetch_k,
            lambda_mult,
            filter,
        )
        .await
    }

    /// The default index name, `<table>langchainvectorindex`.
    fn default_index_name(&self) -> String {
        format!("{}{DEFAULT_INDEX_NAME_SUFFIX}", self.table_name)
    }

    async fn run_ddl(&self, sql: &str, concurrently: bool) -> Result<()> {
        let mut client = self.pool.get().await.map_err(pool_error)?;
        if concurrently {
            // AUTOCOMMIT: CONCURRENTLY cannot run in a transaction.
            client.batch_execute(sql).await.map_err(database)
        } else {
            let transaction = client.transaction().await.map_err(database)?;
            transaction.batch_execute(sql).await.map_err(database)?;
            transaction.commit().await.map_err(database)
        }
    }

    /// `aapply_hybrid_search_index`: an index (GIN by default) on the
    /// `tsv_column`, or on `to_tsvector(lang, content)` without one.
    pub async fn apply_hybrid_search_index(&self, concurrently: bool) -> Result<()> {
        let sql = self.hybrid_index_sql(concurrently)?;
        self.run_ddl(&sql, concurrently).await
    }

    pub(crate) fn hybrid_index_sql(&self, concurrently: bool) -> Result<String> {
        let config = self
            .hybrid_config()
            .filter(|h| !h.index_type.is_empty() && !h.index_name.is_empty())
            .ok_or_else(|| {
                Error::InvalidInput("Hybrid Search Config cannot create index.".into())
            })?;
        let lang = config.lang_prefix();
        let tsv = if config.tsv_column.is_empty() {
            format!("to_tsvector({lang} {})", self.content_column)
        } else {
            config.tsv_column.clone()
        };
        Ok(format!(
            "CREATE INDEX {} {} ON {} USING {}({tsv});",
            if concurrently { "CONCURRENTLY" } else { "" },
            config.index_name,
            self.table(),
            config.index_type
        ))
    }

    /// The `CREATE INDEX` statement of `aapply_vector_index`.
    pub(crate) fn vector_index_sql(
        &self,
        index: &dyn VectorIndex,
        name: Option<&str>,
        concurrently: bool,
    ) -> String {
        let base = index.base();
        let filter = base
            .partial_indexes
            .as_deref()
            .filter(|p| !p.is_empty())
            .map(|p| format!("WHERE ({p})"))
            .unwrap_or_default();
        let params = format!("WITH {}", index.index_options());
        let name = name
            .map(str::to_owned)
            .or_else(|| base.name.clone())
            .unwrap_or_else(|| self.default_index_name());
        format!(
            "CREATE INDEX {} \"{name}\" ON {} USING {} ({} {}) {params} {filter};",
            if concurrently { "CONCURRENTLY" } else { "" },
            self.table(),
            index.index_type(),
            self.embedding_column,
            index.get_index_function()
        )
    }

    /// `aapply_vector_index`: creates the index (and its extension, if it
    /// names one); `ExactNearestNeighbor` drops the default index instead.
    pub async fn apply_vector_index(
        &self,
        index: &dyn VectorIndex,
        name: Option<&str>,
        concurrently: bool,
    ) -> Result<()> {
        indexes::validate_index(index)?;
        if index.is_exact() {
            return self.drop_vector_index(None).await;
        }
        if let Some(extension) = index.base().extension_name.as_deref().filter(|e| !e.is_empty()) {
            self.run_ddl(&format!("CREATE EXTENSION IF NOT EXISTS {extension}"), false).await?;
        }
        let sql = self.vector_index_sql(index, name, concurrently);
        self.run_ddl(&sql, concurrently).await
    }

    /// `areindex`.
    pub async fn reindex(&self, index_name: Option<&str>) -> Result<()> {
        let name = index_name.map_or_else(|| self.default_index_name(), str::to_owned);
        self.run_ddl(&format!("REINDEX INDEX \"{}\".\"{name}\";", self.schema_name), false).await
    }

    /// `adrop_vector_index`.
    pub async fn drop_vector_index(&self, index_name: Option<&str>) -> Result<()> {
        let name = index_name.map_or_else(|| self.default_index_name(), str::to_owned);
        self.run_ddl(&format!("DROP INDEX IF EXISTS \"{}\".\"{name}\";", self.schema_name), false)
            .await
    }

    /// `is_valid_index`: whether exactly one index of that name exists on
    /// the table.
    pub async fn is_valid_index(&self, index_name: Option<&str>) -> Result<bool> {
        let name = index_name.map_or_else(|| self.default_index_name(), str::to_owned);
        let client = self.pool.get().await.map_err(pool_error)?;
        let rows = client
            .query(
                "SELECT tablename, indexname FROM pg_indexes WHERE tablename = $1 AND \
                 schemaname = $2 AND indexname = $3;",
                &[&self.table_name, &self.schema_name, &name],
            )
            .await
            .map_err(database)?;
        Ok(rows.len() == 1)
    }

    /// `aget`: rows by ids, a `where` filter on the metadata and a
    /// `where_document` filter on the content, with `limit` and `offset`.
    /// `include` takes `"metadatas"`, `"documents"` and `"embeddings"`
    /// (default the first two).
    pub async fn get(
        &self,
        ids: Option<&[String]>,
        where_: Option<&Value>,
        limit: Option<i64>,
        offset: Option<i64>,
        where_document: Option<&Value>,
        include: Option<&[&str]>,
    ) -> Result<GetResult> {
        let mut filters = Vec::new();
        if let Some(ids) = ids.filter(|ids| !ids.is_empty()) {
            let mut map = Map::new();
            map.insert(self.id_column.clone(), serde_json::json!({"$in": ids}));
            filters.push(Value::Object(map));
        }
        if let Some(w) = where_.filter(|w| !is_empty_filter(w)) {
            filters.push(w.clone());
        }
        if let Some(w) = where_document.filter(|w| !is_empty_filter(w)) {
            let mut map = Map::new();
            map.insert(self.content_column.clone(), w.clone());
            filters.push(Value::Object(map));
        }
        let include = include.unwrap_or(&["metadatas", "documents"]);
        let mut columns = vec![(self.id_column.clone(), Kind::Text)];
        let want = |field: &str| include.contains(&field);
        if want("embeddings") {
            columns.push((self.embedding_column.clone(), Kind::Text));
        }
        if want("metadatas") {
            columns.extend(self.metadata_columns.iter().map(|c| (c.clone(), Kind::Json)));
            if let Some(json) = &self.metadata_json_column {
                columns.push((json.clone(), Kind::Json));
            }
        }
        if want("documents") {
            columns.push((self.content_column.clone(), Kind::Text));
        }
        let mut bind = Bind::default();
        let safe_filter = if filters.is_empty() {
            String::new()
        } else {
            create_filter_clause(
                &serde_json::json!({"$and": filters}),
                &self.filter_columns(),
                &mut bind,
            )?
        };
        let where_filters =
            if safe_filter.is_empty() { String::new() } else { format!("WHERE {safe_filter}") };
        let p_limit = bind.push(limit.map_or(Value::Null, Value::from));
        let p_offset = bind.push(offset.map_or(Value::Null, Value::from));
        let sql = format!(
            "SELECT {}\n        FROM {} {where_filters} LIMIT {p_limit} OFFSET {p_offset};\n        ",
            Self::select_list(&columns),
            self.table()
        );
        let rows = self.fetch(&sql, &bind.params, false).await?;
        let mut result = GetResult {
            metadatas: want("metadatas").then(Vec::new),
            documents: want("documents").then(Vec::new),
            embeddings: want("embeddings").then(Vec::new),
            ..GetResult::default()
        };
        for row in rows {
            let mut json_metadata = Map::new();
            let mut column_metadata = Vec::new();
            for (i, (name, kind)) in columns.iter().enumerate() {
                let value = match kind {
                    Kind::Text => row
                        .try_get::<_, Option<String>>(i)
                        .map_err(database)?
                        .map_or(Value::Null, Value::String),
                    Kind::Json => row
                        .try_get::<_, Option<Value>>(i)
                        .map_err(database)?
                        .map_or(Value::Null, |v| values::read(&v)),
                };
                let text = value.as_str().unwrap_or_default().to_owned();
                let is_json_column = Some(name) == self.metadata_json_column.as_ref();
                match kind {
                    _ if i == 0 => result.ids.push(text),
                    Kind::Json if is_json_column => {
                        if let Value::Object(map) = value {
                            json_metadata = map;
                        }
                    }
                    Kind::Json => column_metadata.push((name.clone(), value)),
                    Kind::Text if *name == self.embedding_column => {
                        if let Some(e) = result.embeddings.as_mut() {
                            e.push(text);
                        }
                    }
                    Kind::Text => {
                        if let Some(d) = result.documents.as_mut() {
                            d.push(text);
                        }
                    }
                }
            }
            if let Some(m) = result.metadatas.as_mut() {
                json_metadata.extend(column_metadata);
                m.push(json_metadata);
            }
        }
        Ok(result)
    }
}

/// `distance` as a double; `ts_rank_cd` is a `real`.
fn read_float(row: &tokio_postgres::Row, index: usize) -> Result<f64> {
    match row.try_get::<_, f64>(index) {
        Ok(v) => Ok(v),
        Err(_) => row.try_get::<_, f32>(index).map(f64::from).map_err(database),
    }
}

/// Python's `str([float(x) for x in embedding])`, with each number in
/// the shortest form that reads back as the same `f32` (pgvector stores
/// `f32`).
pub(crate) fn python_list(vector: &[f32]) -> String {
    let items: Vec<String> = vector
        .iter()
        .map(|x| {
            let text = format!("{x:?}");
            text.replace("inf", "Infinity")
        })
        .collect();
    format!("[{}]", items.join(", "))
}

/// pgvector's text form back into numbers.
pub(crate) fn parse_vector(text: &str) -> Result<Vec<f32>> {
    let inner = text
        .trim()
        .strip_prefix('[')
        .and_then(|t| t.strip_suffix(']'))
        .ok_or_else(|| Error::Parse("unexpected vector text from PostgreSQL".into()))?;
    if inner.trim().is_empty() {
        return Ok(Vec::new());
    }
    inner
        .split(',')
        .map(|x| {
            x.trim()
                .parse::<f32>()
                .map_err(|_| Error::Parse("unexpected vector text from PostgreSQL".into()))
        })
        .collect()
}

/// Python's falsy filter dicts.
fn is_empty_filter(filter: &Value) -> bool {
    matches!(filter, Value::Null) || matches!(filter, Value::Object(m) if m.is_empty())
}

/// The documents of a search with the closure filter of [`VectorStore`]
/// applied after it.
fn scored(rows: Vec<(Document, f64)>, filter: Option<&Filter>) -> Vec<ScoredDocument> {
    #[allow(clippy::cast_possible_truncation)]
    rows.into_iter()
        .filter(|(d, _)| filter.is_none_or(|keep| keep(d)))
        .map(|(document, score)| ScoredDocument { document, score: score as f32 })
        .collect()
}

#[async_trait]
impl VectorStore for PGVectorStore {
    async fn add_documents(&self, documents: Vec<Document>) -> Result<Vec<String>> {
        let ids: Vec<Option<String>> = documents.iter().map(|d| d.id.clone()).collect();
        let (texts, metadatas) =
            documents.into_iter().map(|d| (d.page_content, d.metadata)).unzip();
        self.add_texts_with_ids(texts, Some(metadatas), Some(ids)).await
    }

    async fn delete(&self, ids: &[String]) -> Result<()> {
        self.delete_where(ids, None).await.map(|_| ())
    }

    /// `aget_by_ids`; an empty list is an SQL error, as in Python.
    async fn get_by_ids(&self, ids: &[String]) -> Result<Vec<Document>> {
        let mut columns: Vec<(String, Kind)> =
            self.metadata_columns.iter().map(|c| (c.clone(), Kind::Json)).collect();
        columns.push((self.id_column.clone(), Kind::Text));
        columns.push((self.content_column.clone(), Kind::Text));
        if let Some(json) = &self.metadata_json_column {
            columns.push((json.clone(), Kind::Json));
        }
        let mut bind = Bind::default();
        let placeholders: Vec<String> =
            ids.iter().map(|id| bind.push(Value::String(id.clone()))).collect();
        let sql = format!(
            "SELECT {} FROM {} WHERE \"{}\" IN ({});",
            Self::select_list(&columns),
            self.table(),
            self.id_column,
            placeholders.join(", ")
        );
        let rows = self.fetch(&sql, &bind.params, false).await?;
        let n = self.metadata_columns.len();
        rows.iter()
            .map(|row| {
                let mut metadata = match &self.metadata_json_column {
                    Some(_) => match row
                        .try_get::<_, Option<Value>>(n + 2)
                        .map_err(database)?
                        .map(|v| values::read(&v))
                    {
                        Some(Value::Object(map)) => map,
                        _ => Map::new(),
                    },
                    None => Map::new(),
                };
                for (i, column) in self.metadata_columns.iter().enumerate() {
                    let v: Option<Value> = row.try_get(i).map_err(database)?;
                    metadata.insert(column.clone(), v.map_or(Value::Null, |v| values::read(&v)));
                }
                let id: Option<String> = row.try_get(n).map_err(database)?;
                let content: Option<String> = row.try_get(n + 1).map_err(database)?;
                Ok(Document { id, page_content: content.unwrap_or_default(), metadata })
            })
            .collect()
    }

    async fn similarity_search(
        &self,
        query: &str,
        k: usize,
        filter: Option<&Filter>,
    ) -> Result<Vec<ScoredDocument>> {
        Ok(scored(self.similarity_search_with_score(query, Some(k), None).await?, filter))
    }

    async fn similarity_search_by_vector(
        &self,
        embedding: &[f32],
        k: usize,
        filter: Option<&Filter>,
    ) -> Result<Vec<ScoredDocument>> {
        Ok(scored(
            self.similarity_search_with_score_by_vector(embedding, Some(k), None).await?,
            filter,
        ))
    }

    /// `filter` is langchain-postgres's filter dict.
    async fn similarity_search_with_native_filter(
        &self,
        query: &str,
        k: usize,
        filter: &Value,
    ) -> Result<Vec<ScoredDocument>> {
        Ok(scored(self.similarity_search_with_score(query, Some(k), Some(filter)).await?, None))
    }

    async fn max_marginal_relevance_search(
        &self,
        query: &str,
        k: usize,
        fetch_k: usize,
        lambda: f32,
        filter: Option<&Filter>,
    ) -> Result<Vec<ScoredDocument>> {
        let rows = self
            .max_marginal_relevance_search_with_score(
                query,
                Some(k),
                Some(fetch_k),
                Some(lambda),
                None,
            )
            .await?;
        Ok(scored(rows, filter))
    }

    /// `_select_relevance_score_fn`: `1 - d` for cosine distance, LangChain's
    /// `_max_inner_product_relevance_score_fn` for the inner product and
    /// `1 - d / sqrt(2)` for Euclidean distance.
    fn relevance_score(&self, score: f32) -> f32 {
        relevance(self.distance_strategy, score)
    }
}

pub(crate) fn relevance(strategy: DistanceStrategy, score: f32) -> f32 {
    match strategy {
        DistanceStrategy::CosineDistance => 1.0 - score,
        DistanceStrategy::InnerProduct => {
            if score > 0.0 {
                1.0 - score
            } else {
                -score
            }
        }
        DistanceStrategy::Euclidean => 1.0 - score / std::f32::consts::SQRT_2,
    }
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used)]

    use super::*;

    #[test]
    fn creates_the_python_table() {
        let options = TableOptions {
            metadata_columns: vec![Column::new("page", "INTEGER").with_nullable(false)],
            ..TableOptions::default()
        };
        let mut hybrid = HybridSearchConfig::default();
        let sql = create_table_sql("docs", 3, &options, Some(&mut hybrid));
        assert_eq!(hybrid.tsv_column, "content_tsv");
        assert!(sql.starts_with("CREATE TABLE \"public\".\"docs\"(\n"));
        assert!(sql.contains("\"langchain_id\" UUID PRIMARY KEY,"));
        assert!(sql.contains(
            "\"embedding\" vector(3) NOT NULL\n            ,\"content_tsv\" TSVECTOR NOT NULL"
        ));
        assert!(sql.ends_with(",\n\"page\" INTEGER NOT NULL,\n\"langchain_metadata\" JSON\n);"));
    }

    #[test]
    fn python_lists_and_relevance() {
        assert_eq!(python_list(&[1.0, 0.5, -2.0]), "[1.0, 0.5, -2.0]");
        assert_eq!(parse_vector("[1,0.5,-2]").unwrap(), vec![1.0, 0.5, -2.0]);
        assert!((relevance(DistanceStrategy::CosineDistance, 0.25) - 0.75).abs() < 1e-6);
        assert!((relevance(DistanceStrategy::InnerProduct, 0.25) - 0.75).abs() < 1e-6);
        assert!((relevance(DistanceStrategy::InnerProduct, -0.25) - 0.25).abs() < 1e-6);
        assert!(
            (relevance(DistanceStrategy::Euclidean, 1.0) - (1.0 - 1.0 / 2f32.sqrt())).abs() < 1e-6
        );
    }

    #[test]
    fn index_statements() {
        assert_eq!(HNSWIndex::default().index_options(), "(m = 16, ef_construction = 64)");
        assert_eq!(IVFFlatIndex::default().index_options(), "(lists = 100)");
        assert_eq!(HNSWQueryOptions::default().to_parameter(), ["hnsw.ef_search = 40"]);
        assert_eq!(IVFFlatQueryOptions { probes: 3 }.to_parameter(), ["ivfflat.probes = 3"]);
        assert!(validate_identifier("Ok_1").is_ok());
        assert!(validate_identifier("1bad").is_err());
        assert!(
            HNSWIndex::new(
                IndexBase { extension_name: Some("bad name".into()), ..IndexBase::default() },
                16,
                64
            )
            .is_err()
        );
    }
}
