//! PostgreSQL with the `pgvector` extension.
//!
//! [`PgVectorStore`] keeps documents in one table: a text id, the content,
//! the metadata as `JSONB` and the embedding as `vector(n)`. Connections come
//! from a [`Pool`], opened with [`connect_pool`] (TLS through rustls,
//! certificates always verified, passwords kept out of errors), the same
//! way as `langgraph-checkpoint-postgres` does.
//!
//! ```no_run
//! # async fn demo() -> langchain_core::Result<()> {
//! use std::sync::Arc;
//! use langchain_community::vectorstores::pgvector::{
//!     ConnectOptions, PgDistance, PgFilter, PgIndex, PgVectorConfig, PgVectorStore, connect_pool,
//! };
//! use langchain_core::{Document, VectorStore};
//! use langchain_core::testing::HashEmbeddings;
//!
//! let url = std::env::var("DATABASE_URL").unwrap_or_default();
//! let pool = connect_pool(&url, &ConnectOptions::default()).await?;
//! let config = PgVectorConfig::new("documents", 8)
//!     .with_distance(PgDistance::Cosine)
//!     .with_index(PgIndex::hnsw());
//! let store = PgVectorStore::new(pool, Arc::new(HashEmbeddings::new(8)), config)?
//!     .with_filter(PgFilter::new().eq("lang", "en"));
//! store.setup().await?;
//! store.add_documents(vec![Document::new("hello").with_metadata("lang", "en")]).await?;
//! let hits = store.similarity_search("hello", 4, None).await?;
//! # Ok(())
//! # }
//! ```
//!
//! Every value travels as a query parameter. Table, schema and column names
//! cannot be parameters, so they are checked to be lowercase identifiers
//! and quoted.

mod filter;
mod translator;

use std::sync::Arc;

pub use crate::postgres::{ConnectOptions, Pool, connect_pool};
use async_trait::async_trait;
pub use filter::PgFilter;
use langchain_core::vectorstores::{Filter, ScoredDocument, ScoredVector, VectorCandidates};
use langchain_core::{Document, Embeddings, Error, Result, VectorStore};
use serde_json::{Map, Value};
use tokio_postgres::types::ToSql;
pub use translator::PGVectorTranslator;

use super::common::{OVERFETCH, check_vector, check_vectors, fresh_id, shorten};
use crate::postgres::{database, pool_error};
use filter::Param;

/// Rows written per statement.
const BATCH: usize = 500;
/// Largest `LIMIT` of a search.
const MAX_LIMIT: usize = 10_000;
/// pgvector indexes vectors of at most this many dimensions.
const MAX_INDEXED_DIMENSIONS: usize = 2000;
/// Longest table name, leaving room for index name suffixes within 63 bytes.
const MAX_TABLE: usize = 50;
/// Serializes `setup` across processes; an arbitrary constant.
const SETUP_LOCK: i64 = 0x6c63_5f70_6776_6563;

/// How vectors are compared.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum PgDistance {
    /// Cosine distance, `<=>` (the default). Scores are `1 - distance`, the
    /// cosine similarity.
    #[default]
    Cosine,
    /// Euclidean distance, `<->`. Scores are `1 / (1 + distance)`.
    L2,
    /// Negative inner product, `<#>`. Scores are the inner product.
    InnerProduct,
}

impl PgDistance {
    fn operator(self) -> &'static str {
        match self {
            Self::Cosine => "<=>",
            Self::L2 => "<->",
            Self::InnerProduct => "<#>",
        }
    }

    fn operator_class(self) -> &'static str {
        match self {
            Self::Cosine => "vector_cosine_ops",
            Self::L2 => "vector_l2_ops",
            Self::InnerProduct => "vector_ip_ops",
        }
    }

    fn score(self, distance: f64) -> f32 {
        #[allow(clippy::cast_possible_truncation)]
        let score = match self {
            Self::Cosine => 1.0 - distance,
            Self::L2 => 1.0 / (1.0 + distance.max(0.0)),
            Self::InnerProduct => -distance,
        };
        score as f32
    }
}

/// The approximate index `setup` creates on the embedding column. Without
/// one, searches are exact sequential scans.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum PgIndex {
    /// No vector index: exact results, linear time.
    #[default]
    None,
    /// HNSW graph: fast and accurate, slower to build.
    Hnsw {
        /// Connections per node (pgvector default 16).
        m: u32,
        /// Candidate list size while building (pgvector default 64).
        ef_construction: u32,
    },
    /// IVFFlat lists: quick to build; create it once the table has data.
    IvfFlat {
        /// Number of lists, about rows / 1000 up to a million rows.
        lists: u32,
    },
}

impl PgIndex {
    /// HNSW with pgvector's defaults, `m = 16` and `ef_construction = 64`.
    pub fn hnsw() -> Self {
        Self::Hnsw { m: 16, ef_construction: 64 }
    }

    /// IVFFlat with `lists` lists.
    pub fn ivfflat(lists: u32) -> Self {
        Self::IvfFlat { lists }
    }
}

/// Column names of the table.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PgColumns {
    /// `TEXT PRIMARY KEY` holding the document id. Default `id`.
    pub id: String,
    /// `TEXT` holding the document text. Default `content`.
    pub content: String,
    /// `JSONB` holding the metadata. Default `metadata`.
    pub metadata: String,
    /// `vector(n)` holding the embedding. Default `embedding`.
    pub embedding: String,
}

impl Default for PgColumns {
    fn default() -> Self {
        Self {
            id: "id".into(),
            content: "content".into(),
            metadata: "metadata".into(),
            embedding: "embedding".into(),
        }
    }
}

/// Table layout and search settings of a [`PgVectorStore`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PgVectorConfig {
    /// Table name.
    pub table: String,
    /// Schema; `None` uses the first schema of the search path.
    pub schema: Option<String>,
    /// Dimension of the `vector` column.
    pub dimension: usize,
    /// How vectors are compared.
    pub distance: PgDistance,
    /// The vector index `setup` creates.
    pub index: PgIndex,
    /// Column names.
    pub columns: PgColumns,
}

impl PgVectorConfig {
    /// A table of `dimension`-dimensional vectors compared by cosine
    /// distance, without a vector index.
    pub fn new(table: impl Into<String>, dimension: usize) -> Self {
        Self {
            table: table.into(),
            schema: None,
            dimension,
            distance: PgDistance::default(),
            index: PgIndex::default(),
            columns: PgColumns::default(),
        }
    }

    /// Puts the table in this schema.
    #[must_use]
    pub fn with_schema(mut self, schema: impl Into<String>) -> Self {
        self.schema = Some(schema.into());
        self
    }

    /// Sets how vectors are compared.
    #[must_use]
    pub fn with_distance(mut self, distance: PgDistance) -> Self {
        self.distance = distance;
        self
    }

    /// Sets the vector index `setup` creates.
    #[must_use]
    pub fn with_index(mut self, index: PgIndex) -> Self {
        self.index = index;
        self
    }

    /// Sets the column names.
    #[must_use]
    pub fn with_columns(mut self, columns: PgColumns) -> Self {
        self.columns = columns;
        self
    }

    fn validate(&self) -> Result<()> {
        validate_identifier(&self.table, MAX_TABLE)?;
        if let Some(schema) = &self.schema {
            validate_identifier(schema, 63)?;
        }
        let c = &self.columns;
        let names = [&c.id, &c.content, &c.metadata, &c.embedding];
        for name in names {
            validate_identifier(name, 63)?;
        }
        if names.iter().enumerate().any(|(i, a)| names[i + 1..].contains(a)) {
            return Err(Error::InvalidInput("column names must differ".into()));
        }
        if !(1..=16_000).contains(&self.dimension) {
            return Err(Error::InvalidInput("the dimension must be between 1 and 16000".into()));
        }
        if self.index != PgIndex::None && self.dimension > MAX_INDEXED_DIMENSIONS {
            return Err(Error::InvalidInput(format!(
                "pgvector indexes at most {MAX_INDEXED_DIMENSIONS} dimensions"
            )));
        }
        match self.index {
            PgIndex::Hnsw { m, ef_construction }
                if !(2..=100).contains(&m) || ef_construction < 2 * m || ef_construction > 1000 =>
            {
                Err(Error::InvalidInput(
                    "HNSW needs 2 <= m <= 100 and 2 * m <= ef_construction <= 1000".into(),
                ))
            }
            PgIndex::IvfFlat { lists } if !(1..=32_768).contains(&lists) => {
                Err(Error::InvalidInput("IVFFlat needs 1 to 32768 lists".into()))
            }
            _ => Ok(()),
        }
    }
}

/// Lowercase identifiers only, so quoting never changes their meaning and
/// they match the unquoted names people write in SQL.
fn validate_identifier(name: &str, max: usize) -> Result<()> {
    let mut bytes = name.bytes();
    let valid = name.len() <= max
        && bytes.next().is_some_and(|b| b.is_ascii_lowercase() || b == b'_')
        && bytes.all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'_');
    if !valid {
        return Err(Error::InvalidInput(format!(
            "PostgreSQL names must be 1 to {max} lowercase letters, digits or `_`, \
             not starting with a digit; got {:?}",
            shorten(name)
        )));
    }
    Ok(())
}

/// The SQL text of the store, built once from validated names.
#[derive(Debug, Clone)]
struct Statements {
    setup: String,
    upsert: String,
    delete: String,
    /// `SELECT ... FROM ... WHERE TRUE`; filters and ordering are appended.
    select: String,
    select_with_vectors: String,
    /// ` ORDER BY ... LIMIT ...` with the query vector as `$1` and the
    /// limit as `$2`.
    order: String,
    drop: String,
    quoted_metadata: String,
}

impl Statements {
    fn new(config: &PgVectorConfig) -> Self {
        let q = |name: &str| format!("\"{name}\"");
        let table = match &config.schema {
            Some(schema) => format!("{}.{}", q(schema), q(&config.table)),
            None => q(&config.table),
        };
        let c = &config.columns;
        let (id, content, metadata, embedding) =
            (q(&c.id), q(&c.content), q(&c.metadata), q(&c.embedding));
        let index = |suffix: &str| q(&format!("{}_{suffix}", config.table));
        let mut setup = format!(
            "CREATE EXTENSION IF NOT EXISTS vector;
             CREATE TABLE IF NOT EXISTS {table} (
                 {id} TEXT PRIMARY KEY,
                 {content} TEXT NOT NULL,
                 {metadata} JSONB NOT NULL DEFAULT '{{}}',
                 {embedding} vector({dimension}) NOT NULL
             );
             CREATE INDEX IF NOT EXISTS {meta_index} ON {table} USING gin ({metadata} jsonb_path_ops);",
            dimension = config.dimension,
            meta_index = index("meta_idx"),
        );
        let class = config.distance.operator_class();
        match config.index {
            PgIndex::None => {}
            PgIndex::Hnsw { m, ef_construction } => setup.push_str(&format!(
                "\nCREATE INDEX IF NOT EXISTS {} ON {table} USING hnsw ({embedding} {class}) \
                 WITH (m = {m}, ef_construction = {ef_construction});",
                index("vec_idx")
            )),
            PgIndex::IvfFlat { lists } => setup.push_str(&format!(
                "\nCREATE INDEX IF NOT EXISTS {} ON {table} USING ivfflat ({embedding} {class}) \
                 WITH (lists = {lists});",
                index("vec_idx")
            )),
        }
        let operator = config.distance.operator();
        let columns =
            format!("{id}, {content}, {metadata}, {embedding} {operator} $1::text::vector");
        Self {
            setup,
            upsert: format!(
                "INSERT INTO {table} ({id}, {content}, {metadata}, {embedding})
                 SELECT i, c, m, e::vector
                 FROM unnest($1::text[], $2::text[], $3::jsonb[], $4::text[]) AS u(i, c, m, e)
                 ON CONFLICT ({id}) DO UPDATE SET
                     {content} = EXCLUDED.{content},
                     {metadata} = EXCLUDED.{metadata},
                     {embedding} = EXCLUDED.{embedding}"
            ),
            delete: format!("DELETE FROM {table} WHERE {id} = ANY($1::text[])"),
            select: format!("SELECT {columns} FROM {table} WHERE TRUE"),
            select_with_vectors: format!(
                "SELECT {columns}, {embedding}::text FROM {table} WHERE TRUE"
            ),
            order: format!(" ORDER BY {embedding} {operator} $1::text::vector LIMIT $2"),
            drop: format!("DROP TABLE IF EXISTS {table}"),
            quoted_metadata: metadata,
        }
    }
}

/// A [`VectorStore`] in a PostgreSQL table, searched with pgvector.
///
/// Call [`setup`](Self::setup) once to create the extension, table and
/// indexes. Writes are upserts: a document whose id exists replaces it;
/// documents without an id get a random UUID.
///
/// # Filtering
///
/// [`with_filter`](Self::with_filter) adds a [`PgFilter`] on the metadata
/// to every search, run by PostgreSQL before ranking. The closure passed to
/// [`VectorStore::similarity_search`] runs here: the store fetches `k * 4`
/// rows, applies it and keeps the best `k`, so a selective closure can
/// return fewer than `k`. With an approximate index, PostgreSQL may also
/// return fewer rows than asked when a filter is selective (see pgvector's
/// `hnsw.iterative_scan`).
///
/// # Scores
///
/// Higher is closer: cosine similarity, inner product, or
/// `1 / (1 + distance)` for L2.
#[derive(Clone)]
pub struct PgVectorStore {
    pool: Pool,
    embeddings: Arc<dyn Embeddings>,
    config: PgVectorConfig,
    statements: Arc<Statements>,
    filter: Option<PgFilter>,
}

impl PgVectorStore {
    /// Creates a store on `pool`. Names in `config` are validated here.
    pub fn new(
        pool: Pool,
        embeddings: Arc<dyn Embeddings>,
        config: PgVectorConfig,
    ) -> Result<Self> {
        config.validate()?;
        let statements = Arc::new(Statements::new(&config));
        Ok(Self { pool, embeddings, config, statements, filter: None })
    }

    /// Opens a pool with [`connect_pool`] and creates a store on it.
    pub async fn connect(
        url: &str,
        options: &ConnectOptions,
        embeddings: Arc<dyn Embeddings>,
        config: PgVectorConfig,
    ) -> Result<Self> {
        config.validate()?;
        Self::new(connect_pool(url, options).await?, embeddings, config)
    }

    /// Adds this filter to every search.
    #[must_use]
    pub fn with_filter(mut self, filter: PgFilter) -> Self {
        self.filter = (!filter.is_empty()).then_some(filter);
        self
    }

    /// The table layout.
    pub fn config(&self) -> &PgVectorConfig {
        &self.config
    }

    /// The connection pool.
    pub fn pool(&self) -> &Pool {
        &self.pool
    }

    /// Creates the `vector` extension (which needs the privilege to do so,
    /// unless it exists), the table, a GIN index on the metadata and the
    /// configured vector index, where missing. Idempotent, and safe to run
    /// from several processes at once.
    pub async fn setup(&self) -> Result<()> {
        let mut client = self.pool.get().await.map_err(pool_error)?;
        let transaction = client.transaction().await.map_err(database)?;
        transaction
            .execute("SELECT pg_advisory_xact_lock($1)", &[&SETUP_LOCK])
            .await
            .map_err(database)?;
        transaction.batch_execute(&self.statements.setup).await.map_err(database)?;
        transaction.commit().await.map_err(database)
    }

    /// Drops the table and everything in it.
    pub async fn drop_table(&self) -> Result<()> {
        let client = self.pool.get().await.map_err(pool_error)?;
        client.batch_execute(&self.statements.drop).await.map_err(database)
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
        if dimension != self.config.dimension {
            return Err(Error::InvalidInput(format!(
                "expected vectors of {} dimensions, got {dimension}",
                self.config.dimension
            )));
        }
        // One statement cannot update a row twice: the last copy of an id wins.
        let mut last = std::collections::HashMap::with_capacity(ids.len());
        for (index, id) in ids.iter().enumerate() {
            last.insert(id.as_str(), index);
        }
        let rows: Vec<(String, String, Value, String)> = documents
            .into_iter()
            .zip(vectors)
            .enumerate()
            .filter(|(index, _)| last.get(ids[*index].as_str()) == Some(index))
            .map(|(index, (document, vector))| {
                (
                    ids[index].clone(),
                    document.page_content,
                    Value::Object(document.metadata),
                    vector_literal(&vector),
                )
            })
            .collect();
        let mut client = self.pool.get().await.map_err(pool_error)?;
        let transaction = client.transaction().await.map_err(database)?;
        let statement = transaction.prepare(&self.statements.upsert).await.map_err(database)?;
        for chunk in rows.chunks(BATCH) {
            let ids: Vec<&str> = chunk.iter().map(|r| r.0.as_str()).collect();
            let texts: Vec<&str> = chunk.iter().map(|r| r.1.as_str()).collect();
            let metadata: Vec<&Value> = chunk.iter().map(|r| &r.2).collect();
            let vectors: Vec<&str> = chunk.iter().map(|r| r.3.as_str()).collect();
            transaction
                .execute(&statement, &[&ids, &texts, &metadata, &vectors])
                .await
                .map_err(database)?;
        }
        transaction.commit().await.map_err(database)?;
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

    /// The SQL and parameters of a search; the vector and limit are `$1`
    /// and `$2`.
    fn search_sql(
        &self,
        vector: &[f32],
        limit: usize,
        with_vectors: bool,
    ) -> Result<(String, Vec<Param>)> {
        let s = &self.statements;
        let mut sql = if with_vectors { s.select_with_vectors.clone() } else { s.select.clone() };
        let limit = i64::try_from(limit.min(MAX_LIMIT)).unwrap_or(i64::MAX);
        let mut params: Vec<Param> = vec![Box::new(vector_literal(vector)), Box::new(limit)];
        if let Some(filter) = &self.filter {
            filter.compile(&s.quoted_metadata, &mut sql, &mut params)?;
        }
        sql.push_str(&s.order);
        Ok((sql, params))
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
        if vector.len() != self.config.dimension {
            return Err(Error::InvalidInput(format!(
                "expected a query vector of {} dimensions, got {}",
                self.config.dimension,
                vector.len()
            )));
        }
        let limit = if filter.is_some() { k.saturating_mul(OVERFETCH) } else { k };
        let (sql, params) = self.search_sql(vector, limit, with_vectors)?;
        let refs: Vec<&(dyn ToSql + Sync)> =
            params.iter().map(|p| p.as_ref() as &(dyn ToSql + Sync)).collect();
        let client = self.pool.get().await.map_err(pool_error)?;
        let statement = client.prepare_cached(&sql).await.map_err(database)?;
        let rows = client.query(&statement, &refs).await.map_err(database)?;
        let mut hits = Vec::with_capacity(k);
        for row in rows {
            let id: String = row.try_get(0).map_err(database)?;
            let page_content: String = row.try_get(1).map_err(database)?;
            let metadata: Value = row.try_get(2).map_err(database)?;
            let distance: f64 = row.try_get(3).map_err(database)?;
            let metadata = match metadata {
                Value::Object(map) => map,
                _ => Map::new(),
            };
            let document = Document { id: Some(id), page_content, metadata };
            if filter.is_some_and(|keep| !keep(&document)) {
                continue;
            }
            let vector = if with_vectors {
                let text: String = row.try_get(4).map_err(database)?;
                parse_vector(&text)?
            } else {
                Vec::new()
            };
            hits.push(ScoredVector {
                document,
                score: self.config.distance.score(distance),
                vector,
            });
            if hits.len() == k {
                break;
            }
        }
        Ok(hits)
    }
}

#[async_trait]
impl VectorStore for PgVectorStore {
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
        // An id PostgreSQL could not store cannot exist.
        let ids: Vec<&str> =
            ids.iter().map(String::as_str).filter(|id| !id.contains('\0')).collect();
        if ids.is_empty() {
            return Ok(());
        }
        let client = self.pool.get().await.map_err(pool_error)?;
        for chunk in ids.chunks(BATCH * 10) {
            client.execute(&self.statements.delete, &[&chunk]).await.map_err(database)?;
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

/// Assigns ids and refuses text PostgreSQL cannot store.
fn prepare(documents: &[Document]) -> Result<Vec<String>> {
    documents
        .iter()
        .map(|document| {
            let id = document.id.clone().unwrap_or_else(fresh_id);
            if id.is_empty() || id.contains('\0') || document.page_content.contains('\0') {
                return Err(Error::InvalidInput(format!(
                    "document {:?}: ids must be non-empty, and ids and text must not contain NUL",
                    shorten(&id)
                )));
            }
            document.metadata.values().try_for_each(check_json)?;
            if document.metadata.keys().any(|k| k.contains('\0')) {
                return Err(Error::InvalidInput("metadata keys must not contain NUL".into()));
            }
            Ok(id)
        })
        .collect()
}

/// pgvector's text form, `[1,2.5,-3]`. Rust prints the shortest text that
/// reads back as the same `f32`.
fn vector_literal(vector: &[f32]) -> String {
    let mut out = String::with_capacity(vector.len() * 10 + 2);
    out.push('[');
    for (i, x) in vector.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        out.push_str(&x.to_string());
    }
    out.push(']');
    out
}

fn parse_vector(text: &str) -> Result<Vec<f32>> {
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

/// Whether a JSON value holds NUL in a string or key; `JSONB` refuses those.
fn has_nul(value: &Value) -> bool {
    match value {
        Value::String(s) => s.contains('\0'),
        Value::Array(values) => values.iter().any(has_nul),
        Value::Object(map) => map.iter().any(|(k, v)| k.contains('\0') || has_nul(v)),
        _ => false,
    }
}

fn check_json(value: &Value) -> Result<()> {
    if has_nul(value) {
        return Err(Error::InvalidInput(
            "PostgreSQL JSONB cannot store the NUL character (\\u0000)".into(),
        ));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used)]

    use serde_json::json;

    use super::*;

    #[test]
    fn validates_identifiers() {
        for good in ["docs", "_x", "a1_b2"] {
            assert!(validate_identifier(good, 63).is_ok(), "{good}");
        }
        for bad in ["", "1a", "Docs", "a-b", "a b", "a\"b", "a;drop", "é", &"x".repeat(64)] {
            assert!(validate_identifier(bad, 63).is_err(), "{bad}");
        }
        assert!(PgVectorConfig::new("x".repeat(51), 3).validate().is_err());
        assert!(PgVectorConfig::new("docs", 0).validate().is_err());
        assert!(PgVectorConfig::new("docs", 3000).with_index(PgIndex::hnsw()).validate().is_err());
        assert!(PgVectorConfig::new("docs", 3000).validate().is_ok());
        assert!(PgVectorConfig::new("docs", 3).with_schema("Bad").validate().is_err());
        let same = PgColumns { content: "id".into(), ..PgColumns::default() };
        assert!(PgVectorConfig::new("docs", 3).with_columns(same).validate().is_err());
        let bad_hnsw = PgIndex::Hnsw { m: 16, ef_construction: 8 };
        assert!(PgVectorConfig::new("docs", 3).with_index(bad_hnsw).validate().is_err());
        assert!(PgVectorConfig::new("docs", 3).with_index(PgIndex::ivfflat(0)).validate().is_err());
    }

    #[test]
    fn builds_statements_from_quoted_names() {
        let config = PgVectorConfig::new("docs", 3)
            .with_schema("rag")
            .with_distance(PgDistance::InnerProduct)
            .with_index(PgIndex::hnsw());
        let s = Statements::new(&config);
        assert!(s.setup.contains("CREATE TABLE IF NOT EXISTS \"rag\".\"docs\""));
        assert!(s.setup.contains("\"embedding\" vector(3) NOT NULL"));
        assert!(s.setup.contains(
            "CREATE INDEX IF NOT EXISTS \"docs_vec_idx\" ON \"rag\".\"docs\" USING hnsw (\"embedding\" vector_ip_ops) WITH (m = 16, ef_construction = 64);"
        ));
        assert!(s.setup.contains("USING gin (\"metadata\" jsonb_path_ops)"));
        assert!(s.upsert.contains("ON CONFLICT (\"id\") DO UPDATE"));
        assert_eq!(s.delete, "DELETE FROM \"rag\".\"docs\" WHERE \"id\" = ANY($1::text[])");
        assert_eq!(s.order, " ORDER BY \"embedding\" <#> $1::text::vector LIMIT $2");

        let ivf = Statements::new(&PgVectorConfig::new("t", 2).with_index(PgIndex::ivfflat(100)));
        assert!(
            ivf.setup
                .contains("USING ivfflat (\"embedding\" vector_cosine_ops) WITH (lists = 100)")
        );
        assert!(!Statements::new(&PgVectorConfig::new("t", 2)).setup.contains("vec_idx"));
    }

    #[test]
    fn search_sql_keeps_values_out_of_the_text() {
        let config = PgVectorConfig::new("docs", 2).with_distance(PgDistance::L2);
        let s = Arc::new(Statements::new(&config));
        let mut sql = s.select.clone();
        let mut params: Vec<Param> = vec![Box::new(String::new()), Box::new(1i64)];
        PgFilter::new()
            .eq("lang", "x' OR 1=1 --")
            .compile(&s.quoted_metadata, &mut sql, &mut params)
            .unwrap();
        sql.push_str(&s.order);
        assert_eq!(
            sql,
            "SELECT \"id\", \"content\", \"metadata\", \"embedding\" <-> $1::text::vector FROM \"docs\" \
             WHERE TRUE AND \"metadata\" @> $3::jsonb ORDER BY \"embedding\" <-> $1::text::vector LIMIT $2"
        );
        assert_eq!(params.len(), 3);
    }

    #[test]
    fn vector_text_round_trips() {
        let vector = vec![1.0, -0.5, 0.1, 3.4028235e38, 1e-7];
        let text = vector_literal(&vector);
        assert_eq!(&text[..10], "[1,-0.5,0.");
        assert_eq!(parse_vector(&text).unwrap(), vector);
        assert_eq!(parse_vector("[]").unwrap(), Vec::<f32>::new());
        assert!(parse_vector("1,2").is_err());
        assert!(parse_vector("[1,x]").is_err());
    }

    #[test]
    fn scores_are_higher_for_closer() {
        assert_eq!(PgDistance::Cosine.score(0.25), 0.75);
        assert_eq!(PgDistance::InnerProduct.score(-3.0), 3.0);
        assert!(PgDistance::L2.score(0.1) > PgDistance::L2.score(2.0));
    }

    #[test]
    fn refuses_nul() {
        assert!(prepare(&[Document::new("a\0")]).is_err());
        assert!(prepare(&[Document::new("a").with_id("")]).is_err());
        assert!(prepare(&[Document::new("a").with_metadata("k", json!({"x": "\u{0}"}))]).is_err());
        assert!(prepare(&[Document::new("a").with_metadata("k\0", 1)]).is_err());
        assert_eq!(prepare(&[Document::new("a").with_id("x")]).unwrap(), ["x"]);
    }
}
