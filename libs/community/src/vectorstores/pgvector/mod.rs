//! PostgreSQL with the `pgvector` extension.
//!
//! Two stores live here, as in `langchain-postgres`:
//!
//! - [`PGVector`], the package's original store
//!   (`langchain_postgres.vectorstores.PGVector`): every collection shares
//!   the `langchain_pg_collection` and `langchain_pg_embedding` tables,
//!   metadata is `JSONB` and filters are the package's dictionary filters.
//! - [`v2::PGVectorStore`], `langchain_postgres.v2`: one table per store
//!   with typed metadata columns, indexes and hybrid search.
//!
//! ```no_run
//! # async fn demo() -> langchain_core::Result<()> {
//! use std::sync::Arc;
//! use langchain_community::vectorstores::pgvector::{
//!     ConnectOptions, PGVector, PGVectorOptions, connect_pool,
//! };
//! use langchain_core::{Document, VectorStore};
//! use langchain_core::testing::HashEmbeddings;
//! use serde_json::json;
//!
//! let url = std::env::var("DATABASE_URL").unwrap_or_default();
//! let pool = connect_pool(&url, &ConnectOptions::default()).await?;
//! let store = PGVector::new(pool, Arc::new(HashEmbeddings::new(8)), PGVectorOptions::default())?;
//! store.add_documents(vec![Document::new("hello").with_metadata("lang", "en")]).await?;
//! let hits = store
//!     .similarity_search_with_score("hello", 4, Some(&json!({"lang": "en"})))
//!     .await?;
//! # Ok(())
//! # }
//! ```

mod filter;
mod translator;
pub mod v2;

use std::collections::HashSet;
use std::sync::Arc;

pub use crate::postgres::{ConnectOptions, Pool, connect_pool};
use async_trait::async_trait;
pub use filter::PgFilter;

use langchain_core::vectorstores::{Filter, ScoredDocument, maximal_marginal_relevance};
use langchain_core::{Document, Embeddings, Error, Result, VectorStore};
use serde_json::{Map, Value};
use tokio::sync::OnceCell;
use tokio_postgres::types::ToSql;
pub use translator::PGVectorTranslator;

use super::common::fresh_id;
use crate::postgres::{database, pool_error};
use filter::Param;

/// `_LANGCHAIN_DEFAULT_COLLECTION_NAME`.
pub const DEFAULT_COLLECTION_NAME: &str = "langchain";
/// The advisory lock taken while creating the extension.
const EXTENSION_LOCK: i64 = 1_573_678_846_307_946_496;

/// `DistanceStrategy` of `PGVector`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum DistanceStrategy {
    /// `EUCLIDEAN` (`"l2"`): `embedding <-> query`.
    Euclidean,
    /// `COSINE` (`"cosine"`, the default): `embedding <=> query`.
    #[default]
    Cosine,
    /// `MAX_INNER_PRODUCT` (`"inner"`): `embedding <#> query`, the negative
    /// inner product.
    MaxInnerProduct,
}

impl DistanceStrategy {
    /// The enum value, `l2`, `cosine` or `inner`.
    pub fn value(self) -> &'static str {
        match self {
            Self::Euclidean => "l2",
            Self::Cosine => "cosine",
            Self::MaxInnerProduct => "inner",
        }
    }

    fn operator(self) -> &'static str {
        match self {
            Self::Euclidean => "<->",
            Self::Cosine => "<=>",
            Self::MaxInnerProduct => "<#>",
        }
    }
}

/// A relevance function replacing the distance strategy's,
/// `relevance_score_fn`.
pub type RelevanceScoreFn = Arc<dyn Fn(f32) -> f32 + Send + Sync>;

/// The keyword arguments of `PGVector(...)`.
#[derive(Clone)]
pub struct PGVectorOptions {
    /// `embedding_length`: the dimension of the `vector` column; `None`
    /// creates an unsized `VECTOR` column (which cannot be indexed).
    pub embedding_length: Option<usize>,
    /// `collection_name` (`langchain`).
    pub collection_name: String,
    /// `collection_metadata`, stored when the collection is created.
    pub collection_metadata: Option<Value>,
    /// `distance_strategy` (cosine).
    pub distance_strategy: DistanceStrategy,
    /// `pre_delete_collection`: delete the collection (and its rows) when
    /// the store initializes.
    pub pre_delete_collection: bool,
    /// `relevance_score_fn`.
    pub relevance_score_fn: Option<RelevanceScoreFn>,
    /// `use_jsonb` (true); false fails, as in Python.
    pub use_jsonb: bool,
    /// `create_extension` (true): create the `vector` extension.
    pub create_extension: bool,
}

impl Default for PGVectorOptions {
    fn default() -> Self {
        Self {
            embedding_length: None,
            collection_name: DEFAULT_COLLECTION_NAME.into(),
            collection_metadata: None,
            distance_strategy: DistanceStrategy::default(),
            pre_delete_collection: false,
            relevance_score_fn: None,
            use_jsonb: true,
            create_extension: true,
        }
    }
}

impl std::fmt::Debug for PGVectorOptions {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PGVectorOptions")
            .field("embedding_length", &self.embedding_length)
            .field("collection_name", &self.collection_name)
            .field("distance_strategy", &self.distance_strategy)
            .field("pre_delete_collection", &self.pre_delete_collection)
            .finish_non_exhaustive()
    }
}

/// `CREATE TABLE` statements of SQLAlchemy's `create_all` for the
/// `CollectionStore` and `EmbeddingStore` models.
fn create_tables_sql(embedding_length: Option<usize>) -> String {
    let vector = match embedding_length {
        Some(n) => format!("VECTOR({n})"),
        None => "VECTOR".into(),
    };
    format!(
        "CREATE TABLE IF NOT EXISTS langchain_pg_collection (\n\tuuid UUID NOT NULL, \n\t\
         name VARCHAR NOT NULL, \n\tcmetadata JSON, \n\tPRIMARY KEY (uuid), \n\tUNIQUE (name)\n);\n\
         CREATE TABLE IF NOT EXISTS langchain_pg_embedding (\n\tid VARCHAR NOT NULL, \n\t\
         collection_id UUID, \n\tembedding {vector}, \n\tdocument VARCHAR, \n\tcmetadata JSONB, \n\t\
         PRIMARY KEY (id), \n\tFOREIGN KEY(collection_id) REFERENCES langchain_pg_collection \
         (uuid) ON DELETE CASCADE\n);\n\
         CREATE INDEX IF NOT EXISTS ix_cmetadata_gin ON langchain_pg_embedding USING gin \
         (cmetadata jsonb_path_ops);"
    )
}

/// The search of `__query_collection`, with the query vector as `$1`, the
/// collection as `$2` and the limit as `$3`; filter clauses go between
/// [`SEARCH_HEAD`] and [`search_tail`].
const SEARCH_HEAD: &str = "SELECT langchain_pg_embedding.id, langchain_pg_embedding.document, \
     langchain_pg_embedding.cmetadata, langchain_pg_embedding.embedding::text";

fn search_sql(
    strategy: DistanceStrategy,
    filter: Option<&PgFilter>,
) -> Result<(String, Vec<Param>)> {
    let mut sql = format!(
        "{SEARCH_HEAD}, (langchain_pg_embedding.embedding {} $1::text::vector)::float8 AS distance \
         \nFROM langchain_pg_embedding JOIN langchain_pg_collection ON \
         langchain_pg_embedding.collection_id = langchain_pg_collection.uuid \
         \nWHERE langchain_pg_embedding.collection_id = $2::text::uuid",
        strategy.operator()
    );
    let mut params: Vec<Param> =
        vec![Box::new(String::new()), Box::new(String::new()), Box::new(0i64)];
    if let Some(filter) = filter {
        filter.compile("langchain_pg_embedding.cmetadata", &mut sql, &mut params)?;
    }
    sql.push_str(" ORDER BY distance ASC \n LIMIT $3");
    Ok((sql, params))
}

/// `langchain_postgres.vectorstores.PGVector`, on the async engine: the
/// first operation creates the `vector` extension, the tables and the
/// collection, as `__apost_init__` does.
///
/// Scores are the distance PostgreSQL computes (lower is closer):
/// cosine distance, Euclidean distance or the negative inner product.
/// [`VectorStore::relevance_score`] is `_select_relevance_score_fn`.
///
/// Searches through [`VectorStore`] apply the filter set with
/// [`with_filter`](Self::with_filter) (Python's `filter=` keyword) in SQL,
/// then the closure filter of the trait on the returned rows.
#[derive(Clone)]
pub struct PGVector {
    pool: Pool,
    embeddings: Arc<dyn Embeddings>,
    options: PGVectorOptions,
    filter: Option<PgFilter>,
    init: Arc<OnceCell<()>>,
}

impl std::fmt::Debug for PGVector {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PGVector").field("options", &self.options).finish_non_exhaustive()
    }
}

impl PGVector {
    /// `PGVector(embeddings, connection=engine, ...)` on a pool.
    /// `use_jsonb=False` fails as in Python.
    pub fn new(
        pool: Pool,
        embeddings: Arc<dyn Embeddings>,
        options: PGVectorOptions,
    ) -> Result<Self> {
        if !options.use_jsonb {
            return Err(Error::Config("use_jsonb=False is no longer supported.".into()));
        }
        Ok(Self { pool, embeddings, options, filter: None, init: Arc::new(OnceCell::new()) })
    }

    /// `PGVector(embeddings, connection="postgresql+psycopg://...")`: opens
    /// a pool with [`connect_pool`]. SQLAlchemy's `+psycopg` driver suffix
    /// is accepted and dropped.
    pub async fn connect(
        connection: &str,
        connect_options: &ConnectOptions,
        embeddings: Arc<dyn Embeddings>,
        options: PGVectorOptions,
    ) -> Result<Self> {
        let url = match connection.strip_prefix("postgresql+psycopg") {
            Some(rest) => format!("postgresql{rest}"),
            None => connection.to_owned(),
        };
        Self::new(connect_pool(&url, connect_options).await?, embeddings, options)
    }

    /// `get_connection_string`: the `PGVECTOR_CONNECTION_STRING`
    /// environment variable when `connection` is `None`.
    pub fn get_connection_string(connection: Option<&str>) -> Result<String> {
        connection
            .map(str::to_owned)
            .or_else(|| std::env::var("PGVECTOR_CONNECTION_STRING").ok())
            .filter(|c| !c.is_empty())
            .ok_or_else(|| {
                Error::Config(
                    "Postgres connection string is requiredEither pass it as a parameteror set \
                     the PGVECTOR_CONNECTION_STRING environment variable."
                        .into(),
                )
            })
    }

    /// `connection_string_from_db_params`; only the `psycopg` driver.
    pub fn connection_string_from_db_params(
        driver: &str,
        host: &str,
        port: u16,
        database: &str,
        user: &str,
        password: &str,
    ) -> Result<String> {
        if driver != "psycopg" {
            return Err(Error::Config("Only psycopg3 driver is supported".into()));
        }
        Ok(format!("postgresql+{driver}://{user}:{password}@{host}:{port}/{database}"))
    }

    /// Adds this filter dict to every search through [`VectorStore`].
    #[must_use]
    pub fn with_filter(mut self, filter: PgFilter) -> Self {
        self.filter = (!filter.is_empty()).then_some(filter);
        self
    }

    /// The options.
    pub fn options(&self) -> &PGVectorOptions {
        &self.options
    }

    /// The connection pool.
    pub fn pool(&self) -> &Pool {
        &self.pool
    }

    /// `__apost_init__`, once: the extension (with `create_extension`),
    /// the tables and the collection.
    async fn post_init(&self) -> Result<()> {
        self.init
            .get_or_try_init(|| async {
                if self.options.create_extension {
                    self.create_vector_extension().await?;
                }
                self.create_tables_if_not_exists().await?;
                self.create_collection().await
            })
            .await
            .map(|_| ())
    }

    /// `acreate_vector_extension`, under an advisory lock.
    pub async fn create_vector_extension(&self) -> Result<()> {
        let mut client = self.pool.get().await.map_err(pool_error)?;
        let transaction = client.transaction().await.map_err(database)?;
        transaction
            .batch_execute(&format!(
                "SELECT pg_advisory_xact_lock({EXTENSION_LOCK});CREATE EXTENSION IF NOT EXISTS vector;"
            ))
            .await
            .map_err(|e| {
                Error::Config(format!("Failed to create vector extension: {}", database(e)))
            })?;
        transaction.commit().await.map_err(database)
    }

    /// `acreate_tables_if_not_exists`.
    pub async fn create_tables_if_not_exists(&self) -> Result<()> {
        let client = self.pool.get().await.map_err(pool_error)?;
        client
            .batch_execute(&create_tables_sql(self.options.embedding_length))
            .await
            .map_err(database)
    }

    /// `adrop_tables`: both tables, for every collection.
    pub async fn drop_tables(&self) -> Result<()> {
        self.post_init().await?;
        let client = self.pool.get().await.map_err(pool_error)?;
        client
            .batch_execute(
                "DROP TABLE IF EXISTS langchain_pg_embedding;\n\
                 DROP TABLE IF EXISTS langchain_pg_collection;",
            )
            .await
            .map_err(database)
    }

    /// `acreate_collection`: deletes it first with `pre_delete_collection`,
    /// then gets or creates it.
    pub async fn create_collection(&self) -> Result<()> {
        if self.options.pre_delete_collection {
            self.delete_collection_now().await?;
        }
        if self.collection_uuid().await?.is_some() {
            return Ok(());
        }
        let metadata = self
            .options
            .collection_metadata
            .as_ref()
            .map(langchain_core::messages::python_json_dumps);
        let client = self.pool.get().await.map_err(pool_error)?;
        client
            .execute(
                "INSERT INTO langchain_pg_collection (uuid, name, cmetadata) \
                 VALUES ($1::text::uuid, $2, $3::text::json)",
                &[&fresh_id(), &self.options.collection_name, &metadata],
            )
            .await
            .map_err(database)?;
        Ok(())
    }

    /// The collection's uuid, `aget_collection`.
    async fn collection_uuid(&self) -> Result<Option<String>> {
        let client = self.pool.get().await.map_err(pool_error)?;
        let row = client
            .query_opt(
                "SELECT uuid::text FROM langchain_pg_collection WHERE name = $1 LIMIT 1",
                &[&self.options.collection_name],
            )
            .await
            .map_err(database)?;
        row.map(|r| r.try_get(0).map_err(database)).transpose()
    }

    async fn delete_collection_now(&self) -> Result<()> {
        let client = self.pool.get().await.map_err(pool_error)?;
        let deleted = client
            .execute(
                "DELETE FROM langchain_pg_collection WHERE name = $1",
                &[&self.options.collection_name],
            )
            .await
            .map_err(database)?;
        if deleted == 0 {
            tracing::warn!("Collection not found");
        }
        Ok(())
    }

    /// `adelete_collection`: the collection and, through the foreign key's
    /// `ON DELETE CASCADE`, its rows.
    pub async fn delete_collection(&self) -> Result<()> {
        self.post_init().await?;
        self.delete_collection_now().await
    }

    /// `adelete(ids, collection_only)`: rows with these ids, in any
    /// collection unless `collection_only`. `None` deletes nothing.
    pub async fn delete_ids(&self, ids: Option<&[String]>, collection_only: bool) -> Result<()> {
        self.post_init().await?;
        let Some(ids) = ids else { return Ok(()) };
        let ids: Vec<&str> = ids.iter().map(String::as_str).collect();
        let client = self.pool.get().await.map_err(pool_error)?;
        if collection_only {
            let Some(uuid) = self.collection_uuid().await? else {
                tracing::warn!("Collection not found");
                return Ok(());
            };
            client
                .execute(
                    "DELETE FROM langchain_pg_embedding WHERE \
                     langchain_pg_embedding.collection_id = $1::text::uuid AND \
                     langchain_pg_embedding.id = ANY($2::text[])",
                    &[&uuid, &ids],
                )
                .await
                .map_err(database)?;
        } else {
            client
                .execute("DELETE FROM langchain_pg_embedding WHERE id = ANY($1::text[])", &[&ids])
                .await
                .map_err(database)?;
        }
        Ok(())
    }

    async fn required_collection(&self) -> Result<String> {
        self.collection_uuid()
            .await?
            .ok_or_else(|| Error::InvalidInput("Collection not found".into()))
    }

    /// `aadd_embeddings`: one upsert of every row (`ON CONFLICT (id)`
    /// updates the embedding, document and metadata; an id stored in
    /// another collection stays there). Missing ids get a random UUID;
    /// rows stop at the shortest list, as Python's `zip`.
    pub async fn add_embeddings(
        &self,
        texts: Vec<String>,
        embeddings: Vec<Vec<f32>>,
        metadatas: Option<Vec<Map<String, Value>>>,
        ids: Option<Vec<Option<String>>>,
    ) -> Result<Vec<String>> {
        self.post_init().await?;
        let ids: Vec<String> = match ids {
            None => texts.iter().map(|_| fresh_id()).collect(),
            Some(ids) => ids.into_iter().map(|id| id.unwrap_or_else(fresh_id)).collect(),
        };
        let metadatas = metadatas
            .filter(|m| !m.is_empty())
            .unwrap_or_else(|| texts.iter().map(|_| Map::new()).collect());
        let uuid = self.required_collection().await?;
        let n = texts.len().min(metadatas.len()).min(embeddings.len()).min(ids.len());
        if n == 0 {
            return Ok(ids);
        }
        for metadata in &metadatas[..n] {
            metadata.values().try_for_each(check_json)?;
        }
        let row_ids: Vec<&str> = ids[..n].iter().map(String::as_str).collect();
        let vectors: Vec<String> = embeddings[..n].iter().map(|v| vector_literal(v)).collect();
        let metadata: Vec<Value> =
            metadatas[..n].iter().map(|m| Value::Object(m.clone())).collect();
        let client = self.pool.get().await.map_err(pool_error)?;
        client
            .execute(
                "INSERT INTO langchain_pg_embedding (id, collection_id, embedding, document, cmetadata) \
                 SELECT i, $1::text::uuid, e::vector, d, m \
                 FROM unnest($2::text[], $3::text[], $4::text[], $5::jsonb[]) AS u(i, e, d, m) \
                 ON CONFLICT (id) DO UPDATE SET embedding = excluded.embedding, \
                 document = excluded.document, cmetadata = excluded.cmetadata",
                &[&uuid, &row_ids, &vectors, &&texts[..n], &metadata],
            )
            .await
            .map_err(database)?;
        Ok(ids)
    }

    /// `aadd_texts`.
    pub async fn add_texts_with_ids(
        &self,
        texts: Vec<String>,
        metadatas: Option<Vec<Map<String, Value>>>,
        ids: Option<Vec<Option<String>>>,
    ) -> Result<Vec<String>> {
        let embeddings = self.embeddings.embed_documents(&texts).await?;
        self.add_embeddings(texts, embeddings, metadatas, ids.filter(|i| !i.is_empty())).await
    }

    /// `__aquery_collection` with the rows' stored vectors.
    async fn query_collection(
        &self,
        embedding: &[f32],
        k: usize,
        filter: Option<&PgFilter>,
    ) -> Result<Vec<(Document, f64, String)>> {
        self.post_init().await?;
        let uuid = self.required_collection().await?;
        let (sql, mut params) = search_sql(self.options.distance_strategy, filter)?;
        params[0] = Box::new(vector_literal(embedding));
        params[1] = Box::new(uuid);
        params[2] = Box::new(i64::try_from(k).unwrap_or(i64::MAX));
        let refs: Vec<&(dyn ToSql + Sync)> =
            params.iter().map(|p| p.as_ref() as &(dyn ToSql + Sync)).collect();
        let client = self.pool.get().await.map_err(pool_error)?;
        let rows = client.query(&sql, &refs).await.map_err(database)?;
        rows.iter()
            .map(|row| {
                let (document, vector) = row_document(row)?;
                let distance: f64 = row.try_get(4).map_err(database)?;
                Ok((document, distance, vector))
            })
            .collect()
    }

    fn dict_filter(filter: Option<&Value>) -> Option<PgFilter> {
        // Python's `if filter:` skips an empty dict.
        filter
            .filter(|f| !matches!(f, Value::Null) && !matches!(f, Value::Object(m) if m.is_empty()))
            .map(|f| PgFilter::new().dict(f.clone()))
    }

    /// `asimilarity_search_with_score_by_vector`: documents and their
    /// distance, closest first.
    pub async fn similarity_search_with_score_by_vector(
        &self,
        embedding: &[f32],
        k: usize,
        filter: Option<&Value>,
    ) -> Result<Vec<(Document, f64)>> {
        let filter = Self::dict_filter(filter);
        Ok(self
            .query_collection(embedding, k, filter.as_ref())
            .await?
            .into_iter()
            .map(|(d, s, _)| (d, s))
            .collect())
    }

    /// `asimilarity_search_with_score`.
    pub async fn similarity_search_with_score(
        &self,
        query: &str,
        k: usize,
        filter: Option<&Value>,
    ) -> Result<Vec<(Document, f64)>> {
        let embedding = self.embeddings.embed_query(query).await?;
        self.similarity_search_with_score_by_vector(&embedding, k, filter).await
    }

    /// `amax_marginal_relevance_search_with_score_by_vector`: fetches
    /// `fetch_k` rows and keeps the MMR picks in their rank order.
    pub async fn max_marginal_relevance_search_with_score_by_vector(
        &self,
        embedding: &[f32],
        k: usize,
        fetch_k: usize,
        lambda_mult: f32,
        filter: Option<&Value>,
    ) -> Result<Vec<(Document, f64)>> {
        let filter = Self::dict_filter(filter);
        self.mmr(embedding, k, fetch_k, lambda_mult, filter.as_ref()).await
    }

    async fn mmr(
        &self,
        embedding: &[f32],
        k: usize,
        fetch_k: usize,
        lambda_mult: f32,
        filter: Option<&PgFilter>,
    ) -> Result<Vec<(Document, f64)>> {
        let results = self.query_collection(embedding, fetch_k, filter).await?;
        let vectors = results.iter().map(|r| parse_vector(&r.2)).collect::<Result<Vec<_>>>()?;
        let selected: HashSet<usize> =
            maximal_marginal_relevance(embedding, &vectors, k, lambda_mult).into_iter().collect();
        Ok(results
            .into_iter()
            .enumerate()
            .filter(|(i, _)| selected.contains(i))
            .map(|(_, (d, s, _))| (d, s))
            .collect())
    }

    /// `amax_marginal_relevance_search_with_score`.
    pub async fn max_marginal_relevance_search_with_score(
        &self,
        query: &str,
        k: usize,
        fetch_k: usize,
        lambda_mult: f32,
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

    /// `afrom_texts`: a store whose collection gets these texts.
    pub async fn from_texts(
        texts: Vec<String>,
        embedding: Arc<dyn Embeddings>,
        pool: Pool,
        metadatas: Option<Vec<Map<String, Value>>>,
        ids: Option<Vec<Option<String>>>,
        options: PGVectorOptions,
    ) -> Result<Self> {
        let embeddings = embedding.embed_documents(&texts).await?;
        Self::from_embeddings(
            texts.into_iter().zip(embeddings).collect(),
            embedding,
            pool,
            metadatas,
            ids,
            options,
        )
        .await
    }

    /// `afrom_embeddings`: texts with vectors computed elsewhere.
    pub async fn from_embeddings(
        text_embeddings: Vec<(String, Vec<f32>)>,
        embedding: Arc<dyn Embeddings>,
        pool: Pool,
        metadatas: Option<Vec<Map<String, Value>>>,
        ids: Option<Vec<Option<String>>>,
        options: PGVectorOptions,
    ) -> Result<Self> {
        let store = Self::new(pool, embedding, options)?;
        let (texts, embeddings) = text_embeddings.into_iter().unzip();
        store.add_embeddings(texts, embeddings, metadatas, ids).await?;
        Ok(store)
    }
}

/// The document and stored vector of a search row.
fn row_document(row: &tokio_postgres::Row) -> Result<(Document, String)> {
    let id: String = row.try_get(0).map_err(database)?;
    let page_content: Option<String> = row.try_get(1).map_err(database)?;
    let metadata: Option<Value> = row.try_get(2).map_err(database)?;
    let vector: Option<String> = row.try_get(3).map_err(database)?;
    let metadata = match metadata {
        Some(Value::Object(map)) => map,
        _ => Map::new(),
    };
    Ok((
        Document { id: Some(id), page_content: page_content.unwrap_or_default(), metadata },
        vector.unwrap_or_default(),
    ))
}

/// The documents of a search with the trait's closure filter applied.
fn scored(rows: Vec<(Document, f64)>, filter: Option<&Filter>) -> Vec<ScoredDocument> {
    #[allow(clippy::cast_possible_truncation)]
    rows.into_iter()
        .filter(|(d, _)| filter.is_none_or(|keep| keep(d)))
        .map(|(document, score)| ScoredDocument { document, score: score as f32 })
        .collect()
}

#[async_trait]
impl VectorStore for PGVector {
    async fn add_documents(&self, documents: Vec<Document>) -> Result<Vec<String>> {
        // `VectorStore.aadd_documents`: ids from the documents, none when
        // no document has one.
        let ids: Vec<Option<String>> = documents.iter().map(|d| d.id.clone()).collect();
        let ids = ids.iter().any(Option::is_some).then_some(ids);
        let (texts, metadatas) =
            documents.into_iter().map(|d| (d.page_content, d.metadata)).unzip();
        self.add_texts_with_ids(texts, Some(metadatas), ids).await
    }

    async fn delete(&self, ids: &[String]) -> Result<()> {
        self.delete_ids(Some(ids), false).await
    }

    /// `aget_by_ids`: rows of this collection with these ids.
    async fn get_by_ids(&self, ids: &[String]) -> Result<Vec<Document>> {
        self.post_init().await?;
        let uuid = self.required_collection().await?;
        let ids: Vec<&str> = ids.iter().map(String::as_str).collect();
        let client = self.pool.get().await.map_err(pool_error)?;
        let rows = client
            .query(
                "SELECT langchain_pg_embedding.id, langchain_pg_embedding.document, \
                 langchain_pg_embedding.cmetadata, NULL::text FROM langchain_pg_embedding \
                 WHERE langchain_pg_embedding.id = ANY($1::text[]) AND \
                 langchain_pg_embedding.collection_id = $2::text::uuid",
                &[&ids, &uuid],
            )
            .await
            .map_err(database)?;
        rows.iter().map(|row| row_document(row).map(|(d, _)| d)).collect()
    }

    async fn similarity_search(
        &self,
        query: &str,
        k: usize,
        filter: Option<&Filter>,
    ) -> Result<Vec<ScoredDocument>> {
        let embedding = self.embeddings.embed_query(query).await?;
        self.similarity_search_by_vector(&embedding, k, filter).await
    }

    async fn similarity_search_by_vector(
        &self,
        embedding: &[f32],
        k: usize,
        filter: Option<&Filter>,
    ) -> Result<Vec<ScoredDocument>> {
        let rows = self.query_collection(embedding, k, self.filter.as_ref()).await?;
        Ok(scored(rows.into_iter().map(|(d, s, _)| (d, s)).collect(), filter))
    }

    /// `filter` is langchain-postgres's filter dict, used instead of the
    /// store's own.
    async fn similarity_search_with_native_filter(
        &self,
        query: &str,
        k: usize,
        filter: &Value,
    ) -> Result<Vec<ScoredDocument>> {
        Ok(scored(self.similarity_search_with_score(query, k, Some(filter)).await?, None))
    }

    async fn max_marginal_relevance_search(
        &self,
        query: &str,
        k: usize,
        fetch_k: usize,
        lambda: f32,
        filter: Option<&Filter>,
    ) -> Result<Vec<ScoredDocument>> {
        let embedding = self.embeddings.embed_query(query).await?;
        let rows = self.mmr(&embedding, k, fetch_k, lambda, self.filter.as_ref()).await?;
        Ok(scored(rows, filter))
    }

    /// `_select_relevance_score_fn`: `relevance_score_fn` when given, else
    /// `1 - d` (cosine), `1 - d / sqrt(2)` (Euclidean) or LangChain's
    /// `_max_inner_product_relevance_score_fn`.
    fn relevance_score(&self, score: f32) -> f32 {
        if let Some(f) = &self.options.relevance_score_fn {
            return f(score);
        }
        match self.options.distance_strategy {
            DistanceStrategy::Cosine => 1.0 - score,
            DistanceStrategy::Euclidean => 1.0 - score / std::f32::consts::SQRT_2,
            DistanceStrategy::MaxInnerProduct => {
                if score > 0.0 {
                    1.0 - score
                } else {
                    -score
                }
            }
        }
    }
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
    v2::parse_vector(text)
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

    use super::*;

    #[test]
    fn creates_the_sqlalchemy_tables() {
        let sql = create_tables_sql(Some(3));
        assert!(sql.contains("embedding VECTOR(3), \n\tdocument VARCHAR, \n\tcmetadata JSONB"));
        assert!(sql.contains("REFERENCES langchain_pg_collection (uuid) ON DELETE CASCADE"));
        assert!(sql.contains("USING gin (cmetadata jsonb_path_ops)"));
        assert!(create_tables_sql(None).contains("embedding VECTOR, "));
    }

    #[test]
    fn searches_order_by_the_distance_strategy() {
        let (sql, params) = search_sql(DistanceStrategy::MaxInnerProduct, None).unwrap();
        assert!(sql.contains(
            "(langchain_pg_embedding.embedding <#> $1::text::vector)::float8 AS distance"
        ));
        assert!(sql.ends_with("ORDER BY distance ASC \n LIMIT $3"));
        assert_eq!(params.len(), 3);
        let filter = PgFilter::new().dict(serde_json::json!({"lang": "en"}));
        let (sql, params) = search_sql(DistanceStrategy::Cosine, Some(&filter)).unwrap();
        assert!(sql.contains(
            "= $2::text::uuid AND jsonb_path_match(langchain_pg_embedding.cmetadata, \
             $4::text::jsonpath, $5::jsonb)"
        ));
        assert_eq!(params.len(), 5);
    }

    #[test]
    fn options_follow_python() {
        assert_eq!(DistanceStrategy::default().value(), "cosine");
        assert_eq!(
            PGVector::connection_string_from_db_params("psycopg", "h", 5432, "d", "u", "p")
                .unwrap(),
            "postgresql+psycopg://u:p@h:5432/d"
        );
        assert!(
            PGVector::connection_string_from_db_params("asyncpg", "h", 1, "d", "u", "p").is_err()
        );
        assert_eq!(vector_literal(&[1.0, 2.5, -3.0]), "[1,2.5,-3]");
    }
}
