//! Long-term memory in PostgreSQL.

use std::collections::{HashMap, HashSet};
use std::fmt;
use std::sync::Arc;
use std::sync::atomic::{AtomicU8, Ordering};

use async_trait::async_trait;
use deadpool_postgres::{Object, Pool};
use langchain_core::utils::python::non_finite_float;
use langchain_core::{Error, Result};
use langgraph_checkpoint::store::index::{
    cosine_similarity, list_namespaces_in, literal_prefix, matches_filter, rank,
};
use langgraph_checkpoint::store::{
    tokenize_path, validate_namespace_labels, validate_put, validate_search,
};
use langgraph_checkpoint::{
    Item, ListNamespacesOp, PutOptions, SearchItem, SearchQuery, Store, StoreConfig, TtlConfig,
};
use serde_json::{Map, Value};
use tokio_postgres::Row;
use tokio_postgres::types::ToSql;

use crate::connect::{ConnectOptions, connect_pool};
use crate::migrate::{apply, begin, migrate};
use crate::{check_json, database, has_nul, pool_error, sql_int};

/// Longest key, in bytes.
pub const MAX_KEY: usize = 1024;
/// Longest namespace, in bytes of its encoding: each segment's bytes plus one,
/// with bytes 0 and 1 counting twice.
pub const MAX_STORE_NAMESPACE: usize = 1024;
/// Most dimensions pgvector accepts.
const PGVECTOR_MAX_DIMS: usize = 16_000;

// Namespaces are stored as escaped, terminated segments (see `encode`) so a
// prefix search is a byte range that can neither match `["ab"]` for `["a"]`
// nor be widened by `%` or `_` in a segment. Keys use the "C" collation so
// they sort by bytes, like the other stores.
const MIGRATIONS: &[&str] = &[r#"
CREATE TABLE langgraph_store_items (
    namespace BYTEA NOT NULL CHECK (octet_length(namespace) <= 1024),
    key TEXT COLLATE "C" NOT NULL CHECK (octet_length(key) <= 1024),
    value JSONB NOT NULL,
    created_at_ms BIGINT NOT NULL,
    updated_at_ms BIGINT NOT NULL,
    ttl_ms BIGINT,
    expires_at_ms BIGINT,
    PRIMARY KEY (namespace, key)
);
CREATE INDEX langgraph_store_items_expiry ON langgraph_store_items (expires_at_ms)
    WHERE expires_at_ms IS NOT NULL;
CREATE TABLE langgraph_store_vectors (
    namespace BYTEA NOT NULL,
    key TEXT COLLATE "C" NOT NULL,
    seq INTEGER NOT NULL,
    components REAL[] NOT NULL,
    PRIMARY KEY (namespace, key, seq),
    FOREIGN KEY (namespace, key) REFERENCES langgraph_store_items (namespace, key)
        ON DELETE CASCADE
);"#];

/// Adds a pgvector copy of each vector, computed by the database so every
/// writer fills it. Vectors pgvector cannot hold are left out of it.
const PGVECTOR_MIGRATIONS: &[&str] = &["
ALTER TABLE langgraph_store_vectors ADD COLUMN embedding vector GENERATED ALWAYS AS (
    CASE WHEN cardinality(components) BETWEEN 1 AND 16000
          AND NOT ('NaN' = ANY (components) OR 'Infinity' = ANY (components)
                   OR '-Infinity' = ANY (components))
    THEN components::vector END
) STORED;"];

const COLUMNS: &str = "i.namespace, i.key, i.value, i.created_at_ms, i.updated_at_ms, i.ttl_ms";

/// Where similarity for semantic search is computed.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum VectorSearch {
    /// In the database with the pgvector extension if [`PostgresStore::setup`]
    /// finds it installed or can install it, otherwise in Rust.
    #[default]
    Auto,
    /// In Rust, over every live item under the prefix; never touches pgvector.
    Rust,
    /// In the database; [`PostgresStore::setup`] fails without pgvector.
    Require,
}

/// How similarity scores are computed. Python `PostgresIndexConfig.distance_type`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum DistanceType {
    /// Cosine similarity, `1 - (a <=> b)`; zero for a zero vector. Python
    /// `"cosine"`, the default.
    #[default]
    Cosine,
    /// Negated Euclidean distance, `-(a <-> b)`. Python `"l2"`.
    L2,
    /// Inner product, `-(a <#> b)`. Python `"inner_product"`.
    InnerProduct,
}

impl DistanceType {
    /// Score of a stored vector against the query, as pgvector computes it.
    pub fn score(self, stored: &[f32], query: &[f32]) -> f32 {
        match self {
            Self::Cosine => cosine_similarity(stored, query),
            Self::L2 => {
                -stored.iter().zip(query).map(|(a, b)| (a - b) * (a - b)).sum::<f32>().sqrt()
            }
            Self::InnerProduct => stored.iter().zip(query).map(|(a, b)| a * b).sum(),
        }
    }

    /// The pgvector distance operator.
    fn operator(self) -> &'static str {
        match self {
            Self::Cosine => "<=>",
            Self::L2 => "<->",
            Self::InnerProduct => "<#>",
        }
    }

    /// Suffix of the pgvector operator class (`vector_cosine_ops`, ...).
    fn ops(self) -> &'static str {
        match self {
            Self::Cosine => "cosine_ops",
            Self::L2 => "l2_ops",
            Self::InnerProduct => "ip_ops",
        }
    }

    /// SQL turning the distance `{d}` into a score (higher is better).
    fn score_of(self, d: &str) -> String {
        match self {
            Self::Cosine => format!("CASE WHEN ({d}) = 'NaN' THEN 0 ELSE 1 - ({d}) END"),
            Self::L2 | Self::InnerProduct => format!("-({d})"),
        }
    }

    /// SQL for the score of `v.embedding` against the vector `{q}`.
    fn sql(self, q: &str) -> String {
        self.score_of(&format!("v.embedding {} {q}", self.operator()))
    }
}

/// How vectors are stored for an approximate index. Python
/// `ANNIndexConfig.vector_type`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum VectorType {
    /// Single precision, up to 2000 dimensions in an index. Python `"vector"`.
    #[default]
    Vector,
    /// Half precision, up to 4000 dimensions in an index. Python `"halfvec"`.
    HalfVec,
}

impl VectorType {
    fn sql(self) -> &'static str {
        match self {
            Self::Vector => "vector",
            Self::HalfVec => "halfvec",
        }
    }
}

/// Which approximate nearest-neighbour index pgvector builds. Python
/// `ANNIndexConfig.kind` with `HNSWConfig` / `IVFFlatConfig`. Parameters that
/// are `None` or zero are left to pgvector, as Python leaves out values that
/// are not positive.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AnnIndexKind {
    /// HNSW. Python `HNSWConfig`.
    Hnsw {
        /// Most connections per layer (pgvector default 16). Python `m`.
        m: Option<u32>,
        /// Candidate list size while building (pgvector default 64). Python
        /// `ef_construction`.
        ef_construction: Option<u32>,
    },
    /// IVFFlat. Python `IVFFlatConfig`.
    IvfFlat {
        /// Number of lists (pgvector default 100). Python `nlist`.
        nlist: Option<u32>,
    },
    /// No index: the same search, scanning every vector. Python `"flat"`.
    Flat,
}

/// The approximate index of a [`PostgresStore`] whose
/// [`IndexConfig::dims`](langgraph_checkpoint::IndexConfig::dims) is set.
/// Python `ANNIndexConfig`; the default, as in Python, is HNSW over
/// `vector`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AnnIndexConfig {
    /// The index.
    pub kind: AnnIndexKind,
    /// How vectors are stored in it and compared.
    pub vector_type: VectorType,
}

impl Default for AnnIndexConfig {
    fn default() -> Self {
        Self {
            kind: AnnIndexKind::Hnsw { m: None, ef_construction: None },
            vector_type: VectorType::Vector,
        }
    }
}

impl AnnIndexConfig {
    /// HNSW with these parameters.
    pub fn hnsw(m: Option<u32>, ef_construction: Option<u32>) -> Self {
        Self { kind: AnnIndexKind::Hnsw { m, ef_construction }, ..Self::default() }
    }

    /// IVFFlat with this many lists.
    pub fn ivfflat(nlist: Option<u32>) -> Self {
        Self { kind: AnnIndexKind::IvfFlat { nlist }, ..Self::default() }
    }

    /// No index.
    pub fn flat() -> Self {
        Self { kind: AnnIndexKind::Flat, ..Self::default() }
    }

    /// Stores vectors as `vector_type`.
    #[must_use]
    pub fn with_vector_type(mut self, vector_type: VectorType) -> Self {
        self.vector_type = vector_type;
        self
    }

    /// `CREATE INDEX` for vectors of `dims` dimensions, as Python's vector
    /// migration builds it; `None` for [`AnnIndexKind::Flat`]. The index is
    /// on the vectors of that length only, cast to the stored type.
    fn create_sql(self, dims: usize, distance: DistanceType) -> Option<String> {
        let positive = |name: &str, value: Option<u32>| {
            value.filter(|v| *v > 0).map(|v| format!("{name} = {v}"))
        };
        let (method, params): (&str, Vec<String>) = match self.kind {
            AnnIndexKind::Hnsw { m, ef_construction } => (
                "hnsw",
                [positive("m", m), positive("ef_construction", ef_construction)]
                    .into_iter()
                    .flatten()
                    .collect(),
            ),
            AnnIndexKind::IvfFlat { nlist } => {
                ("ivfflat", positive("lists", nlist).into_iter().collect())
            }
            AnnIndexKind::Flat => return None,
        };
        let t = self.vector_type.sql();
        let ops = distance.ops();
        let with = if params.is_empty() {
            String::new()
        } else {
            format!(" WITH ({})", params.join(", "))
        };
        Some(format!(
            "CREATE INDEX IF NOT EXISTS langgraph_store_vectors_{method}_{t}_{ops}_{dims}
             ON langgraph_store_vectors USING {method} ((embedding::{t}({dims})) {t}_{ops}){with}
             WHERE vector_dims(embedding) = {dims}"
        ))
    }
}

const UNKNOWN: u8 = 0;
const WITHOUT: u8 = 1;
const WITH: u8 = 2;

/// Keeps long-term memory in PostgreSQL with the semantics of
/// [`InMemoryStore`](langgraph_checkpoint::InMemoryStore). Cloning shares the
/// pool. Call [`PostgresStore::setup`] before first use.
///
/// Python `PostgresStore` / `AsyncPostgresStore`.
///
/// Searches without query text are paginated by the database. Filter
/// conditions of equality, `$eq` and `$ne` are applied by the database;
/// nested objects, arrays and the ordering operators narrow the rows there
/// and are decided in Rust, which then cuts the page. Ranked searches score
/// items in the database with pgvector (see [`VectorSearch`]); there, vectors
/// whose length differs from the query's get no score. Without pgvector,
/// scores are computed in Rust over every item under the prefix. Scores
/// follow [`DistanceType`].
///
/// When [`IndexConfig::dims`](langgraph_checkpoint::IndexConfig::dims) is set
/// and pgvector is in use, the store behaves as Python's: `setup` builds the
/// approximate index of [`AnnIndexConfig`] (HNSW by default) over vectors of
/// that length, and a ranked search takes the nearest vectors through it,
/// keeps the best per item and ranks those, so items without vectors are not
/// returned and results are approximate. Python fetches
/// `limit * vectors_per_item * 2 + 1` vectors; this store fetches
/// `(offset + limit) * vectors_per_item * 2 + 1` so later pages are not cut
/// short. Like Python, it leaves pgvector's `hnsw.ef_search` and
/// `ivfflat.probes` at their session settings.
///
/// Keys have at most [`MAX_KEY`] bytes and no NUL, namespaces at most
/// [`MAX_STORE_NAMESPACE`] encoded bytes. Expired items are deleted by
/// [`Store::sweep`] (or a [`TtlSweeper`](langgraph_checkpoint::TtlSweeper));
/// until then they are still returned unless [`TtlConfig::omit_expired`] is
/// set, as in Python.
#[derive(Clone)]
pub struct PostgresStore {
    pool: Pool,
    config: StoreConfig,
    vectors: VectorSearch,
    distance: DistanceType,
    ann: AnnIndexConfig,
    pgvector: Arc<AtomicU8>,
}

impl fmt::Debug for PostgresStore {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("PostgresStore")
            .field("pool", &self.pool.status())
            .field("vectors", &self.vectors)
            .finish_non_exhaustive()
    }
}

impl PostgresStore {
    /// Connects with default [`ConnectOptions`].
    pub async fn connect(url: &str, config: StoreConfig) -> Result<Self> {
        Self::connect_with(url, &ConnectOptions::default(), config).await
    }

    /// Connects with these options.
    pub async fn connect_with(
        url: &str,
        options: &ConnectOptions,
        config: StoreConfig,
    ) -> Result<Self> {
        Ok(Self::from_pool(connect_pool(url, options).await?, config))
    }

    /// Uses an existing pool, possibly shared with a
    /// [`PostgresSaver`](crate::PostgresSaver).
    pub fn from_pool(pool: Pool, config: StoreConfig) -> Self {
        Self {
            pool,
            config,
            vectors: VectorSearch::Auto,
            distance: DistanceType::Cosine,
            ann: AnnIndexConfig::default(),
            pgvector: Arc::new(AtomicU8::new(0)),
        }
    }

    /// Chooses the approximate index (Python `ann_index_config`); set it
    /// before [`PostgresStore::setup`]. It is used when the store's
    /// [`IndexConfig::dims`](langgraph_checkpoint::IndexConfig::dims) is set
    /// and pgvector is in use; see [`PostgresStore`].
    #[must_use]
    pub fn with_ann_index(mut self, ann: AnnIndexConfig) -> Self {
        self.ann = ann;
        self
    }

    /// Chooses how scores are computed. Python `distance_type`.
    #[must_use]
    pub fn with_distance_type(mut self, distance: DistanceType) -> Self {
        self.distance = distance;
        self
    }

    /// Chooses where similarity is computed; set it before
    /// [`PostgresStore::setup`].
    #[must_use]
    pub fn with_vector_search(mut self, vectors: VectorSearch) -> Self {
        self.vectors = vectors;
        self.pgvector = Arc::new(AtomicU8::new(UNKNOWN));
        self
    }

    /// The pool.
    pub fn pool(&self) -> &Pool {
        &self.pool
    }

    /// Creates or upgrades the tables and, unless [`VectorSearch::Rust`],
    /// enables pgvector if it can. Idempotent.
    pub async fn setup(&self) -> Result<()> {
        let mut client = self.client().await?;
        migrate(&mut client, "store", MIGRATIONS).await?;
        let enabled = match self.vectors {
            VectorSearch::Rust => false,
            VectorSearch::Auto | VectorSearch::Require => enable_pgvector(&mut client).await?,
        };
        if !enabled && self.vectors == VectorSearch::Require {
            return Err(Error::InvalidInput(
                "the pgvector extension is not available in this database".into(),
            ));
        }
        let dims = self.config.index.as_ref().and_then(|index| index.dims);
        let create = dims.filter(|_| enabled).and_then(|d| self.ann.create_sql(d, self.distance));
        if let Some(sql) = create {
            client.batch_execute(&sql).await.map_err(database)?;
        }
        self.pgvector.store(if enabled { WITH } else { WITHOUT }, Ordering::Relaxed);
        Ok(())
    }

    /// Python's estimate of vectors per item: one per `"$"` field, else one
    /// per token of each field path.
    fn vectors_per_item(&self) -> usize {
        let fields = self.config.index.as_ref().map(|index| index.fields.as_slice()).unwrap_or(&[]);
        if fields.is_empty() {
            return 1;
        }
        fields
            .iter()
            .map(|field| if field == "$" { 1 } else { tokenize_path(field).len() })
            .sum::<usize>()
            .max(1)
    }

    /// Whether ranked searches are computed by pgvector.
    pub async fn uses_pgvector(&self) -> Result<bool> {
        if self.vectors == VectorSearch::Rust {
            return Ok(false);
        }
        match self.pgvector.load(Ordering::Relaxed) {
            WITH => return Ok(true),
            WITHOUT => return Ok(false),
            _ => {}
        }
        let client = self.client().await?;
        let found: bool = client
            .query_one(
                "SELECT EXISTS (SELECT 1 FROM pg_attribute
                 WHERE attrelid = to_regclass('langgraph_store_vectors')
                   AND attname = 'embedding' AND NOT attisdropped)",
                &[],
            )
            .await
            .map_err(database)?
            .try_get(0)
            .map_err(database)?;
        self.pgvector.store(if found { WITH } else { WITHOUT }, Ordering::Relaxed);
        Ok(found)
    }

    async fn client(&self) -> Result<Object> {
        self.pool.get().await.map_err(pool_error)
    }
}

/// Installs pgvector if possible and adds the generated column. Failures
/// leave the store working without it.
async fn enable_pgvector(client: &mut Object) -> Result<bool> {
    let mut transaction = begin(client).await?;
    let installed: bool = transaction
        .query_one("SELECT EXISTS (SELECT 1 FROM pg_extension WHERE extname = 'vector')", &[])
        .await
        .map_err(database)?
        .try_get(0)
        .map_err(database)?;
    if !installed {
        let available: bool = transaction
            .query_one(
                "SELECT EXISTS (SELECT 1 FROM pg_available_extensions WHERE name = 'vector')",
                &[],
            )
            .await
            .map_err(database)?
            .try_get(0)
            .map_err(database)?;
        if !available {
            transaction.commit().await.map_err(database)?;
            return Ok(false);
        }
    }
    // A savepoint, so missing privileges do not abort the outer transaction.
    let savepoint = transaction.savepoint("langgraph_pgvector").await.map_err(database)?;
    let enabled = async {
        savepoint.batch_execute("CREATE EXTENSION IF NOT EXISTS vector").await.map_err(database)?;
        apply(&savepoint, "store_pgvector", PGVECTOR_MIGRATIONS).await
    }
    .await;
    match enabled {
        Ok(()) => savepoint.commit().await.map_err(database)?,
        Err(_) => savepoint.rollback().await.map_err(database)?,
    }
    let enabled = enabled.is_ok();
    transaction.commit().await.map_err(database)?;
    Ok(enabled)
}

fn check_key(key: &str) -> Result<()> {
    if key.len() <= MAX_KEY && !key.contains('\0') {
        Ok(())
    } else {
        Err(Error::InvalidInput(format!("store keys must have at most {MAX_KEY} bytes and no NUL")))
    }
}

fn check_namespace(encoded: &[u8]) -> Result<()> {
    if encoded.len() <= MAX_STORE_NAMESPACE {
        Ok(())
    } else {
        Err(Error::InvalidInput(format!(
            "store namespaces must have at most {MAX_STORE_NAMESPACE} bytes"
        )))
    }
}

type Params = Vec<Param>;

/// The condition without its operator objects, which `@>` cannot express;
/// leaving them out only widens the containment test.
fn containable(condition: &Value) -> Value {
    let plain = |v: &&Value| !v.as_object().is_some_and(|m| m.keys().any(|k| k.starts_with('$')));
    match condition {
        Value::Object(map) => Value::Object(
            map.iter()
                .filter(|(_, v)| plain(v))
                .map(|(k, v)| (k.clone(), containable(v)))
                .collect(),
        ),
        Value::Array(items) => Value::Array(items.iter().filter(plain).map(containable).collect()),
        other => other.clone(),
    }
}

fn next(params: &mut Params, param: Param) -> String {
    params.push(param);
    format!("${}", params.len())
}

/// The filter with non-finite floats as Python's query holds them: a bare
/// one is `null` (`orjson.dumps`), and the operands of `$eq` and `$ne` are
/// what `json.dumps` writes, which `jsonb` refuses. PostgreSQL also refuses
/// the NUL character, in a field name and in every operand.
fn python_filter(mut filter: Map<String, Value>) -> Result<Map<String, Value>> {
    for (field, condition) in &mut filter {
        if field.contains('\0') || has_nul(condition) {
            return Err(Error::InvalidInput(
                "PostgreSQL filters cannot contain the NUL character (\\u0000)".into(),
            ));
        }
        if non_finite_float(condition).is_some() {
            *condition = Value::Null;
        } else if let Value::Object(map) = condition {
            for operator in ["$eq", "$ne"] {
                map.get(operator).map_or(Ok(()), check_json)?;
            }
        }
    }
    Ok(filter)
}

/// Adds SQL narrowing the rows to those passing the condition on top-level
/// `field`. Returns whether the SQL decides exactly; if not, Rust decides.
/// A missing field compares as JSON `null`, as in Rust.
fn push_filter(field: &str, condition: &Value, params: &mut Params, sql: &mut String) -> bool {
    let compare = |params: &mut Params, sql: &mut String, operator: &str, operand: &Value| {
        let f = next(params, Box::new(field.to_owned()));
        let v = next(params, Box::new(operand.clone()));
        sql.push_str(&format!(
            " AND COALESCE(i.value -> {f}::text, 'null'::jsonb) {operator} {v}::jsonb"
        ));
    };
    match condition {
        Value::Object(map) if map.keys().any(|k| k.starts_with('$')) => {
            let mut exact = true;
            for (operator, operand) in map {
                match operator.as_str() {
                    "$eq" => compare(params, sql, "=", operand),
                    "$ne" => compare(params, sql, "IS DISTINCT FROM", operand),
                    _ => exact = false,
                }
            }
            exact
        }
        // Containment admits every partial match, and more.
        Value::Object(_) | Value::Array(_) => {
            compare(params, sql, "@>", &containable(condition));
            false
        }
        scalar => {
            compare(params, sql, "=", scalar);
            true
        }
    }
}

/// Whether pgvector can score against this query vector.
fn pgvector_query(vector: &[f32]) -> bool {
    (1..=PGVECTOR_MAX_DIMS).contains(&vector.len()) && vector.iter().all(|x| x.is_finite())
}

type Param = Box<dyn ToSql + Sync + Send>;

#[async_trait]
impl Store for PostgresStore {
    async fn put(&self, namespace: &[String], key: &str, value: Value) -> Result<()> {
        self.put_with(namespace, key, value, PutOptions::default()).await
    }

    async fn put_with(
        &self,
        namespace: &[String],
        key: &str,
        value: Value,
        options: PutOptions,
    ) -> Result<()> {
        validate_put(self, namespace, &value, options.ttl)?;
        let encoded = encode(namespace);
        check_namespace(&encoded)?;
        check_key(key)?;
        check_json(&value)?;
        let vectors = self.config.embed_value(&value, &options.index).await?;
        let now = self.config.now();
        let ttl = self.config.ttl_ms(options.ttl);
        let expires = ttl.map(|ttl| sql_int(now.saturating_add(ttl)));
        let (now, ttl) = (sql_int(now), ttl.map(sql_int));

        let mut client = self.client().await?;
        let transaction = client.transaction().await.map_err(database)?;
        let upsert = transaction
            .prepare_cached(
                "INSERT INTO langgraph_store_items
                     (namespace, key, value, created_at_ms, updated_at_ms, ttl_ms, expires_at_ms)
                 VALUES ($1, $2, $3, $4, $4, $5, $6)
                 ON CONFLICT (namespace, key) DO UPDATE SET
                     value = excluded.value,
                     updated_at_ms = excluded.updated_at_ms,
                     ttl_ms = excluded.ttl_ms,
                     expires_at_ms = excluded.expires_at_ms",
            )
            .await
            .map_err(database)?;
        transaction
            .execute(&upsert, &[&encoded, &key, &value, &now, &ttl, &expires])
            .await
            .map_err(database)?;
        let clear = transaction
            .prepare_cached("DELETE FROM langgraph_store_vectors WHERE namespace = $1 AND key = $2")
            .await
            .map_err(database)?;
        transaction.execute(&clear, &[&encoded, &key]).await.map_err(database)?;
        if !vectors.is_empty() {
            let insert = transaction
                .prepare_cached(
                    "INSERT INTO langgraph_store_vectors (namespace, key, seq, components)
                     VALUES ($1, $2, $3, $4)",
                )
                .await
                .map_err(database)?;
            for (seq, vector) in vectors.iter().enumerate() {
                let seq = i32::try_from(seq).unwrap_or(i32::MAX);
                transaction
                    .execute(&insert, &[&encoded, &key, &seq, vector])
                    .await
                    .map_err(database)?;
            }
        }
        transaction.commit().await.map_err(database)
    }

    async fn get(&self, namespace: &[String], key: &str) -> Result<Option<Item>> {
        self.get_with(namespace, key, None).await
    }

    async fn get_with(
        &self,
        namespace: &[String],
        key: &str,
        refresh_ttl: Option<bool>,
    ) -> Result<Option<Item>> {
        validate_namespace_labels(namespace)?;
        let encoded = encode(namespace);
        if check_namespace(&encoded).is_err() || check_key(key).is_err() {
            return Ok(None);
        }
        let now = sql_int(self.config.now());
        let refresh = self.config.refresh(refresh_ttl);
        let omit = self.config.ttl.omit_expired;
        let client = self.client().await?;
        // Reads and renews in one statement.
        let statement = client
            .prepare_cached(&format!(
                "WITH hit AS (
                     SELECT {COLUMNS} FROM langgraph_store_items i
                     WHERE i.namespace = $1 AND i.key = $2
                       AND (NOT $5 OR i.expires_at_ms IS NULL OR i.expires_at_ms > $3)
                 ), renewed AS (
                     UPDATE langgraph_store_items u
                     SET expires_at_ms = $3 + LEAST(hit.ttl_ms, 9223372036854775807 - $3)
                     FROM hit
                     WHERE $4 AND hit.ttl_ms IS NOT NULL
                       AND u.namespace = hit.namespace AND u.key = hit.key
                 )
                 SELECT * FROM hit"
            ))
            .await
            .map_err(database)?;
        let row = client
            .query_opt(&statement, &[&encoded, &key, &now, &refresh, &omit])
            .await
            .map_err(database)?;
        row.map(|row| item(&row)).transpose()
    }

    async fn delete(&self, namespace: &[String], key: &str) -> Result<()> {
        validate_namespace_labels(namespace)?;
        let encoded = encode(namespace);
        if check_namespace(&encoded).is_err() || check_key(key).is_err() {
            return Ok(());
        }
        let client = self.client().await?;
        // Vectors go with the item (ON DELETE CASCADE).
        let statement = client
            .prepare_cached("DELETE FROM langgraph_store_items WHERE namespace = $1 AND key = $2")
            .await
            .map_err(database)?;
        client.execute(&statement, &[&encoded, &key]).await.map_err(database)?;
        Ok(())
    }

    async fn search(&self, prefix: &[String], limit: usize, offset: usize) -> Result<Vec<Item>> {
        let query = SearchQuery { prefix: prefix.to_vec(), limit, offset, ..Default::default() };
        Ok(self.search_with(&query).await?.into_iter().map(|found| found.item).collect())
    }

    async fn search_with(&self, query: &SearchQuery) -> Result<Vec<SearchItem>> {
        validate_search(query)?;
        let low = encode(&query.prefix);
        if query.limit == 0 || check_namespace(&low).is_err() {
            return Ok(Vec::new());
        }
        let filter = python_filter(query.filter.clone().unwrap_or_default())?;
        let vector = self.config.embed_query(query.query.as_deref()).await?;
        let refresh = self.config.refresh(query.refresh_ttl);
        let now = sql_int(self.config.now());
        let omit = self.config.ttl.omit_expired;
        let in_database = match &vector {
            Some(v) => pgvector_query(v) && self.uses_pgvector().await?,
            None => false,
        };

        let high = upper_bound(&low);
        let mut params: Params = vec![Box::new(low.clone()), Box::new(now), Box::new(omit)];
        let mut conditions = String::from(
            "i.namespace >= $1 AND (NOT $3 OR i.expires_at_ms IS NULL OR i.expires_at_ms > $2)",
        );
        if let Some(high) = &high {
            let p = next(&mut params, Box::new(high.clone()));
            conditions.push_str(&format!(" AND i.namespace < {p}"));
        }
        let mut exact = true;
        for (field, condition) in &filter {
            exact &= push_filter(field, condition, &mut params, &mut conditions);
        }
        let dims = self.config.index.as_ref().and_then(|index| index.dims);
        let mut sql = match &vector {
            // Python's query: the nearest vectors by the index, best per item.
            Some(v) if in_database && dims == Some(v.len()) => {
                let dims = v.len();
                let q = next(&mut params, Box::new(v.clone()));
                let t = self.ann.vector_type.sql();
                let distance = format!(
                    "(v.embedding::{t}({dims})) {} {q}::real[]::{t}({dims})",
                    self.distance.operator()
                );
                let wanted = query
                    .offset
                    .saturating_add(query.limit)
                    .saturating_mul(self.vectors_per_item())
                    .saturating_mul(2)
                    .saturating_add(1);
                let cap = next(&mut params, Box::new(sql_int(wanted as u64)));
                let score = self.distance.score_of("b.d");
                format!(
                    "WITH scored AS (
                         SELECT i.namespace, i.key, {distance} AS d
                         FROM langgraph_store_items i
                         JOIN langgraph_store_vectors v
                           ON v.namespace = i.namespace AND v.key = i.key
                         WHERE {conditions} AND vector_dims(v.embedding) = {dims}
                         ORDER BY {distance} LIMIT {cap}
                     ), best AS (
                         SELECT DISTINCT ON (namespace, key) namespace, key, d FROM scored
                         ORDER BY namespace, key, d
                     )
                     SELECT {COLUMNS}, {score} AS score FROM best b
                     JOIN langgraph_store_items i ON i.namespace = b.namespace AND i.key = b.key
                     ORDER BY score DESC, i.updated_at_ms DESC, i.namespace, i.key"
                )
            }
            Some(v) if in_database => {
                let q = next(&mut params, Box::new(v.clone()));
                let dims = next(&mut params, Box::new(i32::try_from(v.len()).unwrap_or(i32::MAX)));
                let score = self.distance.sql(&format!("{q}::real[]::vector"));
                format!(
                    "SELECT {COLUMNS}, (SELECT max({score}) FROM langgraph_store_vectors v
                         WHERE v.namespace = i.namespace AND v.key = i.key
                           AND vector_dims(v.embedding) = {dims}::integer) AS score
                     FROM langgraph_store_items i WHERE {conditions}
                     ORDER BY score DESC NULLS LAST, i.updated_at_ms DESC, i.namespace, i.key"
                )
            }
            _ => format!(
                "SELECT {COLUMNS} FROM langgraph_store_items i WHERE {conditions}
                 ORDER BY i.updated_at_ms DESC, i.namespace, i.key"
            ),
        };
        // The database cuts the page when its order and filter are final.
        let paginate = (vector.is_none() || in_database) && exact;
        if paginate {
            let limit = next(&mut params, Box::new(sql_int(query.limit as u64)));
            let offset = next(&mut params, Box::new(sql_int(query.offset as u64)));
            sql.push_str(&format!(" LIMIT {limit} OFFSET {offset}"));
        }

        let client = self.client().await?;
        let statement = client.prepare_cached(&sql).await.map_err(database)?;
        let refs: Vec<&(dyn ToSql + Sync)> =
            params.iter().map(|p| p.as_ref() as &(dyn ToSql + Sync)).collect();
        let rows = client.query(&statement, &refs).await.map_err(database)?;

        let stored = match (&vector, in_database) {
            (Some(_), false) => load_vectors(&client, &low, high.as_deref()).await?,
            _ => HashMap::new(),
        };
        let mut ttls = HashSet::new();
        let mut candidates = Vec::with_capacity(rows.len());
        for row in rows {
            let encoded: Vec<u8> = row.try_get(0).map_err(database)?;
            let ttl: Option<i64> = row.try_get(5).map_err(database)?;
            let found = item(&row)?;
            let score = match &vector {
                Some(_) if in_database => {
                    row.try_get::<_, Option<f64>>(6).map_err(database)?.map(|s| s as f32)
                }
                Some(v) => stored.get(&(encoded.clone(), found.key.clone())).and_then(|vectors| {
                    vectors.iter().map(|s| self.distance.score(s, v)).max_by(f32::total_cmp)
                }),
                None => None,
            };
            if matches_filter(&found.value, &filter) {
                if ttl.is_some() {
                    ttls.insert((encoded, found.key.clone()));
                }
                candidates.push((found, score));
            }
        }
        let found = if paginate {
            // Already ordered and cut by the database.
            candidates.into_iter().map(|(item, score)| SearchItem { item, score }).collect()
        } else {
            rank(candidates, vector.is_some(), query.offset, query.limit)
        };
        if refresh {
            let (namespaces, keys): (Vec<Vec<u8>>, Vec<String>) = found
                .iter()
                .map(|hit| (encode(&hit.item.namespace), hit.item.key.clone()))
                .filter(|id| ttls.contains(id))
                .unzip();
            if !keys.is_empty() {
                let statement = client
                    .prepare_cached(
                        "UPDATE langgraph_store_items i
                         SET expires_at_ms = $3::bigint
                             + LEAST(i.ttl_ms, 9223372036854775807 - $3::bigint)
                         FROM unnest($1::bytea[], $2::text[]) AS u(namespace, key)
                         WHERE i.namespace = u.namespace AND i.key = u.key
                           AND i.ttl_ms IS NOT NULL",
                    )
                    .await
                    .map_err(database)?;
                client.execute(&statement, &[&namespaces, &keys, &now]).await.map_err(database)?;
            }
        }
        Ok(found)
    }

    async fn list_namespaces(&self, op: &ListNamespacesOp) -> Result<Vec<Vec<String>>> {
        op.match_conditions.iter().try_for_each(|c| validate_namespace_labels(&c.path))?;
        let low = encode(&literal_prefix(op));
        if check_namespace(&low).is_err() {
            return Ok(Vec::new());
        }
        let high = upper_bound(&low);
        let now = sql_int(self.config.now());
        let omit = self.config.ttl.omit_expired;
        let client = self.client().await?;
        let statement = client
            .prepare_cached(
                "SELECT DISTINCT namespace FROM langgraph_store_items
                 WHERE namespace >= $1 AND ($2::bytea IS NULL OR namespace < $2::bytea)
                   AND (NOT $3 OR expires_at_ms IS NULL OR expires_at_ms > $4)
                 ORDER BY namespace",
            )
            .await
            .map_err(database)?;
        let rows = client.query(&statement, &[&low, &high, &omit, &now]).await.map_err(database)?;
        let namespaces = rows
            .iter()
            .map(|row| decode(&row.try_get::<_, Vec<u8>>(0).map_err(database)?))
            .collect::<Result<Vec<_>>>()?;
        Ok(list_namespaces_in(namespaces, op))
    }

    fn supports_ttl(&self) -> bool {
        true
    }

    fn ttl_config(&self) -> Option<TtlConfig> {
        Some(self.config.ttl)
    }

    async fn sweep(&self) -> Result<usize> {
        let now = sql_int(self.config.now());
        let client = self.client().await?;
        let statement = client
            .prepare_cached("DELETE FROM langgraph_store_items WHERE expires_at_ms <= $1")
            .await
            .map_err(database)?;
        let removed = client.execute(&statement, &[&now]).await.map_err(database)?;
        Ok(usize::try_from(removed).unwrap_or(usize::MAX))
    }
}

/// Every stored vector under a prefix, by namespace and key.
async fn load_vectors(
    client: &Object,
    low: &[u8],
    high: Option<&[u8]>,
) -> Result<HashMap<(Vec<u8>, String), Vec<Vec<f32>>>> {
    let statement = client
        .prepare_cached(
            "SELECT namespace, key, components FROM langgraph_store_vectors
             WHERE namespace >= $1 AND ($2::bytea IS NULL OR namespace < $2::bytea)
             ORDER BY namespace, key, seq",
        )
        .await
        .map_err(database)?;
    let rows = client.query(&statement, &[&low, &high]).await.map_err(database)?;
    let mut vectors: HashMap<_, Vec<_>> = HashMap::new();
    for row in rows {
        let id = (row.try_get(0).map_err(database)?, row.try_get(1).map_err(database)?);
        vectors.entry(id).or_default().push(row.try_get(2).map_err(database)?);
    }
    Ok(vectors)
}

fn item(row: &Row) -> Result<Item> {
    let namespace: Vec<u8> = row.try_get(0).map_err(database)?;
    let created: i64 = row.try_get(3).map_err(database)?;
    let updated: i64 = row.try_get(4).map_err(database)?;
    Ok(Item {
        namespace: decode(&namespace)?,
        key: row.try_get(1).map_err(database)?,
        value: row.try_get(2).map_err(database)?,
        created_at_ms: u64::try_from(created).unwrap_or(0),
        updated_at_ms: u64::try_from(updated).unwrap_or(0),
    })
}

/// Each segment's bytes with 0 and 1 escaped, then a 0 terminator. Byte order
/// of the encoding equals segment-wise order of the namespaces.
fn encode(namespace: &[String]) -> Vec<u8> {
    let mut out = Vec::new();
    for segment in namespace {
        for &byte in segment.as_bytes() {
            match byte {
                0 => out.extend([1, 1]),
                1 => out.extend([1, 2]),
                other => out.push(other),
            }
        }
        out.push(0);
    }
    out
}

fn decode(bytes: &[u8]) -> Result<Vec<String>> {
    let bad = || Error::Parse("stored namespace is not readable".into());
    let mut segments = Vec::new();
    let mut current = Vec::new();
    let mut bytes = bytes.iter();
    while let Some(&byte) = bytes.next() {
        match byte {
            0 => segments.push(String::from_utf8(std::mem::take(&mut current)).map_err(|_| bad())?),
            1 => current.push(match bytes.next() {
                Some(1) => 0,
                Some(2) => 1,
                _ => return Err(bad()),
            }),
            other => current.push(other),
        }
    }
    if current.is_empty() { Ok(segments) } else { Err(bad()) }
}

/// Smallest encoding above every namespace under `prefix`, `None` for the root.
fn upper_bound(prefix: &[u8]) -> Option<Vec<u8>> {
    let mut bound = prefix.to_vec();
    // The last byte is a terminator (0); raising it skips exactly the subtree.
    *bound.last_mut()? = 1;
    Some(bound)
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used)]

    use serde_json::json;

    use super::*;

    fn filter_of(value: Value) -> Map<String, Value> {
        value.as_object().cloned().unwrap_or_default()
    }

    #[test]
    fn encoding_round_trips_and_orders() {
        let ns = |parts: &[&str]| parts.iter().map(|p| (*p).to_owned()).collect::<Vec<_>>();
        let cases = [ns(&[]), ns(&["a"]), ns(&["a", "\u{0}"]), ns(&["a", "\u{1}x"]), ns(&["ab"])];
        for case in &cases {
            assert_eq!(&decode(&encode(case)).unwrap(), case);
        }
        for pair in cases.windows(2) {
            assert!(encode(&pair[0]) < encode(&pair[1]), "{pair:?}");
        }
        let high = upper_bound(&encode(&ns(&["a"]))).unwrap();
        assert!(encode(&ns(&["a", "zz"])) < high && encode(&ns(&["ab"])) >= high);
        assert!(decode(b"a").is_err() && decode(&[1, 3, 0]).is_err());
    }

    #[test]
    fn non_finite_filters_are_python_s() {
        let nan = json!({"$python_float": "NaN"});
        let filter = python_filter(filter_of(json!({"a": nan, "b": {"$lt": nan}}))).unwrap();
        assert_eq!(Value::Object(filter), json!({"a": null, "b": {"$lt": nan}}));
        assert!(python_filter(filter_of(json!({"a": {"$ne": nan}}))).is_err());
        for nul in [json!({"a": "\u{0}"}), json!({"a": {"$gt": "\u{0}"}}), json!({"a\u{0}": 1})] {
            assert!(python_filter(filter_of(nul)).is_err());
        }
    }

    #[test]
    fn filters_are_pushed_down_where_exact() {
        let push = |condition: Value| {
            let (mut params, mut sql) = (Params::new(), String::new());
            let exact = push_filter("f", &condition, &mut params, &mut sql);
            (exact, sql.matches(" AND ").count())
        };
        assert_eq!(push(json!("x")), (true, 1));
        assert_eq!(push(json!(1.5)), (true, 1));
        assert_eq!(push(json!({"$eq": 1, "$ne": 2})), (true, 2));
        assert_eq!(push(json!({"$gt": 1, "$ne": 2})), (false, 1));
        assert_eq!(push(json!({"a": 1})), (false, 1));
        assert_eq!(push(json!([1])), (false, 1));
        assert_eq!(
            containable(
                &json!({"a": {"$gt": 1}, "b": [{"$lt": 2}, {"c": {"d": 1, "e": {"$ne": 0}}}]})
            ),
            json!({"b": [{"c": {"d": 1}}]})
        );
        let filter = filter_of(json!({"a": 1}));
        assert!(matches_filter(&json!({"a": 1.0}), &filter));
    }

    #[test]
    fn ann_indexes_are_created_like_python() {
        let sql = |ann: AnnIndexConfig, distance| ann.create_sql(3, distance);
        let hnsw = sql(AnnIndexConfig::default(), DistanceType::Cosine).unwrap();
        assert!(hnsw.contains("USING hnsw ((embedding::vector(3)) vector_cosine_ops)"), "{hnsw}");
        assert!(!hnsw.contains("WITH") && hnsw.contains("WHERE vector_dims(embedding) = 3"));
        let tuned = sql(AnnIndexConfig::hnsw(Some(8), Some(0)), DistanceType::L2).unwrap();
        assert!(tuned.contains("vector_l2_ops) WITH (m = 8)"), "{tuned}");
        let ivf = AnnIndexConfig::ivfflat(Some(4)).with_vector_type(VectorType::HalfVec);
        let ivf = sql(ivf, DistanceType::InnerProduct).unwrap();
        assert!(
            ivf.contains("USING ivfflat ((embedding::halfvec(3)) halfvec_ip_ops) WITH (lists = 4)"),
            "{ivf}"
        );
        assert!(sql(AnnIndexConfig::flat(), DistanceType::Cosine).is_none());
    }

    #[test]
    fn distances_score_like_pgvector() {
        assert!((DistanceType::Cosine.score(&[1.0, 0.0], &[2.0, 0.0]) - 1.0).abs() < 1e-6);
        assert!((DistanceType::L2.score(&[0.0, 0.0], &[3.0, 4.0]) + 5.0).abs() < 1e-6);
        assert!((DistanceType::InnerProduct.score(&[1.0, 2.0], &[3.0, 4.0]) - 11.0).abs() < 1e-6);
        assert_eq!(DistanceType::default(), DistanceType::Cosine);
    }

    #[test]
    fn limits_and_query_vectors() {
        assert!(check_key(&"k".repeat(MAX_KEY)).is_ok());
        assert!(check_key(&"k".repeat(MAX_KEY + 1)).is_err());
        assert!(check_key("a\u{0}").is_err());
        assert!(check_namespace(&encode(&["x".repeat(MAX_STORE_NAMESPACE)])).is_err());
        assert!(pgvector_query(&[0.5, 1.0]));
        assert!(!pgvector_query(&[]) && !pgvector_query(&[f32::NAN]));
        assert!(!pgvector_query(&vec![1.0; PGVECTOR_MAX_DIMS + 1]));
    }

    #[test]
    fn default_vector_search_is_auto() {
        assert_eq!(VectorSearch::default(), VectorSearch::Auto);
    }
}
