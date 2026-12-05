//! Long-term memory in PostgreSQL.

use std::collections::{HashMap, HashSet};
use std::fmt;
use std::sync::Arc;
use std::sync::atomic::{AtomicU8, Ordering};

use async_trait::async_trait;
use deadpool_postgres::{Object, Pool};
use langchain_core::{Error, Result};
use langgraph_checkpoint::store::index::{best_score, matches_filter, rank};
use langgraph_checkpoint::{Item, PutOptions, SearchItem, SearchQuery, Store, StoreConfig};
use serde_json::Value;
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

const UNKNOWN: u8 = 0;
const WITHOUT: u8 = 1;
const WITH: u8 = 2;

/// Keeps long-term memory in PostgreSQL with the semantics of
/// [`InMemoryStore`](langgraph_checkpoint::InMemoryStore). Cloning shares the
/// pool. Call [`PostgresStore::setup`] before first use.
///
/// Searches without query text are paginated by the database. Equality
/// filters are applied by the database and checked again in Rust; if a
/// filter compares numbers, which `JSONB` and Rust compare differently (`1`
/// and `1.0`), the page is cut in Rust. Ranked searches score items in the
/// database with pgvector (see [`VectorSearch`]); there, vectors whose length
/// differs from the query's get no score. Without pgvector, scores are
/// computed in Rust over every live item under the prefix.
///
/// Keys have at most [`MAX_KEY`] bytes and no NUL, namespaces at most
/// [`MAX_STORE_NAMESPACE`] encoded bytes. Expired items are never returned;
/// [`Store::sweep`] deletes them.
#[derive(Clone)]
pub struct PostgresStore {
    pool: Pool,
    config: StoreConfig,
    vectors: VectorSearch,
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
        Self { pool, config, vectors: VectorSearch::Auto, pgvector: Arc::new(AtomicU8::new(0)) }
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
        self.pgvector.store(if enabled { WITH } else { WITHOUT }, Ordering::Relaxed);
        Ok(())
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

/// Whether `JSONB` equality may disagree with `serde_json` for this value.
fn has_number(value: &Value) -> bool {
    match value {
        Value::Number(_) => true,
        Value::Array(values) => values.iter().any(has_number),
        Value::Object(map) => map.values().any(has_number),
        _ => false,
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
                     created_at_ms = CASE
                         WHEN langgraph_store_items.expires_at_ms <= excluded.updated_at_ms
                         THEN excluded.created_at_ms
                         ELSE langgraph_store_items.created_at_ms END,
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
        let encoded = encode(namespace);
        if check_namespace(&encoded).is_err() || check_key(key).is_err() {
            return Ok(None);
        }
        let now = sql_int(self.config.now());
        let refresh = self.config.ttl.refresh_on_read;
        let client = self.client().await?;
        // Reads and renews in one statement.
        let statement = client
            .prepare_cached(&format!(
                "WITH hit AS (
                     SELECT {COLUMNS} FROM langgraph_store_items i
                     WHERE i.namespace = $1 AND i.key = $2
                       AND (i.expires_at_ms IS NULL OR i.expires_at_ms > $3)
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
            .query_opt(&statement, &[&encoded, &key, &now, &refresh])
            .await
            .map_err(database)?;
        row.map(|row| item(&row)).transpose()
    }

    async fn delete(&self, namespace: &[String], key: &str) -> Result<()> {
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
        let low = encode(&query.prefix);
        if query.limit == 0 || check_namespace(&low).is_err() {
            return Ok(Vec::new());
        }
        let filter = query.filter.clone().unwrap_or_default();
        // Stored values hold no NUL, so such a filter matches nothing.
        if filter.iter().any(|(k, v)| k.contains('\0') || has_nul(v)) {
            return Ok(Vec::new());
        }
        let vector = self.config.embed_query(query.query.as_deref()).await?;
        let refresh = query.refresh_ttl.unwrap_or(self.config.ttl.refresh_on_read);
        let now = sql_int(self.config.now());
        let in_database = match &vector {
            Some(v) => pgvector_query(v) && self.uses_pgvector().await?,
            None => false,
        };
        // The database cuts the page when its order and filter are final.
        let paginate = (vector.is_none() || in_database) && !filter.values().any(has_number);

        let high = upper_bound(&low);
        let mut sql = format!("SELECT {COLUMNS}");
        let mut params: Vec<Param> = vec![Box::new(low.clone()), Box::new(now)];
        let next = |params: &mut Vec<Param>, param: Param| {
            params.push(param);
            format!("${}", params.len())
        };
        if let (true, Some(v)) = (in_database, &vector) {
            let q = next(&mut params, Box::new(v.clone()));
            let dims = next(&mut params, Box::new(i32::try_from(v.len()).unwrap_or(i32::MAX)));
            sql.push_str(&format!(
                ", (SELECT max(CASE WHEN d = 'NaN' THEN 0 ELSE 1 - d END) FROM (
                     SELECT v.embedding <=> {q}::real[]::vector AS d
                     FROM langgraph_store_vectors v
                     WHERE v.namespace = i.namespace AND v.key = i.key
                       AND vector_dims(v.embedding) = {dims}::integer) s) AS score"
            ));
        }
        sql.push_str(
            " FROM langgraph_store_items i WHERE i.namespace >= $1
              AND (i.expires_at_ms IS NULL OR i.expires_at_ms > $2)",
        );
        if let Some(high) = &high {
            let p = next(&mut params, Box::new(high.clone()));
            sql.push_str(&format!(" AND i.namespace < {p}"));
        }
        for (field, expected) in &filter {
            let f = next(&mut params, Box::new(field.clone()));
            let v = next(&mut params, Box::new(expected.clone()));
            sql.push_str(&format!(" AND i.value -> {f}::text = {v}::jsonb"));
        }
        sql.push_str(if in_database {
            " ORDER BY score DESC NULLS LAST, i.namespace, i.key"
        } else {
            " ORDER BY i.namespace, i.key"
        });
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
                Some(v) => stored
                    .get(&(encoded.clone(), found.key.clone()))
                    .and_then(|vectors| best_score(vectors, v)),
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
            rank(candidates, false, 0, usize::MAX)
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

    use serde_json::{Map, json};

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
    fn numbers_in_filters_are_detected() {
        assert!(
            !filter_of(json!({"a": "x", "b": [true, null], "c": {"d": "e"}}))
                .values()
                .any(has_number)
        );
        assert!(filter_of(json!({"a": "x", "b": {"c": [1]}})).values().any(has_number));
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
