//! Node results in SQLite. Python `langgraph.cache.sqlite.SqliteCache`.

use std::collections::HashMap;
use std::fmt;
use std::path::Path;
use std::sync::{Arc, Mutex};

use async_trait::async_trait;
use langchain_core::Result;
use langgraph_checkpoint::cache::expiry_ms;
use langgraph_checkpoint::{
    Cache, CacheEntries, FullKey, JsonPlusSerializer, Namespace, Serializer, now_ms,
};
use rusqlite::{Connection, OptionalExtension, params};
use serde_json::Value;

use crate::{database, prepare, run};

/// Python's table, unchanged: namespaces joined with `,`, expiry in seconds
/// since 1970 (`NULL` for never).
const SCHEMA: &str = "
CREATE TABLE IF NOT EXISTS cache (
    ns TEXT,
    key TEXT,
    expiry REAL,
    encoding TEXT NOT NULL,
    val BLOB NOT NULL,
    PRIMARY KEY (ns, key)
);";

/// Caches node results in a SQLite file, in the table `cache` that Python's
/// `SqliteCache` uses. Cloning shares the connection.
///
/// As in Python, namespaces are stored joined with `,`, so `["a,b"]` and
/// `["a", "b"]` are the same namespace, and expired entries are deleted when
/// a read finds them. Values are MessagePack by default (Python's
/// `JsonPlusSerializer`); entries stored as JSON by earlier versions stay
/// readable.
#[derive(Clone)]
pub struct SqliteCache {
    connection: Arc<Mutex<Connection>>,
    serde: Arc<dyn Serializer>,
}

impl fmt::Debug for SqliteCache {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("SqliteCache").finish_non_exhaustive()
    }
}

impl SqliteCache {
    /// Opens or creates a database file; it may be the saver's file.
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        Self::setup(Connection::open(path).map_err(database)?)
    }

    /// Creates a database that disappears with the cache.
    pub fn in_memory() -> Result<Self> {
        Self::setup(Connection::open_in_memory().map_err(database)?)
    }

    /// Serializes values with `serde` instead of MessagePack. Python `serde=`.
    #[must_use]
    pub fn with_serde(mut self, serde: Arc<dyn Serializer>) -> Self {
        self.serde = serde;
        self
    }

    fn setup(connection: Connection) -> Result<Self> {
        Ok(Self { connection: prepare(connection, SCHEMA)?, serde: Arc::new(JsonPlusSerializer) })
    }
}

fn joined(namespace: &Namespace) -> String {
    namespace.join(",")
}

/// Seconds since 1970, as Python's `datetime.timestamp()`.
fn seconds(ms: u64) -> f64 {
    ms as f64 / 1000.0
}

#[async_trait]
impl Cache for SqliteCache {
    async fn get(&self, keys: &[FullKey]) -> Result<HashMap<FullKey, Value>> {
        if keys.is_empty() {
            return Ok(HashMap::new());
        }
        let now = seconds(now_ms());
        let keys = keys.to_vec();
        let rows = run(&self.connection, move |connection| {
            let transaction = connection.transaction().map_err(database)?;
            let mut found = Vec::new();
            for (namespace, key) in keys {
                let ns = joined(&namespace);
                let row = transaction
                    .prepare_cached(
                        "SELECT expiry, encoding, val FROM cache WHERE ns = ?1 AND key = ?2",
                    )
                    .and_then(|mut q| {
                        q.query_row(params![ns, key], |row| {
                            Ok((
                                row.get::<_, Option<f64>>(0)?,
                                row.get::<_, String>(1)?,
                                row.get::<_, Vec<u8>>(2)?,
                            ))
                        })
                        .optional()
                    })
                    .map_err(database)?;
                let Some((expiry, encoding, data)) = row else { continue };
                if expiry.is_none_or(|at| now < at) {
                    found.push(((namespace, key), encoding, data));
                } else {
                    transaction
                        .prepare_cached("DELETE FROM cache WHERE ns = ?1 AND key = ?2")
                        .and_then(|mut q| q.execute(params![ns, key]))
                        .map_err(database)?;
                }
            }
            transaction.commit().map_err(database)?;
            Ok(found)
        })
        .await?;
        rows.into_iter()
            .map(|(key, encoding, data)| Ok((key, self.serde.loads_typed(&encoding, &data)?)))
            .collect()
    }

    async fn set(&self, pairs: CacheEntries) -> Result<()> {
        let now = now_ms();
        let mut rows = Vec::with_capacity(pairs.len());
        for ((namespace, key), (value, ttl)) in pairs {
            let (encoding, data) = self.serde.dumps_typed(&value)?;
            rows.push((joined(&namespace), key, expiry_ms(now, ttl).map(seconds), encoding, data));
        }
        run(&self.connection, move |connection| {
            let transaction = connection.transaction().map_err(database)?;
            for (ns, key, expiry, encoding, data) in rows {
                transaction
                    .prepare_cached(
                        "INSERT OR REPLACE INTO cache (ns, key, expiry, encoding, val)
                         VALUES (?1, ?2, ?3, ?4, ?5)",
                    )
                    .and_then(|mut q| q.execute(params![ns, key, expiry, encoding, data]))
                    .map_err(database)?;
            }
            transaction.commit().map_err(database)
        })
        .await
    }

    async fn clear(&self, namespaces: Option<&[Namespace]>) -> Result<()> {
        let namespaces = namespaces.map(|all| all.iter().map(joined).collect::<Vec<_>>());
        run(&self.connection, move |connection| {
            let transaction = connection.transaction().map_err(database)?;
            match namespaces {
                None => {
                    transaction.execute("DELETE FROM cache", []).map_err(database)?;
                }
                Some(namespaces) => {
                    for ns in namespaces {
                        transaction
                            .execute("DELETE FROM cache WHERE ns = ?1", [ns])
                            .map_err(database)?;
                    }
                }
            }
            transaction.commit().map_err(database)
        })
        .await
    }
}
