//! Long-term memory in SQLite.

use std::collections::BTreeMap;
use std::path::Path;
use std::sync::{Arc, Mutex};

use async_trait::async_trait;
use langchain_core::{Error, Result};
use langgraph_checkpoint::store::index::{
    best_score, list_namespaces_in, literal_prefix, matches_filter, rank,
};
use langgraph_checkpoint::store::{validate_namespace_labels, validate_put, validate_search};
use langgraph_checkpoint::{
    Item, ListNamespacesOp, PutOptions, SearchItem, SearchQuery, Store, StoreConfig, TtlConfig,
};
use rusqlite::types::Value as SqlValue;
use rusqlite::{Connection, OptionalExtension, Transaction, params, params_from_iter};
use serde_json::Value;

use crate::{database, prepare, run};

// Namespaces are stored as escaped, terminated segments (see `encode`) so a
// prefix search is a byte range that can neither match `["ab"]` for `["a"]`
// nor be widened by `%` or `_` in a segment.
const SCHEMA: &str = "
CREATE TABLE IF NOT EXISTS store_items (
    namespace BLOB NOT NULL,
    key TEXT NOT NULL,
    value TEXT NOT NULL,
    created_at_ms INTEGER NOT NULL,
    updated_at_ms INTEGER NOT NULL,
    ttl_ms INTEGER,
    expires_at_ms INTEGER,
    PRIMARY KEY (namespace, key)
) WITHOUT ROWID;
CREATE INDEX IF NOT EXISTS store_items_expiry ON store_items (expires_at_ms)
    WHERE expires_at_ms IS NOT NULL;
CREATE TABLE IF NOT EXISTS store_vectors (
    namespace BLOB NOT NULL,
    key TEXT NOT NULL,
    seq INTEGER NOT NULL,
    vector BLOB NOT NULL,
    PRIMARY KEY (namespace, key, seq)
) WITHOUT ROWID;";

const COLUMNS: &str = "SELECT namespace, key, value, created_at_ms, updated_at_ms, ttl_ms
    FROM store_items WHERE namespace >= ?1 AND (NOT ?2 OR expires_at_ms IS NULL OR expires_at_ms > ?3)";

/// Keeps long-term memory in SQLite with the semantics of
/// [`InMemoryStore`](langgraph_checkpoint::InMemoryStore). Cloning shares the
/// connection.
///
/// Filters and similarity are computed in Rust over every item under the
/// prefix, so ranked or filtered searches take time linear in those items.
/// Expired items are deleted by [`Store::sweep`] (or a
/// [`TtlSweeper`](langgraph_checkpoint::TtlSweeper)); until then they are
/// still returned unless [`TtlConfig::omit_expired`] is set, as in Python.
#[derive(Clone)]
pub struct SqliteStore {
    connection: Arc<Mutex<Connection>>,
    config: StoreConfig,
}

impl SqliteStore {
    /// Opens or creates a database file; it may be the saver's file.
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        Self::open_with(path, StoreConfig::default())
    }

    /// Opens or creates a database file with an index, expiry or clock.
    pub fn open_with(path: impl AsRef<Path>, config: StoreConfig) -> Result<Self> {
        Self::setup(Connection::open(path).map_err(database)?, config)
    }

    /// Creates a database that disappears with the store.
    pub fn in_memory() -> Result<Self> {
        Self::in_memory_with(StoreConfig::default())
    }

    /// Creates a database that disappears with the store, with an index,
    /// expiry or clock.
    pub fn in_memory_with(config: StoreConfig) -> Result<Self> {
        Self::setup(Connection::open_in_memory().map_err(database)?, config)
    }

    fn setup(connection: Connection, config: StoreConfig) -> Result<Self> {
        Ok(Self { connection: prepare(connection, SCHEMA)?, config })
    }
}

#[async_trait]
impl Store for SqliteStore {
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
        let vectors = self.config.embed_value(&value, &options.index).await?;
        let now = self.config.now();
        let ttl = self.config.ttl_ms(options.ttl);
        let expires = ttl.map(|ttl| sql_int(now.saturating_add(ttl)));
        let (namespace, key) = (encode(namespace), key.to_owned());
        // `orjson.dumps` writes `NaN` and the infinities as `null`.
        let body = langchain_core::utils::python::non_finite_to_null(value.clone()).to_string();
        run(&self.connection, move |connection| {
            let transaction = connection.transaction().map_err(database)?;
            transaction
                .prepare_cached(
                    "INSERT INTO store_items VALUES (?1, ?2, ?3, ?4, ?4, ?5, ?6)
                     ON CONFLICT (namespace, key) DO UPDATE SET
                         value = excluded.value,
                         updated_at_ms = excluded.updated_at_ms,
                         ttl_ms = excluded.ttl_ms,
                         expires_at_ms = excluded.expires_at_ms",
                )
                .and_then(|mut q| {
                    q.execute(params![
                        namespace,
                        key,
                        body,
                        sql_int(now),
                        ttl.map(sql_int),
                        expires
                    ])
                })
                .map_err(database)?;
            delete_vectors(&transaction, &namespace, &key)?;
            let mut insert = transaction
                .prepare_cached("INSERT INTO store_vectors VALUES (?1, ?2, ?3, ?4)")
                .map_err(database)?;
            for (seq, vector) in vectors.iter().enumerate() {
                let blob: Vec<u8> = vector.iter().flat_map(|x| x.to_le_bytes()).collect();
                insert
                    .execute(params![namespace, key, sql_int(seq as u64), blob])
                    .map_err(database)?;
            }
            drop(insert);
            transaction.commit().map_err(database)
        })
        .await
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
        let now = self.config.now();
        let refresh = self.config.refresh(refresh_ttl);
        let omit = self.config.ttl.omit_expired;
        let (encoded, key) = (encode(namespace), key.to_owned());
        run(&self.connection, move |connection| {
            let transaction = connection.transaction().map_err(database)?;
            let row = transaction
                .prepare_cached(
                    "SELECT namespace, key, value, created_at_ms, updated_at_ms, ttl_ms,
                         expires_at_ms
                     FROM store_items WHERE namespace = ?1 AND key = ?2",
                )
                .and_then(|mut q| {
                    q.query_row(params![encoded, key], |row| Ok((read_row(row)?, row.get(6)?)))
                        .optional()
                })
                .map_err(database)?;
            let Some((row, expires)) = row else { return Ok(None) };
            let expires: Option<i64> = expires;
            if omit && expires.is_some_and(|at| at <= sql_int(now)) {
                return Ok(None);
            }
            if refresh {
                refresh_item(&transaction, &encoded, &key, row.ttl_ms, now)?;
            }
            transaction.commit().map_err(database)?;
            row.into_item().map(Some)
        })
        .await
    }

    async fn delete(&self, namespace: &[String], key: &str) -> Result<()> {
        validate_namespace_labels(namespace)?;
        let (namespace, key) = (encode(namespace), key.to_owned());
        run(&self.connection, move |connection| {
            let transaction = connection.transaction().map_err(database)?;
            delete_item(&transaction, &namespace, &key)?;
            transaction.commit().map_err(database)
        })
        .await
    }

    async fn search(&self, prefix: &[String], limit: usize, offset: usize) -> Result<Vec<Item>> {
        let query = SearchQuery { prefix: prefix.to_vec(), limit, offset, ..Default::default() };
        Ok(self.search_with(&query).await?.into_iter().map(|found| found.item).collect())
    }

    async fn search_with(&self, query: &SearchQuery) -> Result<Vec<SearchItem>> {
        validate_search(query)?;
        let vector = self.config.embed_query(query.query.as_deref()).await?;
        let refresh = self.config.refresh(query.refresh_ttl);
        let now = self.config.now();
        let omit = self.config.ttl.omit_expired;
        let query = query.clone();
        run(&self.connection, move |connection| {
            let transaction = connection.transaction().map_err(database)?;
            let low = encode(&query.prefix);
            let high = upper_bound(&low);
            // Without filter or ranking the database can paginate by itself.
            let in_sql = query.filter.is_none() && vector.is_none();
            let mut sql = String::from(COLUMNS);
            let mut args = vec![
                SqlValue::Blob(low),
                SqlValue::Integer(i64::from(omit)),
                SqlValue::Integer(sql_int(now)),
            ];
            if let Some(high) = high {
                sql.push_str(" AND namespace < ?4");
                args.push(SqlValue::Blob(high));
            }
            sql.push_str(" ORDER BY updated_at_ms DESC, namespace, key");
            if in_sql {
                sql.push_str(&format!(" LIMIT ?{} OFFSET ?{}", args.len() + 1, args.len() + 2));
                args.push(SqlValue::Integer(sql_int(query.limit as u64)));
                args.push(SqlValue::Integer(sql_int(query.offset as u64)));
            }
            let rows = transaction
                .prepare_cached(&sql)
                .and_then(|mut q| {
                    q.query_map(params_from_iter(args), read_row)?
                        .collect::<rusqlite::Result<Vec<_>>>()
                })
                .map_err(database)?;

            let mut ttls = BTreeMap::new();
            let mut candidates = Vec::with_capacity(rows.len());
            for row in rows {
                let score = match &vector {
                    Some(v) => {
                        best_score(&load_vectors(&transaction, &row.namespace, &row.key)?, v)
                    }
                    None => None,
                };
                let ttl = row.ttl_ms;
                let encoded = row.namespace.clone();
                let item = row.into_item()?;
                if query.filter.as_ref().is_none_or(|f| matches_filter(&item.value, f)) {
                    ttls.insert((encoded.clone(), item.key.clone()), ttl);
                    candidates.push((item, score));
                }
            }
            let found = if in_sql {
                // Already ordered and cut by the database.
                candidates.into_iter().map(|(item, score)| SearchItem { item, score }).collect()
            } else {
                rank(candidates, vector.is_some(), query.offset, query.limit)
            };
            if refresh {
                for hit in &found {
                    let id = (encode(&hit.item.namespace), hit.item.key.clone());
                    if let Some(ttl) = ttls.get(&id) {
                        refresh_item(&transaction, &id.0, &id.1, *ttl, now)?;
                    }
                }
            }
            transaction.commit().map_err(database)?;
            Ok(found)
        })
        .await
    }

    async fn list_namespaces(&self, op: &ListNamespacesOp) -> Result<Vec<Vec<String>>> {
        op.match_conditions.iter().try_for_each(|c| validate_namespace_labels(&c.path))?;
        let now = sql_int(self.config.now());
        let omit = self.config.ttl.omit_expired;
        let low = encode(&literal_prefix(op));
        let high = upper_bound(&low);
        let encoded = run(&self.connection, move |connection| {
            connection
                .prepare_cached(
                    "SELECT DISTINCT namespace FROM store_items
                     WHERE namespace >= ?1 AND (?2 IS NULL OR namespace < ?2)
                       AND (NOT ?3 OR expires_at_ms IS NULL OR expires_at_ms > ?4)
                     ORDER BY namespace",
                )
                .and_then(|mut q| {
                    q.query_map(params![low, high, omit, now], |row| row.get::<_, Vec<u8>>(0))?
                        .collect::<rusqlite::Result<Vec<_>>>()
                })
                .map_err(database)
        })
        .await?;
        let namespaces = encoded.iter().map(|ns| decode(ns)).collect::<Result<Vec<_>>>()?;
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
        run(&self.connection, move |connection| {
            let transaction = connection.transaction().map_err(database)?;
            transaction
                .execute(
                    "DELETE FROM store_vectors WHERE (namespace, key) IN
                         (SELECT namespace, key FROM store_items WHERE expires_at_ms <= ?1)",
                    [now],
                )
                .map_err(database)?;
            let removed = transaction
                .execute("DELETE FROM store_items WHERE expires_at_ms <= ?1", [now])
                .map_err(database)?;
            transaction.commit().map_err(database)?;
            Ok(removed)
        })
        .await
    }
}

struct Row {
    namespace: Vec<u8>,
    key: String,
    value: String,
    created_at_ms: i64,
    updated_at_ms: i64,
    ttl_ms: Option<i64>,
}

impl Row {
    fn into_item(self) -> Result<Item> {
        Ok(Item {
            namespace: decode(&self.namespace)?,
            key: self.key,
            value: serde_json::from_str(&self.value)
                .map_err(|e| Error::Parse(format!("stored item is not readable: {e}")))?,
            created_at_ms: u64::try_from(self.created_at_ms).unwrap_or(0),
            updated_at_ms: u64::try_from(self.updated_at_ms).unwrap_or(0),
        })
    }
}

fn read_row(row: &rusqlite::Row<'_>) -> rusqlite::Result<Row> {
    Ok(Row {
        namespace: row.get(0)?,
        key: row.get(1)?,
        value: row.get(2)?,
        created_at_ms: row.get(3)?,
        updated_at_ms: row.get(4)?,
        ttl_ms: row.get(5)?,
    })
}

fn load_vectors(
    transaction: &Transaction<'_>,
    namespace: &[u8],
    key: &str,
) -> Result<Vec<Vec<f32>>> {
    transaction
        .prepare_cached("SELECT vector FROM store_vectors WHERE namespace = ?1 AND key = ?2")
        .and_then(|mut q| {
            q.query_map(params![namespace, key], |row| {
                let blob: Vec<u8> = row.get(0)?;
                Ok(blob.as_chunks::<4>().0.iter().map(|b| f32::from_le_bytes(*b)).collect())
            })?
            .collect()
        })
        .map_err(database)
}

fn refresh_item(
    transaction: &Transaction<'_>,
    namespace: &[u8],
    key: &str,
    ttl: Option<i64>,
    now: u64,
) -> Result<()> {
    let Some(ttl) = ttl else { return Ok(()) };
    let expires = sql_int(now.saturating_add(u64::try_from(ttl).unwrap_or(0)));
    transaction
        .prepare_cached(
            "UPDATE store_items SET expires_at_ms = ?3 WHERE namespace = ?1 AND key = ?2",
        )
        .and_then(|mut q| q.execute(params![namespace, key, expires]))
        .map_err(database)?;
    Ok(())
}

fn delete_vectors(transaction: &Transaction<'_>, namespace: &[u8], key: &str) -> Result<()> {
    transaction
        .prepare_cached("DELETE FROM store_vectors WHERE namespace = ?1 AND key = ?2")
        .and_then(|mut q| q.execute(params![namespace, key]))
        .map_err(database)?;
    Ok(())
}

fn delete_item(transaction: &Transaction<'_>, namespace: &[u8], key: &str) -> Result<()> {
    delete_vectors(transaction, namespace, key)?;
    transaction
        .prepare_cached("DELETE FROM store_items WHERE namespace = ?1 AND key = ?2")
        .and_then(|mut q| q.execute(params![namespace, key]))
        .map_err(database)?;
    Ok(())
}

/// SQLite integers are signed; times this large do not occur.
fn sql_int(value: u64) -> i64 {
    i64::try_from(value).unwrap_or(i64::MAX)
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

    use super::*;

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
    }
}
