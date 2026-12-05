//! A record manager in a SQLite file.

use std::path::Path;
use std::sync::{Arc, Mutex, PoisonError};
use std::time::Duration;

use async_trait::async_trait;
use langchain_core::indexing::{ListKeysOptions, RecordManager, check_update, system_time_micros};
use langchain_core::{Error, Result};
use rusqlite::{Connection, params, params_from_iter, types::Value as SqlValue};

const SCHEMA: &str = "
CREATE TABLE IF NOT EXISTS upsertion_record (
    namespace TEXT NOT NULL,
    key TEXT NOT NULL,
    group_id TEXT,
    updated_at INTEGER NOT NULL,
    PRIMARY KEY (namespace, key)
);
CREATE INDEX IF NOT EXISTS upsertion_record_updated_at
    ON upsertion_record (namespace, updated_at);
CREATE INDEX IF NOT EXISTS upsertion_record_group_id
    ON upsertion_record (namespace, group_id);
";

/// Statements stay well under SQLite's limit of bound parameters.
const CHUNK: usize = 500;

/// A [`RecordManager`] keeping its records in a SQLite database, so that
/// [`index`](langchain_core::indexing::index) can resume across runs.
///
/// Records live in the `upsertion_record` table, one namespace per manager;
/// several managers may share a file. Times come from the local clock and
/// never repeat within the process, and the database uses write-ahead
/// logging. Queries run on Tokio's blocking thread pool.
#[derive(Clone)]
pub struct SqliteRecordManager {
    namespace: String,
    connection: Arc<Mutex<Connection>>,
    last_time: Arc<Mutex<i64>>,
}

impl std::fmt::Debug for SqliteRecordManager {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SqliteRecordManager")
            .field("namespace", &self.namespace)
            .finish_non_exhaustive()
    }
}

impl SqliteRecordManager {
    /// Opens or creates a database file. Call
    /// [`create_schema`](RecordManager::create_schema) before use.
    pub fn open(namespace: impl Into<String>, path: impl AsRef<Path>) -> Result<Self> {
        let connection = Connection::open(path).map_err(database)?;
        connection.busy_timeout(Duration::from_secs(10)).map_err(database)?;
        connection
            .pragma_update_and_check(None, "journal_mode", "WAL", |_| Ok(()))
            .map_err(database)?;
        Ok(Self::wrap(namespace.into(), connection))
    }

    /// Creates a database that disappears with the manager.
    pub fn in_memory(namespace: impl Into<String>) -> Result<Self> {
        let connection = Connection::open_in_memory().map_err(database)?;
        Ok(Self::wrap(namespace.into(), connection))
    }

    fn wrap(namespace: String, connection: Connection) -> Self {
        Self {
            namespace,
            connection: Arc::new(Mutex::new(connection)),
            last_time: Arc::new(Mutex::new(0)),
        }
    }

    /// The namespace given when opening.
    pub fn namespace(&self) -> &str {
        &self.namespace
    }

    fn tick(&self) -> i64 {
        let mut last = self.last_time.lock().unwrap_or_else(PoisonError::into_inner);
        *last = system_time_micros().max(last.saturating_add(1));
        *last
    }

    /// Runs a query on a thread where blocking is allowed.
    async fn run<T: Send + 'static>(
        &self,
        query: impl FnOnce(&mut Connection, &str) -> rusqlite::Result<T> + Send + 'static,
    ) -> Result<T> {
        let connection = Arc::clone(&self.connection);
        let namespace = self.namespace.clone();
        tokio::task::spawn_blocking(move || {
            let mut connection = connection.lock().unwrap_or_else(PoisonError::into_inner);
            query(&mut connection, &namespace).map_err(database)
        })
        .await
        .map_err(|e| storage(format!("database task failed: {e}")))?
    }
}

#[async_trait]
impl RecordManager for SqliteRecordManager {
    async fn create_schema(&self) -> Result<()> {
        self.run(|connection, _| connection.execute_batch(SCHEMA)).await
    }

    async fn get_time(&self) -> Result<i64> {
        Ok(self.tick())
    }

    async fn update(
        &self,
        keys: &[String],
        group_ids: Option<&[Option<String>]>,
        time_at_least: Option<i64>,
    ) -> Result<()> {
        let now = self.tick();
        check_update(keys, group_ids, now, time_at_least)?;
        let rows: Vec<(String, Option<String>)> = keys
            .iter()
            .enumerate()
            .map(|(i, key)| (key.clone(), group_ids.and_then(|groups| groups[i].clone())))
            .collect();
        self.run(move |connection, namespace| {
            let transaction = connection.transaction()?;
            {
                let mut statement = transaction.prepare_cached(
                    "INSERT INTO upsertion_record (namespace, key, group_id, updated_at)
                     VALUES (?1, ?2, ?3, ?4)
                     ON CONFLICT (namespace, key)
                     DO UPDATE SET group_id = excluded.group_id, updated_at = excluded.updated_at",
                )?;
                for (key, group_id) in &rows {
                    statement.execute(params![namespace, key, group_id, now])?;
                }
            }
            transaction.commit()
        })
        .await
    }

    async fn exists(&self, keys: &[String]) -> Result<Vec<bool>> {
        let keys = keys.to_vec();
        self.run(move |connection, namespace| {
            let mut found: std::collections::HashSet<String> = std::collections::HashSet::new();
            for chunk in keys.chunks(CHUNK) {
                let marks = vec!["?"; chunk.len()].join(",");
                let sql = format!(
                    "SELECT key FROM upsertion_record WHERE namespace = ? AND key IN ({marks})"
                );
                let mut statement = connection.prepare(&sql)?;
                let values = std::iter::once(namespace).chain(chunk.iter().map(String::as_str));
                let rows = statement.query_map(params_from_iter(values), |row| row.get(0))?;
                for row in rows {
                    found.insert(row?);
                }
            }
            Ok(keys.iter().map(|key: &String| found.contains(key)).collect())
        })
        .await
    }

    async fn list_keys(&self, options: &ListKeysOptions) -> Result<Vec<String>> {
        let options = options.clone();
        self.run(move |connection, namespace| {
            let mut sql = String::from("SELECT key FROM upsertion_record WHERE namespace = ?");
            let mut values: Vec<SqlValue> = vec![SqlValue::Text(namespace.to_owned())];
            if let Some(before) = options.before {
                sql.push_str(" AND updated_at < ?");
                values.push(SqlValue::Integer(before));
            }
            if let Some(after) = options.after {
                sql.push_str(" AND updated_at > ?");
                values.push(SqlValue::Integer(after));
            }
            if let Some(groups) = &options.group_ids {
                if groups.is_empty() {
                    return Ok(Vec::new());
                }
                // Groups are bound as one JSON array, so any number fits.
                sql.push_str(" AND group_id IN (SELECT value FROM json_each(?))");
                let json = serde_json::to_string(groups).unwrap_or_else(|_| "[]".into());
                values.push(SqlValue::Text(json));
            }
            sql.push_str(" ORDER BY updated_at, key");
            if let Some(limit) = options.limit {
                sql.push_str(" LIMIT ?");
                values.push(SqlValue::Integer(i64::try_from(limit).unwrap_or(i64::MAX)));
            }
            let mut statement = connection.prepare(&sql)?;
            let rows = statement.query_map(params_from_iter(values), |row| row.get(0))?;
            rows.collect()
        })
        .await
    }

    async fn delete_keys(&self, keys: &[String]) -> Result<()> {
        let keys = keys.to_vec();
        self.run(move |connection, namespace| {
            let transaction = connection.transaction()?;
            {
                let mut statement = transaction.prepare_cached(
                    "DELETE FROM upsertion_record WHERE namespace = ?1 AND key = ?2",
                )?;
                for key in &keys {
                    statement.execute(params![namespace, key])?;
                }
            }
            transaction.commit()
        })
        .await
    }
}

fn storage(message: String) -> Error {
    Error::Transport { message, retryable: false }
}

fn database(error: rusqlite::Error) -> Error {
    storage(format!("sqlite: {error}"))
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used)]

    use std::sync::Arc;

    use langchain_core::indexing::{Cleanup, IndexOptions, IndexResult, index};
    use langchain_core::testing::HashEmbeddings;
    use langchain_core::{Document, InMemoryVectorStore};

    use super::*;

    fn keys(names: &[&str]) -> Vec<String> {
        names.iter().map(|n| (*n).to_owned()).collect()
    }

    #[tokio::test]
    async fn records_keys_by_namespace_group_and_time() {
        let dir = std::env::temp_dir().join(format!("records-{:016x}", fastrand::u64(..)));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("records.db");
        let manager = SqliteRecordManager::open("ns", &path).unwrap();
        manager.create_schema().await.unwrap();
        manager.create_schema().await.unwrap();
        let groups = [Some("s1".to_owned()), None];
        manager.update(&keys(&["a", "b"]), Some(&groups), None).await.unwrap();
        let middle = manager.get_time().await.unwrap();
        manager.update(&keys(&["c"]), None, Some(middle)).await.unwrap();
        assert!(manager.update(&keys(&["d"]), None, Some(i64::MAX)).await.is_err());
        assert!(manager.update(&keys(&["d"]), Some(&[]), None).await.is_err());

        assert_eq!(manager.exists(&keys(&["a", "x", "c"])).await.unwrap(), [true, false, true]);
        let list = |options: ListKeysOptions| {
            let manager = manager.clone();
            async move { manager.list_keys(&options).await.unwrap() }
        };
        assert_eq!(
            list(ListKeysOptions { before: Some(middle), ..Default::default() }).await,
            ["a", "b"]
        );
        assert_eq!(
            list(ListKeysOptions { after: Some(middle), ..Default::default() }).await,
            ["c"]
        );
        let s1 = ListKeysOptions { group_ids: Some(vec!["s1".into()]), ..Default::default() };
        assert_eq!(list(s1).await, ["a"]);
        assert!(
            list(ListKeysOptions { group_ids: Some(vec![]), ..Default::default() })
                .await
                .is_empty()
        );
        assert_eq!(
            list(ListKeysOptions { limit: Some(2), ..Default::default() }).await,
            ["a", "b"]
        );

        // Another namespace in the same file sees nothing; reopening keeps data.
        let other = SqliteRecordManager::open("other", &path).unwrap();
        assert_eq!(other.exists(&keys(&["a"])).await.unwrap(), [false]);
        drop(manager);
        let reopened = SqliteRecordManager::open("ns", &path).unwrap();
        reopened.delete_keys(&keys(&["a", "zz"])).await.unwrap();
        assert_eq!(reopened.exists(&keys(&["a", "b"])).await.unwrap(), [false, true]);
        drop((reopened, other));
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[tokio::test]
    async fn drives_incremental_indexing() {
        let manager = SqliteRecordManager::in_memory("ns").unwrap();
        manager.create_schema().await.unwrap();
        let store = InMemoryVectorStore::new(Arc::new(HashEmbeddings::new(16)));
        let options =
            IndexOptions::new().with_cleanup(Cleanup::Incremental).with_source_id_key("source");
        let doc = |text: &str| Document::new(text).with_metadata("source", "a.md");
        let first = index(vec![doc("one"), doc("two")], &manager, &store, &options).await.unwrap();
        assert_eq!(first.num_added, 2);
        let second =
            index(vec![doc("one"), doc("three")], &manager, &store, &options).await.unwrap();
        assert_eq!(
            second,
            IndexResult { num_added: 1, num_updated: 0, num_skipped: 1, num_deleted: 1 }
        );
        assert_eq!(store.len(), 2);
    }
}
