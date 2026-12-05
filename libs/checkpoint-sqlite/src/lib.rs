//! Durable checkpoints and long-term memory in a SQLite file.
//!
//! The file is not encrypted; keep it where only the application can read it.

mod store;

pub use store::SqliteStore;

use std::collections::BTreeMap;
use std::path::Path;
use std::sync::{Arc, Mutex, PoisonError};
use std::time::Duration;

use async_trait::async_trait;
use langchain_core::{Error, Result};
use langgraph_checkpoint::{Checkpoint, CheckpointSaver, SavedCheckpoint, TaskProgress, ThreadKey};
use rusqlite::{Connection, params};

const SCHEMA: &str = "
CREATE TABLE IF NOT EXISTS checkpoints (
    seq INTEGER PRIMARY KEY AUTOINCREMENT,
    thread_id TEXT NOT NULL,
    namespace TEXT NOT NULL,
    id TEXT NOT NULL,
    body TEXT NOT NULL,
    UNIQUE (thread_id, namespace, id)
);
CREATE INDEX IF NOT EXISTS checkpoints_latest ON checkpoints (thread_id, namespace, seq);
CREATE TABLE IF NOT EXISTS progress (
    thread_id TEXT NOT NULL,
    namespace TEXT NOT NULL,
    checkpoint_id TEXT NOT NULL,
    task_id TEXT NOT NULL,
    body TEXT NOT NULL,
    PRIMARY KEY (thread_id, namespace, checkpoint_id, task_id)
) WITHOUT ROWID;";

/// Stores checkpoints in SQLite. Cloning shares the connection.
#[derive(Clone)]
pub struct SqliteSaver(Arc<Mutex<Connection>>);

impl SqliteSaver {
    /// Opens or creates a database file.
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        Self::setup(Connection::open(path).map_err(database)?)
    }

    /// Creates a database that disappears with the saver.
    pub fn in_memory() -> Result<Self> {
        Self::setup(Connection::open_in_memory().map_err(database)?)
    }

    fn setup(connection: Connection) -> Result<Self> {
        Ok(Self(prepare(connection, SCHEMA)?))
    }

    async fn run<T: Send + 'static>(
        &self,
        query: impl FnOnce(&mut Connection) -> Result<T> + Send + 'static,
    ) -> Result<T> {
        run(&self.0, query).await
    }
}

/// Turns on WAL and creates the tables.
fn prepare(connection: Connection, schema: &str) -> Result<Arc<Mutex<Connection>>> {
    connection.busy_timeout(Duration::from_secs(10)).map_err(database)?;
    connection
        .pragma_update_and_check(None, "journal_mode", "WAL", |_| Ok(()))
        .map_err(database)?;
    connection.execute_batch(schema).map_err(database)?;
    Ok(Arc::new(Mutex::new(connection)))
}

/// Runs a query on a thread where blocking is allowed.
async fn run<T: Send + 'static>(
    connection: &Arc<Mutex<Connection>>,
    query: impl FnOnce(&mut Connection) -> Result<T> + Send + 'static,
) -> Result<T> {
    let connection = Arc::clone(connection);
    tokio::task::spawn_blocking(move || {
        query(&mut connection.lock().unwrap_or_else(PoisonError::into_inner))
    })
    .await
    .map_err(|e| storage(format!("database task failed: {e}")))?
}

fn storage(message: String) -> Error {
    Error::Transport { message, retryable: false }
}

fn database(error: rusqlite::Error) -> Error {
    storage(format!("sqlite: {error}"))
}

fn corrupt(error: serde_json::Error) -> Error {
    Error::Parse(format!("stored checkpoint is not readable: {error}"))
}

fn load(
    connection: &Connection,
    key: &ThreadKey,
    id: Option<&str>,
    limit: usize,
) -> Result<Vec<SavedCheckpoint>> {
    let limit = i64::try_from(limit).unwrap_or(i64::MAX);
    let mut query = connection
        .prepare_cached(
            "SELECT body FROM checkpoints
             WHERE thread_id = ?1 AND namespace = ?2 AND (?3 IS NULL OR id = ?3)
             ORDER BY seq DESC LIMIT ?4",
        )
        .map_err(database)?;
    let bodies = query
        .query_map(params![key.thread_id, key.namespace, id, limit], |row| row.get::<_, String>(0))
        .and_then(Iterator::collect::<rusqlite::Result<Vec<_>>>)
        .map_err(database)?;

    let mut query = connection
        .prepare_cached(
            "SELECT task_id, body FROM progress
             WHERE thread_id = ?1 AND namespace = ?2 AND checkpoint_id = ?3",
        )
        .map_err(database)?;
    let mut found = Vec::with_capacity(bodies.len());
    for body in bodies {
        let checkpoint: Checkpoint = serde_json::from_str(&body).map_err(corrupt)?;
        let rows = query
            .query_map(params![key.thread_id, key.namespace, checkpoint.id], |row| {
                Ok((row.get::<_, String>(0)?, row.get::<_, String>(1)?))
            })
            .and_then(Iterator::collect::<rusqlite::Result<Vec<_>>>)
            .map_err(database)?;
        let progress = rows
            .into_iter()
            .map(|(task, body)| Ok((task, serde_json::from_str(&body).map_err(corrupt)?)))
            .collect::<Result<BTreeMap<_, _>>>()?;
        found.push(SavedCheckpoint { checkpoint, progress });
    }
    Ok(found)
}

#[async_trait]
impl CheckpointSaver for SqliteSaver {
    async fn put(&self, key: &ThreadKey, checkpoint: &Checkpoint) -> Result<()> {
        let (key, id) = (key.clone(), checkpoint.id.clone());
        let body = serde_json::to_string(checkpoint).map_err(corrupt)?;
        self.run(move |connection| {
            connection
                .prepare_cached(
                    "INSERT INTO checkpoints (thread_id, namespace, id, body) VALUES (?, ?, ?, ?)",
                )
                .and_then(|mut q| q.execute(params![key.thread_id, key.namespace, id, body]))
                .map_err(database)?;
            Ok(())
        })
        .await
    }

    async fn put_progress(
        &self,
        key: &ThreadKey,
        checkpoint_id: &str,
        task_id: &str,
        progress: &TaskProgress,
    ) -> Result<()> {
        let (key, checkpoint, task) = (key.clone(), checkpoint_id.to_owned(), task_id.to_owned());
        let body = serde_json::to_string(progress).map_err(corrupt)?;
        self.run(move |connection| {
            connection
                .prepare_cached("INSERT OR REPLACE INTO progress VALUES (?, ?, ?, ?, ?)")
                .and_then(|mut q| {
                    q.execute(params![key.thread_id, key.namespace, checkpoint, task, body])
                })
                .map_err(database)?;
            Ok(())
        })
        .await
    }

    async fn get(&self, key: &ThreadKey, id: Option<&str>) -> Result<Option<SavedCheckpoint>> {
        let (key, id) = (key.clone(), id.map(str::to_owned));
        self.run(move |connection| Ok(load(connection, &key, id.as_deref(), 1)?.pop())).await
    }

    async fn list(&self, key: &ThreadKey, limit: usize) -> Result<Vec<SavedCheckpoint>> {
        let key = key.clone();
        self.run(move |connection| load(connection, &key, None, limit)).await
    }

    async fn delete_thread(&self, thread_id: &str) -> Result<()> {
        let thread_id = thread_id.to_owned();
        self.run(move |connection| {
            let transaction = connection.transaction().map_err(database)?;
            for table in ["checkpoints", "progress"] {
                transaction
                    .execute(&format!("DELETE FROM {table} WHERE thread_id = ?"), [&thread_id])
                    .map_err(database)?;
            }
            transaction.commit().map_err(database)
        })
        .await
    }
}
