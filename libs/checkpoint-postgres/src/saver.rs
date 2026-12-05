//! Checkpoints in PostgreSQL.

use std::collections::BTreeMap;
use std::fmt;

use async_trait::async_trait;
use deadpool_postgres::{Object, Pool};
use langchain_core::{Error, Result};
use langgraph_checkpoint::{Checkpoint, CheckpointSaver, SavedCheckpoint, TaskProgress, ThreadKey};
use serde_json::Value;

use crate::connect::{ConnectOptions, connect_pool};
use crate::migrate::migrate;
use crate::{check_json, corrupt, database, pool_error};

/// Longest thread identifier, in bytes.
pub const MAX_THREAD_ID: usize = 255;
/// Longest subgraph namespace, in bytes; keeps index entries within
/// PostgreSQL's limit.
pub const MAX_NAMESPACE: usize = 1500;
/// Longest checkpoint or task identifier, in bytes.
pub const MAX_ID: usize = 255;

/// Version `i + 1` of the checkpoint tables. Append only.
const MIGRATIONS: &[&str] = &["
CREATE TABLE langgraph_checkpoints (
    seq BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    thread_id TEXT NOT NULL CHECK (octet_length(thread_id) BETWEEN 1 AND 255),
    namespace TEXT NOT NULL CHECK (octet_length(namespace) <= 1500),
    id TEXT NOT NULL CHECK (octet_length(id) <= 255),
    body JSONB NOT NULL,
    UNIQUE (thread_id, namespace, id)
);
CREATE INDEX langgraph_checkpoints_latest
    ON langgraph_checkpoints (thread_id, namespace, seq DESC);
CREATE TABLE langgraph_progress (
    thread_id TEXT NOT NULL,
    namespace TEXT NOT NULL,
    checkpoint_id TEXT NOT NULL,
    task_id TEXT NOT NULL CHECK (octet_length(task_id) <= 255),
    body JSONB NOT NULL,
    PRIMARY KEY (thread_id, namespace, checkpoint_id, task_id)
);"];

/// Newest first; `$3` selects one checkpoint, `$4` only those older than it.
/// Each row carries its task progress as one JSON object.
const LOAD: &str = "
SELECT c.body, COALESCE((
    SELECT jsonb_object_agg(p.task_id, p.body) FROM langgraph_progress p
    WHERE p.thread_id = c.thread_id AND p.namespace = c.namespace AND p.checkpoint_id = c.id
), '{}'::jsonb)
FROM langgraph_checkpoints c
WHERE c.thread_id = $1 AND c.namespace = $2
  AND ($3::text IS NULL OR c.id = $3::text)
  AND ($4::text IS NULL OR c.seq < (
      SELECT b.seq FROM langgraph_checkpoints b
      WHERE b.thread_id = $1 AND b.namespace = $2 AND b.id = $4::text))
ORDER BY c.seq DESC
LIMIT $5";

/// Stores checkpoints in PostgreSQL. Cloning shares the pool.
///
/// Thread identifiers have 1 to [`MAX_THREAD_ID`] bytes, namespaces at most
/// [`MAX_NAMESPACE`] and checkpoint and task identifiers at most [`MAX_ID`];
/// none may contain NUL. Writes outside these limits fail with
/// [`Error::InvalidInput`]; reads find nothing.
#[derive(Clone)]
pub struct PostgresSaver {
    pool: Pool,
}

impl fmt::Debug for PostgresSaver {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("PostgresSaver").field("pool", &self.pool.status()).finish()
    }
}

impl PostgresSaver {
    /// Connects with default [`ConnectOptions`]. Call [`PostgresSaver::setup`]
    /// before first use.
    pub async fn connect(url: &str) -> Result<Self> {
        Self::connect_with(url, &ConnectOptions::default()).await
    }

    /// Connects with these options.
    pub async fn connect_with(url: &str, options: &ConnectOptions) -> Result<Self> {
        Ok(Self::from_pool(connect_pool(url, options).await?))
    }

    /// Uses an existing pool, possibly shared with a
    /// [`PostgresStore`](crate::PostgresStore).
    pub fn from_pool(pool: Pool) -> Self {
        Self { pool }
    }

    /// The pool.
    pub fn pool(&self) -> &Pool {
        &self.pool
    }

    /// Creates or upgrades the tables. Idempotent.
    pub async fn setup(&self) -> Result<()> {
        migrate(&mut self.client().await?, "checkpoints", MIGRATIONS).await
    }

    /// Returns up to `limit` checkpoints older than the one with identifier
    /// `before` (all if `None`), newest first. An unknown `before` finds
    /// nothing. Use it to page through long histories.
    pub async fn list_before(
        &self,
        key: &ThreadKey,
        before: Option<&str>,
        limit: usize,
    ) -> Result<Vec<SavedCheckpoint>> {
        if limit == 0 || check_key(key).is_err() {
            return Ok(Vec::new());
        }
        self.load(key, None, before, limit).await
    }

    async fn client(&self) -> Result<Object> {
        self.pool.get().await.map_err(pool_error)
    }

    async fn load(
        &self,
        key: &ThreadKey,
        id: Option<&str>,
        before: Option<&str>,
        limit: usize,
    ) -> Result<Vec<SavedCheckpoint>> {
        let limit = i64::try_from(limit).unwrap_or(i64::MAX);
        let client = self.client().await?;
        let statement = client.prepare_cached(LOAD).await.map_err(database)?;
        let rows = client
            .query(&statement, &[&key.thread_id, &key.namespace, &id, &before, &limit])
            .await
            .map_err(database)?;
        rows.into_iter()
            .map(|row| {
                let body: Value = row.try_get(0).map_err(database)?;
                let progress: Value = row.try_get(1).map_err(database)?;
                Ok(SavedCheckpoint {
                    checkpoint: serde_json::from_value(body).map_err(corrupt)?,
                    progress: serde_json::from_value::<BTreeMap<String, TaskProgress>>(progress)
                        .map_err(corrupt)?,
                })
            })
            .collect()
    }
}

fn check_text(what: &str, value: &str, min: usize, max: usize) -> Result<()> {
    if (min..=max).contains(&value.len()) && !value.contains('\0') {
        Ok(())
    } else {
        Err(Error::InvalidInput(format!("{what} must have {min} to {max} bytes and no NUL")))
    }
}

fn check_key(key: &ThreadKey) -> Result<()> {
    check_text("thread_id", &key.thread_id, 1, MAX_THREAD_ID)?;
    check_text("checkpoint namespace", &key.namespace, 0, MAX_NAMESPACE)
}

#[async_trait]
impl CheckpointSaver for PostgresSaver {
    async fn put(&self, key: &ThreadKey, checkpoint: &Checkpoint) -> Result<()> {
        check_key(key)?;
        check_text("checkpoint id", &checkpoint.id, 0, MAX_ID)?;
        let body = serde_json::to_value(checkpoint).map_err(corrupt)?;
        check_json(&body)?;
        let client = self.client().await?;
        let statement = client
            .prepare_cached(
                "INSERT INTO langgraph_checkpoints (thread_id, namespace, id, body)
                 VALUES ($1, $2, $3, $4)",
            )
            .await
            .map_err(database)?;
        client
            .execute(&statement, &[&key.thread_id, &key.namespace, &checkpoint.id, &body])
            .await
            .map_err(database)?;
        Ok(())
    }

    async fn put_progress(
        &self,
        key: &ThreadKey,
        checkpoint_id: &str,
        task_id: &str,
        progress: &TaskProgress,
    ) -> Result<()> {
        check_key(key)?;
        check_text("checkpoint id", checkpoint_id, 0, MAX_ID)?;
        check_text("task id", task_id, 0, MAX_ID)?;
        let body = serde_json::to_value(progress).map_err(corrupt)?;
        check_json(&body)?;
        let client = self.client().await?;
        let statement = client
            .prepare_cached(
                "INSERT INTO langgraph_progress (thread_id, namespace, checkpoint_id, task_id, body)
                 VALUES ($1, $2, $3, $4, $5)
                 ON CONFLICT (thread_id, namespace, checkpoint_id, task_id)
                 DO UPDATE SET body = excluded.body",
            )
            .await
            .map_err(database)?;
        client
            .execute(&statement, &[&key.thread_id, &key.namespace, &checkpoint_id, &task_id, &body])
            .await
            .map_err(database)?;
        Ok(())
    }

    async fn get(&self, key: &ThreadKey, id: Option<&str>) -> Result<Option<SavedCheckpoint>> {
        if check_key(key).is_err() {
            return Ok(None);
        }
        Ok(self.load(key, id, None, 1).await?.pop())
    }

    async fn list(&self, key: &ThreadKey, limit: usize) -> Result<Vec<SavedCheckpoint>> {
        self.list_before(key, None, limit).await
    }

    async fn delete_thread(&self, thread_id: &str) -> Result<()> {
        if check_text("thread_id", thread_id, 1, MAX_THREAD_ID).is_err() {
            return Ok(());
        }
        let client = self.client().await?;
        // One statement, so both tables change together.
        let statement = client
            .prepare_cached(
                "WITH progress AS (DELETE FROM langgraph_progress WHERE thread_id = $1)
                 DELETE FROM langgraph_checkpoints WHERE thread_id = $1",
            )
            .await
            .map_err(database)?;
        client.execute(&statement, &[&thread_id]).await.map_err(database)?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn keys_are_checked() {
        let key = |thread: &str, namespace: &str| ThreadKey {
            thread_id: thread.into(),
            namespace: namespace.into(),
        };
        assert!(check_key(&key("t", "")).is_ok());
        assert!(check_key(&key(&"x".repeat(255), &"n".repeat(MAX_NAMESPACE))).is_ok());
        assert!(check_key(&key("", "")).is_err());
        assert!(check_key(&key(&"x".repeat(256), "")).is_err());
        assert!(check_key(&key("a\u{0}", "")).is_err());
        assert!(check_key(&key("t", &"n".repeat(MAX_NAMESPACE + 1))).is_err());
    }
}
