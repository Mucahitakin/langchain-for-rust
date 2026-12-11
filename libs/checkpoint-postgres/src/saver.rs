//! Checkpoints in PostgreSQL. Python `langgraph.checkpoint.postgres`.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use std::sync::Arc;

use async_trait::async_trait;
use deadpool_postgres::{GenericClient, Object, Pool};
use langchain_core::{Error, Result};
use langgraph_checkpoint::checkpoint::legacy;
use langgraph_checkpoint::{
    ChannelVersions, Checkpoint, CheckpointConfig, CheckpointMetadata, CheckpointSaver,
    CheckpointTuple, ERROR, INTERRUPT, JsonPlusSerializer, ListOptions, PendingWrite,
    PruneStrategy, RESUME, SCHEDULED, Serializer, TASKS, next_version, write_index,
};
use serde_json::{Map, Value};
use tokio_postgres::IsolationLevel;
use tokio_postgres::types::ToSql;

use crate::connect::{ConnectOptions, connect_pool};
use crate::migrate::lock;
use crate::{check_json, corrupt, database, pool_error};

/// Longest thread identifier, in bytes.
pub const MAX_THREAD_ID: usize = 255;
/// Longest subgraph namespace, in bytes; keeps index entries within
/// PostgreSQL's limit.
pub const MAX_NAMESPACE: usize = 1500;
/// Longest checkpoint identifier, task identifier, channel name and channel
/// version, in bytes.
pub const MAX_ID: usize = 255;

/// Python `MIGRATIONS`; migration `v` is recorded in `checkpoint_migrations`
/// as `v`. Python builds the three indexes with `CREATE INDEX CONCURRENTLY`,
/// which cannot run inside a transaction; here every migration runs in the
/// transaction that holds the setup lock, so they are built with a plain
/// `CREATE INDEX IF NOT EXISTS` (same name, same columns). Append only.
const MIGRATIONS: &[&str] = &[
    "CREATE TABLE IF NOT EXISTS checkpoint_migrations (
    v INTEGER PRIMARY KEY
);",
    "CREATE TABLE IF NOT EXISTS checkpoints (
    thread_id TEXT NOT NULL,
    checkpoint_ns TEXT NOT NULL DEFAULT '',
    checkpoint_id TEXT NOT NULL,
    parent_checkpoint_id TEXT,
    type TEXT,
    checkpoint JSONB NOT NULL,
    metadata JSONB NOT NULL DEFAULT '{}',
    PRIMARY KEY (thread_id, checkpoint_ns, checkpoint_id)
);",
    "CREATE TABLE IF NOT EXISTS checkpoint_blobs (
    thread_id TEXT NOT NULL,
    checkpoint_ns TEXT NOT NULL DEFAULT '',
    channel TEXT NOT NULL,
    version TEXT NOT NULL,
    type TEXT NOT NULL,
    blob BYTEA,
    PRIMARY KEY (thread_id, checkpoint_ns, channel, version)
);",
    "CREATE TABLE IF NOT EXISTS checkpoint_writes (
    thread_id TEXT NOT NULL,
    checkpoint_ns TEXT NOT NULL DEFAULT '',
    checkpoint_id TEXT NOT NULL,
    task_id TEXT NOT NULL,
    idx INTEGER NOT NULL,
    channel TEXT NOT NULL,
    type TEXT,
    blob BYTEA NOT NULL,
    PRIMARY KEY (thread_id, checkpoint_ns, checkpoint_id, task_id, idx)
);",
    "ALTER TABLE checkpoint_blobs ALTER COLUMN blob DROP not null;",
    "SELECT 1;",
    "CREATE INDEX IF NOT EXISTS checkpoints_thread_id_idx ON checkpoints(thread_id);",
    "CREATE INDEX IF NOT EXISTS checkpoint_blobs_thread_id_idx ON checkpoint_blobs(thread_id);",
    "CREATE INDEX IF NOT EXISTS checkpoint_writes_thread_id_idx ON checkpoint_writes(thread_id);",
    "ALTER TABLE checkpoint_writes ADD COLUMN IF NOT EXISTS task_path TEXT NOT NULL DEFAULT '';",
];

/// Python `SELECT_SQL`: each checkpoint with the blobs of its channel
/// versions and its writes, the writes in Python's `writes_sort_key` order.
/// Arrays of columns instead of Python's two-dimensional `bytea` arrays.
const SELECT: &str = "
SELECT c.thread_id, c.checkpoint_ns, c.checkpoint_id, c.parent_checkpoint_id, c.checkpoint,
    c.metadata, b.channels, b.types, b.blobs, w.tasks, w.channels, w.types, w.blobs
FROM checkpoints c
LEFT JOIN LATERAL (
    SELECT array_agg(bl.channel ORDER BY bl.channel) AS channels,
        array_agg(bl.type ORDER BY bl.channel) AS types,
        array_agg(bl.blob ORDER BY bl.channel) AS blobs
    FROM jsonb_each_text(c.checkpoint -> 'channel_versions') AS v
    JOIN checkpoint_blobs bl
        ON bl.thread_id = c.thread_id AND bl.checkpoint_ns = c.checkpoint_ns
        AND bl.channel = v.key AND bl.version = v.value
) AS b ON true
LEFT JOIN LATERAL (
    SELECT array_agg(cw.task_id ORDER BY cw.task_path, cw.task_id, cw.idx) AS tasks,
        array_agg(cw.channel ORDER BY cw.task_path, cw.task_id, cw.idx) AS channels,
        array_agg(cw.type ORDER BY cw.task_path, cw.task_id, cw.idx) AS types,
        array_agg(cw.blob ORDER BY cw.task_path, cw.task_id, cw.idx) AS blobs
    FROM checkpoint_writes cw
    WHERE cw.thread_id = c.thread_id AND cw.checkpoint_ns = c.checkpoint_ns
        AND cw.checkpoint_id = c.checkpoint_id
) AS w ON true
";

/// Python `SELECT_PENDING_SENDS_SQL`, for one parent checkpoint.
const SELECT_PENDING_SENDS: &str = "
SELECT type, blob FROM checkpoint_writes
WHERE thread_id = $1 AND checkpoint_ns = $2 AND checkpoint_id = $3 AND channel = $4
ORDER BY task_path, task_id, idx";

/// Python `UPSERT_CHECKPOINT_BLOBS_SQL` and `UPSERT_CHECKPOINTS_SQL` in one
/// statement, so that both are stored or neither.
const PUT: &str = "
WITH blobs AS (
    INSERT INTO checkpoint_blobs (thread_id, checkpoint_ns, channel, version, type, blob)
    SELECT $1, $2, b.channel, b.version, b.type, b.blob
    FROM unnest($7::text[], $8::text[], $9::text[], $10::bytea[]) AS b(channel, version, type, blob)
    ON CONFLICT (thread_id, checkpoint_ns, channel, version) DO NOTHING
)
INSERT INTO checkpoints (thread_id, checkpoint_ns, checkpoint_id, parent_checkpoint_id, checkpoint, metadata)
VALUES ($1, $2, $3, $4, $5, $6)
ON CONFLICT (thread_id, checkpoint_ns, checkpoint_id)
DO UPDATE SET checkpoint = EXCLUDED.checkpoint, metadata = EXCLUDED.metadata";

/// [`PUT`] that keeps a checkpoint already stored, for converting old data.
const PUT_IF_ABSENT: &str = "
WITH blobs AS (
    INSERT INTO checkpoint_blobs (thread_id, checkpoint_ns, channel, version, type, blob)
    SELECT $1, $2, b.channel, b.version, b.type, b.blob
    FROM unnest($7::text[], $8::text[], $9::text[], $10::bytea[]) AS b(channel, version, type, blob)
    ON CONFLICT (thread_id, checkpoint_ns, channel, version) DO NOTHING
)
INSERT INTO checkpoints (thread_id, checkpoint_ns, checkpoint_id, parent_checkpoint_id, checkpoint, metadata)
VALUES ($1, $2, $3, $4, $5, $6)
ON CONFLICT (thread_id, checkpoint_ns, checkpoint_id) DO NOTHING";

const INSERT_WRITES: &str = "
INSERT INTO checkpoint_writes
    (thread_id, checkpoint_ns, checkpoint_id, task_id, task_path, idx, channel, type, blob)
SELECT $1, $2, $3, $4, $5, w.idx, w.channel, w.type, w.blob
FROM unnest($6::int4[], $7::text[], $8::text[], $9::bytea[]) AS w(idx, channel, type, blob)
ON CONFLICT (thread_id, checkpoint_ns, checkpoint_id, task_id, idx)";

/// Python `UPSERT_CHECKPOINT_WRITES_SQL`.
const UPSERT_WRITES_ACTION: &str =
    "DO UPDATE SET channel = EXCLUDED.channel, type = EXCLUDED.type, blob = EXCLUDED.blob";

/// Python `INSERT_CHECKPOINT_WRITES_SQL`.
const INSERT_WRITES_ACTION: &str = "DO NOTHING";

/// One statement, so that the three tables change together.
const DELETE_THREAD: &str = "
WITH blobs AS (DELETE FROM checkpoint_blobs WHERE thread_id = $1),
    writes AS (DELETE FROM checkpoint_writes WHERE thread_id = $1)
DELETE FROM checkpoints WHERE thread_id = $1";

/// Python `PRUNE_DELETE_THREADS_SQL`.
const PRUNE_DELETE_THREADS: &[&str] = &[
    "DELETE FROM checkpoints WHERE thread_id = ANY($1)",
    "DELETE FROM checkpoint_blobs WHERE thread_id = ANY($1)",
    "DELETE FROM checkpoint_writes WHERE thread_id = ANY($1)",
];

/// Python `PRUNE_DELTA_THREADS_SQL`: the threads that use a `DeltaChannel`,
/// with update counters in their metadata (or LangGraph.js's
/// `delta_writes_versioned`) or a snapshot: an inline `true` with a blob
/// behind it.
const PRUNE_DELTA_THREADS: &str = "
SELECT thread_id FROM checkpoints
WHERE thread_id = ANY($1) AND (
    metadata ? 'counters_since_delta_snapshot'
    OR metadata ? 'delta_writes_versioned'
)
UNION
SELECT c.thread_id
FROM checkpoints c
CROSS JOIN LATERAL jsonb_each(c.checkpoint -> 'channel_values') AS v
CROSS JOIN LATERAL (
    SELECT 1 FROM checkpoint_blobs b
    WHERE b.thread_id = c.thread_id
    AND b.checkpoint_ns = c.checkpoint_ns
    AND b.channel = v.key
    AND b.version = c.checkpoint -> 'channel_versions' ->> v.key
    LIMIT 1
) AS snapshot
WHERE c.thread_id = ANY($1) AND v.value = 'true'::jsonb";

/// The checkpoints of runs, for `delete_for_runs`.
const RUN_CHECKPOINTS: &str = "
DELETE FROM checkpoints WHERE metadata ->> 'run_id' = ANY($1)
RETURNING thread_id, checkpoint_ns, checkpoint_id";

/// The writes of deleted checkpoints, for `delete_for_runs`.
const RUN_WRITES: &str = "
DELETE FROM checkpoint_writes w
USING unnest($1::text[], $2::text[], $3::text[]) AS d(thread_id, checkpoint_ns, checkpoint_id)
WHERE w.thread_id = d.thread_id AND w.checkpoint_ns = d.checkpoint_ns
AND w.checkpoint_id = d.checkpoint_id";

/// The blobs no checkpoint of their namespace uses, in the namespaces of
/// deleted checkpoints, for `delete_for_runs`.
const RUN_BLOBS: &str = "
DELETE FROM checkpoint_blobs b
USING unnest($1::text[], $2::text[]) AS d(thread_id, checkpoint_ns)
WHERE b.thread_id = d.thread_id AND b.checkpoint_ns = d.checkpoint_ns
AND NOT EXISTS (
    SELECT 1 FROM checkpoints c
    WHERE c.thread_id = b.thread_id AND c.checkpoint_ns = b.checkpoint_ns
    AND c.checkpoint -> 'channel_versions' ->> b.channel = b.version
)";

/// `copy_thread`: the rows of thread `$1` again under thread `$2`,
/// replacing rows the target has with the same keys.
const COPY_THREAD: &[&str] = &[
    "INSERT INTO checkpoints (thread_id, checkpoint_ns, checkpoint_id, parent_checkpoint_id,
        type, checkpoint, metadata)
    SELECT $2, checkpoint_ns, checkpoint_id, parent_checkpoint_id, type, checkpoint, metadata
    FROM checkpoints WHERE thread_id = $1
    ON CONFLICT (thread_id, checkpoint_ns, checkpoint_id) DO UPDATE SET
        parent_checkpoint_id = EXCLUDED.parent_checkpoint_id, type = EXCLUDED.type,
        checkpoint = EXCLUDED.checkpoint, metadata = EXCLUDED.metadata",
    "INSERT INTO checkpoint_blobs (thread_id, checkpoint_ns, channel, version, type, blob)
    SELECT $2, checkpoint_ns, channel, version, type, blob
    FROM checkpoint_blobs WHERE thread_id = $1
    ON CONFLICT (thread_id, checkpoint_ns, channel, version) DO UPDATE SET
        type = EXCLUDED.type, blob = EXCLUDED.blob",
    "INSERT INTO checkpoint_writes (thread_id, checkpoint_ns, checkpoint_id, task_id, task_path,
        idx, channel, type, blob)
    SELECT $2, checkpoint_ns, checkpoint_id, task_id, task_path, idx, channel, type, blob
    FROM checkpoint_writes WHERE thread_id = $1
    ON CONFLICT (thread_id, checkpoint_ns, checkpoint_id, task_id, idx) DO UPDATE SET
        task_path = EXCLUDED.task_path, channel = EXCLUDED.channel, type = EXCLUDED.type,
        blob = EXCLUDED.blob",
];

/// Python `PRUNE_HEADS_SQL`: per namespace, the latest checkpoint, the
/// parent it reads its pending sends from when it predates format 4, and
/// the root graph's checkpoint its subgraph call started from, with whether
/// that one is saved.
const PRUNE_HEADS: &str = "
SELECT
    h.checkpoint_ns,
    h.checkpoint_id AS head,
    CASE WHEN (c.checkpoint ->> 'v')::int < 4 AND EXISTS (
        SELECT 1 FROM checkpoint_writes w
        WHERE w.thread_id = $1
        AND w.checkpoint_ns = h.checkpoint_ns
        AND w.checkpoint_id = c.parent_checkpoint_id
        AND w.channel = $2
    ) THEN c.parent_checkpoint_id END AS sends_parent,
    c.metadata -> 'parents' ->> '' AS root,
    EXISTS (
        SELECT 1 FROM checkpoints r
        WHERE r.thread_id = $1 AND r.checkpoint_ns = ''
        AND r.checkpoint_id = c.metadata -> 'parents' ->> ''
    ) AS root_saved
FROM (
    SELECT DISTINCT ON (checkpoint_ns) checkpoint_ns, checkpoint_id
    FROM checkpoints
    WHERE thread_id = $1
    ORDER BY checkpoint_ns DESC, checkpoint_id DESC
) AS h
CROSS JOIN LATERAL (
    SELECT checkpoint, parent_checkpoint_id, metadata FROM checkpoints
    WHERE thread_id = $1
    AND checkpoint_ns = h.checkpoint_ns
    AND checkpoint_id = h.checkpoint_id
) AS c";

/// Python `PRUNE_UNKEPT_SQL`.
const PRUNE_UNKEPT: &str = "
SELECT checkpoint_id FROM checkpoints
WHERE thread_id = $1 AND checkpoint_ns = $2 AND checkpoint_id <> ALL($3)";

/// Python `PRUNE_WRITES_SQL`: writes go by the checkpoints deleted, since a
/// run can commit a step's writes before their checkpoint.
const PRUNE_WRITES: &str = "
DELETE FROM checkpoint_writes
WHERE thread_id = $1 AND checkpoint_ns = $2 AND checkpoint_id = ANY($3)";

/// Python `PRUNE_CHECKPOINTS_SQL`: deletes and returns the blobs the deleted
/// checkpoints used.
const PRUNE_CHECKPOINTS: &str = "
WITH deleted AS (
    DELETE FROM checkpoints
    WHERE thread_id = $1 AND checkpoint_ns = $2 AND checkpoint_id <> ALL($3)
    RETURNING checkpoint -> 'channel_versions' AS versions
)
SELECT DISTINCT v.key AS channel, v.value AS version
FROM deleted
CROSS JOIN LATERAL jsonb_each_text(deleted.versions) AS v";

/// Python `PRUNE_PARENTS_SQL`.
const PRUNE_PARENTS: &str = "
UPDATE checkpoints SET parent_checkpoint_id = NULL
WHERE thread_id = $1 AND checkpoint_ns = $2
AND checkpoint_id = ANY($3) AND parent_checkpoint_id <> ALL($3)";

/// Python `PRUNE_REFERENCED_BLOBS_SQL`.
const PRUNE_REFERENCED_BLOBS: &str = "
SELECT DISTINCT v.key AS channel, v.value AS version
FROM checkpoints c
CROSS JOIN LATERAL jsonb_each_text(c.checkpoint -> 'channel_versions') AS v
WHERE c.thread_id = $1 AND c.checkpoint_ns = $2";

/// Python `PRUNE_BLOBS_SQL`.
const PRUNE_BLOBS: &str = "
DELETE FROM checkpoint_blobs
WHERE thread_id = $1 AND checkpoint_ns = $2 AND channel = $3 AND version = ANY($4)";

/// Python `PRUNE_SUBGRAPH_CALLS_SQL`.
const PRUNE_SUBGRAPH_CALLS: &[&str] = &[
    "DELETE FROM checkpoints WHERE thread_id = $1 AND checkpoint_ns = ANY($2)",
    "DELETE FROM checkpoint_writes WHERE thread_id = $1 AND checkpoint_ns = ANY($2)",
    "DELETE FROM checkpoint_blobs WHERE thread_id = $1 AND checkpoint_ns = ANY($2)",
];

/// Checkpoints of the tables of earlier versions of this crate converted per
/// query.
const LEGACY_BATCH: i64 = 500;

/// Stores checkpoints in PostgreSQL with the tables of Python's
/// `PostgresSaver`. Cloning shares the pool.
///
/// Thread identifiers have 1 to [`MAX_THREAD_ID`] bytes, namespaces at most
/// [`MAX_NAMESPACE`], and checkpoint and task identifiers, channel names and
/// versions at most [`MAX_ID`]; none may contain NUL. Writes outside these
/// limits fail with [`Error::InvalidInput`]; reads find nothing.
#[derive(Clone)]
pub struct PostgresSaver {
    pool: Pool,
    serde: Arc<dyn Serializer>,
}

impl fmt::Debug for PostgresSaver {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("PostgresSaver").field("pool", &self.pool.status()).finish_non_exhaustive()
    }
}

impl PostgresSaver {
    /// Connects with default [`ConnectOptions`]. Call [`PostgresSaver::setup`]
    /// before first use. Python `PostgresSaver.from_conn_string`.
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
        Self { pool, serde: Arc::new(JsonPlusSerializer) }
    }

    /// Serializes channel values and writes with `serde` instead of
    /// MessagePack. Python `serde=`. Data converted by [`setup`](Self::setup)
    /// from the tables of earlier versions is written with it too.
    #[must_use]
    pub fn with_serde(mut self, serde: Arc<dyn Serializer>) -> Self {
        self.serde = serde;
        self
    }

    /// The pool.
    pub fn pool(&self) -> &Pool {
        &self.pool
    }

    /// Creates or upgrades the tables like Python's `setup()`, then converts
    /// the tables of earlier versions of this crate, if any, and drops them.
    /// Everything happens in one transaction holding an advisory lock, so it
    /// is idempotent and safe to run from several processes at once.
    pub async fn setup(&self) -> Result<()> {
        let mut client = self.client().await?;
        let transaction = lock(&mut client).await?;
        transaction.batch_execute(MIGRATIONS[0]).await.map_err(database)?;
        let current: Option<i32> = transaction
            .query_opt("SELECT v FROM checkpoint_migrations ORDER BY v DESC LIMIT 1", &[])
            .await
            .map_err(database)?
            .map(|row| row.try_get(0))
            .transpose()
            .map_err(database)?;
        // Like Python, a version beyond this list (a newer release) is left
        // as it is.
        let next = current.map_or(0, |v| usize::try_from(v).map_or(0, |v| v + 1));
        for (version, migration) in MIGRATIONS.iter().enumerate().skip(next) {
            transaction.batch_execute(migration).await.map_err(database)?;
            let version = i32::try_from(version).unwrap_or(i32::MAX);
            transaction
                .execute("INSERT INTO checkpoint_migrations (v) VALUES ($1)", &[&version])
                .await
                .map_err(database)?;
        }
        convert_legacy(&transaction, self.serde.as_ref()).await?;
        transaction.commit().await.map_err(database)
    }

    async fn client(&self) -> Result<Object> {
        self.pool.get().await.map_err(pool_error)
    }

    /// Runs [`SELECT`] with `clause` and turns the rows into tuples.
    async fn select(
        &self,
        clause: &str,
        params: &[&(dyn ToSql + Sync)],
    ) -> Result<Vec<CheckpointTuple>> {
        let client = self.client().await?;
        let rows = client.query(&format!("{SELECT} {clause}"), params).await.map_err(database)?;
        let mut tuples = Vec::with_capacity(rows.len());
        for row in rows {
            let stored = StoredRow::read(&row).map_err(database)?;
            tuples.push(stored.tuple(&client, self.serde.as_ref()).await?);
        }
        Ok(tuples)
    }
}

/// A row of [`SELECT`].
struct StoredRow {
    thread_id: String,
    ns: String,
    id: String,
    parent: Option<String>,
    checkpoint: Value,
    metadata: Value,
    blob_channels: Vec<String>,
    blob_types: Vec<String>,
    blobs: Vec<Option<Vec<u8>>>,
    write_tasks: Vec<String>,
    write_channels: Vec<String>,
    write_types: Vec<Option<String>>,
    write_blobs: Vec<Option<Vec<u8>>>,
}

impl StoredRow {
    fn read(row: &tokio_postgres::Row) -> std::result::Result<Self, tokio_postgres::Error> {
        Ok(Self {
            thread_id: row.try_get(0)?,
            ns: row.try_get(1)?,
            id: row.try_get(2)?,
            parent: row.try_get(3)?,
            checkpoint: row.try_get(4)?,
            metadata: row.try_get(5)?,
            blob_channels: row.try_get::<_, Option<_>>(6)?.unwrap_or_default(),
            blob_types: row.try_get::<_, Option<_>>(7)?.unwrap_or_default(),
            blobs: row.try_get::<_, Option<_>>(8)?.unwrap_or_default(),
            write_tasks: row.try_get::<_, Option<_>>(9)?.unwrap_or_default(),
            write_channels: row.try_get::<_, Option<_>>(10)?.unwrap_or_default(),
            write_types: row.try_get::<_, Option<_>>(11)?.unwrap_or_default(),
            write_blobs: row.try_get::<_, Option<_>>(12)?.unwrap_or_default(),
        })
    }

    /// Python `_load_checkpoint_tuple`, after `_migrate_pending_sends` for
    /// checkpoints older than format 4.
    async fn tuple(self, client: &Object, serde: &dyn Serializer) -> Result<CheckpointTuple> {
        let mut checkpoint: Checkpoint =
            serde_json::from_value(self.checkpoint).map_err(corrupt)?;
        // Python `_load_blobs`: blobs override inline values.
        for ((channel, kind), blob) in
            self.blob_channels.into_iter().zip(self.blob_types).zip(self.blobs)
        {
            if kind != "empty" {
                let value = serde.loads_typed(&kind, blob.as_deref().unwrap_or_default())?;
                checkpoint.channel_values.insert(channel, value);
            }
        }
        if checkpoint.v < 4
            && let Some(parent) = self.parent.as_deref().filter(|p| !p.is_empty())
        {
            let sends = client
                .query(SELECT_PENDING_SENDS, &[&self.thread_id, &self.ns, &parent, &TASKS])
                .await
                .map_err(database)?;
            if !sends.is_empty() {
                let mut values = Vec::with_capacity(sends.len());
                for row in sends {
                    let kind: Option<String> = row.try_get(0).map_err(database)?;
                    let blob: Option<Vec<u8>> = row.try_get(1).map_err(database)?;
                    values.push(serde.loads_typed(
                        kind.as_deref().unwrap_or("null"),
                        blob.as_deref().unwrap_or_default(),
                    )?);
                }
                checkpoint.channel_values.insert(TASKS.to_owned(), Value::Array(values));
                let version = checkpoint
                    .channel_versions
                    .values()
                    .max()
                    .cloned()
                    .unwrap_or_else(|| next_version(None));
                checkpoint.channel_versions.insert(TASKS.to_owned(), version);
            }
        }
        let mut pending_writes: Vec<PendingWrite> = Vec::with_capacity(self.write_tasks.len());
        for (((task, channel), kind), blob) in self
            .write_tasks
            .into_iter()
            .zip(self.write_channels)
            .zip(self.write_types)
            .zip(self.write_blobs)
        {
            let value = serde.loads_typed(
                kind.as_deref().unwrap_or("null"),
                blob.as_deref().unwrap_or_default(),
            )?;
            pending_writes.push((task, channel, value));
        }
        let metadata = match self.metadata {
            Value::Null => CheckpointMetadata::default(),
            metadata => serde_json::from_value(metadata).map_err(corrupt)?,
        };
        let config = |id: String| CheckpointConfig {
            thread_id: self.thread_id.clone(),
            checkpoint_ns: Some(self.ns.clone()),
            checkpoint_id: Some(id),
        };
        Ok(CheckpointTuple {
            config: config(self.id.clone()),
            checkpoint,
            metadata,
            parent_config: self.parent.clone().filter(|p| !p.is_empty()).map(config),
            pending_writes,
        })
    }
}

fn check_text(what: &str, value: &str, min: usize, max: usize) -> Result<()> {
    if (min..=max).contains(&value.len()) && !value.contains('\0') {
        Ok(())
    } else {
        Err(Error::InvalidInput(format!("{what} must have {min} to {max} bytes and no NUL")))
    }
}

fn check_no_nul(what: &str, value: &str) -> Result<()> {
    check_text(what, value, 0, usize::MAX)
}

fn check_key(thread_id: &str, ns: &str) -> Result<()> {
    check_text("thread_id", thread_id, 1, MAX_THREAD_ID)?;
    check_text("checkpoint namespace", ns, 0, MAX_NAMESPACE)
}

/// Whether Python's `put` keeps a channel value in the checkpoint document:
/// `None`, `str`, `int`, `float` and `bool`. Text with NUL, which `JSONB`
/// cannot hold, goes to the blobs instead.
fn inline(value: &Value) -> bool {
    match value {
        Value::Null | Value::Bool(_) | Value::Number(_) => true,
        Value::String(text) => !text.contains('\0'),
        Value::Array(_) | Value::Object(_) => false,
    }
}

/// Parallel columns of blob rows for `unnest`.
#[derive(Default)]
struct BlobColumns {
    channels: Vec<String>,
    versions: Vec<String>,
    types: Vec<String>,
    blobs: Vec<Option<Vec<u8>>>,
}

/// Python `put` before its statements: the checkpoint document with only
/// inline values, and the blobs of the other values whose channel is in
/// `new_versions` (Python `_dump_blobs`).
fn split_checkpoint(
    serde: &dyn Serializer,
    checkpoint: &Checkpoint,
    new_versions: &ChannelVersions,
) -> Result<(Value, BlobColumns)> {
    let mut stored = checkpoint.clone();
    let mut blobs = BlobColumns::default();
    let mut kept = Map::new();
    for (channel, value) in std::mem::take(&mut stored.channel_values) {
        // Python marks a `_DeltaSnapshot` with an inline `true` and stores
        // the snapshot as a blob.
        let snapshot = langgraph_checkpoint::serializer::is_delta_snapshot(&value);
        if snapshot {
            kept.insert(channel.clone(), Value::Bool(true));
        }
        if !snapshot && inline(&value) {
            kept.insert(channel, value);
        } else if let Some(version) = new_versions.get(&channel) {
            check_text("channel name", &channel, 0, MAX_ID)?;
            check_text("channel version", version, 0, MAX_ID)?;
            let (kind, data) = serde.dumps_typed(&value)?;
            blobs.channels.push(channel);
            blobs.versions.push(version.clone());
            blobs.types.push(kind);
            blobs.blobs.push(Some(data));
        }
    }
    stored.channel_values = kept;
    let document = serde_json::to_value(&stored).map_err(corrupt)?;
    check_json(&document)?;
    Ok((document, blobs))
}

/// Stores a checkpoint with `statement` ([`PUT`] or [`PUT_IF_ABSENT`]).
#[allow(clippy::too_many_arguments)]
async fn store_checkpoint(
    client: &impl GenericClient,
    statement: &str,
    serde: &dyn Serializer,
    thread_id: &str,
    ns: &str,
    checkpoint: &Checkpoint,
    parent: Option<&str>,
    metadata: &CheckpointMetadata,
    new_versions: &ChannelVersions,
) -> Result<()> {
    check_key(thread_id, ns)?;
    check_text("checkpoint id", &checkpoint.id, 0, MAX_ID)?;
    if let Some(parent) = parent {
        check_no_nul("parent checkpoint id", parent)?;
    }
    let metadata = serde_json::to_value(metadata).map_err(corrupt)?;
    check_json(&metadata)?;
    let (document, blobs) = split_checkpoint(serde, checkpoint, new_versions)?;
    let statement = client.prepare_cached(statement).await.map_err(database)?;
    client
        .execute(
            &statement,
            &[
                &thread_id,
                &ns,
                &checkpoint.id,
                &parent,
                &document,
                &metadata,
                &blobs.channels,
                &blobs.versions,
                &blobs.types,
                &blobs.blobs,
            ],
        )
        .await
        .map_err(database)?;
    Ok(())
}

/// A write row: index, channel, type, bytes.
type WriteRow = (i32, String, String, Vec<u8>);

/// Stores writes of one task; `replace` upserts, otherwise rows already
/// stored are kept. Rows with the same index keep the last one when
/// replacing and the first one otherwise, as Python's `executemany` does.
#[allow(clippy::too_many_arguments)]
async fn store_writes(
    client: &impl GenericClient,
    thread_id: &str,
    ns: &str,
    checkpoint_id: &str,
    task_id: &str,
    task_path: &str,
    rows: Vec<WriteRow>,
    replace: bool,
) -> Result<()> {
    check_key(thread_id, ns)?;
    check_text("checkpoint id", checkpoint_id, 0, MAX_ID)?;
    check_text("task id", task_id, 0, MAX_ID)?;
    check_no_nul("task path", task_path)?;
    let mut unique: BTreeMap<i32, WriteRow> = BTreeMap::new();
    for row in rows {
        check_no_nul("channel name", &row.1)?;
        if replace || !unique.contains_key(&row.0) {
            unique.insert(row.0, row);
        }
    }
    if unique.is_empty() {
        return Ok(());
    }
    let (mut idx, mut channels, mut types, mut blobs) = (vec![], vec![], vec![], vec![]);
    for (i, channel, kind, blob) in unique.into_values() {
        idx.push(i);
        channels.push(channel);
        types.push(kind);
        blobs.push(blob);
    }
    let action = if replace { UPSERT_WRITES_ACTION } else { INSERT_WRITES_ACTION };
    let statement =
        client.prepare_cached(&format!("{INSERT_WRITES} {action}")).await.map_err(database)?;
    client
        .execute(
            &statement,
            &[
                &thread_id,
                &ns,
                &checkpoint_id,
                &task_id,
                &task_path,
                &idx,
                &channels,
                &types,
                &blobs,
            ],
        )
        .await
        .map_err(database)?;
    Ok(())
}

fn sql_index(idx: i64) -> i32 {
    i32::try_from(idx).unwrap_or(if idx < 0 { i32::MIN } else { i32::MAX })
}

/// Whether a table of this name is on the search path.
async fn table_exists(client: &impl GenericClient, name: &str) -> Result<bool> {
    client
        .query_one("SELECT to_regclass($1) IS NOT NULL", &[&name])
        .await
        .map_err(database)?
        .try_get(0)
        .map_err(database)
}

/// Converts the tables of earlier versions of this crate,
/// `langgraph_checkpoints` (one JSON document per checkpoint) and
/// `langgraph_progress` (the progress of each task), with
/// [`legacy::upgrade`], keeping rows already in Python's tables, then drops
/// them and their entry in `langgraph_migrations`.
async fn convert_legacy(client: &impl GenericClient, serde: &dyn Serializer) -> Result<()> {
    if !table_exists(client, "langgraph_checkpoints").await? {
        return Ok(());
    }
    let progress = if table_exists(client, "langgraph_progress").await? {
        "SELECT jsonb_object_agg(p.task_id, p.body) FROM langgraph_progress p
         WHERE p.thread_id = c.thread_id AND p.namespace = c.namespace AND p.checkpoint_id = c.id"
    } else {
        "SELECT NULL::jsonb"
    };
    let query = format!(
        "SELECT c.seq, c.thread_id, c.namespace, c.body, ({progress})
         FROM langgraph_checkpoints c WHERE c.seq > $1 ORDER BY c.seq LIMIT $2"
    );
    let mut after = 0_i64;
    loop {
        let rows = client.query(&query, &[&after, &LEGACY_BATCH]).await.map_err(database)?;
        let Some(last) = rows.last() else { break };
        after = last.try_get(0).map_err(database)?;
        for row in &rows {
            let thread_id: String = row.try_get(1).map_err(database)?;
            let ns: String = row.try_get(2).map_err(database)?;
            let body: Value = row.try_get(3).map_err(database)?;
            let progress: Option<Value> = row.try_get(4).map_err(database)?;
            let progress: BTreeMap<String, Value> = match progress {
                Some(Value::Object(map)) => map.into_iter().collect(),
                _ => BTreeMap::new(),
            };
            let up = legacy::upgrade(&body, &progress, &ns)?;
            let versions = up.checkpoint.channel_versions.clone();
            store_checkpoint(
                client,
                PUT_IF_ABSENT,
                serde,
                &thread_id,
                &ns,
                &up.checkpoint,
                up.parent_id.as_deref(),
                &up.metadata,
                &versions,
            )
            .await?;
            let mut by_task: BTreeMap<(String, String), Vec<WriteRow>> = BTreeMap::new();
            for write in up.writes {
                let (kind, data) = serde.dumps_typed(&write.value)?;
                by_task.entry((write.task_id, write.task_path)).or_default().push((
                    sql_index(write.idx),
                    write.channel,
                    kind,
                    data,
                ));
            }
            for ((task_id, task_path), rows) in by_task {
                store_writes(
                    client,
                    &thread_id,
                    &ns,
                    &up.checkpoint.id,
                    &task_id,
                    &task_path,
                    rows,
                    false,
                )
                .await?;
            }
        }
    }
    client
        .batch_execute("DROP TABLE IF EXISTS langgraph_progress; DROP TABLE langgraph_checkpoints;")
        .await
        .map_err(database)?;
    if table_exists(client, "langgraph_migrations").await? {
        client
            .execute("DELETE FROM langgraph_migrations WHERE component = 'checkpoints'", &[])
            .await
            .map_err(database)?;
    }
    Ok(())
}

/// Whether Python's `put_writes` replaces: every channel is in
/// `WRITES_IDX_MAP`.
fn all_special(writes: &[(String, Value)]) -> bool {
    writes
        .iter()
        .all(|(channel, _)| [ERROR, SCHEDULED, INTERRUPT, RESUME].contains(&channel.as_str()))
}

/// A query parameter.
type Param = Box<dyn ToSql + Sync + Send>;

/// Python `_search_where`: the `WHERE` clause of `list` and its parameters.
fn search_where(
    config: Option<&CheckpointConfig>,
    options: &ListOptions,
) -> Result<(String, Vec<Param>)> {
    let mut wheres = Vec::new();
    let mut params: Vec<Param> = Vec::new();
    let mut push = |condition: &str, param: Param, params: &mut Vec<Param>| {
        params.push(param);
        wheres.push(format!("{condition} ${}", params.len()));
    };
    if let Some(config) = config {
        push("c.thread_id =", Box::new(config.thread_id.clone()), &mut params);
        if let Some(ns) = &config.checkpoint_ns {
            push("c.checkpoint_ns =", Box::new(ns.clone()), &mut params);
        }
        if let Some(id) = &config.checkpoint_id {
            push("c.checkpoint_id =", Box::new(id.clone()), &mut params);
        }
    }
    if let Some(filter) = options.filter.as_ref().filter(|f| !f.is_empty()) {
        let filter = Value::Object(filter.clone());
        check_json(&filter)?;
        push("c.metadata @>", Box::new(filter), &mut params);
    }
    if let Some(before) = options.before.as_ref().and_then(|b| b.checkpoint_id.clone()) {
        push("c.checkpoint_id <", Box::new(before), &mut params);
    }
    let clause =
        if wheres.is_empty() { String::new() } else { format!("WHERE {}", wheres.join(" AND ")) };
    Ok((clause, params))
}

/// Whether a read with this config can find anything.
fn readable(config: &CheckpointConfig) -> bool {
    check_text("thread_id", &config.thread_id, 1, MAX_THREAD_ID).is_ok()
        && config
            .checkpoint_ns
            .as_deref()
            .is_none_or(|ns| check_text("namespace", ns, 0, MAX_NAMESPACE).is_ok())
        && config.checkpoint_id.as_deref().is_none_or(|id| !id.contains('\0'))
}

#[async_trait]
impl CheckpointSaver for PostgresSaver {
    async fn get_tuple(&self, config: &CheckpointConfig) -> Result<Option<CheckpointTuple>> {
        if !readable(config) {
            return Ok(None);
        }
        let ns = config.ns();
        let found = match &config.checkpoint_id {
            Some(id) => {
                self.select(
                    "WHERE c.thread_id = $1 AND c.checkpoint_ns = $2 AND c.checkpoint_id = $3",
                    &[&config.thread_id, &ns, id],
                )
                .await?
            }
            None => {
                self.select(
                    "WHERE c.thread_id = $1 AND c.checkpoint_ns = $2
                     ORDER BY c.checkpoint_id DESC LIMIT 1",
                    &[&config.thread_id, &ns],
                )
                .await?
            }
        };
        Ok(found.into_iter().next())
    }

    async fn list(
        &self,
        config: Option<&CheckpointConfig>,
        options: &ListOptions,
    ) -> Result<Vec<CheckpointTuple>> {
        if options.is_empty_page() || config.is_some_and(|c| !readable(c)) {
            return Ok(Vec::new());
        }
        let (mut clause, mut params) = search_where(config, options)?;
        clause.push_str(" ORDER BY c.checkpoint_id DESC");
        if let Some(limit) = options.limit {
            params.push(Box::new(i64::try_from(limit).unwrap_or(i64::MAX)));
            clause.push_str(&format!(" LIMIT ${}", params.len()));
        }
        let refs: Vec<&(dyn ToSql + Sync)> =
            params.iter().map(|p| p.as_ref() as &(dyn ToSql + Sync)).collect();
        self.select(&clause, &refs).await
    }

    async fn put(
        &self,
        config: &CheckpointConfig,
        checkpoint: &Checkpoint,
        metadata: &CheckpointMetadata,
        new_versions: &ChannelVersions,
    ) -> Result<CheckpointConfig> {
        let ns = config.ns();
        let client = self.client().await?;
        store_checkpoint(
            &client,
            PUT,
            self.serde.as_ref(),
            &config.thread_id,
            ns,
            checkpoint,
            config.checkpoint_id.as_deref(),
            metadata,
            new_versions,
        )
        .await?;
        Ok(CheckpointConfig {
            thread_id: config.thread_id.clone(),
            checkpoint_ns: Some(ns.to_owned()),
            checkpoint_id: Some(checkpoint.id.clone()),
        })
    }

    async fn put_writes(
        &self,
        config: &CheckpointConfig,
        writes: &[(String, Value)],
        task_id: &str,
        task_path: &str,
    ) -> Result<()> {
        let id = config
            .checkpoint_id
            .as_deref()
            .ok_or_else(|| Error::InvalidInput("writes need a checkpoint id".into()))?;
        let mut rows = Vec::with_capacity(writes.len());
        for (idx, (channel, value)) in writes.iter().enumerate() {
            let (kind, data) = self.serde.dumps_typed(value)?;
            rows.push((sql_index(write_index(channel, idx)), channel.clone(), kind, data));
        }
        let client = self.client().await?;
        store_writes(
            &client,
            &config.thread_id,
            config.ns(),
            id,
            task_id,
            task_path,
            rows,
            all_special(writes),
        )
        .await
    }

    async fn delete_thread(&self, thread_id: &str) -> Result<()> {
        if check_text("thread_id", thread_id, 1, MAX_THREAD_ID).is_err() {
            return Ok(());
        }
        let client = self.client().await?;
        let statement = client.prepare_cached(DELETE_THREAD).await.map_err(database)?;
        client.execute(&statement, &[&thread_id]).await.map_err(database)?;
        Ok(())
    }

    /// Deletes the checkpoints whose metadata has one of `run_ids` as
    /// `run_id`, in every thread and namespace, with their writes and the
    /// blobs no other checkpoint of their namespace uses, in one
    /// transaction.
    async fn delete_for_runs(&self, run_ids: &[String]) -> Result<()> {
        if run_ids.is_empty() {
            return Ok(());
        }
        let mut client = self.client().await?;
        let transaction = client.transaction().await.map_err(database)?;
        let rows = transaction.query(RUN_CHECKPOINTS, &[&run_ids]).await.map_err(database)?;
        let (mut threads, mut namespaces, mut ids) = (Vec::new(), Vec::new(), Vec::new());
        for row in &rows {
            threads.push(row.try_get::<_, String>(0).map_err(database)?);
            namespaces.push(row.try_get::<_, String>(1).map_err(database)?);
            ids.push(row.try_get::<_, String>(2).map_err(database)?);
        }
        if !ids.is_empty() {
            transaction
                .execute(RUN_WRITES, &[&threads, &namespaces, &ids])
                .await
                .map_err(database)?;
            let pairs: BTreeSet<(String, String)> = threads.into_iter().zip(namespaces).collect();
            let (threads, namespaces): (Vec<String>, Vec<String>) = pairs.into_iter().unzip();
            transaction.execute(RUN_BLOBS, &[&threads, &namespaces]).await.map_err(database)?;
        }
        transaction.commit().await.map_err(database)
    }

    /// Copies every checkpoint, blob and write of a thread, in all
    /// namespaces, to another thread, in one transaction. A source without
    /// checkpoints copies nothing.
    async fn copy_thread(&self, source_thread_id: &str, target_thread_id: &str) -> Result<()> {
        check_key(target_thread_id, "")?;
        let mut client = self.client().await?;
        let transaction = client.transaction().await.map_err(database)?;
        for sql in COPY_THREAD {
            transaction
                .execute(*sql, &[&source_thread_id, &target_thread_id])
                .await
                .map_err(database)?;
        }
        transaction.commit().await.map_err(database)
    }

    /// Python `prune`. [`PruneStrategy::Delete`] removes every checkpoint,
    /// write and blob of the threads in one transaction.
    /// [`PruneStrategy::KeepLatest`] keeps the latest checkpoint of each
    /// namespace (and its parent when it predates format 4 and has pending
    /// sends), with its writes and the blobs it references, and deletes the
    /// rest; a kept checkpoint whose parent is deleted is left without one. A
    /// subgraph call's namespace (with a `:`) is deleted whole once the root
    /// checkpoint it started from is saved and not kept. Each thread is
    /// pruned in its own `REPEATABLE READ` transaction; one that another
    /// transaction changes meanwhile fails with a retryable error, leaving the
    /// threads before it pruned. As in Python, `KeepLatest` refuses threads
    /// that use a `DeltaChannel`: if any does, nothing is pruned.
    async fn prune(&self, thread_ids: &[String], strategy: PruneStrategy) -> Result<()> {
        if thread_ids.is_empty() {
            return Ok(());
        }
        let mut client = self.client().await?;
        match strategy {
            PruneStrategy::Delete => {
                let transaction = client.transaction().await.map_err(database)?;
                for sql in PRUNE_DELETE_THREADS {
                    transaction.execute(*sql, &[&thread_ids]).await.map_err(database)?;
                }
                transaction.commit().await.map_err(database)
            }
            PruneStrategy::KeepLatest => {
                refuse_delta(&client, thread_ids).await?;
                for thread_id in thread_ids {
                    let transaction = client
                        .build_transaction()
                        .isolation_level(IsolationLevel::RepeatableRead)
                        .start()
                        .await
                        .map_err(database)?;
                    // Catches a thread that started using a DeltaChannel
                    // after the check of the batch.
                    refuse_delta(&transaction, std::slice::from_ref(thread_id)).await?;
                    keep_latest(&transaction, thread_id).await?;
                    transaction.commit().await.map_err(database)?;
                }
                Ok(())
            }
        }
    }
}

/// Python `_refuse_delta_threads`: `keep_latest` rebuilds nothing, so it
/// refuses threads that use a `DeltaChannel`.
async fn refuse_delta(client: &impl GenericClient, thread_ids: &[String]) -> Result<()> {
    let rows = client.query(PRUNE_DELTA_THREADS, &[&thread_ids]).await.map_err(database)?;
    let threads =
        rows.iter().map(|row| row.try_get(0).map_err(database)).collect::<Result<Vec<String>>>()?;
    langgraph_checkpoint::checkpoint::maintenance::refuse_delta(threads)
}

/// Python `_keep_latest` for one thread, without its `DeltaChannel` check.
async fn keep_latest(client: &impl GenericClient, thread_id: &str) -> Result<()> {
    let heads = client.query(PRUNE_HEADS, &[&thread_id, &TASKS]).await.map_err(database)?;
    let mut kept: BTreeMap<String, Vec<String>> = BTreeMap::new();
    let mut roots = Vec::new();
    for head in &heads {
        let ns: String = head.try_get(0).map_err(database)?;
        let id: String = head.try_get(1).map_err(database)?;
        let sends_parent: Option<String> = head.try_get(2).map_err(database)?;
        let root: Option<String> = head.try_get(3).map_err(database)?;
        let root_saved: bool = head.try_get(4).map_err(database)?;
        roots.push((ns.clone(), root, root_saved));
        kept.insert(ns, std::iter::once(id).chain(sends_parent).collect());
    }
    let root_kept = kept.get("").cloned().unwrap_or_default();
    let calls: BTreeSet<String> = roots
        .into_iter()
        .filter(|(ns, root, saved)| {
            ns.contains(':') && *saved && root.as_ref().is_some_and(|r| !root_kept.contains(r))
        })
        .map(|(ns, _, _)| ns)
        .collect();
    if !calls.is_empty() {
        let calls: Vec<&String> = calls.iter().collect();
        for sql in PRUNE_SUBGRAPH_CALLS {
            client.execute(*sql, &[&thread_id, &calls]).await.map_err(database)?;
        }
    }
    for (ns, ids) in &kept {
        if calls.contains(ns) {
            continue;
        }
        let unkept: Vec<String> = client
            .query(PRUNE_UNKEPT, &[&thread_id, ns, ids])
            .await
            .map_err(database)?
            .iter()
            .map(|row| row.try_get(0))
            .collect::<std::result::Result<_, _>>()
            .map_err(database)?;
        if !unkept.is_empty() {
            client.execute(PRUNE_WRITES, &[&thread_id, ns, &unkept]).await.map_err(database)?;
        }
        let freed = channel_versions(
            client.query(PRUNE_CHECKPOINTS, &[&thread_id, ns, ids]).await.map_err(database)?,
        )?;
        client.execute(PRUNE_PARENTS, &[&thread_id, ns, ids]).await.map_err(database)?;
        if freed.is_empty() {
            continue;
        }
        let referenced = channel_versions(
            client.query(PRUNE_REFERENCED_BLOBS, &[&thread_id, ns]).await.map_err(database)?,
        )?;
        // Python `_garbage_blobs`.
        let mut garbage: BTreeMap<String, Vec<String>> = BTreeMap::new();
        for (channel, version) in freed.difference(&referenced) {
            garbage.entry(channel.clone()).or_default().push(version.clone());
        }
        for (channel, versions) in garbage {
            client
                .execute(PRUNE_BLOBS, &[&thread_id, ns, &channel, &versions])
                .await
                .map_err(database)?;
        }
    }
    Ok(())
}

fn channel_versions(rows: Vec<tokio_postgres::Row>) -> Result<BTreeSet<(String, String)>> {
    rows.iter()
        .map(|row| Ok((row.try_get(0).map_err(database)?, row.try_get(1).map_err(database)?)))
        .collect()
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used)]

    use serde_json::json;

    use super::*;

    #[test]
    fn keys_are_checked() {
        assert!(check_key("t", "").is_ok());
        assert!(check_key(&"x".repeat(255), &"n".repeat(MAX_NAMESPACE)).is_ok());
        assert!(check_key("", "").is_err());
        assert!(check_key(&"x".repeat(256), "").is_err());
        assert!(check_key("a\u{0}", "").is_err());
        assert!(check_key("t", &"n".repeat(MAX_NAMESPACE + 1)).is_err());
    }

    #[test]
    fn primitives_stay_inline_like_python() {
        let mut checkpoint = Checkpoint::empty();
        for (channel, value) in [
            ("null", json!(null)),
            ("text", json!("ğ")),
            ("nul", json!("a\u{0}b")),
            ("int", json!(u64::MAX)),
            ("float", json!(1.5)),
            ("bool", json!(true)),
            ("list", json!([1])),
            ("map", json!({"k": 1})),
            ("old", json!({"k": 2})),
        ] {
            checkpoint.channel_values.insert(channel.into(), value);
            checkpoint.channel_versions.insert(channel.into(), next_version(None));
        }
        let mut new_versions = checkpoint.channel_versions.clone();
        new_versions.remove("old");
        let (document, blobs) =
            split_checkpoint(&JsonPlusSerializer, &checkpoint, &new_versions).unwrap();
        let mut inline: Vec<&String> =
            document["channel_values"].as_object().unwrap().keys().collect();
        inline.sort();
        assert_eq!(inline, ["bool", "float", "int", "null", "text"]);
        let mut channels = blobs.channels.clone();
        channels.sort();
        assert_eq!(channels, ["list", "map", "nul"]);
        assert!(blobs.types.iter().all(|t| t == "msgpack"));
    }

    #[test]
    fn list_filters_like_python() {
        let config = CheckpointConfig { checkpoint_ns: None, ..CheckpointConfig::new("t") };
        let options = ListOptions {
            filter: json!({"source": "loop"}).as_object().cloned(),
            before: Some(CheckpointConfig::new("t").with_checkpoint_id("b")),
            limit: None,
        };
        let (clause, params) = search_where(Some(&config), &options).unwrap();
        assert_eq!(clause, "WHERE c.thread_id = $1 AND c.metadata @> $2 AND c.checkpoint_id < $3");
        assert_eq!(params.len(), 3);
        assert_eq!(search_where(None, &ListOptions::default()).unwrap().0, "");
        let nul = ListOptions { filter: json!({"a": "\u{0}"}).as_object().cloned(), ..options };
        assert!(search_where(None, &nul).is_err());
    }

    #[test]
    fn indexes_fit_postgres_integers() {
        assert_eq!(sql_index(-3), -3);
        assert_eq!(sql_index(i64::MAX), i32::MAX);
    }
}
