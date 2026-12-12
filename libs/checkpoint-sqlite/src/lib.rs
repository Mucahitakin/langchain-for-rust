//! Durable checkpoints, long-term memory and node caches in a SQLite file.
//! Python `langgraph.checkpoint.sqlite` and `langgraph.cache.sqlite`.
//!
//! [`SqliteSaver`], [`SqliteStore`] and [`SqliteCache`] may share one file.
//! The saver and the cache use the tables of their Python counterparts, so
//! a file can be read by either language:
//!
//! | Table         | Columns                                                                                                   | Written by      |
//! |---------------|-----------------------------------------------------------------------------------------------------------|-----------------|
//! | `checkpoints` | `thread_id`, `checkpoint_ns`, `checkpoint_id`, `parent_checkpoint_id`, `type`, `checkpoint`, `metadata` | [`SqliteSaver`] |
//! | `writes`      | `thread_id`, `checkpoint_ns`, `checkpoint_id`, `task_id`, `task_path`, `idx`, `channel`, `type`, `value` | [`SqliteSaver`] |
//! | `cache`       | `ns`, `key`, `expiry`, `encoding`, `val`                                                                  | [`SqliteCache`] |
//! | `store_items`, `store_vectors` | see [`SqliteStore`]                                                                      | [`SqliteStore`] |
//!
//! As in Python:
//!
//! * a checkpoint is stored whole, with its channel values, as the
//!   `type` and bytes of [`Serializer::dumps_typed`] (MessagePack by
//!   default); there is no separate table of channel values;
//! * metadata is stored as JSON text, so that `list` can filter it with
//!   `json_extract`; filter keys may only contain letters, digits, `_`, `.`
//!   and `-`;
//! * a write is stored under the index of [`write_index`]; a batch of writes
//!   that are all special (`__error__`, `__interrupt__`, ...) replaces what
//!   is stored, any other batch keeps values already stored;
//! * checkpoints are ordered by identifier, newest first.
//!
//! Files written by earlier versions of this crate, which kept checkpoints as
//! JSON documents in other tables, are converted the first time a saver
//! uses them, in one transaction; see [`legacy`].
//!
//! The file is not encrypted; keep it where only the application can read it.

mod cache;
mod store;

pub use cache::SqliteCache;
pub use store::SqliteStore;

use std::collections::BTreeMap;
use std::fmt;
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, PoisonError};
use std::time::Duration;

use async_trait::async_trait;
use langchain_core::{Error, Result};
use langgraph_checkpoint::checkpoint::legacy;
use langgraph_checkpoint::checkpoint::maintenance::{self, Stored};
use langgraph_checkpoint::{
    ChannelVersions, Checkpoint, CheckpointConfig, CheckpointMetadata, CheckpointSaver,
    CheckpointTuple, ERROR, INTERRUPT, JsonPlusSerializer, ListOptions, PendingWrite,
    PruneStrategy, RESUME, SCHEDULED, Serializer, TASKS, write_index,
};
use rusqlite::types::{Value as SqlValue, ValueRef};
use rusqlite::{Connection, OptionalExtension, Row, Transaction, TransactionBehavior, params};
use serde_json::Value;

/// Python `SqliteSaver.setup()`, unchanged.
const SCHEMA: &str = "
CREATE TABLE IF NOT EXISTS checkpoints (
    thread_id TEXT NOT NULL,
    checkpoint_ns TEXT NOT NULL DEFAULT '',
    checkpoint_id TEXT NOT NULL,
    parent_checkpoint_id TEXT,
    type TEXT,
    checkpoint BLOB,
    metadata BLOB,
    PRIMARY KEY (thread_id, checkpoint_ns, checkpoint_id)
);
CREATE TABLE IF NOT EXISTS writes (
    thread_id TEXT NOT NULL,
    checkpoint_ns TEXT NOT NULL DEFAULT '',
    checkpoint_id TEXT NOT NULL,
    task_id TEXT NOT NULL,
    task_path TEXT NOT NULL DEFAULT '',
    idx INTEGER NOT NULL,
    channel TEXT NOT NULL,
    type TEXT,
    value BLOB,
    PRIMARY KEY (thread_id, checkpoint_ns, checkpoint_id, task_id, idx)
);";

const COLUMNS: &str =
    "thread_id, checkpoint_ns, checkpoint_id, parent_checkpoint_id, type, checkpoint, metadata";

const INSERT_CHECKPOINT: &str = "INSERT OR REPLACE INTO checkpoints
    (thread_id, checkpoint_ns, checkpoint_id, parent_checkpoint_id, type, checkpoint, metadata)
    VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7)";

const WRITE_COLUMNS: &str =
    "INTO writes (thread_id, checkpoint_ns, checkpoint_id, task_id, task_path, idx, channel, type, value)
     VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9)";

/// Stores checkpoints in SQLite with the tables of Python's `SqliteSaver`.
/// Cloning shares the connection.
#[derive(Clone)]
pub struct SqliteSaver {
    connection: Arc<Mutex<Connection>>,
    serde: Arc<dyn Serializer>,
    /// Whether the tables exist and older data is converted. Python
    /// `is_setup`; read and set only while holding the connection.
    ready: Arc<AtomicBool>,
}

impl fmt::Debug for SqliteSaver {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("SqliteSaver").finish_non_exhaustive()
    }
}

impl SqliteSaver {
    /// Opens or creates a database file. Python
    /// `SqliteSaver.from_conn_string(path)`.
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        Self::setup(Connection::open(path).map_err(database)?)
    }

    /// Creates a database that disappears with the saver. Python
    /// `from_conn_string(":memory:")`.
    pub fn in_memory() -> Result<Self> {
        Self::setup(Connection::open_in_memory().map_err(database)?)
    }

    /// Serializes checkpoints and writes with `serde` instead of
    /// MessagePack. Python `serde=`. Call it before the first use: data
    /// converted from the old format is written with it.
    #[must_use]
    pub fn with_serde(mut self, serde: Arc<dyn Serializer>) -> Self {
        self.serde = serde;
        self
    }

    fn setup(connection: Connection) -> Result<Self> {
        Ok(Self {
            connection: prepare(connection, "")?,
            serde: Arc::new(JsonPlusSerializer),
            ready: Arc::new(AtomicBool::new(false)),
        })
    }

    /// Runs `query` after creating the tables if needed.
    async fn run<T: Send + 'static>(
        &self,
        query: impl FnOnce(&mut Connection, &dyn Serializer) -> Result<T> + Send + 'static,
    ) -> Result<T> {
        let (serde, ready) = (Arc::clone(&self.serde), Arc::clone(&self.ready));
        run(&self.connection, move |connection| {
            if !ready.load(Ordering::Acquire) {
                create_tables(connection, serde.as_ref())?;
                ready.store(true, Ordering::Release);
            }
            query(connection, serde.as_ref())
        })
        .await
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

fn corrupt(error: impl std::fmt::Display) -> Error {
    Error::Parse(format!("stored checkpoint is not readable: {error}"))
}

fn has_column(connection: &Connection, table: &str, column: &str) -> Result<bool> {
    connection
        .query_row(
            "SELECT 1 FROM pragma_table_info(?1) WHERE name = ?2",
            params![table, column],
            |_| Ok(()),
        )
        .optional()
        .map(|found| found.is_some())
        .map_err(database)
}

/// Python `setup()`: creates the tables, adds `task_path` to `writes`
/// tables of older Python versions, and converts the tables of earlier
/// versions of this crate.
fn create_tables(connection: &mut Connection, serde: &dyn Serializer) -> Result<()> {
    if has_column(connection, "checkpoints", "body")? {
        let transaction = connection
            .transaction_with_behavior(TransactionBehavior::Immediate)
            .map_err(database)?;
        // Another process may have converted it while this one waited.
        if has_column(&transaction, "checkpoints", "body")? {
            convert_legacy(&transaction, serde)?;
        }
        transaction.commit().map_err(database)?;
    }
    connection.execute_batch(SCHEMA).map_err(database)?;
    if !has_column(connection, "writes", "task_path")? {
        connection
            .execute("ALTER TABLE writes ADD COLUMN task_path TEXT NOT NULL DEFAULT ''", [])
            .map_err(database)?;
    }
    Ok(())
}

/// Moves the old tables (`checkpoints` with JSON `body` documents and
/// `progress` with the progress of each task) out of the way, creates
/// Python's tables, converts every old checkpoint with [`legacy::upgrade`]
/// and drops the old tables.
fn convert_legacy(transaction: &Transaction<'_>, serde: &dyn Serializer) -> Result<()> {
    let has_progress = has_column(transaction, "progress", "body")?;
    transaction
        .execute_batch("ALTER TABLE checkpoints RENAME TO legacy_checkpoints;")
        .map_err(database)?;
    if has_progress {
        transaction
            .execute_batch("ALTER TABLE progress RENAME TO legacy_progress;")
            .map_err(database)?;
    }
    transaction.execute_batch(SCHEMA).map_err(database)?;

    let mut progress: BTreeMap<(String, String, String), BTreeMap<String, Value>> = BTreeMap::new();
    if has_progress {
        let mut query = transaction
            .prepare(
                "SELECT thread_id, namespace, checkpoint_id, task_id, body FROM legacy_progress",
            )
            .map_err(database)?;
        let rows = query
            .query_map([], |row| {
                Ok((
                    (row.get::<_, String>(0)?, row.get::<_, String>(1)?, row.get::<_, String>(2)?),
                    row.get::<_, String>(3)?,
                    row.get::<_, String>(4)?,
                ))
            })
            .and_then(Iterator::collect::<rusqlite::Result<Vec<_>>>)
            .map_err(database)?;
        for (checkpoint, task, body) in rows {
            let body = serde_json::from_str(&body).map_err(corrupt)?;
            progress.entry(checkpoint).or_default().insert(task, body);
        }
    }

    let mut query = transaction
        .prepare("SELECT thread_id, namespace, body FROM legacy_checkpoints ORDER BY seq")
        .map_err(database)?;
    let rows = query
        .query_map([], |row| {
            Ok((row.get::<_, String>(0)?, row.get::<_, String>(1)?, row.get::<_, String>(2)?))
        })
        .and_then(Iterator::collect::<rusqlite::Result<Vec<_>>>)
        .map_err(database)?;
    let no_progress = BTreeMap::new();
    for (thread_id, ns, body) in rows {
        let document: Value = serde_json::from_str(&body).map_err(corrupt)?;
        let id = document.get("id").and_then(Value::as_str).unwrap_or_default().to_owned();
        let key = (thread_id.clone(), ns.clone(), id);
        let up = legacy::upgrade(&document, progress.get(&key).unwrap_or(&no_progress), &ns)?;
        let (kind, data) = dump_checkpoint(serde, &up.checkpoint)?;
        transaction
            .execute(
                INSERT_CHECKPOINT,
                params![
                    thread_id,
                    ns,
                    up.checkpoint.id,
                    up.parent_id,
                    kind,
                    data,
                    dump_metadata(&up.metadata)?
                ],
            )
            .map_err(database)?;
        for write in up.writes {
            let (kind, data) = serde.dumps_typed(&write.value)?;
            transaction
                .execute(
                    &format!("INSERT OR REPLACE {WRITE_COLUMNS}"),
                    params![
                        thread_id,
                        ns,
                        up.checkpoint.id,
                        write.task_id,
                        write.task_path,
                        write.idx,
                        write.channel,
                        kind,
                        data
                    ],
                )
                .map_err(database)?;
        }
    }
    drop(query);
    transaction
        .execute_batch("DROP TABLE legacy_checkpoints; DROP TABLE IF EXISTS legacy_progress;")
        .map_err(database)
}

fn dump_checkpoint(serde: &dyn Serializer, checkpoint: &Checkpoint) -> Result<(String, Vec<u8>)> {
    serde.dumps_typed(&serde_json::to_value(checkpoint).map_err(corrupt)?)
}

/// Metadata as JSON bytes, like Python's `json.dumps(..., ensure_ascii=False)`.
fn dump_metadata(metadata: &CheckpointMetadata) -> Result<Vec<u8>> {
    let value = langchain_core::utils::python::to_value(metadata).map_err(corrupt)?;
    if langchain_core::utils::python::has_non_finite(&value) {
        return Ok(langchain_core::utils::python::json_dumps(&value).into_bytes());
    }
    serde_json::to_vec(&value).map_err(corrupt)
}

/// Bytes of a `BLOB` or `TEXT` column; Python's driver accepts both.
fn bytes(row: &Row<'_>, index: usize) -> rusqlite::Result<Option<Vec<u8>>> {
    Ok(match row.get_ref(index)? {
        ValueRef::Blob(data) | ValueRef::Text(data) => Some(data.to_vec()),
        _ => None,
    })
}

/// A row of `checkpoints`, not yet deserialized.
struct StoredCheckpoint {
    thread_id: String,
    ns: String,
    id: String,
    parent: Option<String>,
    kind: Option<String>,
    checkpoint: Option<Vec<u8>>,
    metadata: Option<Vec<u8>>,
}

impl StoredCheckpoint {
    fn read(row: &Row<'_>) -> rusqlite::Result<Self> {
        Ok(Self {
            thread_id: row.get(0)?,
            ns: row.get(1)?,
            id: row.get(2)?,
            parent: row.get(3)?,
            kind: row.get(4)?,
            checkpoint: bytes(row, 5)?,
            metadata: bytes(row, 6)?,
        })
    }

    /// Python's `CheckpointTuple(...)` with the pending writes of
    /// `pending_writes_sql`, in `writes_sort_key` order.
    fn tuple(self, connection: &Connection, serde: &dyn Serializer) -> Result<CheckpointTuple> {
        let writes = connection
            .prepare_cached(
                "SELECT task_id, channel, type, value FROM writes
                 WHERE thread_id = ?1 AND checkpoint_ns = ?2 AND checkpoint_id = ?3
                 ORDER BY task_path, task_id, idx",
            )
            .and_then(|mut q| {
                q.query_map(params![self.thread_id, self.ns, self.id], |row| {
                    Ok((
                        row.get::<_, String>(0)?,
                        row.get::<_, String>(1)?,
                        row.get::<_, Option<String>>(2)?,
                        bytes(row, 3)?,
                    ))
                })
                .and_then(Iterator::collect::<rusqlite::Result<Vec<_>>>)
            })
            .map_err(database)?;
        let pending_writes = writes
            .into_iter()
            .map(|(task, channel, kind, value)| -> Result<PendingWrite> {
                let kind = kind.as_deref().unwrap_or("null");
                Ok((task, channel, serde.loads_typed(kind, value.as_deref().unwrap_or_default())?))
            })
            .collect::<Result<_>>()?;
        let checkpoint = serde.loads_typed(
            self.kind.as_deref().unwrap_or("null"),
            self.checkpoint.as_deref().unwrap_or_default(),
        )?;
        let checkpoint: Checkpoint = serde_json::from_value(checkpoint).map_err(corrupt)?;
        let metadata = match &self.metadata {
            // Python's `json.loads`, which takes `NaN` and the infinities.
            Some(text) => {
                let text = std::str::from_utf8(text).map_err(corrupt)?;
                let value = langchain_core::output_parsers::loads_strict(text).map_err(corrupt)?;
                langchain_core::utils::python::from_value(value).map_err(corrupt)?
            }
            None => CheckpointMetadata::default(),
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

/// Python `_validate_filter_key`.
fn valid_filter_key(key: &str) -> bool {
    !key.is_empty()
        && key.bytes().all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'.' | b'-'))
}

/// Python `search_where`: the `WHERE` clause of `list` and its parameters.
fn search_where(
    config: Option<&CheckpointConfig>,
    options: &ListOptions,
) -> Result<(String, Vec<SqlValue>)> {
    let mut wheres = Vec::new();
    let mut values = Vec::new();
    if let Some(config) = config {
        wheres.push("thread_id = ?".to_owned());
        values.push(SqlValue::Text(config.thread_id.clone()));
        if let Some(ns) = &config.checkpoint_ns {
            wheres.push("checkpoint_ns = ?".to_owned());
            values.push(SqlValue::Text(ns.clone()));
        }
        if let Some(id) = &config.checkpoint_id {
            wheres.push("checkpoint_id = ?".to_owned());
            values.push(SqlValue::Text(id.clone()));
        }
    }
    for (key, value) in options.filter.iter().flatten() {
        if !valid_filter_key(key) {
            return Err(Error::InvalidInput(format!(
                "Invalid filter key: '{key}'. Filter keys must contain only alphanumeric \
                 characters, underscores, dots, and hyphens."
            )));
        }
        let (operator, value) = match value {
            Value::Null => ("IS", SqlValue::Null),
            Value::Bool(b) => ("=", SqlValue::Integer(i64::from(*b))),
            Value::Number(n) => match n.as_i64() {
                Some(i) => ("=", SqlValue::Integer(i)),
                None => ("=", SqlValue::Real(n.as_f64().unwrap_or(f64::NAN))),
            },
            Value::String(s) => ("=", SqlValue::Text(s.clone())),
            // `json_extract` returns objects and lists as compact JSON.
            other => ("=", SqlValue::Text(other.to_string())),
        };
        wheres.push(format!("json_extract(CAST(metadata AS TEXT), '$.{key}') {operator} ?"));
        values.push(value);
    }
    if let Some(before) = options.before.as_ref().and_then(|b| b.checkpoint_id.as_ref()) {
        wheres.push("checkpoint_id < ?".to_owned());
        values.push(SqlValue::Text(before.clone()));
    }
    let clause =
        if wheres.is_empty() { String::new() } else { format!("WHERE {}", wheres.join(" AND ")) };
    Ok((clause, values))
}

/// Whether Python's `put_writes` replaces: every channel is in
/// `WRITES_IDX_MAP`.
fn all_special(writes: &[(String, Value)]) -> bool {
    writes
        .iter()
        .all(|(channel, _)| [ERROR, SCHEDULED, INTERRUPT, RESUME].contains(&channel.as_str()))
}

#[async_trait]
impl CheckpointSaver for SqliteSaver {
    async fn get_tuple(&self, config: &CheckpointConfig) -> Result<Option<CheckpointTuple>> {
        let config = config.clone();
        self.run(move |connection, serde| {
            let ns = config.ns();
            let found = match &config.checkpoint_id {
                Some(id) => connection
                    .prepare_cached(&format!(
                        "SELECT {COLUMNS} FROM checkpoints
                         WHERE thread_id = ?1 AND checkpoint_ns = ?2 AND checkpoint_id = ?3"
                    ))
                    .and_then(|mut q| {
                        q.query_row(params![config.thread_id, ns, id], StoredCheckpoint::read)
                            .optional()
                    }),
                None => connection
                    .prepare_cached(&format!(
                        "SELECT {COLUMNS} FROM checkpoints
                         WHERE thread_id = ?1 AND checkpoint_ns = ?2
                         ORDER BY checkpoint_id DESC LIMIT 1"
                    ))
                    .and_then(|mut q| {
                        q.query_row(params![config.thread_id, ns], StoredCheckpoint::read)
                            .optional()
                    }),
            }
            .map_err(database)?;
            found.map(|stored| stored.tuple(connection, serde)).transpose()
        })
        .await
    }

    async fn list(
        &self,
        config: Option<&CheckpointConfig>,
        options: &ListOptions,
    ) -> Result<Vec<CheckpointTuple>> {
        let (mut clause, mut values) = search_where(config, options)?;
        clause = format!("SELECT {COLUMNS} FROM checkpoints {clause} ORDER BY checkpoint_id DESC");
        if let Some(limit) = options.limit {
            clause.push_str(" LIMIT ?");
            values.push(SqlValue::Integer(i64::try_from(limit).unwrap_or(i64::MAX)));
        }
        self.run(move |connection, serde| {
            let rows = connection
                .prepare(&clause)
                .and_then(|mut q| {
                    q.query_map(rusqlite::params_from_iter(values), StoredCheckpoint::read)
                        .and_then(Iterator::collect::<rusqlite::Result<Vec<_>>>)
                })
                .map_err(database)?;
            rows.into_iter().map(|stored| stored.tuple(connection, serde)).collect()
        })
        .await
    }

    async fn put(
        &self,
        config: &CheckpointConfig,
        checkpoint: &Checkpoint,
        metadata: &CheckpointMetadata,
        _new_versions: &ChannelVersions,
    ) -> Result<CheckpointConfig> {
        let saved = CheckpointConfig {
            thread_id: config.thread_id.clone(),
            checkpoint_ns: Some(config.ns().to_owned()),
            checkpoint_id: Some(checkpoint.id.clone()),
        };
        let parent = config.checkpoint_id.clone();
        let (checkpoint, metadata) = (checkpoint.clone(), dump_metadata(metadata)?);
        let (thread_id, ns) = (saved.thread_id.clone(), config.ns().to_owned());
        self.run(move |connection, serde| {
            let (kind, data) = dump_checkpoint(serde, &checkpoint)?;
            connection
                .prepare_cached(INSERT_CHECKPOINT)
                .and_then(|mut q| {
                    q.execute(params![thread_id, ns, checkpoint.id, parent, kind, data, metadata])
                })
                .map_err(database)?;
            Ok(())
        })
        .await?;
        Ok(saved)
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
            .clone()
            .ok_or_else(|| Error::InvalidInput("writes need a checkpoint id".into()))?;
        let verb = if all_special(writes) { "INSERT OR REPLACE" } else { "INSERT OR IGNORE" };
        let (thread_id, ns) = (config.thread_id.clone(), config.ns().to_owned());
        let (task_id, task_path, writes) =
            (task_id.to_owned(), task_path.to_owned(), writes.to_vec());
        self.run(move |connection, serde| {
            let transaction = connection.transaction().map_err(database)?;
            {
                let mut query = transaction
                    .prepare_cached(&format!("{verb} {WRITE_COLUMNS}"))
                    .map_err(database)?;
                for (idx, (channel, value)) in writes.iter().enumerate() {
                    let (kind, data) = serde.dumps_typed(value)?;
                    query
                        .execute(params![
                            thread_id,
                            ns,
                            id,
                            task_id,
                            task_path,
                            write_index(channel, idx),
                            channel,
                            kind,
                            data
                        ])
                        .map_err(database)?;
                }
            }
            transaction.commit().map_err(database)
        })
        .await
    }

    async fn delete_thread(&self, thread_id: &str) -> Result<()> {
        let thread_id = thread_id.to_owned();
        self.run(move |connection, _| {
            let transaction = connection.transaction().map_err(database)?;
            for table in ["checkpoints", "writes"] {
                transaction
                    .execute(&format!("DELETE FROM {table} WHERE thread_id = ?1"), [&thread_id])
                    .map_err(database)?;
            }
            transaction.commit().map_err(database)
        })
        .await
    }

    /// Deletes the checkpoints whose metadata has one of `run_ids` as
    /// `run_id`, in every thread and namespace, with their writes, in one
    /// transaction.
    async fn delete_for_runs(&self, run_ids: &[String]) -> Result<()> {
        if run_ids.is_empty() {
            return Ok(());
        }
        let run_ids = run_ids.to_vec();
        self.run(move |connection, _| {
            let transaction = connection
                .transaction_with_behavior(TransactionBehavior::Immediate)
                .map_err(database)?;
            let doomed: Vec<(String, String, String)> = {
                let mut query = transaction
                    .prepare(
                        "SELECT thread_id, checkpoint_ns, checkpoint_id FROM checkpoints
                         WHERE json_valid(metadata) AND json_extract(metadata, '$.run_id') = ?1",
                    )
                    .map_err(database)?;
                let mut doomed = Vec::new();
                for run in &run_ids {
                    let rows = query
                        .query_map([run], |row| Ok((row.get(0)?, row.get(1)?, row.get(2)?)))
                        .and_then(Iterator::collect::<rusqlite::Result<Vec<_>>>)
                        .map_err(database)?;
                    doomed.extend(rows);
                }
                doomed
            };
            delete_checkpoints(&transaction, &doomed)?;
            transaction.commit().map_err(database)
        })
        .await
    }

    /// Copies every checkpoint and write of a thread, in all namespaces, to
    /// another thread, in one transaction. A source without checkpoints
    /// copies nothing.
    async fn copy_thread(&self, source_thread_id: &str, target_thread_id: &str) -> Result<()> {
        let (source, target) = (source_thread_id.to_owned(), target_thread_id.to_owned());
        self.run(move |connection, _| {
            let transaction = connection
                .transaction_with_behavior(TransactionBehavior::Immediate)
                .map_err(database)?;
            transaction
                .execute(
                    "INSERT OR REPLACE INTO checkpoints (thread_id, checkpoint_ns, checkpoint_id,
                         parent_checkpoint_id, type, checkpoint, metadata)
                     SELECT ?2, checkpoint_ns, checkpoint_id, parent_checkpoint_id, type,
                         checkpoint, metadata
                     FROM checkpoints WHERE thread_id = ?1",
                    [&source, &target],
                )
                .map_err(database)?;
            transaction
                .execute(
                    "INSERT OR REPLACE INTO writes (thread_id, checkpoint_ns, checkpoint_id,
                         task_id, task_path, idx, channel, type, value)
                     SELECT ?2, checkpoint_ns, checkpoint_id, task_id, task_path, idx, channel,
                         type, value
                     FROM writes WHERE thread_id = ?1",
                    [&source, &target],
                )
                .map_err(database)?;
            transaction.commit().map_err(database)
        })
        .await
    }

    /// Python `PostgresSaver.prune`'s strategies, in one transaction:
    /// [`PruneStrategy::Delete`] deletes the threads;
    /// [`PruneStrategy::KeepLatest`] keeps the latest checkpoint of each
    /// namespace (see [`maintenance::keep_latest`]) with its writes, unsets
    /// the parent of a kept checkpoint whose parent goes, and refuses,
    /// pruning nothing, if a thread uses a `DeltaChannel`.
    async fn prune(&self, thread_ids: &[String], strategy: PruneStrategy) -> Result<()> {
        if thread_ids.is_empty() {
            return Ok(());
        }
        let thread_ids = thread_ids.to_vec();
        self.run(move |connection, serde| {
            let transaction =
                connection.transaction_with_behavior(TransactionBehavior::Immediate).map_err(database)?;
            if strategy == PruneStrategy::Delete {
                for table in ["checkpoints", "writes"] {
                    let sql = format!("DELETE FROM {table} WHERE thread_id = ?1");
                    for thread in &thread_ids {
                        transaction.execute(&sql, [thread]).map_err(database)?;
                    }
                }
                return transaction.commit().map_err(database);
            }
            let mut delta = Vec::new();
            let mut plans = Vec::new();
            for thread in &thread_ids {
                let rows = transaction
                    .prepare_cached(&format!("SELECT {COLUMNS} FROM checkpoints WHERE thread_id = ?1"))
                    .and_then(|mut q| {
                        q.query_map([thread], StoredCheckpoint::read)
                            .and_then(Iterator::collect::<rusqlite::Result<Vec<_>>>)
                    })
                    .map_err(database)?;
                let mut stored = Vec::with_capacity(rows.len());
                for row in rows {
                    let parent = row.parent.clone().filter(|p| !p.is_empty());
                    let ns = row.ns.clone();
                    let tuple = row.tuple(&transaction, serde)?;
                    if maintenance::uses_delta(&tuple.checkpoint, &tuple.metadata) {
                        delta.push(thread.clone());
                    }
                    stored.push(Stored::of(&ns, &tuple.checkpoint, &tuple.metadata, parent.as_deref()));
                }
                let mut sends = transaction
                    .prepare_cached(
                        "SELECT 1 FROM writes WHERE thread_id = ?1 AND checkpoint_ns = ?2
                         AND checkpoint_id = ?3 AND channel = ?4 LIMIT 1",
                    )
                    .map_err(database)?;
                let plan = maintenance::keep_latest(&stored, |ns, id| {
                    sends.exists(params![thread, ns, id, TASKS]).unwrap_or(false)
                });
                plans.push((thread.clone(), stored, plan));
            }
            maintenance::refuse_delta(delta)?;
            for (thread, stored, plan) in plans {
                for ns in &plan.calls {
                    for table in ["checkpoints", "writes"] {
                        transaction
                            .execute(
                                &format!("DELETE FROM {table} WHERE thread_id = ?1 AND checkpoint_ns = ?2"),
                                params![thread, ns],
                            )
                            .map_err(database)?;
                    }
                }
                let doomed: Vec<_> = stored
                    .iter()
                    .filter(|c| !plan.calls.contains(&c.ns) && !plan.keeps(&c.ns, &c.id))
                    .map(|c| (thread.clone(), c.ns.clone(), c.id.clone()))
                    .collect();
                delete_checkpoints(&transaction, &doomed)?;
                // Python `PRUNE_PARENTS_SQL`.
                for (ns, ids) in &plan.kept {
                    for id in ids {
                        transaction
                            .execute(
                                "UPDATE checkpoints SET parent_checkpoint_id = NULL
                                 WHERE thread_id = ?1 AND checkpoint_ns = ?2 AND checkpoint_id = ?3
                                 AND parent_checkpoint_id IS NOT NULL
                                 AND NOT EXISTS (SELECT 1 FROM checkpoints p
                                     WHERE p.thread_id = ?1 AND p.checkpoint_ns = ?2
                                     AND p.checkpoint_id = checkpoints.parent_checkpoint_id)",
                                params![thread, ns, id],
                            )
                            .map_err(database)?;
                    }
                }
            }
            transaction.commit().map_err(database)
        })
        .await
    }
}

/// Deletes checkpoints, given as (thread, namespace, identifier), with their
/// writes.
fn delete_checkpoints(
    transaction: &Transaction<'_>,
    doomed: &[(String, String, String)],
) -> Result<()> {
    for table in ["checkpoints", "writes"] {
        let sql = format!(
            "DELETE FROM {table} WHERE thread_id = ?1 AND checkpoint_ns = ?2 AND checkpoint_id = ?3"
        );
        let mut statement = transaction.prepare_cached(&sql).map_err(database)?;
        for (thread, ns, id) in doomed {
            statement.execute(params![thread, ns, id]).map_err(database)?;
        }
    }
    Ok(())
}
