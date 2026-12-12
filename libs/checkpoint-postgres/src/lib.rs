//! Durable checkpoints and long-term memory in PostgreSQL. Python
//! `langgraph.checkpoint.postgres`.
//!
//! [`PostgresSaver`] and [`PostgresStore`] behave like the SQLite and
//! in-memory implementations. Both share one connection pool if built with
//! [`connect_pool`] and `from_pool`:
//!
//! ```no_run
//! # async fn demo() -> langchain_core::Result<()> {
//! use langgraph_checkpoint::StoreConfig;
//! use langgraph_checkpoint_postgres::{
//!     ConnectOptions, PostgresSaver, PostgresStore, connect_pool,
//! };
//!
//! let url = std::env::var("DATABASE_URL").unwrap_or_default();
//! let pool = connect_pool(&url, &ConnectOptions::default()).await?;
//! let saver = PostgresSaver::from_pool(pool.clone());
//! let store = PostgresStore::from_pool(pool, StoreConfig::default());
//! saver.setup().await?;
//! store.setup().await?;
//! # Ok(())
//! # }
//! ```
//!
//! Call `setup` once per database before use (it is idempotent and safe to
//! run from several processes at once: each runs in one transaction holding
//! an advisory lock); it creates or upgrades the tables in the first schema
//! of the search path.
//!
//! # Tables
//!
//! [`PostgresSaver`] uses the tables of Python's `PostgresSaver`, so that a
//! database can be shared with Python:
//!
//! | Table                   | Columns                                                                                                    |
//! |-------------------------|------------------------------------------------------------------------------------------------------------|
//! | `checkpoint_migrations` | `v`: the migrations of Python's `MIGRATIONS` list applied                                                  |
//! | `checkpoints`           | `thread_id`, `checkpoint_ns`, `checkpoint_id`, `parent_checkpoint_id`, `type`, `checkpoint` (JSONB), `metadata` (JSONB) |
//! | `checkpoint_blobs`      | `thread_id`, `checkpoint_ns`, `channel`, `version`, `type`, `blob`                                         |
//! | `checkpoint_writes`     | `thread_id`, `checkpoint_ns`, `checkpoint_id`, `task_id`, `idx`, `channel`, `type`, `blob`, `task_path`    |
//!
//! As in Python:
//!
//! * the `checkpoint` document keeps channel values that are null, text,
//!   numbers or booleans; every other value is stored once per channel
//!   version in `checkpoint_blobs`, as the `type` and bytes of
//!   [`Serializer::dumps_typed`](langgraph_checkpoint::Serializer::dumps_typed)
//!   (MessagePack by default), when the channel is in `new_versions`;
//! * `list` filters metadata with `metadata @> filter` (JSON containment),
//!   orders by checkpoint identifier, newest first, and lists every
//!   namespace when `checkpoint_ns` is `None` and every thread without a
//!   config;
//! * a write is stored under the index of
//!   [`write_index`](langgraph_checkpoint::write_index); a batch of writes
//!   that are all special (`__error__`, `__interrupt__`, ...) replaces what is
//!   stored, any other batch keeps values already stored; pending writes come
//!   back ordered by task path, task and index;
//! * checkpoints of format 3 and older written by Python get the pending
//!   sends of their parent as the `__pregel_tasks` channel;
//! * `prune` keeps the latest checkpoint of each namespace or deletes whole
//!   threads; see [`PostgresSaver`]'s `prune`.
//!
//! Differences: Python builds the three `thread_id` indexes with
//! `CREATE INDEX CONCURRENTLY`, which cannot run in a transaction; here they
//! are built with `CREATE INDEX IF NOT EXISTS` inside the `setup`
//! transaction (same names and columns, recorded under the same migration
//! numbers). Text channel values containing NUL, which `JSONB` cannot hold,
//! are stored as blobs instead of failing. The `DeltaChannel` support of
//! Python (delta history, refusing to prune such threads) is not offered.
//!
//! Databases written by earlier versions of this crate, with the tables
//! `langgraph_checkpoints` and `langgraph_progress`, are converted by
//! `setup` in the same transaction: every old checkpoint and the progress of
//! its tasks are upgraded with
//! [`legacy::upgrade`](langgraph_checkpoint::checkpoint::legacy::upgrade)
//! into the tables above (keeping rows already there), then the old tables
//! and their entry in `langgraph_migrations` are dropped.
//!
//! [`PostgresStore`] keeps its own tables, `langgraph_store_items` and
//! `langgraph_store_vectors`, versioned in `langgraph_migrations`.
//!
//! Metadata and store values are stored as `JSONB`, which cannot hold the
//! NUL character; such values, keys and identifiers are refused with
//! [`Error::InvalidInput`]. Data is not encrypted at rest by this crate;
//! protect the database like the conversations themselves, and connect over
//! TLS (`sslmode=require`) when the server is not on the same machine.
//!
//! # Testing
//!
//! The tests that need a database read its URL from
//! `LANGGRAPH_TEST_POSTGRES_URL` and pass without running when it is unset;
//! each works in its own schema and drops it. `docker-compose.yml` in this
//! crate starts a suitable server with pgvector:
//!
//! ```text
//! docker compose -f libs/checkpoint-postgres/docker-compose.yml up -d --wait
//! LANGGRAPH_TEST_POSTGRES_URL=postgres://postgres:postgres@localhost:55432/postgres //!     cargo test -p langgraph-checkpoint-postgres
//! docker compose -f libs/checkpoint-postgres/docker-compose.yml down
//! ```
//!
//! `tests/conformance.rs` runs the checks every saver passes,
//! `tests/layout.rs` the rows as Python lays them out, Python rows of older
//! formats, `prune` and the conversion of the old tables, and
//! `tests/store_conformance.rs` and `tests/pool.rs` the store and the pool.

mod connect;
mod migrate;
mod saver;
mod store;

pub use connect::{ConnectOptions, PoolConfig, connect_pool};
pub use deadpool_postgres::Pool;
pub use saver::{MAX_ID, MAX_NAMESPACE, MAX_THREAD_ID, PostgresSaver};
pub use store::{
    AnnIndexConfig, AnnIndexKind, DistanceType, MAX_KEY, MAX_STORE_NAMESPACE, PostgresStore,
    VectorSearch, VectorType,
};

use langchain_core::Error;
use serde_json::Value;
use tokio_postgres::error::SqlState;

fn storage(message: String, retryable: bool) -> Error {
    Error::Transport { message, retryable }
}

/// Describes a database error without its detail, which may quote stored data.
fn database(error: tokio_postgres::Error) -> Error {
    if let Some(db) = error.as_db_error() {
        let code = db.code();
        let retryable = [
            SqlState::T_R_SERIALIZATION_FAILURE,
            SqlState::T_R_DEADLOCK_DETECTED,
            SqlState::ADMIN_SHUTDOWN,
            SqlState::CRASH_SHUTDOWN,
            SqlState::CANNOT_CONNECT_NOW,
            SqlState::TOO_MANY_CONNECTIONS,
            SqlState::LOCK_NOT_AVAILABLE,
        ]
        .contains(code);
        let message = format!("postgres: {} {}: {}", db.severity(), code.code(), db.message());
        return storage(message, retryable);
    }
    let io = std::error::Error::source(&error).is_some_and(|s| s.is::<std::io::Error>());
    storage(format!("postgres: {error}"), error.is_closed() || io)
}

fn pool_error(error: deadpool_postgres::PoolError) -> Error {
    use deadpool_postgres::PoolError;
    match error {
        PoolError::Backend(error) => database(error),
        PoolError::Timeout(_) => {
            storage("postgres: timed out waiting for a connection".into(), true)
        }
        other => storage(format!("postgres pool: {other}"), false),
    }
}

fn corrupt(error: serde_json::Error) -> Error {
    Error::Parse(format!("stored data is not readable: {error}"))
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

fn check_json(value: &Value) -> langchain_core::Result<()> {
    if has_nul(value) {
        return Err(Error::InvalidInput(
            "PostgreSQL JSONB cannot store the NUL character (\\u0000)".into(),
        ));
    }
    // psycopg sends what `json.dumps` writes, `NaN`, which `jsonb` refuses.
    if let Some(float) = non_finite(value) {
        return Err(Error::InvalidInput(format!(
            "invalid input syntax for type json\nDETAIL:  Token \"{}\" is invalid.",
            langchain_core::utils::python::json_dumps(float)
        )));
    }
    Ok(())
}

/// The first non-finite float of `value`.
fn non_finite(value: &Value) -> Option<&Value> {
    if langchain_core::utils::python::non_finite_float(value).is_some() {
        return Some(value);
    }
    match value {
        Value::Array(items) => items.iter().find_map(non_finite),
        Value::Object(map) => map.values().find_map(non_finite),
        _ => None,
    }
}

/// Saturating conversion; PostgreSQL integers are signed.
fn sql_int(value: u64) -> i64 {
    i64::try_from(value).unwrap_or(i64::MAX)
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;

    #[test]
    fn finds_nul_anywhere() {
        assert!(!has_nul(&json!({"a": ["b", 1, null, {"c": "d"}]})));
        assert!(has_nul(&json!({"a": ["b", {"c": "d\u{0}"}]})));
        assert!(has_nul(&json!({"a\u{0}": 1})));
        assert!(check_json(&json!("x\u{0}")).is_err());
        let error = check_json(&json!({"a": {"$python_float": "NaN"}})).unwrap_err();
        assert!(error.to_string().contains("Token \"NaN\" is invalid"), "{error}");
    }

    #[test]
    fn ints_saturate() {
        assert_eq!(sql_int(u64::MAX), i64::MAX);
        assert_eq!(sql_int(5), 5);
    }
}
