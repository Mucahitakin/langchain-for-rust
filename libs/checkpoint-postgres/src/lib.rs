//! Durable checkpoints and long-term memory in PostgreSQL.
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
//! run from several processes at once); it creates or upgrades the tables,
//! all named `langgraph_*`, in the first schema of the search path.
//!
//! Values are stored as `JSONB`, which cannot hold the NUL character; such
//! values, keys and identifiers are refused with [`Error::InvalidInput`].
//! Data is not encrypted at rest by this crate; protect the database like the
//! conversations themselves, and connect over TLS (`sslmode=require`) when the
//! server is not on the same machine.
//!
//! # Testing
//!
//! The tests that need a database read its URL from
//! `LANGGRAPH_TEST_POSTGRES_URL` and pass without running when it is unset.
//! `docker-compose.yml` in this crate starts a suitable server with pgvector:
//!
//! ```text
//! docker compose -f libs/checkpoint-postgres/docker-compose.yml up -d --wait
//! LANGGRAPH_TEST_POSTGRES_URL=postgres://postgres:postgres@localhost:55432/postgres //!     cargo test -p langgraph-checkpoint-postgres
//! docker compose -f libs/checkpoint-postgres/docker-compose.yml down
//! ```

mod connect;
mod migrate;
mod saver;
mod store;

pub use connect::{ConnectOptions, connect_pool};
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
    Ok(())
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
    }

    #[test]
    fn ints_saturate() {
        assert_eq!(sql_int(u64::MAX), i64::MAX);
        assert_eq!(sql_int(5), 5);
    }
}
