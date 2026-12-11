//! The PostgreSQL connection stack shared by the pgvector store and the
//! chat message history: pools from `deadpool-postgres` over
//! `tokio-postgres`, TLS through rustls, and errors without passwords or
//! stored data.

#![cfg_attr(not(all(feature = "pgvector", feature = "postgres-history")), allow(dead_code))]

mod connect;

#[cfg(any(
    feature = "pgvector",
    feature = "postgres-history",
    feature = "sql-database-postgres"
))]
pub use connect::{ConnectOptions, connect_pool};
#[cfg(any(
    feature = "pgvector",
    feature = "postgres-history",
    feature = "sql-database-postgres"
))]
pub use deadpool_postgres::Pool;

use langchain_core::Error;
use tokio_postgres::error::SqlState;

pub(crate) fn storage(message: String, retryable: bool) -> Error {
    Error::Transport { message, retryable }
}

/// Describes a database error without its detail, which may quote stored data.
pub(crate) fn database(error: tokio_postgres::Error) -> Error {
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

pub(crate) fn pool_error(error: deadpool_postgres::PoolError) -> Error {
    use deadpool_postgres::PoolError;
    match error {
        PoolError::Backend(error) => database(error),
        PoolError::Timeout(_) => {
            storage("postgres: timed out waiting for a connection".into(), true)
        }
        other => storage(format!("postgres pool: {other}"), false),
    }
}
