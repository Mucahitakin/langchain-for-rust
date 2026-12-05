//! Conversation histories in a PostgreSQL table, like
//! `PostgresChatMessageHistory` of LangChain JS.

use std::fmt;
use std::sync::Arc;

use async_trait::async_trait;
use langchain_core::chat_history::ChatMessageHistory;
use langchain_core::messages::Message;
use langchain_core::{Error, Result};
use serde_json::Value;
use tokio::sync::OnceCell;

pub use crate::postgres::{ConnectOptions, Pool, connect_pool};
use crate::postgres::{database, pool_error};

/// Table used unless another is set, as in LangChain JS.
pub const DEFAULT_TABLE: &str = "langchain_chat_histories";
/// Lock taken while creating the table, so processes do not race.
const SETUP_LOCK: i64 = 0x6c63_6869_7374_0001;
const MAX_SESSION_BYTES: usize = 1024;
const MAX_TABLE_BYTES: usize = 50;

struct Statements {
    setup: String,
    select: String,
    insert: String,
    delete: String,
}

impl Statements {
    fn new(table: &str) -> Self {
        Self {
            setup: format!(
                "CREATE TABLE IF NOT EXISTS \"{table}\" (\
                 id BIGSERIAL PRIMARY KEY, \
                 session_id TEXT NOT NULL, \
                 message JSONB NOT NULL, \
                 created_at TIMESTAMPTZ NOT NULL DEFAULT now()); \
                 CREATE INDEX IF NOT EXISTS \"{table}_session_idx\" ON \"{table}\" (session_id, id);"
            ),
            select: format!("SELECT message FROM \"{table}\" WHERE session_id = $1 ORDER BY id"),
            insert: format!("INSERT INTO \"{table}\" (session_id, message) VALUES ($1, $2)"),
            delete: format!("DELETE FROM \"{table}\" WHERE session_id = $1"),
        }
    }
}

/// The messages of one session as rows of a table: `id BIGSERIAL`,
/// `session_id TEXT`, `message JSONB` and `created_at`, read in `id` order.
///
/// The table (and an index on `session_id, id`) is created on first use, or
/// with [`setup`](Self::setup). Every value is a query parameter; the table
/// name is checked to be a lowercase identifier and quoted. Connections
/// come from the same pools as the pgvector store (TLS through rustls,
/// passwords kept out of errors).
///
/// ```no_run
/// # async fn demo() -> langchain_core::Result<()> {
/// use langchain_community::chat_message_histories::postgres::{
///     ConnectOptions, PostgresChatMessageHistory, connect_pool,
/// };
/// use langchain_core::Message;
/// use langchain_core::chat_history::ChatMessageHistory;
///
/// let url = std::env::var("DATABASE_URL").unwrap_or_default();
/// let pool = connect_pool(&url, &ConnectOptions::default()).await?;
/// let histories = PostgresChatMessageHistory::new(pool, "default")?;
/// let history = histories.session("user-42")?;
/// history.add_message(Message::human("hello")).await?;
/// # Ok(())
/// # }
/// ```
#[derive(Clone)]
pub struct PostgresChatMessageHistory {
    pool: Pool,
    table: String,
    session_id: String,
    statements: Arc<Statements>,
    ready: Arc<OnceCell<()>>,
}

impl fmt::Debug for PostgresChatMessageHistory {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("PostgresChatMessageHistory")
            .field("table", &self.table)
            .field("session_id", &self.session_id)
            .finish()
    }
}

impl PostgresChatMessageHistory {
    /// The history of `session_id` in [`DEFAULT_TABLE`].
    pub fn new(pool: Pool, session_id: &str) -> Result<Self> {
        check_session(session_id)?;
        Ok(Self {
            pool,
            table: DEFAULT_TABLE.into(),
            session_id: session_id.into(),
            statements: Arc::new(Statements::new(DEFAULT_TABLE)),
            ready: Arc::default(),
        })
    }

    /// Opens a pool with [`connect_pool`] for the history of `session_id`.
    pub async fn connect(url: &str, options: &ConnectOptions, session_id: &str) -> Result<Self> {
        check_session(session_id)?;
        Self::new(connect_pool(url, options).await?, session_id)
    }

    /// Uses another table: 1 to 50 lowercase letters, digits or `_`, not
    /// starting with a digit.
    pub fn with_table(mut self, table: &str) -> Result<Self> {
        validate_table(table)?;
        self.table = table.into();
        self.statements = Arc::new(Statements::new(table));
        self.ready = Arc::default();
        Ok(self)
    }

    /// The history of another session, sharing the pool and table.
    pub fn session(&self, session_id: &str) -> Result<Self> {
        check_session(session_id)?;
        Ok(Self { session_id: session_id.into(), ..self.clone() })
    }

    /// The session id.
    pub fn session_id(&self) -> &str {
        &self.session_id
    }

    /// The connection pool.
    pub fn pool(&self) -> &Pool {
        &self.pool
    }

    /// Creates the table and index where missing. Idempotent, and safe to
    /// run from several processes at once; other methods call it once.
    pub async fn setup(&self) -> Result<()> {
        let mut client = self.pool.get().await.map_err(pool_error)?;
        let transaction = client.transaction().await.map_err(database)?;
        transaction
            .execute("SELECT pg_advisory_xact_lock($1)", &[&SETUP_LOCK])
            .await
            .map_err(database)?;
        transaction.batch_execute(&self.statements.setup).await.map_err(database)?;
        transaction.commit().await.map_err(database)
    }

    async fn ready(&self) -> Result<()> {
        self.ready.get_or_try_init(|| self.setup()).await.map(|_| ())
    }
}

fn check_session(session_id: &str) -> Result<()> {
    if session_id.is_empty() || session_id.len() > MAX_SESSION_BYTES || session_id.contains('\0') {
        return Err(Error::InvalidInput(format!(
            "session ids must be 1 to {MAX_SESSION_BYTES} bytes without NUL"
        )));
    }
    Ok(())
}

fn validate_table(name: &str) -> Result<()> {
    let mut bytes = name.bytes();
    let valid = name.len() <= MAX_TABLE_BYTES
        && bytes.next().is_some_and(|b| b.is_ascii_lowercase() || b == b'_')
        && bytes.all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'_');
    if !valid {
        return Err(Error::InvalidInput(format!(
            "table names must be 1 to {MAX_TABLE_BYTES} lowercase letters, digits or `_`, \
             not starting with a digit"
        )));
    }
    Ok(())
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

#[async_trait]
impl ChatMessageHistory for PostgresChatMessageHistory {
    async fn get_messages(&self) -> Result<Vec<Message>> {
        self.ready().await?;
        let client = self.pool.get().await.map_err(pool_error)?;
        let rows =
            client.query(&self.statements.select, &[&self.session_id]).await.map_err(database)?;
        rows.into_iter()
            .map(|row| {
                let value: Value = row.try_get(0).map_err(database)?;
                serde_json::from_value(value)
                    .map_err(|e| Error::Parse(format!("unreadable message in PostgreSQL: {e}")))
            })
            .collect()
    }

    async fn add_messages(&self, messages: Vec<Message>) -> Result<()> {
        if messages.is_empty() {
            return Ok(());
        }
        let mut values = Vec::with_capacity(messages.len());
        for message in &messages {
            let value = serde_json::to_value(message)
                .map_err(|e| Error::InvalidInput(format!("message cannot be encoded: {e}")))?;
            if has_nul(&value) {
                return Err(Error::InvalidInput(
                    "PostgreSQL JSONB cannot store the NUL character (\\u0000)".into(),
                ));
            }
            values.push(value);
        }
        self.ready().await?;
        let mut client = self.pool.get().await.map_err(pool_error)?;
        let transaction = client.transaction().await.map_err(database)?;
        let statement = transaction.prepare(&self.statements.insert).await.map_err(database)?;
        for value in &values {
            transaction.execute(&statement, &[&self.session_id, value]).await.map_err(database)?;
        }
        transaction.commit().await.map_err(database)
    }

    async fn clear(&self) -> Result<()> {
        self.ready().await?;
        let client = self.pool.get().await.map_err(pool_error)?;
        client.execute(&self.statements.delete, &[&self.session_id]).await.map_err(database)?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used)]

    use serde_json::json;

    use super::*;

    #[test]
    fn statements_quote_checked_names() {
        assert!(validate_table("chat_1").is_ok());
        for bad in ["", "1a", "Chat", "a-b", "a\"b", "a;drop", &"x".repeat(51)] {
            assert!(validate_table(bad).is_err(), "{bad}");
        }
        let statements = Statements::new("chat");
        assert!(statements.setup.contains("CREATE TABLE IF NOT EXISTS \"chat\""));
        assert_eq!(statements.insert, "INSERT INTO \"chat\" (session_id, message) VALUES ($1, $2)");
        assert!(statements.select.ends_with("WHERE session_id = $1 ORDER BY id"));
        assert!(check_session("").is_err());
        assert!(check_session("a\0b").is_err());
        assert!(has_nul(&json!({"a": ["x\u{0}"]})));
        assert!(!has_nul(&json!({"a": ["x"]})));
    }
}
