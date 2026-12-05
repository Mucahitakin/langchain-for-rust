//! Conversation histories in Redis lists.

use std::fmt;
use std::time::Duration;

use async_trait::async_trait;
use langchain_core::chat_history::ChatMessageHistory;
use langchain_core::messages::Message;
use langchain_core::{Error, Result, SecretString};
use redis::aio::ConnectionManager;

use crate::connection::Connection;

/// Prefix of the list keys unless another is set, as in LangChain Python.
pub const DEFAULT_HISTORY_PREFIX: &str = "message_store:";
const MAX_SESSION_BYTES: usize = 1024;

/// The messages of one session in a Redis list, one JSON message per entry,
/// oldest first, under the key `{prefix}{session id}`.
///
/// Connect once and call [`session`](Self::session) for each conversation;
/// sessions share the connection. With [`with_ttl`](Self::with_ttl), every
/// write pushes the expiry of the whole list forward.
///
/// ```no_run
/// # async fn demo() -> langchain_core::Result<()> {
/// use std::sync::Arc;
/// use std::time::Duration;
/// use langchain_core::chat_history::{ChatMessageHistory, WithMessageHistory};
/// use langchain_core::testing::FakeChatModel;
/// use langchain_redis::RedisChatMessageHistory;
///
/// let url = langchain_core::SecretString::from_env("REDIS_URL")?;
/// let histories = RedisChatMessageHistory::connect(&url, "default")
///     .await?
///     .with_ttl(Duration::from_secs(86_400));
/// let chat = WithMessageHistory::new(FakeChatModel::default(), move |id: &str| {
///     match histories.session(id) {
///         Ok(history) => Arc::new(history) as Arc<dyn ChatMessageHistory>,
///         Err(_) => Arc::new(langchain_core::InMemoryChatMessageHistory::new()),
///     }
/// });
/// # Ok(())
/// # }
/// ```
#[derive(Clone)]
pub struct RedisChatMessageHistory {
    connection: Connection,
    prefix: String,
    session_id: String,
    ttl: Option<Duration>,
}

impl fmt::Debug for RedisChatMessageHistory {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("RedisChatMessageHistory")
            .field("prefix", &self.prefix)
            .field("session_id", &self.session_id)
            .field("ttl", &self.ttl)
            .finish()
    }
}

impl RedisChatMessageHistory {
    /// Connects to `url` (`redis://`, or `rediss://` for TLS) for the
    /// history of `session_id`. Errors never contain the URL or password.
    pub async fn connect(url: &SecretString, session_id: &str) -> Result<Self> {
        check_session(session_id)?;
        Ok(Self::with_connection(Connection::connect(url).await?, session_id))
    }

    /// Uses a connection set up elsewhere; it must use RESP2.
    pub fn from_connection(connection: ConnectionManager, session_id: &str) -> Result<Self> {
        check_session(session_id)?;
        Ok(Self::with_connection(Connection::from_manager(connection), session_id))
    }

    fn with_connection(connection: Connection, session_id: &str) -> Self {
        Self {
            connection,
            prefix: DEFAULT_HISTORY_PREFIX.into(),
            session_id: session_id.into(),
            ttl: None,
        }
    }

    /// The history of another session, on the same connection and settings.
    /// Session ids are 1 to 1024 bytes.
    pub fn session(&self, session_id: &str) -> Result<Self> {
        check_session(session_id)?;
        Ok(Self { session_id: session_id.into(), ..self.clone() })
    }

    /// Sets the key prefix.
    #[must_use]
    pub fn with_key_prefix(mut self, prefix: impl Into<String>) -> Self {
        self.prefix = prefix.into();
        self
    }

    /// Expires the list this long after its last write (at least a second).
    #[must_use]
    pub fn with_ttl(mut self, ttl: Duration) -> Self {
        self.ttl = Some(ttl.max(Duration::from_secs(1)));
        self
    }

    /// The session id.
    pub fn session_id(&self) -> &str {
        &self.session_id
    }

    /// The list key.
    pub fn key(&self) -> String {
        format!("{}{}", self.prefix, self.session_id)
    }
}

fn check_session(session_id: &str) -> Result<()> {
    if session_id.is_empty() || session_id.len() > MAX_SESSION_BYTES {
        return Err(Error::InvalidInput(format!(
            "session ids must be 1 to {MAX_SESSION_BYTES} bytes"
        )));
    }
    Ok(())
}

#[async_trait]
impl ChatMessageHistory for RedisChatMessageHistory {
    async fn get_messages(&self) -> Result<Vec<Message>> {
        let mut command = redis::cmd("LRANGE");
        command.arg(self.key()).arg(0).arg(-1);
        let entries: Vec<String> = self.connection.run(&command).await?;
        entries
            .iter()
            .map(|entry| {
                serde_json::from_str(entry)
                    .map_err(|e| Error::Parse(format!("unreadable message in Redis: {e}")))
            })
            .collect()
    }

    async fn add_messages(&self, messages: Vec<Message>) -> Result<()> {
        if messages.is_empty() {
            return Ok(());
        }
        let key = self.key();
        let mut entries = Vec::with_capacity(messages.len());
        for message in &messages {
            entries.push(
                serde_json::to_string(message)
                    .map_err(|e| Error::InvalidInput(format!("message cannot be encoded: {e}")))?,
            );
        }
        let mut pipe = redis::pipe();
        pipe.atomic();
        pipe.cmd("RPUSH").arg(&key).arg(entries).ignore();
        if let Some(ttl) = self.ttl {
            pipe.cmd("PEXPIRE").arg(&key).arg(millis(ttl)).ignore();
        }
        self.connection.run_pipe::<()>(&pipe).await
    }

    async fn clear(&self) -> Result<()> {
        let mut command = redis::cmd("DEL");
        command.arg(self.key());
        self.connection.run::<()>(&command).await
    }
}

pub(crate) fn millis(ttl: Duration) -> u64 {
    u64::try_from(ttl.as_millis()).unwrap_or(u64::MAX).max(1)
}
