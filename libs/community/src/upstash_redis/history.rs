//! Conversation histories in Upstash Redis lists.

use std::fmt;
use std::time::Duration;

use async_trait::async_trait;
use langchain_core::chat_history::ChatMessageHistory;
use langchain_core::messages::Message;
use langchain_core::{Error, Result};
use serde_json::Value;

use super::{UpstashRedisClient, millis};

/// Prefix of the list keys unless another is set, as in LangChain Python.
const DEFAULT_PREFIX: &str = "message_store:";
const MAX_SESSION_BYTES: usize = 1024;

/// The messages of one session in an Upstash Redis list, one JSON message
/// per entry, oldest first, under `{prefix}{session id}` (the prefix is
/// `message_store:` unless set).
///
/// With [`with_ttl`](Self::with_ttl), like `sessionTTL` in LangChain JS,
/// every write pushes the expiry of the list forward.
#[derive(Clone)]
pub struct UpstashRedisChatMessageHistory {
    client: UpstashRedisClient,
    prefix: String,
    session_id: String,
    ttl: Option<Duration>,
}

impl fmt::Debug for UpstashRedisChatMessageHistory {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("UpstashRedisChatMessageHistory")
            .field("prefix", &self.prefix)
            .field("session_id", &self.session_id)
            .field("ttl", &self.ttl)
            .finish()
    }
}

impl UpstashRedisChatMessageHistory {
    /// The history of `session_id` (1 to 1024 bytes).
    pub fn new(client: UpstashRedisClient, session_id: &str) -> Result<Self> {
        check_session(session_id)?;
        Ok(Self { client, prefix: DEFAULT_PREFIX.into(), session_id: session_id.into(), ttl: None })
    }

    /// The history of another session, with the same client and settings.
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

    /// Expires the list this long after its last write.
    #[must_use]
    pub fn with_ttl(mut self, ttl: Duration) -> Self {
        self.ttl = Some(ttl);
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
impl ChatMessageHistory for UpstashRedisChatMessageHistory {
    async fn get_messages(&self) -> Result<Vec<Message>> {
        let command = [Value::from("LRANGE"), Value::from(self.key()), "0".into(), "-1".into()];
        let entries: Vec<String> = serde_json::from_value(self.client.command(&command).await?)
            .map_err(|_| Error::Parse("unexpected LRANGE reply from Upstash".into()))?;
        entries
            .iter()
            .map(|entry| {
                serde_json::from_str(entry)
                    .map_err(|e| Error::Parse(format!("unreadable message in Upstash Redis: {e}")))
            })
            .collect()
    }

    async fn add_messages(&self, messages: Vec<Message>) -> Result<()> {
        if messages.is_empty() {
            return Ok(());
        }
        let key = self.key();
        let mut push = vec![Value::from("RPUSH"), Value::from(key.as_str())];
        for message in &messages {
            push.push(Value::from(
                serde_json::to_string(message)
                    .map_err(|e| Error::InvalidInput(format!("message cannot be encoded: {e}")))?,
            ));
        }
        let mut commands = vec![push];
        if let Some(ttl) = self.ttl {
            commands.push(vec![Value::from("PEXPIRE"), Value::from(key), millis(ttl)]);
        }
        self.client.transaction(&commands).await.map(|_| ())
    }

    async fn clear(&self) -> Result<()> {
        self.client.command(&[Value::from("DEL"), Value::from(self.key())]).await.map(|_| ())
    }
}
