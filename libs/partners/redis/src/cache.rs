//! A cache of model replies in Redis.

use std::fmt;
use std::time::Duration;

use async_trait::async_trait;
use futures::TryStreamExt;
use langchain_core::caches::{CacheKey, ChatCache};
use langchain_core::messages::AiMessage;
use langchain_core::{Error, Result, SecretString};
use redis::aio::ConnectionManager;
use serde::{Deserialize, Serialize};

use crate::connection::{Connection, escape_glob};
use crate::history::millis;

/// Prefix of the cache keys unless another is set.
pub const DEFAULT_CACHE_PREFIX: &str = "langchain:cache:";
const DELETE_BATCH: usize = 1000;

/// What a cache entry holds. The model identity and request are stored with
/// the reply and compared on lookup, so a hash collision reads as a miss.
#[derive(Serialize, Deserialize)]
struct Entry {
    model: String,
    prompt: String,
    reply: AiMessage,
}

/// A [`ChatCache`] in Redis strings, like `RedisCache` in LangChain JS.
///
/// Each reply is stored under `{prefix}{digest}`, where the digest is
/// [`CacheKey::digest`]; optionally it expires after a TTL. Use it with
/// `langchain_core::Cached`. [`clear`](ChatCache::clear) deletes the keys
/// under the prefix, found with `SCAN`.
///
/// Anyone who can write to the database can plant replies: share a cache
/// only between parties that trust each other.
#[derive(Clone)]
pub struct RedisCache {
    connection: Connection,
    prefix: String,
    ttl: Option<Duration>,
}

impl fmt::Debug for RedisCache {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("RedisCache").field("prefix", &self.prefix).field("ttl", &self.ttl).finish()
    }
}

impl RedisCache {
    /// Connects to `url` (`redis://`, or `rediss://` for TLS). Errors never
    /// contain the URL or password.
    pub async fn connect(url: &SecretString) -> Result<Self> {
        Ok(Self::with_connection(Connection::connect(url).await?))
    }

    /// Uses a connection set up elsewhere; it must use RESP2.
    pub fn from_connection(connection: ConnectionManager) -> Self {
        Self::with_connection(Connection::from_manager(connection))
    }

    fn with_connection(connection: Connection) -> Self {
        Self { connection, prefix: DEFAULT_CACHE_PREFIX.into(), ttl: None }
    }

    /// Sets the key prefix; give each cache its own (non-empty) one, since
    /// [`clear`](ChatCache::clear) deletes everything under it.
    pub fn with_prefix(mut self, prefix: impl Into<String>) -> Result<Self> {
        let prefix = prefix.into();
        if prefix.is_empty() {
            return Err(Error::InvalidInput("the cache prefix must not be empty".into()));
        }
        self.prefix = prefix;
        Ok(self)
    }

    /// Expires replies this long after they are stored.
    #[must_use]
    pub fn with_ttl(mut self, ttl: Duration) -> Self {
        self.ttl = Some(ttl);
        self
    }

    fn redis_key(&self, key: &CacheKey) -> String {
        format!("{}{}", self.prefix, key.digest())
    }
}

#[async_trait]
impl ChatCache for RedisCache {
    async fn lookup(&self, key: &CacheKey) -> Result<Option<AiMessage>> {
        let mut command = redis::cmd("GET");
        command.arg(self.redis_key(key));
        let stored: Option<String> = self.connection.run(&command).await?;
        // An unreadable or colliding entry is a miss; the next update replaces it.
        Ok(stored
            .and_then(|text| serde_json::from_str::<Entry>(&text).ok())
            .filter(|entry| entry.model == key.model() && entry.prompt == key.prompt())
            .map(|entry| entry.reply))
    }

    async fn update(&self, key: &CacheKey, reply: &AiMessage) -> Result<()> {
        let entry = Entry {
            model: key.model().to_owned(),
            prompt: key.prompt().to_owned(),
            reply: reply.clone(),
        };
        let text = serde_json::to_string(&entry)
            .map_err(|e| Error::InvalidInput(format!("reply cannot be encoded: {e}")))?;
        let mut command = redis::cmd("SET");
        command.arg(self.redis_key(key)).arg(text);
        if let Some(ttl) = self.ttl {
            command.arg("PX").arg(millis(ttl));
        }
        self.connection.run::<()>(&command).await
    }

    async fn clear(&self) -> Result<()> {
        let keys: Vec<String> =
            self.connection.scan(format!("{}*", escape_glob(&self.prefix))).try_collect().await?;
        for batch in keys.chunks(DELETE_BATCH) {
            let mut command = redis::cmd("DEL");
            command.arg(batch);
            self.connection.run::<()>(&command).await?;
        }
        Ok(())
    }
}
