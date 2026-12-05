//! A cache of model replies in Upstash Redis.

use std::fmt;
use std::time::Duration;

use async_trait::async_trait;
use futures::TryStreamExt;
use langchain_core::caches::{CacheKey, ChatCache};
use langchain_core::messages::AiMessage;
use langchain_core::{Error, Result};
use serde::{Deserialize, Serialize};
use serde_json::Value;

use super::{UpstashRedisClient, escape_glob, millis};

/// Prefix of the cache keys unless another is set.
const DEFAULT_PREFIX: &str = "langchain:cache:";

/// What an entry holds. The model identity and request are compared on
/// lookup, so a hash collision reads as a miss.
#[derive(Serialize, Deserialize)]
struct Entry {
    model: String,
    prompt: String,
    reply: AiMessage,
}

/// A [`ChatCache`] in Upstash Redis, like `UpstashRedisCache` in LangChain
/// JS: each reply under `{prefix}{digest}` (see [`CacheKey::digest`]), with
/// an optional TTL. [`clear`](ChatCache::clear) deletes the keys under the
/// prefix, found with `SCAN`.
///
/// Anyone who can write to the database can plant replies: share a cache
/// only between parties that trust each other.
#[derive(Clone)]
pub struct UpstashRedisCache {
    client: UpstashRedisClient,
    prefix: String,
    ttl: Option<Duration>,
}

impl fmt::Debug for UpstashRedisCache {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("UpstashRedisCache")
            .field("prefix", &self.prefix)
            .field("ttl", &self.ttl)
            .finish()
    }
}

impl UpstashRedisCache {
    /// A cache on `client` under `langchain:cache:`.
    pub fn new(client: UpstashRedisClient) -> Self {
        Self { client, prefix: DEFAULT_PREFIX.into(), ttl: None }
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
impl ChatCache for UpstashRedisCache {
    async fn lookup(&self, key: &CacheKey) -> Result<Option<AiMessage>> {
        let stored =
            self.client.command(&[Value::from("GET"), Value::from(self.redis_key(key))]).await?;
        // An unreadable or colliding entry is a miss; the next update replaces it.
        Ok(stored
            .as_str()
            .and_then(|text| serde_json::from_str::<Entry>(text).ok())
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
        let mut command =
            vec![Value::from("SET"), Value::from(self.redis_key(key)), Value::from(text)];
        if let Some(ttl) = self.ttl {
            command.extend([Value::from("PX"), millis(ttl)]);
        }
        self.client.command(&command).await.map(|_| ())
    }

    async fn clear(&self) -> Result<()> {
        let keys: Vec<String> =
            self.client.scan(format!("{}*", escape_glob(&self.prefix))).try_collect().await?;
        self.client.delete(&keys).await
    }
}
