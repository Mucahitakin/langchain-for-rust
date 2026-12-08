//! Node results in Redis. Python `langgraph.cache.redis.RedisCache`.

use std::collections::HashMap;
use std::fmt;
use std::sync::Arc;

use async_trait::async_trait;
use langchain_core::{Result, SecretString};
use langgraph_checkpoint::{
    Cache, CacheEntries, FullKey, JsonPlusSerializer, Namespace, Serializer,
};
use redis::aio::ConnectionManager;
use serde_json::Value;

use crate::connection::{Connection, escape_glob};

/// Python's default key prefix, `langgraph:cache:`.
pub const DEFAULT_CACHE_PREFIX: &str = "langgraph:cache:";

/// Keys deleted per `DEL`.
const DELETE_BATCH: usize = 500;

/// Caches node results in Redis with the layout of Python's `RedisCache`.
/// Cloning shares the connection.
///
/// An entry is the string key `{prefix}{namespace labels joined with
/// ":"}:{key}` (`{prefix}{key}` in the empty namespace) holding the encoding
/// name, `:` and the serialized value: MessagePack (`msgpack:...`) by
/// default, as Python's default `JsonPlusSerializer` writes it; entries
/// written as JSON (`json:...`) by earlier versions are still read. Entries
/// with a time to live expire in Redis (`SET ... PX`; Python uses `SETEX`
/// with whole seconds).
///
/// As in Python, clearing a namespace also clears the namespaces under it
/// (and any whose joined labels start the same way, since labels may contain
/// `:`); entries that cannot be decoded are skipped. Unlike Python, clearing
/// walks the keys with `SCAN` instead of `KEYS`, and errors are reported
/// instead of ignored.
#[derive(Clone)]
pub struct RedisCache {
    connection: Connection,
    prefix: String,
    serde: Arc<dyn Serializer>,
}

impl fmt::Debug for RedisCache {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("RedisCache").field("prefix", &self.prefix).finish_non_exhaustive()
    }
}

impl RedisCache {
    /// Connects to `url` (`redis://`, or `rediss://` for TLS).
    pub async fn connect(url: &SecretString) -> Result<Self> {
        Ok(Self::with_connection(Connection::connect(url).await?))
    }

    /// Uses a connection set up elsewhere.
    pub fn from_connection(connection: ConnectionManager) -> Self {
        Self::with_connection(Connection::from_manager(connection))
    }

    fn with_connection(connection: Connection) -> Self {
        Self {
            connection,
            prefix: DEFAULT_CACHE_PREFIX.into(),
            serde: Arc::new(JsonPlusSerializer),
        }
    }

    /// Puts `prefix` before every key instead of `langgraph:cache:`. Python
    /// `prefix=`.
    #[must_use]
    pub fn with_prefix(mut self, prefix: impl Into<String>) -> Self {
        self.prefix = prefix.into();
        self
    }

    /// Serializes values with `serde` instead of MessagePack. Python `serde=`.
    #[must_use]
    pub fn with_serde(mut self, serde: Arc<dyn Serializer>) -> Self {
        self.serde = serde;
        self
    }

    /// Python `_make_key`.
    fn key(&self, namespace: &Namespace, key: &str) -> String {
        if namespace.is_empty() {
            format!("{}{key}", self.prefix)
        } else {
            format!("{}{}:{key}", self.prefix, namespace.join(":"))
        }
    }

    async fn delete_matching(&self, pattern: &str) -> Result<()> {
        let mut keys = self.connection.scan(pattern).await?;
        keys.sort();
        keys.dedup();
        for batch in keys.chunks(DELETE_BATCH) {
            let mut command = redis::cmd("UNLINK");
            command.arg(batch);
            self.connection.run::<()>(&command).await?;
        }
        Ok(())
    }
}

#[async_trait]
impl Cache for RedisCache {
    async fn get(&self, keys: &[FullKey]) -> Result<HashMap<FullKey, Value>> {
        if keys.is_empty() {
            return Ok(HashMap::new());
        }
        let mut command = redis::cmd("MGET");
        for (namespace, key) in keys {
            command.arg(self.key(namespace, key));
        }
        let values: Vec<Option<Vec<u8>>> = self.connection.run(&command).await?;
        let mut found = HashMap::new();
        for (full, stored) in keys.iter().zip(values) {
            let Some(stored) = stored else { continue };
            let Some(split) = stored.iter().position(|b| *b == b':') else { continue };
            let Ok(encoding) = std::str::from_utf8(&stored[..split]) else { continue };
            if let Ok(value) = self.serde.loads_typed(encoding, &stored[split + 1..]) {
                found.insert(full.clone(), value);
            }
        }
        Ok(found)
    }

    async fn set(&self, pairs: CacheEntries) -> Result<()> {
        if pairs.is_empty() {
            return Ok(());
        }
        let mut pipe = redis::pipe();
        pipe.atomic();
        for ((namespace, key), (value, ttl)) in pairs {
            let (encoding, data) = self.serde.dumps_typed(&value)?;
            let mut stored = format!("{encoding}:").into_bytes();
            stored.extend(data);
            let redis_key = self.key(&namespace, &key);
            match ttl.map(|ttl| u64::try_from(ttl.as_millis()).unwrap_or(u64::MAX)) {
                // Expires at once: there is nothing to keep.
                Some(0) => pipe.cmd("DEL").arg(redis_key).ignore(),
                Some(ms) => pipe.cmd("SET").arg(redis_key).arg(stored).arg("PX").arg(ms).ignore(),
                None => pipe.cmd("SET").arg(redis_key).arg(stored).ignore(),
            };
        }
        self.connection.run_pipe::<()>(&pipe).await
    }

    async fn clear(&self, namespaces: Option<&[Namespace]>) -> Result<()> {
        let prefix = escape_glob(&self.prefix);
        match namespaces {
            None => self.delete_matching(&format!("{prefix}*")).await,
            Some(namespaces) => {
                for namespace in namespaces {
                    let pattern = if namespace.is_empty() {
                        format!("{prefix}*")
                    } else {
                        format!("{prefix}{}:*", escape_glob(&namespace.join(":")))
                    };
                    self.delete_matching(&pattern).await?;
                }
                Ok(())
            }
        }
    }
}
