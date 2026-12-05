//! A byte store in Redis strings.

use std::fmt;
use std::time::Duration;

use async_trait::async_trait;
use futures::StreamExt;
use langchain_core::stores::{KeyStream, KeyValueStore};
use langchain_core::{Result, SecretString};
use redis::aio::ConnectionManager;

use crate::connection::{Connection, escape_glob};
use crate::history::millis;

/// Keys per `DEL` command.
const DELETE_BATCH: usize = 1000;

/// Values as Redis strings, like `RedisByteStore` in LangChain JS.
///
/// Keys are stored as `{namespace}/{key}` when a namespace is set, and as is
/// otherwise. [`yield_keys`](KeyValueStore::yield_keys) walks the keyspace
/// with `SCAN` (never `KEYS`, which blocks the server), so it is safe on
/// large databases; it returns keys without the namespace. Writes of one
/// `mset` are applied atomically.
#[derive(Clone)]
pub struct RedisByteStore {
    connection: Connection,
    namespace: Option<String>,
    ttl: Option<Duration>,
}

impl fmt::Debug for RedisByteStore {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("RedisByteStore")
            .field("namespace", &self.namespace)
            .field("ttl", &self.ttl)
            .finish()
    }
}

impl RedisByteStore {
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
        Self { connection, namespace: None, ttl: None }
    }

    /// Keeps keys under `{namespace}/`.
    #[must_use]
    pub fn with_namespace(mut self, namespace: impl Into<String>) -> Self {
        self.namespace = Some(namespace.into()).filter(|n| !n.is_empty());
        self
    }

    /// Expires values this long after they are written.
    #[must_use]
    pub fn with_ttl(mut self, ttl: Duration) -> Self {
        self.ttl = Some(ttl);
        self
    }

    fn full_key(&self, key: &str) -> String {
        match &self.namespace {
            Some(namespace) => format!("{namespace}/{key}"),
            None => key.to_owned(),
        }
    }
}

#[async_trait]
impl KeyValueStore<Vec<u8>> for RedisByteStore {
    async fn mget(&self, keys: &[String]) -> Result<Vec<Option<Vec<u8>>>> {
        if keys.is_empty() {
            return Ok(Vec::new());
        }
        let mut command = redis::cmd("MGET");
        for key in keys {
            command.arg(self.full_key(key));
        }
        self.connection.run(&command).await
    }

    async fn mset(&self, pairs: Vec<(String, Vec<u8>)>) -> Result<()> {
        if pairs.is_empty() {
            return Ok(());
        }
        let mut pipe = redis::pipe();
        pipe.atomic();
        for (key, value) in &pairs {
            let command = pipe.cmd("SET").arg(self.full_key(key)).arg(value.as_slice());
            if let Some(ttl) = self.ttl {
                command.arg("PX").arg(millis(ttl));
            }
            command.ignore();
        }
        self.connection.run_pipe::<()>(&pipe).await
    }

    async fn mdelete(&self, keys: &[String]) -> Result<()> {
        for batch in keys.chunks(DELETE_BATCH) {
            let mut command = redis::cmd("DEL");
            for key in batch {
                command.arg(self.full_key(key));
            }
            self.connection.run::<()>(&command).await?;
        }
        Ok(())
    }

    async fn yield_keys(&self, prefix: Option<&str>) -> Result<KeyStream> {
        let strip = self.namespace.as_ref().map(|n| format!("{n}/")).unwrap_or_default();
        let pattern = format!("{}*", escape_glob(&self.full_key(prefix.unwrap_or_default())));
        Ok(self
            .connection
            .scan(pattern)
            .map(move |key| key.map(|key| key.strip_prefix(&strip).unwrap_or(&key).to_owned()))
            .boxed())
    }
}
