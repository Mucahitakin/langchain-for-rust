//! A byte store in Upstash Redis.

use std::fmt;
use std::time::Duration;

use async_trait::async_trait;
use base64::Engine as _;
use base64::engine::general_purpose::STANDARD;
use futures::StreamExt;
use langchain_core::stores::{KeyStream, KeyValueStore};
use langchain_core::{Error, Result};
use serde_json::Value;

use super::{UpstashRedisClient, escape_glob, millis};

/// Values as Upstash Redis strings, like `UpstashRedisStore` in LangChain
/// JS.
///
/// Values are stored base64-encoded, so any bytes survive the JSON of the
/// REST API (other clients see the base64 text). Keys are stored as
/// `{namespace}/{key}` when a namespace is set.
/// [`yield_keys`](KeyValueStore::yield_keys) walks the keyspace with `SCAN`
/// and returns keys without the namespace. One `mset` is one transaction.
#[derive(Clone)]
pub struct UpstashRedisStore {
    client: UpstashRedisClient,
    namespace: Option<String>,
    ttl: Option<Duration>,
}

impl fmt::Debug for UpstashRedisStore {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("UpstashRedisStore")
            .field("namespace", &self.namespace)
            .field("ttl", &self.ttl)
            .finish()
    }
}

impl UpstashRedisStore {
    /// A store on `client`.
    pub fn new(client: UpstashRedisClient) -> Self {
        Self { client, namespace: None, ttl: None }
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
impl KeyValueStore<Vec<u8>> for UpstashRedisStore {
    async fn mget(&self, keys: &[String]) -> Result<Vec<Option<Vec<u8>>>> {
        if keys.is_empty() {
            return Ok(Vec::new());
        }
        let mut command = vec![Value::from("MGET")];
        command.extend(keys.iter().map(|key| Value::from(self.full_key(key))));
        let values: Vec<Option<String>> =
            serde_json::from_value(self.client.command(&command).await?)
                .map_err(|_| Error::Parse("unexpected MGET reply from Upstash".into()))?;
        if values.len() != keys.len() {
            return Err(Error::Parse("Upstash returned the wrong number of values".into()));
        }
        values
            .into_iter()
            .map(|value| {
                value
                    .map(|text| {
                        STANDARD.decode(text).map_err(|_| {
                            Error::Parse(
                                "a stored value is not base64; was it written by \
                                          another client?"
                                    .into(),
                            )
                        })
                    })
                    .transpose()
            })
            .collect()
    }

    async fn mset(&self, pairs: Vec<(String, Vec<u8>)>) -> Result<()> {
        let commands: Vec<Vec<Value>> = pairs
            .iter()
            .map(|(key, value)| {
                let mut command = vec![
                    Value::from("SET"),
                    Value::from(self.full_key(key)),
                    Value::from(STANDARD.encode(value)),
                ];
                if let Some(ttl) = self.ttl {
                    command.extend([Value::from("PX"), millis(ttl)]);
                }
                command
            })
            .collect();
        self.client.transaction(&commands).await.map(|_| ())
    }

    async fn mdelete(&self, keys: &[String]) -> Result<()> {
        let keys: Vec<String> = keys.iter().map(|key| self.full_key(key)).collect();
        self.client.delete(&keys).await
    }

    async fn yield_keys(&self, prefix: Option<&str>) -> Result<KeyStream> {
        let strip = self.namespace.as_ref().map(|n| format!("{n}/")).unwrap_or_default();
        let pattern = format!("{}*", escape_glob(&self.full_key(prefix.unwrap_or_default())));
        Ok(self
            .client
            .scan(pattern)
            .map(move |key| key.map(|key| key.strip_prefix(&strip).unwrap_or(&key).to_owned()))
            .boxed())
    }
}
