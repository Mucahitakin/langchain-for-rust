//! Long-term memory in Redis. Python `langgraph.store.redis.RedisStore`.

use std::collections::HashMap;
use std::fmt;

use async_trait::async_trait;
use langchain_core::utils::python::{float_value, json_dumps, non_finite_float};
use langchain_core::{Error, Result, SecretString};
use langgraph_checkpoint::store::index::{
    best_score, list_namespaces_in, literal_prefix, matches_filter, rank,
};
use langgraph_checkpoint::store::{validate_namespace_labels, validate_put, validate_search};
use langgraph_checkpoint::{
    Item, ListNamespacesOp, PutOptions, SearchItem, SearchQuery, Store, StoreConfig, TtlConfig,
};
use redis::Script;
use redis::aio::ConnectionManager;
use serde_json::Value;

use crate::connection::Connection;
use crate::{safe, split_safe, unsafe_id};

/// Every namespace holding items, encoded (see [`encode`]) so that a prefix
/// is a range of members.
const NAMESPACES: &str = "store_namespaces";
/// Items with a time to live, scored by expiry in milliseconds.
const EXPIRY: &str = "store_expiry";

/// Writes an item. KEYS: item, vectors, keys of its namespace, namespaces,
/// expiry. ARGV: key, encoded namespace, prefix, value, now in microseconds,
/// TTL in minutes (empty: none), expiry in seconds, expiry in milliseconds,
/// whether Redis expires the keys itself, then the vectors.
const PUT: &str = r"
local created = redis.call('HGET', KEYS[1], 'created_at') or ARGV[5]
redis.call('DEL', KEYS[1], KEYS[2])
redis.call('HSET', KEYS[1], 'prefix', ARGV[3], 'key', ARGV[1], 'value', ARGV[4],
  'created_at', created, 'updated_at', ARGV[5])
for i = 10, #ARGV do
  redis.call('HSET', KEYS[2], 'embedding:' .. (i - 10), ARGV[i])
end
redis.call('SADD', KEYS[3], ARGV[1])
redis.call('ZADD', KEYS[4], 0, ARGV[2])
if ARGV[6] ~= '' then
  redis.call('HSET', KEYS[1], 'ttl_minutes', ARGV[6], 'expires_at', ARGV[7])
  redis.call('ZADD', KEYS[5], ARGV[8], KEYS[1])
  if ARGV[9] == '1' then
    redis.call('PEXPIREAT', KEYS[1], ARGV[8])
    redis.call('PEXPIREAT', KEYS[2], ARGV[8])
  end
else
  redis.call('ZREM', KEYS[5], KEYS[1])
end
return 1
";

/// Deletes an item; returns whether it existed. KEYS as for [`PUT`]. ARGV:
/// key, encoded namespace.
const DELETE: &str = r"
local existed = redis.call('DEL', KEYS[1])
redis.call('DEL', KEYS[2])
redis.call('SREM', KEYS[3], ARGV[1])
if redis.call('SCARD', KEYS[3]) == 0 then redis.call('ZREM', KEYS[4], ARGV[2]) end
redis.call('ZREM', KEYS[5], KEYS[1])
return existed
";

/// Moves the expiry of an existing item with a time to live. KEYS: item,
/// vectors, expiry. ARGV: now in milliseconds, whether Redis expires keys.
const REFRESH: &str = r"
local minutes = redis.call('HGET', KEYS[1], 'ttl_minutes')
if not minutes then return 0 end
local at = tonumber(ARGV[1]) + math.floor(tonumber(minutes) * 60000 + 0.5)
redis.call('HSET', KEYS[1], 'expires_at', string.format('%.3f', at / 1000))
redis.call('ZADD', KEYS[3], at, KEYS[1])
if ARGV[2] == '1' then
  redis.call('PEXPIREAT', KEYS[1], at)
  redis.call('PEXPIREAT', KEYS[2], at)
end
return 1
";

/// Keeps long-term memory in Redis with the semantics of
/// [`InMemoryStore`](langgraph_checkpoint::InMemoryStore) and the fields of
/// Python's `RedisStore`. Cloning shares the connection.
///
/// An item is the hash `store:{namespace}:{key}` (labels joined with `.`)
/// with Python's fields `prefix` (the joined labels), `key`, `value` (JSON),
/// `created_at` and `updated_at` (microseconds) and, with a time to live,
/// `ttl_minutes` and `expires_at` (seconds). Its vectors are the hash
/// `store_vectors:{namespace}:{key}` with one little-endian `FLOAT32` field
/// `embedding:{n}` per embedded text.
///
/// Unlike Python, item keys are derived from the namespace and key rather
/// than random ULIDs, and the store keeps its own index in the set
/// `store_keys:{namespace}` and the sorted sets `store_namespaces` and
/// `store_expiry` instead of RediSearch indexes, so filters and similarity
/// are computed in Rust over the items under the searched prefix, with the
/// semantics every other store has (Python ranks with RediSearch KNN).
///
/// Python's `json.dumps` writes `NaN` and the infinities, which RedisJSON
/// refuses after the old item was deleted. So here too: putting a value that
/// holds one fails **and the item already under the key is lost**, so check
/// values that may hold one before putting them. A vector that holds one
/// fails as well, and leaves the item without it and without a time to live.
///
/// Expiry: by default Redis deletes expired items by itself, as in Python;
/// the store's clock must then be the real time.
/// [`RedisStore::with_native_expiry`]`(false)` keeps expired items until
/// [`Store::sweep`], like the SQLite and PostgreSQL stores.
#[derive(Clone)]
pub struct RedisStore {
    connection: Connection,
    config: StoreConfig,
    native_expiry: bool,
    prefix: String,
}

impl fmt::Debug for RedisStore {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("RedisStore")
            .field("ttl", &self.config.ttl)
            .field("native_expiry", &self.native_expiry)
            .finish_non_exhaustive()
    }
}

/// One item as read.
struct Found {
    item: Item,
    vectors: Vec<Vec<f32>>,
    expires_at_ms: Option<u64>,
}

impl RedisStore {
    /// Connects to `url` (`redis://`, or `rediss://` for TLS). Python
    /// `RedisStore.from_conn_string`. Nothing needs to be set up.
    pub async fn connect(url: &SecretString, config: StoreConfig) -> Result<Self> {
        Ok(Self::with_connection(Connection::connect(url).await?, config))
    }

    /// Uses a connection set up elsewhere.
    pub fn from_connection(connection: ConnectionManager, config: StoreConfig) -> Self {
        Self::with_connection(Connection::from_manager(connection), config)
    }

    fn with_connection(connection: Connection, config: StoreConfig) -> Self {
        Self { connection, config, native_expiry: true, prefix: String::new() }
    }

    /// Puts `prefix` before every key the store uses, so that several stores
    /// can share one Redis database. Empty by default, which gives Python's
    /// key names.
    #[must_use]
    pub fn with_key_prefix(mut self, prefix: impl Into<String>) -> Self {
        self.prefix = prefix.into();
        self
    }

    fn item_key(&self, namespace: &[String], key: &str) -> String {
        format!("{}{}", self.prefix, item_key(namespace, key))
    }

    fn vectors_key(&self, namespace: &[String], key: &str) -> String {
        format!("{}{}", self.prefix, vectors_key(namespace, key))
    }

    fn keys_key(&self, namespace: &[String]) -> String {
        format!("{}{}", self.prefix, keys_key(namespace))
    }

    fn namespaces_key(&self) -> String {
        format!("{}{NAMESPACES}", self.prefix)
    }

    fn expiry_key(&self) -> String {
        format!("{}{EXPIRY}", self.prefix)
    }

    /// Reverses [`RedisStore::item_key`].
    fn parse_item_key(&self, item: &str) -> Option<(Vec<String>, String)> {
        parse_item_key(item.strip_prefix(self.prefix.as_str())?)
    }

    /// Whether Redis deletes expired items by itself (default `true`, as in
    /// Python). Turn it off to keep them until [`Store::sweep`], or when the
    /// store's clock is not the real time.
    #[must_use]
    pub fn with_native_expiry(mut self, enabled: bool) -> Self {
        self.native_expiry = enabled;
        self
    }

    fn native(&self) -> &'static str {
        if self.native_expiry { "1" } else { "0" }
    }

    /// Drops index entries of items Redis expired by itself.
    async fn reap(&self, now: u64) -> Result<()> {
        if !self.native_expiry {
            return Ok(());
        }
        let mut command = redis::cmd("ZRANGEBYSCORE");
        command.arg(self.expiry_key()).arg("-inf").arg(now);
        let due: Vec<String> = self.connection.run(&command).await?;
        if due.is_empty() {
            return Ok(());
        }
        let mut pipe = redis::pipe();
        for item in &due {
            pipe.cmd("EXISTS").arg(item);
        }
        let exists: Vec<bool> = self.connection.run_pipe(&pipe).await?;
        for (item, exists) in due.iter().zip(exists) {
            if exists {
                continue;
            }
            match self.parse_item_key(item) {
                Some((namespace, key)) => {
                    self.delete_item(&namespace, &key).await?;
                }
                None => {
                    let mut command = redis::cmd("ZREM");
                    command.arg(self.expiry_key()).arg(item);
                    self.connection.run::<()>(&command).await?;
                }
            }
        }
        Ok(())
    }

    async fn delete_item(&self, namespace: &[String], key: &str) -> Result<bool> {
        let script = Script::new(DELETE);
        let mut invocation = script.key(self.item_key(namespace, key));
        invocation.key(self.vectors_key(namespace, key)).key(self.keys_key(namespace));
        invocation.key(self.namespaces_key()).key(self.expiry_key());
        invocation.arg(key).arg(encode(namespace));
        let existed: i64 = self.connection.run_script(&invocation).await?;
        Ok(existed > 0)
    }

    async fn refresh(&self, items: &[(&[String], &str)], now: u64) -> Result<()> {
        let script = Script::new(REFRESH);
        for (namespace, key) in items {
            let mut invocation = script.key(self.item_key(namespace, key));
            invocation.key(self.vectors_key(namespace, key)).key(self.expiry_key());
            invocation.arg(now).arg(self.native());
            self.connection.run_script::<i64>(&invocation).await?;
        }
        Ok(())
    }

    /// Reads items, skipping those that are gone.
    async fn read(&self, ids: &[(Vec<String>, String)], with_vectors: bool) -> Result<Vec<Found>> {
        if ids.is_empty() {
            return Ok(Vec::new());
        }
        let mut pipe = redis::pipe();
        for (namespace, key) in ids {
            pipe.cmd("HGETALL").arg(self.item_key(namespace, key));
            if with_vectors {
                pipe.cmd("HGETALL").arg(self.vectors_key(namespace, key));
            }
        }
        let mut replies: std::vec::IntoIter<HashMap<String, Vec<u8>>> =
            self.connection.run_pipe::<Vec<_>>(&pipe).await?.into_iter();
        let mut found = Vec::with_capacity(ids.len());
        for (namespace, key) in ids {
            let hash = replies.next().unwrap_or_default();
            let vectors =
                if with_vectors { replies.next().unwrap_or_default() } else { HashMap::new() };
            if hash.is_empty() {
                continue;
            }
            found.push(parse(namespace, key, &hash, &vectors)?);
        }
        Ok(found)
    }

    /// Namespaces under `prefix` that hold items, from the index.
    async fn namespaces_under(&self, prefix: &[String]) -> Result<Vec<Vec<String>>> {
        let low = encode(prefix);
        let mut command = redis::cmd("ZRANGEBYLEX");
        command.arg(self.namespaces_key());
        match upper_bound(&low) {
            Some(high) => {
                command.arg([b"[".as_slice(), &low].concat()).arg([b"(".as_slice(), &high].concat())
            }
            None => command.arg("-").arg("+"),
        };
        let members: Vec<Vec<u8>> = self.connection.run(&command).await?;
        members.iter().map(|m| decode(m)).collect()
    }

    fn hidden(&self, found: &Found, now: u64) -> bool {
        self.config.ttl.omit_expired && found.expires_at_ms.is_some_and(|at| at <= now)
    }
}

fn joined(namespace: &[String]) -> String {
    namespace.join(".")
}

fn item_key(namespace: &[String], key: &str) -> String {
    format!("store:{}:{}", safe(&joined(namespace)), safe(key))
}

fn vectors_key(namespace: &[String], key: &str) -> String {
    format!("store_vectors:{}:{}", safe(&joined(namespace)), safe(key))
}

fn keys_key(namespace: &[String]) -> String {
    format!("store_keys:{}", safe(&joined(namespace)))
}

/// Reverses [`item_key`]. Namespace labels never contain `.`.
fn parse_item_key(item: &str) -> Option<(Vec<String>, String)> {
    let rest = item.strip_prefix("store:")?;
    let (namespace, key) = split_safe(rest)?;
    let namespace = unsafe_id(namespace).split('.').map(str::to_owned).collect();
    Some((namespace, unsafe_id(key)))
}

/// redisvl's `RedisVLError` for a document RedisJSON does not accept.
fn load_error(token: &str) -> Error {
    Error::InvalidInput(format!("Failed to load data: Redis JSON cannot hold {token}"))
}

/// The first non-finite float of `value`.
fn non_finite(value: &Value) -> Option<&Value> {
    if non_finite_float(value).is_some() {
        return Some(value);
    }
    match value {
        Value::Array(items) => items.iter().find_map(non_finite),
        Value::Object(map) => map.values().find_map(non_finite),
        _ => None,
    }
}

fn corrupt() -> Error {
    Error::Parse("stored item is not readable".into())
}

fn text(hash: &HashMap<String, Vec<u8>>, field: &str) -> Option<String> {
    hash.get(field).and_then(|v| String::from_utf8(v.clone()).ok())
}

fn parse(
    namespace: &[String],
    key: &str,
    hash: &HashMap<String, Vec<u8>>,
    vectors: &HashMap<String, Vec<u8>>,
) -> Result<Found> {
    let number = |field: &str| text(hash, field).and_then(|t| t.parse::<f64>().ok());
    let micros = |field: &str| number(field).map(|us| (us / 1000.0).round() as u64);
    let value: Value =
        serde_json::from_str(&text(hash, "value").ok_or_else(corrupt)?).map_err(|_| corrupt())?;
    let mut ordered: Vec<(u64, Vec<f32>)> = vectors
        .iter()
        .filter_map(|(field, blob)| {
            let n = field.strip_prefix("embedding:")?.parse().ok()?;
            Some((n, blob.as_chunks::<4>().0.iter().map(|b| f32::from_le_bytes(*b)).collect()))
        })
        .collect();
    ordered.sort_by_key(|(n, _)| *n);
    Ok(Found {
        item: Item {
            namespace: namespace.to_vec(),
            key: key.to_owned(),
            value,
            created_at_ms: micros("created_at").ok_or_else(corrupt)?,
            updated_at_ms: micros("updated_at").ok_or_else(corrupt)?,
        },
        vectors: ordered.into_iter().map(|(_, v)| v).collect(),
        expires_at_ms: number("expires_at").map(|s| (s * 1000.0).round() as u64),
    })
}

/// Each label's bytes with 0 and 1 escaped, then a 0 terminator: byte order
/// of the encoding is label-wise order of the namespaces.
fn encode(namespace: &[String]) -> Vec<u8> {
    let mut out = Vec::new();
    for label in namespace {
        for &byte in label.as_bytes() {
            match byte {
                0 => out.extend([1, 1]),
                1 => out.extend([1, 2]),
                other => out.push(other),
            }
        }
        out.push(0);
    }
    out
}

fn decode(bytes: &[u8]) -> Result<Vec<String>> {
    let mut labels = Vec::new();
    let mut current = Vec::new();
    let mut bytes = bytes.iter();
    while let Some(&byte) = bytes.next() {
        match byte {
            0 => {
                labels.push(String::from_utf8(std::mem::take(&mut current)).map_err(|_| corrupt())?)
            }
            1 => current.push(match bytes.next() {
                Some(1) => 0,
                Some(2) => 1,
                _ => return Err(corrupt()),
            }),
            other => current.push(other),
        }
    }
    if current.is_empty() { Ok(labels) } else { Err(corrupt()) }
}

/// Smallest encoding above every namespace under `prefix`, `None` for the
/// root.
fn upper_bound(prefix: &[u8]) -> Option<Vec<u8>> {
    let mut bound = prefix.to_vec();
    *bound.last_mut()? = 1;
    Some(bound)
}

#[async_trait]
impl Store for RedisStore {
    async fn put(&self, namespace: &[String], key: &str, value: Value) -> Result<()> {
        self.put_with(namespace, key, value, PutOptions::default()).await
    }

    async fn put_with(
        &self,
        namespace: &[String],
        key: &str,
        value: Value,
        options: PutOptions,
    ) -> Result<()> {
        validate_put(self, namespace, &value, options.ttl)?;
        if let Some(float) = non_finite(&value) {
            self.delete_item(namespace, key).await?;
            return Err(load_error(&json_dumps(float)));
        }
        let mut vectors = self.config.embed_value(&value, &options.index).await?;
        let refused = vectors.iter().flatten().find(|x| !x.is_finite()).copied();
        vectors.retain(|vector| vector.iter().all(|x| x.is_finite()));
        let now = self.config.now();
        let ttl = self.config.ttl_ms(options.ttl).filter(|_| refused.is_none());
        let script = Script::new(PUT);
        let mut invocation = script.key(self.item_key(namespace, key));
        invocation.key(self.vectors_key(namespace, key)).key(self.keys_key(namespace));
        invocation.key(self.namespaces_key()).key(self.expiry_key());
        invocation
            .arg(key)
            .arg(encode(namespace))
            .arg(joined(namespace))
            .arg(value.to_string())
            .arg(now.saturating_mul(1000));
        match ttl {
            Some(ttl) => {
                let at = now.saturating_add(ttl);
                invocation
                    .arg((ttl as f64 / 60_000.0).to_string())
                    .arg(format!("{:.3}", at as f64 / 1000.0))
                    .arg(at);
            }
            None => {
                invocation.arg("").arg("").arg("");
            }
        }
        invocation.arg(self.native());
        for vector in &vectors {
            let blob: Vec<u8> = vector.iter().flat_map(|x| x.to_le_bytes()).collect();
            invocation.arg(blob);
        }
        self.connection.run_script::<i64>(&invocation).await?;
        refused.map_or(Ok(()), |x| Err(load_error(&json_dumps(&float_value(f64::from(x))))))
    }

    async fn get(&self, namespace: &[String], key: &str) -> Result<Option<Item>> {
        self.get_with(namespace, key, None).await
    }

    async fn get_with(
        &self,
        namespace: &[String],
        key: &str,
        refresh_ttl: Option<bool>,
    ) -> Result<Option<Item>> {
        validate_namespace_labels(namespace)?;
        if namespace.iter().any(|label| label.contains('.')) {
            return Ok(None);
        }
        let now = self.config.now();
        let id = (namespace.to_vec(), key.to_owned());
        let Some(found) = self.read(std::slice::from_ref(&id), false).await?.pop() else {
            return Ok(None);
        };
        if self.hidden(&found, now) {
            return Ok(None);
        }
        if self.config.refresh(refresh_ttl) && found.expires_at_ms.is_some() {
            self.refresh(&[(namespace, key)], now).await?;
        }
        Ok(Some(found.item))
    }

    async fn delete(&self, namespace: &[String], key: &str) -> Result<()> {
        validate_namespace_labels(namespace)?;
        if namespace.iter().any(|label| label.contains('.')) {
            return Ok(());
        }
        self.delete_item(namespace, key).await?;
        Ok(())
    }

    async fn search(&self, prefix: &[String], limit: usize, offset: usize) -> Result<Vec<Item>> {
        let query = SearchQuery { prefix: prefix.to_vec(), limit, offset, ..Default::default() };
        Ok(self.search_with(&query).await?.into_iter().map(|found| found.item).collect())
    }

    async fn search_with(&self, query: &SearchQuery) -> Result<Vec<SearchItem>> {
        validate_search(query)?;
        let vector = self.config.embed_query(query.query.as_deref()).await?;
        let now = self.config.now();
        self.reap(now).await?;
        let namespaces = self.namespaces_under(&query.prefix).await?;
        let mut ids = Vec::new();
        if !namespaces.is_empty() {
            let mut pipe = redis::pipe();
            for namespace in &namespaces {
                pipe.cmd("SMEMBERS").arg(self.keys_key(namespace));
            }
            let keys: Vec<Vec<String>> = self.connection.run_pipe(&pipe).await?;
            for (namespace, keys) in namespaces.iter().zip(keys) {
                ids.extend(keys.into_iter().map(|key| (namespace.clone(), key)));
            }
        }
        let mut candidates = Vec::new();
        let mut ttl = HashMap::new();
        for found in self.read(&ids, vector.is_some()).await? {
            if self.hidden(&found, now)
                || !query.filter.as_ref().is_none_or(|f| matches_filter(&found.item.value, f))
            {
                continue;
            }
            let score = vector.as_deref().and_then(|v| best_score(&found.vectors, v));
            let id = (found.item.namespace.clone(), found.item.key.clone());
            ttl.insert(id, found.expires_at_ms.is_some());
            candidates.push((found.item, score));
        }
        let found = rank(candidates, vector.is_some(), query.offset, query.limit);
        if self.config.refresh(query.refresh_ttl) {
            let expiring: Vec<(&[String], &str)> = found
                .iter()
                .filter(|hit| {
                    ttl.get(&(hit.item.namespace.clone(), hit.item.key.clone())) == Some(&true)
                })
                .map(|hit| (hit.item.namespace.as_slice(), hit.item.key.as_str()))
                .collect();
            self.refresh(&expiring, now).await?;
        }
        Ok(found)
    }

    async fn list_namespaces(&self, op: &ListNamespacesOp) -> Result<Vec<Vec<String>>> {
        op.match_conditions.iter().try_for_each(|c| validate_namespace_labels(&c.path))?;
        let now = self.config.now();
        self.reap(now).await?;
        let mut namespaces = self.namespaces_under(&literal_prefix(op)).await?;
        if self.config.ttl.omit_expired && !namespaces.is_empty() {
            let mut pipe = redis::pipe();
            for namespace in &namespaces {
                pipe.cmd("SMEMBERS").arg(self.keys_key(namespace));
            }
            let keys: Vec<Vec<String>> = self.connection.run_pipe(&pipe).await?;
            let mut live = Vec::new();
            for (namespace, keys) in namespaces.into_iter().zip(keys) {
                let ids: Vec<_> = keys.into_iter().map(|k| (namespace.clone(), k)).collect();
                if self.read(&ids, false).await?.iter().any(|f| !self.hidden(f, now)) {
                    live.push(namespace);
                }
            }
            namespaces = live;
        }
        Ok(list_namespaces_in(namespaces, op))
    }

    fn supports_ttl(&self) -> bool {
        true
    }

    fn ttl_config(&self) -> Option<TtlConfig> {
        Some(self.config.ttl)
    }

    async fn sweep(&self) -> Result<usize> {
        let now = self.config.now();
        let mut command = redis::cmd("ZRANGEBYSCORE");
        command.arg(self.expiry_key()).arg("-inf").arg(now);
        let due: Vec<String> = self.connection.run(&command).await?;
        let mut removed = 0;
        for item in due {
            match self.parse_item_key(&item) {
                Some((namespace, key)) => {
                    if self.delete_item(&namespace, &key).await? {
                        removed += 1;
                    }
                }
                None => {
                    let mut command = redis::cmd("ZREM");
                    command.arg(self.expiry_key()).arg(&item);
                    self.connection.run::<()>(&command).await?;
                }
            }
        }
        Ok(removed)
    }
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used)]

    use super::*;

    #[test]
    fn non_finite_floats_are_found_and_named() {
        let value = serde_json::json!({"a": [1.5, {"b": {"$python_float": "-Infinity"}}]});
        let error = load_error(&json_dumps(non_finite(&value).unwrap()));
        assert!(error.to_string().contains("cannot hold -Infinity"), "{error}");
        assert!(non_finite(&serde_json::json!({"a": [1.5, null]})).is_none());
    }

    #[test]
    fn keys_round_trip() {
        let ns = vec!["a:b".to_owned(), "c\\".to_owned()];
        let key = item_key(&ns, "k:1");
        assert_eq!(parse_item_key(&key), Some((ns.clone(), "k:1".to_owned())));
        assert_eq!(decode(&encode(&ns)).unwrap(), ns);
        let high = upper_bound(&encode(&["a".to_owned()])).unwrap();
        assert!(encode(&["a".to_owned(), "z".to_owned()]) < high);
        assert!(encode(&["ab".to_owned()]) >= high);
    }
}
