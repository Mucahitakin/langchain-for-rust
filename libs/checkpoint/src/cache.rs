//! Caches of node results. Mirrors Python's `langgraph.cache`.
//!
//! | Python                                  | Rust                              |
//! |-----------------------------------------|-----------------------------------|
//! | `BaseCache`                             | [`Cache`]                         |
//! | `get(keys)` / `aget(keys)`              | [`Cache::get`]                    |
//! | `set(pairs)` / `aset(pairs)`            | [`Cache::set`]                    |
//! | `clear(namespaces)` / `aclear(...)`     | [`Cache::clear`]                  |
//! | `Namespace`, `FullKey`                  | [`Namespace`], [`FullKey`]        |
//! | `BaseCache.serde`, `SerializerProtocol` | [`Serializer`], [`JsonPlusSerializer`]|
//! | `InMemoryCache`                         | [`InMemoryCache`]                 |
//! | `SqliteCache`                           | `langgraph_checkpoint_sqlite::SqliteCache` |
//! | `RedisCache`                            | `langgraph_checkpoint_redis::RedisCache`   |
//!
//! Methods are async only: Rust has no separate `aget`/`aset`/`aclear`.
//! Time to live is a [`Duration`] rather than whole seconds.

use std::collections::HashMap;
use std::fmt;
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};
use std::time::Duration;

use async_trait::async_trait;
use langchain_core::Result;
use serde_json::Value;
use sha2::{Digest, Sha256};

use crate::now_ms;
use crate::serializer::{JsonPlusSerializer, Serializer};
use crate::store::Clock;

/// Labels grouping cache entries. Python `Namespace`.
pub type Namespace = Vec<String>;

/// A namespace and a key within it. Python `FullKey`.
pub type FullKey = (Namespace, String);

/// What [`Cache::set`] takes: for each key, the value and how long it stays
/// valid (`None`: until cleared).
pub type CacheEntries = HashMap<FullKey, (Value, Option<Duration>)>;

/// Stores node results between runs. Python `BaseCache`.
///
/// Entries expire after their time to live; expired entries are never
/// returned.
#[async_trait]
pub trait Cache: Send + Sync {
    /// The valid cached values among `keys`; missing and expired keys are
    /// left out.
    async fn get(&self, keys: &[FullKey]) -> Result<HashMap<FullKey, Value>>;

    /// Stores values, replacing earlier ones under the same keys.
    async fn set(&self, pairs: CacheEntries) -> Result<()>;

    /// Deletes the entries of these namespaces, or everything with `None`.
    async fn clear(&self, namespaces: Option<&[Namespace]>) -> Result<()>;
}

/// The default cache key of a node input: the SHA-256 of its JSON, in hex.
/// Python `default_cache_key` (which hashes the pickled input with xxh3).
///
/// Keys of objects are sorted, at every depth, before hashing, so the key
/// does not depend on the order in which the input's fields were inserted:
/// equal inputs always get the same key, the key of their compact JSON with
/// sorted keys.
pub fn default_cache_key(input: &Value) -> String {
    let canonical = serde_json::to_string(&Canonical(input)).unwrap_or_else(|_| input.to_string());
    let digest = Sha256::digest(canonical.as_bytes());
    digest.iter().map(|b| format!("{b:02x}")).collect()
}

/// A JSON value that serializes with the keys of its objects sorted.
struct Canonical<'a>(&'a Value);

impl serde::Serialize for Canonical<'_> {
    fn serialize<S: serde::Serializer>(
        &self,
        serializer: S,
    ) -> std::result::Result<S::Ok, S::Error> {
        use serde::ser::{SerializeMap, SerializeSeq};
        match self.0 {
            Value::Object(map) => {
                let mut entries: Vec<(&String, &Value)> = map.iter().collect();
                entries.sort_unstable_by(|a, b| a.0.cmp(b.0));
                let mut out = serializer.serialize_map(Some(entries.len()))?;
                for (key, value) in entries {
                    out.serialize_entry(key, &Canonical(value))?;
                }
                out.end()
            }
            Value::Array(items) => {
                let mut out = serializer.serialize_seq(Some(items.len()))?;
                for item in items {
                    out.serialize_element(&Canonical(item))?;
                }
                out.end()
            }
            other => other.serialize(serializer),
        }
    }
}

/// The SHA-256 of `raw` in hex: the cache key Python makes with
/// `xxh3_128_hexdigest` of what a `CachePolicy.key_func` returned.
pub fn hash_key(raw: &str) -> String {
    Sha256::digest(raw.as_bytes()).iter().map(|b| format!("{b:02x}")).collect()
}

/// When an entry set at `now_ms` with `ttl` expires, `None` for never.
pub fn expiry_ms(now_ms: u64, ttl: Option<Duration>) -> Option<u64> {
    ttl.map(|ttl| now_ms.saturating_add(u64::try_from(ttl.as_millis()).unwrap_or(u64::MAX)))
}

struct Entry {
    encoding: String,
    data: Vec<u8>,
    expires_at_ms: Option<u64>,
}

/// Keeps entries in memory until the process ends. Python `InMemoryCache`.
///
/// Expired entries are deleted when a read finds them, as in Python.
pub struct InMemoryCache {
    entries: Mutex<HashMap<Namespace, HashMap<String, Entry>>>,
    serde: Arc<dyn Serializer>,
    clock: Clock,
    capacity: Option<usize>,
}

impl fmt::Debug for InMemoryCache {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("InMemoryCache").field("capacity", &self.capacity).finish_non_exhaustive()
    }
}

impl Default for InMemoryCache {
    fn default() -> Self {
        Self {
            entries: Mutex::default(),
            serde: Arc::new(JsonPlusSerializer),
            clock: Arc::new(now_ms),
            capacity: None,
        }
    }
}

impl InMemoryCache {
    /// Creates an empty, unbounded cache.
    pub fn new() -> Self {
        Self::default()
    }

    /// Serializes values with `serde` instead of MessagePack. Python `serde=`.
    #[must_use]
    pub fn with_serde(mut self, serde: Arc<dyn Serializer>) -> Self {
        self.serde = serde;
        self
    }

    /// Tells time with `clock` (milliseconds since 1970).
    #[must_use]
    pub fn with_clock(mut self, clock: impl Fn() -> u64 + Send + Sync + 'static) -> Self {
        self.clock = Arc::new(clock);
        self
    }

    /// Bounds memory: when `capacity` entries are stored, a write first drops
    /// expired entries, then everything. Python's cache is unbounded.
    #[must_use]
    pub fn with_capacity(mut self, capacity: usize) -> Self {
        self.capacity = Some(capacity);
        self
    }

    fn entries(&self) -> MutexGuard<'_, HashMap<Namespace, HashMap<String, Entry>>> {
        self.entries.lock().unwrap_or_else(PoisonError::into_inner)
    }
}

fn valid(entry: &Entry, now: u64) -> bool {
    entry.expires_at_ms.is_none_or(|at| now < at)
}

#[async_trait]
impl Cache for InMemoryCache {
    async fn get(&self, keys: &[FullKey]) -> Result<HashMap<FullKey, Value>> {
        let now = (self.clock)();
        let mut entries = self.entries();
        let mut found = HashMap::new();
        for (namespace, key) in keys {
            let Some(space) = entries.get_mut(namespace) else { continue };
            let Some(entry) = space.get(key) else { continue };
            if valid(entry, now) {
                let value = self.serde.loads_typed(&entry.encoding, &entry.data)?;
                found.insert((namespace.clone(), key.clone()), value);
            } else {
                space.remove(key);
            }
        }
        Ok(found)
    }

    async fn set(&self, pairs: CacheEntries) -> Result<()> {
        let now = (self.clock)();
        let mut encoded = Vec::with_capacity(pairs.len());
        for ((namespace, key), (value, ttl)) in pairs {
            let (encoding, data) = self.serde.dumps_typed(&value)?;
            encoded.push((
                namespace,
                key,
                Entry { encoding, data, expires_at_ms: expiry_ms(now, ttl) },
            ));
        }
        let mut entries = self.entries();
        if let Some(capacity) = self.capacity {
            let stored: usize = entries.values().map(HashMap::len).sum();
            if stored + encoded.len() > capacity {
                entries.values_mut().for_each(|space| space.retain(|_, e| valid(e, now)));
                entries.retain(|_, space| !space.is_empty());
                let stored: usize = entries.values().map(HashMap::len).sum();
                if stored + encoded.len() > capacity {
                    entries.clear();
                }
            }
        }
        for (namespace, key, entry) in encoded {
            entries.entry(namespace).or_default().insert(key, entry);
        }
        Ok(())
    }

    async fn clear(&self, namespaces: Option<&[Namespace]>) -> Result<()> {
        let mut entries = self.entries();
        match namespaces {
            None => entries.clear(),
            Some(namespaces) => {
                for namespace in namespaces {
                    entries.remove(namespace);
                }
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used)]

    use std::sync::atomic::{AtomicU64, Ordering};

    use serde_json::json;

    use super::*;

    fn key(ns: &[&str], key: &str) -> FullKey {
        (ns.iter().map(|s| (*s).to_owned()).collect(), key.to_owned())
    }

    #[tokio::test]
    async fn capacity_drops_expired_then_everything() {
        let clock = Arc::new(AtomicU64::new(0));
        let time = Arc::clone(&clock);
        let cache =
            InMemoryCache::new().with_capacity(2).with_clock(move || time.load(Ordering::SeqCst));
        let short = Some(Duration::from_millis(5));
        cache.set(HashMap::from([(key(&["a"], "1"), (json!(1), short))])).await.unwrap();
        cache.set(HashMap::from([(key(&["a"], "2"), (json!(2), None))])).await.unwrap();
        clock.store(10, Ordering::SeqCst);
        cache.set(HashMap::from([(key(&["a"], "3"), (json!(3), None))])).await.unwrap();
        let all = [key(&["a"], "1"), key(&["a"], "2"), key(&["a"], "3")];
        assert_eq!(cache.get(&all).await.unwrap().len(), 2);
        cache.set(HashMap::from([(key(&["a"], "4"), (json!(4), None))])).await.unwrap();
        assert_eq!(cache.get(&all).await.unwrap().len(), 0);
    }

    #[test]
    fn keys_are_stable_hashes() {
        let a = default_cache_key(&json!({"x": [1, 2]}));
        assert_eq!(a.len(), 64);
        assert_eq!(a, default_cache_key(&json!({"x": [1, 2]})));
        assert_ne!(a, default_cache_key(&json!({"x": [2, 1]})));
    }

    #[test]
    fn keys_do_not_depend_on_the_order_of_fields() {
        let mut inner = serde_json::Map::new();
        inner.insert("b".into(), json!(1));
        inner.insert("a".into(), json!([{"z": 1, "y": 2}]));
        let mut outer = serde_json::Map::new();
        outer.insert("q".into(), Value::Object(inner));
        outer.insert("p".into(), json!(null));
        let mut reversed_inner = serde_json::Map::new();
        reversed_inner.insert("a".into(), json!([{"y": 2, "z": 1}]));
        reversed_inner.insert("b".into(), json!(1));
        let mut reversed = serde_json::Map::new();
        reversed.insert("p".into(), json!(null));
        reversed.insert("q".into(), Value::Object(reversed_inner));
        let key = default_cache_key(&Value::Object(outer));
        assert_eq!(key, default_cache_key(&Value::Object(reversed)));
        // The key of the compact JSON with sorted keys, as before objects
        // kept their insertion order, so that stored entries still match.
        let sorted = r#"{"p":null,"q":{"a":[{"y":2,"z":1}],"b":1}}"#;
        assert_eq!(key, hash_key(sorted));
    }

    #[tokio::test]
    async fn stores_msgpack_and_reads_old_json_entries() {
        let cache = InMemoryCache::new();
        cache
            .set(HashMap::from([(key(&["a"], "1"), (json!({"a": u64::MAX}), None))]))
            .await
            .unwrap();
        assert_eq!(cache.entries()[&vec!["a".to_owned()]]["1"].encoding, "msgpack");
        let (encoding, data) = crate::JsonSerializer.dumps_typed(&json!([1])).unwrap();
        cache
            .entries()
            .entry(vec!["a".to_owned()])
            .or_default()
            .insert("2".into(), Entry { encoding, data, expires_at_ms: None });
        let found = cache.get(&[key(&["a"], "1"), key(&["a"], "2")]).await.unwrap();
        assert_eq!(found[&key(&["a"], "1")], json!({"a": u64::MAX}));
        assert_eq!(found[&key(&["a"], "2")], json!([1]));
    }
}
