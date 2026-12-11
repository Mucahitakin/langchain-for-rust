//! The client-side response cache of a FastMCP `Client` (SEP-2549), the MCP
//! SDK's `ClientResponseCache` with its default in-memory store.
//!
//! The cache belongs to one [`McpClient`](crate::McpClient), not to a
//! session: it outlives reconnections, and
//! [`new_client`](crate::McpClient::new_client) gives the copy an empty one.
//! Entries are kept per protocol version and in two arms, `"private"` (also
//! keyed by the partition) and `"public"`; the server's `ttlMs` and
//! `cacheScope` hints count only on a modern connection.

use std::collections::HashMap;
use std::sync::{Mutex, PoisonError};
use std::time::{Duration, Instant};

use rmcp::model::{CacheScope, ProtocolVersion};
use serde_json::Value;

use crate::session::CacheMode;

/// Longest time a response is kept, whatever the server says, the SDK's
/// `MAX_TTL_MS` (24 hours).
pub const MAX_TTL_MS: u64 = 24 * 60 * 60 * 1000;

/// Configuration of a client's response cache, the MCP SDK's `CacheConfig`
/// with its in-memory store.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub struct ResponseCacheConfig {
    /// Isolates `"private"` entries, for example one value per verified
    /// credential, the SDK's `partition` (default empty).
    pub partition: String,
    /// Time to live of a result without a `ttlMs` hint, in milliseconds,
    /// the SDK's `default_ttl_ms`; the default `0` leaves such results
    /// uncached.
    pub default_ttl_ms: u64,
    /// Serves `"public"` entries across every partition, the SDK's
    /// `share_public`.
    pub share_public: bool,
    /// Most entries kept, the least recently used going first; `0` for no
    /// bound. The store's default is 1024.
    pub max_entries: usize,
}

impl Default for ResponseCacheConfig {
    fn default() -> Self {
        Self { partition: String::new(), default_ttl_ms: 0, share_public: false, max_entries: 1024 }
    }
}

impl ResponseCacheConfig {
    /// The default configuration, FastMCP's `cache=True`.
    pub fn new() -> Self {
        Self::default()
    }

    /// Sets the partition of `"private"` entries.
    #[must_use]
    pub fn with_partition(mut self, partition: impl Into<String>) -> Self {
        self.partition = partition.into();
        self
    }

    /// Sets the time to live of results without a `ttlMs` hint.
    #[must_use]
    pub fn with_default_ttl(mut self, ttl: Duration) -> Self {
        self.default_ttl_ms = u64::try_from(ttl.as_millis()).unwrap_or(u64::MAX);
        self
    }

    /// Serves `"public"` entries across partitions.
    #[must_use]
    pub fn with_share_public(mut self, share: bool) -> Self {
        self.share_public = share;
        self
    }

    /// Sets the most entries kept (`0` for no bound).
    #[must_use]
    pub fn with_max_entries(mut self, max_entries: usize) -> Self {
        self.max_entries = max_entries;
        self
    }
}

struct Entry {
    value: Value,
    expires_at: Instant,
    public: bool,
    used: u64,
}

#[derive(Default)]
struct Store {
    entries: HashMap<String, Entry>,
    /// Evictions per `(method, params_key)`: a fetch started before one is
    /// not written back.
    generations: HashMap<(String, String), u64>,
    tick: u64,
}

/// A client's response cache.
pub(crate) struct ResponseCache {
    config: ResponseCacheConfig,
    store: Mutex<Store>,
}

impl std::fmt::Debug for ResponseCache {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ResponseCache").field("config", &self.config).finish_non_exhaustive()
    }
}

fn is_modern(version: &ProtocolVersion) -> bool {
    !version.has_initialize()
}

impl ResponseCache {
    pub(crate) fn new(config: ResponseCacheConfig) -> Self {
        Self { config, store: Mutex::new(Store::default()) }
    }

    fn lock(&self) -> std::sync::MutexGuard<'_, Store> {
        self.store.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// The key of one arm, the SDK's JSON array `[scope, version, id]` plus
    /// the partition for private entries or unshared public ones.
    fn arm(
        &self,
        method: &str,
        params_key: &str,
        version: &ProtocolVersion,
        public: bool,
    ) -> String {
        let mut arm = vec![
            Value::from(method),
            Value::from(params_key),
            Value::from(if public { "public" } else { "private" }),
            Value::from(version.as_str()),
        ];
        if !public || !self.config.share_public {
            arm.push(Value::from(self.config.partition.as_str()));
        }
        Value::Array(arm).to_string()
    }

    /// The eviction count of a key, taken before a fetch.
    pub(crate) fn generation(&self, method: &str, params_key: &str) -> u64 {
        let key = (method.to_owned(), params_key.to_owned());
        self.lock().generations.get(&key).copied().unwrap_or(0)
    }

    /// A fresh entry: the private arm first, then the public one.
    pub(crate) fn read(
        &self,
        method: &str,
        params_key: &str,
        version: &ProtocolVersion,
    ) -> Option<Value> {
        let now = Instant::now();
        let private = self.arm(method, params_key, version, false);
        let public = self.arm(method, params_key, version, true);
        let mut store = self.lock();
        store.tick += 1;
        let tick = store.tick;
        for (key, want_public) in [(private, false), (public, true)] {
            if let Some(entry) = store.entries.get_mut(&key) {
                if entry.expires_at > now && entry.public == want_public {
                    entry.used = tick;
                    return Some(entry.value.clone());
                }
                if entry.public != want_public {
                    store.entries.remove(&key);
                }
            }
        }
        None
    }

    /// Stores a fetched result as the SDK's `write` does: not after an
    /// eviction that happened during the fetch; a result that may not be
    /// kept (time to live `0`) removes a refreshed key instead.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn write(
        &self,
        method: &str,
        params_key: &str,
        version: &ProtocolVersion,
        value: Value,
        ttl_ms: Option<u64>,
        scope: Option<CacheScope>,
        generation: u64,
        mode: CacheMode,
    ) {
        let modern = is_modern(version);
        let ttl = match ttl_ms {
            Some(ttl) if modern => ttl,
            _ => self.config.default_ttl_ms,
        }
        .min(MAX_TTL_MS);
        let public = modern && scope == Some(CacheScope::Public);
        let own = self.arm(method, params_key, version, public);
        let other = self.arm(method, params_key, version, !public);
        let mut store = self.lock();
        let key = (method.to_owned(), params_key.to_owned());
        if store.generations.get(&key).copied().unwrap_or(0) != generation {
            return;
        }
        if ttl == 0 {
            if mode == CacheMode::Refresh {
                store.entries.remove(&own);
                store.entries.remove(&other);
            }
            return;
        }
        store.entries.remove(&other);
        store.tick += 1;
        let used = store.tick;
        let expires_at = Instant::now() + Duration::from_millis(ttl);
        store.entries.insert(own, Entry { value, expires_at, public, used });
        let max = self.config.max_entries;
        while max > 0 && store.entries.len() > max {
            let oldest = store
                .entries
                .iter()
                .min_by_key(|(_, entry)| entry.used)
                .map(|(key, _)| key.clone());
            match oldest {
                Some(oldest) => store.entries.remove(&oldest),
                None => break,
            };
        }
    }

    /// Drops every entry of a list method, the SDK's `evict_method`, so that
    /// a fetch in flight is not written back.
    pub(crate) fn evict_method(&self, method: &str) {
        let mut store = self.lock();
        let key = (method.to_owned(), String::new());
        *store.generations.entry(key).or_insert(0) += 1;
        let prefix = Value::Array(vec![Value::from(method), Value::from("")]).to_string();
        // The arms of the key are JSON arrays that start with these two
        // elements.
        let prefix = &prefix[..prefix.len() - 1];
        store.entries.retain(|arm, _| !arm.starts_with(prefix));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const MODERN: ProtocolVersion = ProtocolVersion::LATEST;

    #[test]
    fn keeps_a_result_for_its_ttl_and_drops_an_uncacheable_refresh() {
        let cache = ResponseCache::new(ResponseCacheConfig::new());
        let generation = cache.generation("tools/list", "");
        let one = Value::from(1);
        cache.write(
            "tools/list",
            "",
            &MODERN,
            one.clone(),
            Some(60_000),
            None,
            generation,
            CacheMode::Use,
        );
        assert_eq!(cache.read("tools/list", "", &MODERN), Some(one.clone()));
        // A result without a hint is not kept by default; a refresh drops the old entry.
        cache.write(
            "tools/list",
            "",
            &MODERN,
            Value::from(2),
            None,
            None,
            generation,
            CacheMode::Use,
        );
        assert_eq!(cache.read("tools/list", "", &MODERN), Some(one));
        cache.write(
            "tools/list",
            "",
            &MODERN,
            Value::from(2),
            None,
            None,
            generation,
            CacheMode::Refresh,
        );
        assert_eq!(cache.read("tools/list", "", &MODERN), None);
    }

    #[test]
    fn an_eviction_during_a_fetch_wins() {
        let cache = ResponseCache::new(ResponseCacheConfig::new());
        let generation = cache.generation("tools/list", "");
        cache.evict_method("tools/list");
        cache.write(
            "tools/list",
            "",
            &MODERN,
            Value::from(1),
            Some(60_000),
            None,
            generation,
            CacheMode::Use,
        );
        assert_eq!(cache.read("tools/list", "", &MODERN), None);
    }

    #[test]
    fn partitions_private_entries_and_versions() {
        let a = ResponseCache::new(ResponseCacheConfig::new().with_partition("a"));
        let g = a.generation("tools/list", "");
        a.write(
            "tools/list",
            "",
            &MODERN,
            Value::from(1),
            Some(60_000),
            Some(CacheScope::Public),
            g,
            CacheMode::Use,
        );
        assert_eq!(a.read("tools/list", "", &MODERN), Some(Value::from(1)));
        assert_eq!(a.read("tools/list", "", &ProtocolVersion::LATEST_WITH_INITIALIZE), None);
    }
}
