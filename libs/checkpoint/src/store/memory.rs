//! Store in memory.

use std::collections::BTreeMap;
use std::sync::{Mutex, MutexGuard, PoisonError};

use async_trait::async_trait;
use langchain_core::Result;
use serde_json::Value;

use super::index::{best_score, matches_filter, rank};
use super::{Item, PutOptions, SearchItem, SearchQuery, Store, StoreConfig};

type Id = (Vec<String>, String);

struct Entry {
    item: Item,
    vectors: Vec<Vec<f32>>,
    ttl_ms: Option<u64>,
    expires_at_ms: Option<u64>,
}

impl Entry {
    fn expired(&self, now: u64) -> bool {
        self.expires_at_ms.is_some_and(|at| at <= now)
    }

    fn refresh(&mut self, now: u64) {
        if let Some(ttl) = self.ttl_ms {
            self.expires_at_ms = Some(now.saturating_add(ttl));
        }
    }
}

/// Keeps items until the process ends or they expire.
///
/// Searches scan every item under the prefix and compare every stored vector
/// with the query, so they take time linear in the items searched. Expired
/// items are dropped when a read meets them or on [`Store::sweep`]; call it
/// now and then if many items expire unread.
#[derive(Default)]
pub struct InMemoryStore {
    config: StoreConfig,
    entries: Mutex<BTreeMap<Id, Entry>>,
}

impl InMemoryStore {
    /// Creates an empty store without index or expiry.
    pub fn new() -> Self {
        Self::default()
    }

    /// Creates an empty store with an index, expiry or clock.
    pub fn with_config(config: StoreConfig) -> Self {
        Self { config, entries: Mutex::default() }
    }

    fn entries(&self) -> MutexGuard<'_, BTreeMap<Id, Entry>> {
        self.entries.lock().unwrap_or_else(PoisonError::into_inner)
    }
}

#[async_trait]
impl Store for InMemoryStore {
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
        // Embed before locking: the lock must not be held across an await.
        let vectors = self.config.embed_value(&value, &options.index).await?;
        let now = self.config.now();
        let ttl_ms = self.config.ttl_ms(options.ttl);
        let id = (namespace.to_vec(), key.to_owned());
        let mut entries = self.entries();
        let created_at_ms = entries
            .get(&id)
            .filter(|old| !old.expired(now))
            .map_or(now, |old| old.item.created_at_ms);
        let item = Item {
            namespace: id.0.clone(),
            key: id.1.clone(),
            value,
            created_at_ms,
            updated_at_ms: now,
        };
        let expires_at_ms = ttl_ms.map(|ttl| now.saturating_add(ttl));
        entries.insert(id, Entry { item, vectors, ttl_ms, expires_at_ms });
        Ok(())
    }

    async fn get(&self, namespace: &[String], key: &str) -> Result<Option<Item>> {
        let now = self.config.now();
        let id = (namespace.to_vec(), key.to_owned());
        let mut entries = self.entries();
        let Some(entry) = entries.get_mut(&id) else { return Ok(None) };
        if entry.expired(now) {
            entries.remove(&id);
            return Ok(None);
        }
        if self.config.ttl.refresh_on_read {
            entry.refresh(now);
        }
        Ok(Some(entry.item.clone()))
    }

    async fn delete(&self, namespace: &[String], key: &str) -> Result<()> {
        self.entries().remove(&(namespace.to_vec(), key.to_owned()));
        Ok(())
    }

    async fn search(&self, prefix: &[String], limit: usize, offset: usize) -> Result<Vec<Item>> {
        let query = SearchQuery { prefix: prefix.to_vec(), limit, offset, ..Default::default() };
        Ok(self.search_with(&query).await?.into_iter().map(|found| found.item).collect())
    }

    async fn search_with(&self, query: &SearchQuery) -> Result<Vec<SearchItem>> {
        let vector = self.config.embed_query(query.query.as_deref()).await?;
        let refresh = query.refresh_ttl.unwrap_or(self.config.ttl.refresh_on_read);
        let now = self.config.now();
        let mut entries = self.entries();
        let mut expired = Vec::new();
        let mut candidates = Vec::new();
        let start = (query.prefix.clone(), String::new());
        for (id, entry) in
            entries.range(start..).take_while(|(id, _)| id.0.starts_with(&query.prefix))
        {
            if entry.expired(now) {
                expired.push(id.clone());
            } else if query.filter.as_ref().is_none_or(|f| matches_filter(&entry.item.value, f)) {
                let score = vector.as_deref().and_then(|v| best_score(&entry.vectors, v));
                candidates.push((entry.item.clone(), score));
            }
        }
        for id in &expired {
            entries.remove(id);
        }
        let found = rank(candidates, vector.is_some(), query.offset, query.limit);
        if refresh {
            for hit in &found {
                let id = (hit.item.namespace.clone(), hit.item.key.clone());
                if let Some(entry) = entries.get_mut(&id) {
                    entry.refresh(now);
                }
            }
        }
        Ok(found)
    }

    async fn sweep(&self) -> Result<usize> {
        let now = self.config.now();
        let mut entries = self.entries();
        let before = entries.len();
        entries.retain(|_, entry| !entry.expired(now));
        Ok(before - entries.len())
    }
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used)]

    use serde_json::json;

    use super::*;

    #[tokio::test]
    async fn namespaces_are_isolated_and_searched_by_prefix() {
        let ns = |parts: &[&str]| parts.iter().map(|p| (*p).to_owned()).collect::<Vec<_>>();
        let store = InMemoryStore::new();
        for (namespace, key) in
            [(ns(&["a"]), "1"), (ns(&["a", "x"]), "2"), (ns(&["ab"]), "3"), (ns(&["b"]), "1")]
        {
            store.put(&namespace, key, json!(key)).await.unwrap();
        }
        let found = store.search(&ns(&["a"]), 10, 0).await.unwrap();
        assert_eq!(found.iter().map(|i| i.key.as_str()).collect::<Vec<_>>(), ["1", "2"]);
        assert_eq!(store.search(&[], 2, 1).await.unwrap().len(), 2);
        store.delete(&ns(&["a"]), "1").await.unwrap();
        assert!(store.get(&ns(&["a"]), "1").await.unwrap().is_none());
        assert!(store.get(&ns(&["b"]), "1").await.unwrap().is_some());
    }
}
