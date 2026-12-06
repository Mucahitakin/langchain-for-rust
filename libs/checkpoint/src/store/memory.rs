//! Store in memory. Python `langgraph.store.memory.InMemoryStore`.

use std::collections::BTreeMap;
use std::sync::{Mutex, MutexGuard, PoisonError};

use async_trait::async_trait;
use langchain_core::Result;
use serde_json::Value;

use super::base::{validate_namespace_labels, validate_put, validate_search};
use super::index::{best_score, list_namespaces_in, matches_filter, rank};
use super::{
    Item, ListNamespacesOp, PutOptions, SearchItem, SearchQuery, Store, StoreConfig, TtlConfig,
};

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

/// Keeps items until the process ends or a sweep deletes them after they
/// expire.
///
/// Unlike Python's `InMemoryStore` it supports time to live, like the
/// PostgreSQL and SQLite stores; expired items stay readable until
/// [`Store::sweep`] (or a [`TtlSweeper`](super::TtlSweeper)) deletes them,
/// unless [`TtlConfig::omit_expired`] is set.
///
/// Searches scan every item under the prefix and compare every stored vector
/// with the query, so they take time linear in the items searched.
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

    fn hidden(&self, entry: &Entry, now: u64) -> bool {
        self.config.ttl.omit_expired && entry.expired(now)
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
        validate_put(self, namespace, &value, options.ttl)?;
        // Embed before locking: the lock must not be held across an await.
        let vectors = self.config.embed_value(&value, &options.index).await?;
        let now = self.config.now();
        let ttl_ms = self.config.ttl_ms(options.ttl);
        let id = (namespace.to_vec(), key.to_owned());
        let mut entries = self.entries();
        let created_at_ms = entries.get(&id).map_or(now, |old| old.item.created_at_ms);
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
        self.get_with(namespace, key, None).await
    }

    async fn get_with(
        &self,
        namespace: &[String],
        key: &str,
        refresh_ttl: Option<bool>,
    ) -> Result<Option<Item>> {
        validate_namespace_labels(namespace)?;
        let now = self.config.now();
        let refresh = self.config.refresh(refresh_ttl);
        let mut entries = self.entries();
        let Some(entry) = entries.get_mut(&(namespace.to_vec(), key.to_owned())) else {
            return Ok(None);
        };
        if self.hidden(entry, now) {
            return Ok(None);
        }
        if refresh {
            entry.refresh(now);
        }
        Ok(Some(entry.item.clone()))
    }

    async fn delete(&self, namespace: &[String], key: &str) -> Result<()> {
        validate_namespace_labels(namespace)?;
        self.entries().remove(&(namespace.to_vec(), key.to_owned()));
        Ok(())
    }

    async fn search(&self, prefix: &[String], limit: usize, offset: usize) -> Result<Vec<Item>> {
        let query = SearchQuery { prefix: prefix.to_vec(), limit, offset, ..Default::default() };
        Ok(self.search_with(&query).await?.into_iter().map(|found| found.item).collect())
    }

    async fn search_with(&self, query: &SearchQuery) -> Result<Vec<SearchItem>> {
        validate_search(query)?;
        let vector = self.config.embed_query(query.query.as_deref()).await?;
        let refresh = self.config.refresh(query.refresh_ttl);
        let now = self.config.now();
        let mut entries = self.entries();
        let mut candidates = Vec::new();
        let start = (query.prefix.clone(), String::new());
        for (_, entry) in
            entries.range(start..).take_while(|(id, _)| id.0.starts_with(&query.prefix))
        {
            if !self.hidden(entry, now)
                && query.filter.as_ref().is_none_or(|f| matches_filter(&entry.item.value, f))
            {
                let score = vector.as_deref().and_then(|v| best_score(&entry.vectors, v));
                candidates.push((entry.item.clone(), score));
            }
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

    async fn list_namespaces(&self, op: &ListNamespacesOp) -> Result<Vec<Vec<String>>> {
        op.match_conditions.iter().try_for_each(|c| validate_namespace_labels(&c.path))?;
        let now = self.config.now();
        let entries = self.entries();
        let mut namespaces: Vec<Vec<String>> = entries
            .iter()
            .filter(|(_, entry)| !self.hidden(entry, now))
            .map(|((namespace, _), _)| namespace.clone())
            .collect();
        namespaces.dedup();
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
        let store = InMemoryStore::with_config(StoreConfig::default().with_clock(|| 5));
        for (namespace, key) in
            [(ns(&["a"]), "1"), (ns(&["a", "x"]), "2"), (ns(&["ab"]), "3"), (ns(&["b"]), "1")]
        {
            store.put(&namespace, key, json!({"k": key})).await.unwrap();
        }
        let found = store.search(&ns(&["a"]), 10, 0).await.unwrap();
        assert_eq!(found.iter().map(|i| i.key.as_str()).collect::<Vec<_>>(), ["1", "2"]);
        assert_eq!(store.search(&[], 2, 1).await.unwrap().len(), 2);
        store.delete(&ns(&["a"]), "1").await.unwrap();
        assert!(store.get(&ns(&["a"]), "1").await.unwrap().is_none());
        assert!(store.get(&ns(&["b"]), "1").await.unwrap().is_some());
        assert!(store.put(&ns(&["a"]), "k", json!("not an object")).await.is_err());
        assert!(store.put(&ns(&["a.b"]), "k", json!({})).await.is_err());
        assert!(store.get(&ns(&["a.b"]), "k").await.is_err());
    }
}
