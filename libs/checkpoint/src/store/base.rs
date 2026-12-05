//! Interface.

use std::time::Duration;

use async_trait::async_trait;
use langchain_core::Result;
use serde_json::{Map, Value};

use super::index::matches_filter;

/// A stored value.
#[derive(Debug, Clone, PartialEq)]
pub struct Item {
    /// Path of the collection, for example `["users", "42"]`.
    pub namespace: Vec<String>,
    /// Name within the collection.
    pub key: String,
    /// The value.
    pub value: Value,
    /// First write.
    pub created_at_ms: u64,
    /// Last write.
    pub updated_at_ms: u64,
}

/// An item found by [`Store::search_with`].
#[derive(Debug, Clone, PartialEq)]
pub struct SearchItem {
    /// The item.
    pub item: Item,
    /// Cosine similarity to the query text; `None` when no query was given,
    /// the store has no index, or the item was not embedded.
    pub score: Option<f32>,
}

/// What [`Store::search_with`] looks for.
#[derive(Debug, Clone, PartialEq)]
pub struct SearchQuery {
    /// Namespace to search, including the namespaces below it.
    pub prefix: Vec<String>,
    /// Text to rank by similarity; needs a store built with an index.
    pub query: Option<String>,
    /// Top-level fields the value must have, compared for equality.
    pub filter: Option<Map<String, Value>>,
    /// Most items to return.
    pub limit: usize,
    /// Items to skip first.
    pub offset: usize,
    /// Whether returned items get their time to live renewed; `None` uses
    /// the store's setting.
    pub refresh_ttl: Option<bool>,
}

impl SearchQuery {
    /// Searches `prefix` for the first ten items.
    pub fn new(prefix: impl IntoIterator<Item = impl Into<String>>) -> Self {
        Self {
            prefix: prefix.into_iter().map(Into::into).collect(),
            query: None,
            filter: None,
            limit: 10,
            offset: 0,
            refresh_ttl: None,
        }
    }

    /// Ranks by similarity to `text`.
    #[must_use]
    pub fn query(mut self, text: impl Into<String>) -> Self {
        self.query = Some(text.into());
        self
    }

    /// Keeps only values whose top-level fields equal these.
    #[must_use]
    pub fn filter(mut self, filter: Map<String, Value>) -> Self {
        self.filter = Some(filter);
        self
    }

    /// Sets the most items to return.
    #[must_use]
    pub fn limit(mut self, limit: usize) -> Self {
        self.limit = limit;
        self
    }

    /// Sets the items to skip.
    #[must_use]
    pub fn offset(mut self, offset: usize) -> Self {
        self.offset = offset;
        self
    }

    /// Overrides whether returned items get their time to live renewed.
    #[must_use]
    pub fn refresh_ttl(mut self, refresh: bool) -> Self {
        self.refresh_ttl = Some(refresh);
        self
    }
}

impl Default for SearchQuery {
    fn default() -> Self {
        Self::new(Vec::<String>::new())
    }
}

/// Which parts of a value are embedded for search.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub enum Indexing {
    /// The fields of the store's index configuration.
    #[default]
    Default,
    /// Nothing; the item is found by namespace and filter only.
    Off,
    /// These fields instead of the configured ones.
    Fields(Vec<String>),
}

/// How long an item lives.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum Ttl {
    /// The store's default time to live, if it has one.
    #[default]
    Default,
    /// Forever.
    Never,
    /// This long after the write, or after the last read when the store
    /// refreshes on read.
    After(Duration),
}

/// Options for [`Store::put_with`].
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct PutOptions {
    /// What to embed.
    pub index: Indexing,
    /// How long the item lives.
    pub ttl: Ttl,
}

/// A namespaced key-value store.
///
/// Put the user or tenant in the namespace and take it from trusted context,
/// never from text the model wrote.
#[async_trait]
pub trait Store: Send + Sync {
    /// Creates or replaces a value.
    async fn put(&self, namespace: &[String], key: &str, value: Value) -> Result<()>;

    /// Returns a value.
    async fn get(&self, namespace: &[String], key: &str) -> Result<Option<Item>>;

    /// Deletes a value; a missing one is ignored.
    async fn delete(&self, namespace: &[String], key: &str) -> Result<()>;

    /// Returns items in `prefix` and the namespaces below it, ordered by
    /// namespace and key.
    async fn search(&self, prefix: &[String], limit: usize, offset: usize) -> Result<Vec<Item>>;

    /// Creates or replaces a value with indexing and expiry options.
    ///
    /// The default ignores the options; stores supporting them override it.
    async fn put_with(
        &self,
        namespace: &[String],
        key: &str,
        value: Value,
        options: PutOptions,
    ) -> Result<()> {
        let _ = options;
        self.put(namespace, key, value).await
    }

    /// Searches with a filter and, if the store has an index, ranks by
    /// similarity to the query text: best first, unembedded items last.
    /// Without query text the order is that of [`Store::search`].
    ///
    /// The default pages through [`Store::search`] and applies the filter,
    /// ignoring the query text.
    async fn search_with(&self, query: &SearchQuery) -> Result<Vec<SearchItem>> {
        const PAGE: usize = 100;
        let wanted = query.offset.saturating_add(query.limit);
        let mut found = Vec::new();
        let mut page = 0usize;
        while query.limit > 0 && found.len() < wanted {
            let items = self.search(&query.prefix, PAGE, page.saturating_mul(PAGE)).await?;
            let last = items.len() < PAGE;
            found.extend(
                items
                    .into_iter()
                    .filter(|i| query.filter.as_ref().is_none_or(|f| matches_filter(&i.value, f))),
            );
            if last {
                break;
            }
            page += 1;
        }
        Ok(found
            .into_iter()
            .skip(query.offset)
            .take(query.limit)
            .map(|item| SearchItem { item, score: None })
            .collect())
    }

    /// Removes expired items now and returns how many. Expired items are
    /// never returned either way; this only frees space.
    ///
    /// The default does nothing.
    async fn sweep(&self) -> Result<usize> {
        Ok(0)
    }
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used)]

    use serde_json::json;

    use super::*;
    use crate::InMemoryStore;

    /// Implements only the required methods, like stores written before
    /// `search_with` existed.
    struct Minimal(InMemoryStore);

    #[async_trait]
    impl Store for Minimal {
        async fn put(&self, namespace: &[String], key: &str, value: Value) -> Result<()> {
            self.0.put(namespace, key, value).await
        }
        async fn get(&self, namespace: &[String], key: &str) -> Result<Option<Item>> {
            self.0.get(namespace, key).await
        }
        async fn delete(&self, namespace: &[String], key: &str) -> Result<()> {
            self.0.delete(namespace, key).await
        }
        async fn search(
            &self,
            prefix: &[String],
            limit: usize,
            offset: usize,
        ) -> Result<Vec<Item>> {
            self.0.search(prefix, limit, offset).await
        }
    }

    #[tokio::test]
    async fn default_search_filters_across_pages() {
        let store = Minimal(InMemoryStore::new());
        let namespace = vec!["n".to_owned()];
        for i in 0..250 {
            store.put(&namespace, &format!("{i:03}"), json!({"odd": i % 2 == 1})).await.unwrap();
        }
        let odd = json!({"odd": true}).as_object().cloned().unwrap();
        let query = SearchQuery::new(["n"]).filter(odd).query("ignored").offset(100).limit(5);
        let found = store.search_with(&query).await.unwrap();
        let keys: Vec<_> = found.iter().map(|f| f.item.key.as_str()).collect();
        assert_eq!(keys, ["201", "203", "205", "207", "209"]);
        assert!(found.iter().all(|f| f.score.is_none()));
        assert_eq!(store.sweep().await.unwrap(), 0);
    }
}
