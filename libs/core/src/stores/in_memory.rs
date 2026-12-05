//! A store in process memory.

use std::collections::HashMap;
use std::sync::{Mutex, PoisonError};

use async_trait::async_trait;
use futures::StreamExt;
use futures::stream;

use super::{KeyStream, KeyValueStore};
use crate::Result;

/// Values kept in memory, lost when the process ends.
#[derive(Debug)]
pub struct InMemoryStore<V> {
    entries: Mutex<HashMap<String, V>>,
}

/// An in-memory store of bytes.
pub type InMemoryByteStore = InMemoryStore<Vec<u8>>;

impl<V> InMemoryStore<V> {
    /// Creates an empty store.
    pub fn new() -> Self {
        Self { entries: Mutex::new(HashMap::new()) }
    }

    /// Number of keys.
    pub fn len(&self) -> usize {
        self.entries.lock().unwrap_or_else(PoisonError::into_inner).len()
    }

    /// Whether the store is empty.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

impl<V> Default for InMemoryStore<V> {
    fn default() -> Self {
        Self::new()
    }
}

#[async_trait]
impl<V: Clone + Send + Sync + 'static> KeyValueStore<V> for InMemoryStore<V> {
    async fn mget(&self, keys: &[String]) -> Result<Vec<Option<V>>> {
        let entries = self.entries.lock().unwrap_or_else(PoisonError::into_inner);
        Ok(keys.iter().map(|key| entries.get(key).cloned()).collect())
    }

    async fn mset(&self, pairs: Vec<(String, V)>) -> Result<()> {
        self.entries.lock().unwrap_or_else(PoisonError::into_inner).extend(pairs);
        Ok(())
    }

    async fn mdelete(&self, keys: &[String]) -> Result<()> {
        let mut entries = self.entries.lock().unwrap_or_else(PoisonError::into_inner);
        for key in keys {
            entries.remove(key);
        }
        Ok(())
    }

    async fn yield_keys(&self, prefix: Option<&str>) -> Result<KeyStream> {
        let prefix = prefix.unwrap_or_default();
        let keys: Vec<Result<String>> = self
            .entries
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .keys()
            .filter(|key| key.starts_with(prefix))
            .cloned()
            .map(Ok)
            .collect();
        Ok(stream::iter(keys).boxed())
    }
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used)]

    use futures::TryStreamExt;

    use super::*;

    #[tokio::test]
    async fn round_trip() {
        let store = InMemoryByteStore::new();
        store
            .mset(vec![("a/1".into(), b"one".to_vec()), ("b".into(), b"two".to_vec())])
            .await
            .unwrap();
        let got = store.mget(&["a/1".into(), "zz".into(), "b".into()]).await.unwrap();
        assert_eq!(got, vec![Some(b"one".to_vec()), None, Some(b"two".to_vec())]);
        let mut keys: Vec<String> =
            store.yield_keys(None).await.unwrap().try_collect().await.unwrap();
        keys.sort();
        assert_eq!(keys, ["a/1", "b"]);
        let keys: Vec<String> =
            store.yield_keys(Some("a/")).await.unwrap().try_collect().await.unwrap();
        assert_eq!(keys, ["a/1"]);
        store.mdelete(&["a/1".into(), "missing".into()]).await.unwrap();
        assert_eq!(store.len(), 1);
    }
}
