//! Typed values over a byte store.

use std::marker::PhantomData;

use async_trait::async_trait;
use serde::Serialize;
use serde::de::DeserializeOwned;

use super::{ByteStore, KeyStream, KeyValueStore};
use crate::{Error, Result};

/// Stores values as JSON in a [`ByteStore`].
///
/// A stored value that does not decode as `V` makes [`mget`](KeyValueStore::mget)
/// fail with [`Error::Parse`].
#[derive(Debug)]
pub struct EncoderBackedStore<S, V> {
    inner: S,
    _value: PhantomData<fn(V) -> V>,
}

impl<S, V> EncoderBackedStore<S, V> {
    /// Wraps a byte store.
    pub fn new(inner: S) -> Self {
        Self { inner, _value: PhantomData }
    }

    /// The byte store.
    pub fn inner(&self) -> &S {
        &self.inner
    }

    /// Returns the byte store.
    pub fn into_inner(self) -> S {
        self.inner
    }
}

#[async_trait]
impl<S, V> KeyValueStore<V> for EncoderBackedStore<S, V>
where
    S: ByteStore,
    V: Serialize + DeserializeOwned + Send + Sync + 'static,
{
    async fn mget(&self, keys: &[String]) -> Result<Vec<Option<V>>> {
        self.inner
            .mget(keys)
            .await?
            .into_iter()
            .map(|bytes| {
                bytes
                    .map(|bytes| {
                        serde_json::from_slice(&bytes).map_err(|e| {
                            Error::Parse(format!("a stored value could not be decoded: {e}"))
                        })
                    })
                    .transpose()
            })
            .collect()
    }

    async fn mset(&self, pairs: Vec<(String, V)>) -> Result<()> {
        let encoded = pairs
            .into_iter()
            .map(|(key, value)| {
                serde_json::to_vec(&value)
                    .map(|bytes| (key, bytes))
                    .map_err(|e| Error::InvalidInput(format!("a value could not be encoded: {e}")))
            })
            .collect::<Result<Vec<_>>>()?;
        self.inner.mset(encoded).await
    }

    async fn mdelete(&self, keys: &[String]) -> Result<()> {
        self.inner.mdelete(keys).await
    }

    async fn yield_keys(&self, prefix: Option<&str>) -> Result<KeyStream> {
        self.inner.yield_keys(prefix).await
    }
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used)]

    use serde::Deserialize;

    use super::*;
    use crate::stores::InMemoryByteStore;

    #[derive(Debug, PartialEq, Serialize, Deserialize)]
    struct Item {
        name: String,
        count: u32,
    }

    #[tokio::test]
    async fn values_round_trip_as_json() {
        let store = EncoderBackedStore::<_, Item>::new(InMemoryByteStore::new());
        store.mset(vec![("k".into(), Item { name: "x".into(), count: 2 })]).await.unwrap();
        assert_eq!(
            store.inner().mget(&["k".into()]).await.unwrap()[0].as_deref(),
            Some(&br#"{"name":"x","count":2}"#[..])
        );
        let got = store.mget(&["k".into(), "m".into()]).await.unwrap();
        assert_eq!(got, vec![Some(Item { name: "x".into(), count: 2 }), None]);

        store.inner().mset(vec![("bad".into(), b"nope".to_vec())]).await.unwrap();
        assert!(matches!(store.mget(&["bad".into()]).await, Err(Error::Parse(_))));
    }
}
