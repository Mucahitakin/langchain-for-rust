//! Key-value stores.

mod encoder;
mod file;
mod in_memory;

use async_trait::async_trait;
use futures::stream::BoxStream;

use crate::Result;

pub use encoder::EncoderBackedStore;
pub use file::LocalFileStore;
pub use in_memory::{InMemoryByteStore, InMemoryStore};

/// A stream of keys.
pub type KeyStream = BoxStream<'static, Result<String>>;

/// Batch access to values by string key.
#[async_trait]
pub trait KeyValueStore<V>: Send + Sync
where
    V: Send + 'static,
{
    /// The values of `keys`, in order; `None` where a key is missing.
    async fn mget(&self, keys: &[String]) -> Result<Vec<Option<V>>>;

    /// Stores values, replacing existing ones.
    async fn mset(&self, pairs: Vec<(String, V)>) -> Result<()>;

    /// Removes keys. Missing keys are ignored.
    async fn mdelete(&self, keys: &[String]) -> Result<()>;

    /// Keys starting with `prefix`, or all keys. Order is unspecified.
    async fn yield_keys(&self, prefix: Option<&str>) -> Result<KeyStream>;
}

/// A store of raw bytes.
pub trait ByteStore: KeyValueStore<Vec<u8>> {}

impl<T: KeyValueStore<Vec<u8>> + ?Sized> ByteStore for T {}
