//! Interfaces and in-memory implementations for graph persistence.
//!
//! A [`CheckpointSaver`] keeps the progress of one conversation ("thread"), with
//! Python LangGraph's checkpoint model; values are stored with a
//! [`Serializer`], MessagePack by default as in Python. A
//! [`Store`] keeps data shared between conversations. A [`Cache`] keeps node
//! results for reuse.

pub mod cache;
pub mod checkpoint;
pub mod encrypted;
mod python_types;
pub mod serializer;
pub mod store;

pub use cache::{
    Cache, CacheEntries, FullKey, InMemoryCache, Namespace, default_cache_key, hash_key,
};
pub use checkpoint::{
    CHECKPOINT_VERSION, ChannelVersions, Checkpoint, CheckpointConfig, CheckpointMetadata,
    CheckpointSaver, CheckpointTuple, DeltaChannelHistory, ERROR, ERROR_SOURCE_NODE, INTERRUPT,
    InMemorySaver, Interrupt, ListOptions, NO_WRITES, NULL_TASK_ID, PendingWrite, PruneStrategy,
    RESUME, RETURN, SCHEDULED, Source, TASKS, Task, TaskProgress, ThreadKey,
    get_checkpoint_metadata, iso_now, next_version, uuid6, write_index,
};
pub use encrypted::{AesEaxCipher, Cipher, EncryptedSerializer};
pub use serializer::{JsonPlusSerializer, JsonSerializer, Serializer};
pub use store::{
    AsyncBatchedStore, Clock, GetOp, InMemoryStore, IndexConfig, Indexing, Item, ListNamespacesOp,
    MatchCondition, NamespaceMatchType, Op, OpResult, PutOp, PutOptions, SearchItem, SearchOp,
    SearchQuery, Store, StoreConfig, Ttl, TtlConfig, TtlSweeper,
};

use std::time::{SystemTime, UNIX_EPOCH};

/// Milliseconds since 1970, or zero if the clock is set earlier.
pub fn now_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| u64::try_from(d.as_millis()).unwrap_or(u64::MAX))
}
