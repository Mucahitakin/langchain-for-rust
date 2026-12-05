//! Interfaces and in-memory implementations for graph persistence.
//!
//! A [`CheckpointSaver`] keeps the progress of one conversation ("thread"). A
//! [`Store`] keeps data shared between conversations.

pub mod checkpoint;
pub mod store;

pub use checkpoint::{
    Checkpoint, CheckpointSaver, InMemorySaver, Interrupt, SavedCheckpoint, Source, Task,
    TaskProgress, ThreadKey,
};
pub use store::{
    Clock, InMemoryStore, IndexConfig, Indexing, Item, PutOptions, SearchItem, SearchQuery, Store,
    StoreConfig, Ttl, TtlConfig,
};

use std::time::{SystemTime, UNIX_EPOCH};

/// Milliseconds since 1970, or zero if the clock is set earlier.
pub fn now_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| u64::try_from(d.as_millis()).unwrap_or(u64::MAX))
}
