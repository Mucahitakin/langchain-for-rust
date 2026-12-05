//! Data shared between threads.

mod base;
pub mod index;
mod memory;

pub use base::{Indexing, Item, PutOptions, SearchItem, SearchQuery, Store, Ttl};
pub use index::{Clock, IndexConfig, StoreConfig, TtlConfig};
pub use memory::InMemoryStore;
