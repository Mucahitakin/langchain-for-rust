//! Data shared between threads. Mirrors Python's `langgraph.store`.
//!
//! | Python                                   | Rust                                          |
//! |------------------------------------------|-----------------------------------------------|
//! | `BaseStore`                              | [`Store`]                                     |
//! | `get(ns, key, refresh_ttl=)`             | [`Store::get`], [`Store::get_with`]           |
//! | `put(ns, key, value, index=, ttl=)`      | [`Store::put`], [`Store::put_with`]           |
//! | `delete(ns, key)`                        | [`Store::delete`]                             |
//! | `search(prefix, query=, filter=, ...)`   | [`Store::search`], [`Store::search_with`]     |
//! | `list_namespaces(prefix=, suffix=, ...)` | [`Store::list_namespaces`]                    |
//! | `batch` / `abatch`, `Op`, `Result`       | [`Store::batch`], [`Op`], [`OpResult`]        |
//! | `AsyncBatchedBaseStore`                  | [`AsyncBatchedStore`]                         |
//! | `GetOp`, `PutOp`, `SearchOp`             | [`GetOp`], [`PutOp`], [`SearchOp`]            |
//! | `ListNamespacesOp`, `MatchCondition`     | [`ListNamespacesOp`], [`MatchCondition`]      |
//! | `Item`, `SearchItem`                     | [`Item`], [`SearchItem`]                      |
//! | `IndexConfig`, `TTLConfig`               | [`IndexConfig`], [`TtlConfig`]                |
//! | `sweep_ttl`, `start/stop_ttl_sweeper`    | [`Store::sweep`], [`TtlSweeper`]              |
//! | `tokenize_path`, `get_text_at_path`      | [`tokenize_path`], [`get_text_at_path`]       |
//! | `InvalidNamespaceError`                  | `Error::InvalidInput` from [`validate_namespace`] |
//! | `InMemoryStore`                          | [`InMemoryStore`]                             |
//!
//! Methods are async only: Rust has no separate `aget`/`aput`.

mod base;
mod batch;
mod filter;
pub mod index;
mod memory;
mod path;
mod sweeper;

pub use base::{
    GetOp, Indexing, Item, ListNamespacesOp, MatchCondition, NamespaceMatchType, Op, OpResult,
    PutOp, PutOptions, SearchItem, SearchOp, SearchQuery, Store, Ttl, validate_namespace,
    validate_namespace_labels, validate_op_namespace, validate_put, validate_search,
    validate_value,
};
pub use batch::AsyncBatchedStore;
pub use filter::{FILTER_OPERATORS, check_filter, matches_filter};
pub use index::{Clock, IndexConfig, StoreConfig, TtlConfig};
pub use memory::InMemoryStore;
pub use path::{get_text_at_path, tokenize_path};
pub use sweeper::{DEFAULT_SWEEP_INTERVAL, TtlSweeper};
