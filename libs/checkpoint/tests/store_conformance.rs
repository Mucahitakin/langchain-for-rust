//! The in-memory store must pass the checks shared with the PostgreSQL and
//! SQLite stores, also when wrapped in `AsyncBatchedStore`.

#![allow(clippy::unwrap_used)]

use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;

use langchain_core::testing::HashEmbeddings;
use langgraph_checkpoint::*;
use serde_json::{Map, Value, json};

/// Runs `check` on an in-memory store built from `config`, used directly and
/// through [`AsyncBatchedStore`].
async fn each<F: AsyncFn(&dyn Store, &AtomicU64)>(config: impl Fn() -> StoreConfig, check: F) {
    for batched in [false, true] {
        let clock = Arc::new(AtomicU64::new(1000));
        let time = Arc::clone(&clock);
        let config = config().with_clock(move || time.load(Ordering::SeqCst));
        let store = Arc::new(InMemoryStore::with_config(config));
        if batched {
            check(&AsyncBatchedStore::new(store).unwrap(), &clock).await;
        } else {
            check(store.as_ref(), &clock).await;
        }
    }
}

include!("common/store_checks.rs");

#[tokio::test]
async fn nul_in_filters() {
    each(StoreConfig::default, async |store, _| nul_filters_match(store).await).await;
}
