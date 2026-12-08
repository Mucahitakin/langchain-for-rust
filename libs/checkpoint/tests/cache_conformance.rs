//! The in-memory cache and saver must pass the checks shared with the SQLite,
//! MongoDB and Redis crates.

#![allow(clippy::unwrap_used)]

use langgraph_checkpoint::*;

include!("common/cache_checks.rs");
include!("common/saver_checks.rs");

#[tokio::test]
async fn in_memory_cache_like_python() {
    check_cache(&InMemoryCache::new(), false).await;
}

#[tokio::test]
async fn in_memory_saver_passes_the_shared_checks() {
    check_saver(&InMemorySaver::new(), "").await;
}
