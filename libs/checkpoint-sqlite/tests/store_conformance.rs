//! Every store must behave the same.

#![allow(clippy::unwrap_used)]

use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;

use langchain_core::testing::HashEmbeddings;
use langgraph_checkpoint::*;
use langgraph_checkpoint_sqlite::SqliteStore;
use serde_json::{Map, Value, json};

/// Runs `check` on every store built from `config`.
async fn each<F: AsyncFn(&dyn Store, &AtomicU64)>(config: impl Fn() -> StoreConfig, check: F) {
    for name in ["memory", "sqlite"] {
        let clock = Arc::new(AtomicU64::new(1000));
        let time = Arc::clone(&clock);
        let config = config().with_clock(move || time.load(Ordering::SeqCst));
        let store: Box<dyn Store> = match name {
            "memory" => Box::new(InMemoryStore::with_config(config)),
            _ => Box::new(SqliteStore::in_memory_with(config).unwrap()),
        };
        eprintln!("store: {name}");
        check(store.as_ref(), &clock).await;
    }
}

include!("../../checkpoint/tests/common/store_checks.rs");

#[tokio::test]
async fn sqlite_store_survives_reopening_the_file() {
    let path = std::env::temp_dir().join(format!("langgraph-store-{}.db", std::process::id()));
    let store = SqliteStore::open_with(&path, indexed()).unwrap();
    store.put(&ns(&["m"]), "cat", json!({"text": "cats purr"})).await.unwrap();
    store.put(&ns(&["m"]), "dog", json!({"text": "dogs bark"})).await.unwrap();
    drop(store);
    let store = SqliteStore::open_with(&path, indexed()).unwrap();
    let found = store.search_with(&SearchQuery::new(["m"]).query("dogs")).await.unwrap();
    assert_eq!(keys(&found), ["dog", "cat"]);
    assert!(found[0].score.unwrap() > found[1].score.unwrap());
    let listed = store.list_namespaces(&ListNamespacesOp::new()).await.unwrap();
    assert_eq!(listed, [ns(&["m"])]);
    drop(store);
    for suffix in ["", "-wal", "-shm"] {
        let mut file = path.clone().into_os_string();
        file.push(suffix);
        let _ = std::fs::remove_file(file);
    }
}

#[tokio::test]
async fn nul_in_filters() {
    each(StoreConfig::default, async |store, _| nul_filters_match(store).await).await;
}
