//! The MongoDB store must pass the checks every store passes. Runs only when
//! `LANGGRAPH_TEST_MONGODB_URL` is set.

#![allow(clippy::unwrap_used)]

mod common;

use futures::TryStreamExt;

use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;

use common::TestDb;
use langchain_core::testing::HashEmbeddings;
use langgraph_checkpoint::*;
use langgraph_checkpoint_mongodb::MongoDBStore;
use langgraph_checkpoint_mongodb::bson::{Document, doc};
use serde_json::{Map, Value, json};

/// Runs `check` on the in-memory store and on a MongoDB store built from
/// `config`, each in a fresh database.
async fn each<F: AsyncFn(&dyn Store, &AtomicU64)>(config: impl Fn() -> StoreConfig, check: F) {
    for name in ["memory", "mongodb"] {
        let clock = Arc::new(AtomicU64::new(1000));
        let time = Arc::clone(&clock);
        let config = config().with_clock(move || time.load(Ordering::SeqCst));
        if name == "memory" {
            check(&InMemoryStore::with_config(config), &clock).await;
            continue;
        }
        let Some(db) = TestDb::new().await else { return };
        // The test clock starts in 1970: the server must not expire items.
        let store = MongoDBStore::new(db.database().collection("persistent-store"), config)
            .with_ttl_index(false);
        store.setup().await.unwrap();
        store.setup().await.unwrap(); // idempotent
        eprintln!("store: {name}");
        check(&store, &clock).await;
        db.drop_database().await;
    }
}

include!("../../checkpoint/tests/common/store_checks.rs");

#[tokio::test]
async fn layout_matches_python() {
    let Some(db) = TestDb::new().await else { return };
    let collection = db.database().collection::<Document>("persistent-store");
    let store = MongoDBStore::new(collection.clone(), indexed());
    store.setup().await.unwrap();
    store.put(&ns(&["users", "alice"]), "k", json!({"text": "hi", "n": 1})).await.unwrap();
    let stored = collection.find_one(doc! {}).await.unwrap().unwrap();
    assert_eq!(stored.get_str("namespace_str").unwrap(), "users/alice");
    assert_eq!(stored.get_array("namespace").unwrap().len(), 2);
    assert_eq!(stored.get_str("key").unwrap(), "k");
    assert_eq!(stored.get_document("value").unwrap(), &doc! {"text": "hi", "n": 1_i64});
    assert!(stored.get_datetime("created_at").is_ok() && stored.get_datetime("updated_at").is_ok());
    assert_eq!(stored.get_array("embeddings").unwrap().len(), 1);
    // Python refuses labels with its separator; so does this store.
    assert!(store.put(&ns(&["a/b"]), "k", json!({})).await.is_err());
    assert!(store.get(&ns(&["a/b"]), "k").await.unwrap().is_none());
    // Values MongoDB cannot hold are refused.
    assert!(store.put(&ns(&["n"]), "k", json!({"big": u64::MAX})).await.is_err());
    assert!(store.put(&ns(&["n"]), "k", json!({"$set": 1})).await.is_err());
    // Labels and keys that look like operators or expressions stay data.
    store.put(&ns(&["$x"]), "$key", json!({"a.b": "$c"})).await.unwrap();
    let item = store.get(&ns(&["$x"]), "$key").await.unwrap().unwrap();
    assert_eq!(item.value, json!({"a.b": "$c"}));

    let indexes = collection.list_indexes().await.unwrap().try_collect::<Vec<_>>().await.unwrap();
    let unique = indexes.iter().find(|i| i.keys == doc! {"namespace_str": 1, "key": 1}).unwrap();
    assert_eq!(unique.options.as_ref().unwrap().unique, Some(true));
    let ttl = indexes.iter().find(|i| i.keys == doc! {"expires_at": 1}).unwrap();
    assert_eq!(ttl.options.as_ref().unwrap().expire_after, Some(Duration::ZERO));
    db.drop_database().await;
}

#[tokio::test]
async fn nul_in_filters() {
    each(StoreConfig::default, async |store, _| nul_filters_match(store).await).await;
}
