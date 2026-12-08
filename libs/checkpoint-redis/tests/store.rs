//! The Redis store must pass the checks every store passes. Runs only when
//! `LANGGRAPH_TEST_REDIS_URL` is set.

#![allow(clippy::unwrap_used)]

mod common;

use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;

use langchain_core::testing::HashEmbeddings;
use langgraph_checkpoint::*;
use langgraph_checkpoint_redis::RedisStore;
use serde_json::{Map, Value, json};

/// Runs `check` on the in-memory store and on a Redis store built from
/// `config` under a fresh key prefix.
async fn each<F: AsyncFn(&dyn Store, &AtomicU64)>(config: impl Fn() -> StoreConfig, check: F) {
    for name in ["memory", "redis"] {
        let clock = Arc::new(AtomicU64::new(1000));
        let time = Arc::clone(&clock);
        let config = config().with_clock(move || time.load(Ordering::SeqCst));
        if name == "memory" {
            check(&InMemoryStore::with_config(config), &clock).await;
            continue;
        }
        let Some(url) = common::url() else { return };
        let prefix = common::unique("store");
        // The test clock starts in 1970: Redis must not expire items itself.
        let store = RedisStore::connect(&url, config)
            .await
            .unwrap()
            .with_native_expiry(false)
            .with_key_prefix(&prefix);
        eprintln!("store: {name}");
        check(&store, &clock).await;
        common::delete_prefixed(&url, &prefix).await;
    }
}

include!("../../checkpoint/tests/common/store_checks.rs");

#[tokio::test]
async fn fields_match_python() {
    let Some(url) = common::url() else { return };
    let prefix = common::unique("fields");
    let store = RedisStore::connect(&url, indexed()).await.unwrap().with_key_prefix(&prefix);
    let ttl = PutOptions { ttl: Ttl::After(Duration::from_secs(120)), ..Default::default() };
    store.put_with(&ns(&["users", "a:b"]), "k", json!({"text": "hi"}), ttl).await.unwrap();
    let client = redis::Client::open(url.expose().trim()).unwrap();
    let mut connection = client.get_multiplexed_async_connection().await.unwrap();
    let item = format!("{prefix}store:users.a\\:b:k");
    let fields: std::collections::HashMap<String, String> =
        redis::cmd("HGETALL").arg(&item).query_async(&mut connection).await.unwrap();
    assert_eq!(fields["prefix"], "users.a:b");
    assert_eq!(fields["key"], "k");
    assert_eq!(fields["value"], r#"{"text":"hi"}"#);
    assert_eq!(fields["ttl_minutes"], "2");
    let created: u64 = fields["created_at"].parse().unwrap();
    assert!(created > 1_600_000_000_000_000, "microseconds: {created}");
    let expires: f64 = fields["expires_at"].parse().unwrap();
    assert!((expires - created as f64 / 1e6 - 120.0).abs() < 1.0);
    // Redis expires the item itself, as in Python.
    let ttl: i64 = redis::cmd("TTL").arg(&item).query_async(&mut connection).await.unwrap();
    assert!((100..=120).contains(&ttl), "{ttl}");
    let vectors: std::collections::HashMap<String, Vec<u8>> = redis::cmd("HGETALL")
        .arg(format!("{prefix}store_vectors:users.a\\:b:k"))
        .query_async(&mut connection)
        .await
        .unwrap();
    assert_eq!(vectors["embedding:0"].len(), 256 * 4);
    common::delete_prefixed(&url, &prefix).await;
}

#[tokio::test]
async fn redis_expires_items_by_itself() {
    let Some(url) = common::url() else { return };
    let prefix = common::unique("native");
    let store =
        RedisStore::connect(&url, StoreConfig::default()).await.unwrap().with_key_prefix(&prefix);
    let short = PutOptions { ttl: Ttl::After(Duration::from_millis(300)), ..Default::default() };
    store.put_with(&ns(&["gone"]), "k", json!({}), short).await.unwrap();
    store.put(&ns(&["kept"]), "k", json!({})).await.unwrap();
    assert!(store.get_with(&ns(&["gone"]), "k", Some(false)).await.unwrap().is_some());
    tokio::time::sleep(Duration::from_millis(600)).await;
    assert!(store.get(&ns(&["gone"]), "k").await.unwrap().is_none());
    assert_eq!(
        keys(&store.search_with(&SearchQuery::new(Vec::<String>::new())).await.unwrap()),
        ["k"]
    );
    let listed = store.list_namespaces(&ListNamespacesOp::new()).await.unwrap();
    assert_eq!(listed, [ns(&["kept"])]);
    // Nothing is left for a sweep, as with Python's native expiry.
    assert_eq!(store.sweep().await.unwrap(), 0);
    common::delete_prefixed(&url, &prefix).await;
}
