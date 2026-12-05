//! The PostgreSQL store must behave like the in-memory one, with similarity
//! computed in Rust and, where available, by pgvector. The PostgreSQL part
//! runs only when `LANGGRAPH_TEST_POSTGRES_URL` is set.

#![allow(clippy::unwrap_used)]

mod common;

use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;

use common::TestDb;
use langchain_core::testing::HashEmbeddings;
use langgraph_checkpoint::*;
use langgraph_checkpoint_postgres::{PostgresStore, VectorSearch};
use serde_json::{Value, json};

fn ns(parts: &[&str]) -> Vec<String> {
    parts.iter().map(|p| (*p).to_owned()).collect()
}

fn keys(found: &[SearchItem]) -> Vec<&str> {
    found.iter().map(|f| f.item.key.as_str()).collect()
}

/// Runs `check` on the in-memory store and on PostgreSQL stores built from
/// `config`, each in a fresh schema.
async fn each<F: AsyncFn(&dyn Store, &AtomicU64)>(config: impl Fn() -> StoreConfig, check: F) {
    for name in ["memory", "postgres-rust", "postgres-auto"] {
        let clock = Arc::new(AtomicU64::new(1000));
        let time = Arc::clone(&clock);
        let config = config().with_clock(move || time.load(Ordering::SeqCst));
        if name == "memory" {
            eprintln!("store: {name}");
            check(&InMemoryStore::with_config(config), &clock).await;
            continue;
        }
        let Some(db) = TestDb::new().await else { return };
        let vectors = if name == "postgres-rust" { VectorSearch::Rust } else { VectorSearch::Auto };
        let store = PostgresStore::from_pool(db.pool.clone(), config).with_vector_search(vectors);
        store.setup().await.unwrap();
        store.setup().await.unwrap(); // idempotent
        eprintln!("store: {name}, pgvector: {}", store.uses_pgvector().await.unwrap());
        check(&store, &clock).await;
        db.drop_schema().await;
    }
}

fn indexed() -> StoreConfig {
    let embeddings = Arc::new(HashEmbeddings::new(256));
    StoreConfig::default().with_index(IndexConfig::new(embeddings).with_fields(["text"]))
}

#[tokio::test]
async fn put_get_delete_and_prefix_isolation() {
    each(StoreConfig::default, async |store, clock| {
        let tricky = json!({"text": "ğ'; DROP TABLE langgraph_store_items; --"});
        for (namespace, key) in [
            (ns(&["a"]), "1"),
            (ns(&["a", "x"]), "2"),
            (ns(&["ab"]), "3"),
            (ns(&["%"]), "4"),
            (ns(&["a_"]), "5"),
            (ns(&["a\u{0}"]), "6"),
        ] {
            store.put(&namespace, key, tricky.clone()).await.unwrap();
        }
        let item = store.get(&ns(&["a"]), "1").await.unwrap().unwrap();
        assert_eq!((item.value, item.created_at_ms), (tricky.clone(), 1000));
        let found = |prefix: Vec<String>| async move {
            let items = store.search(&prefix, 10, 0).await.unwrap();
            items.into_iter().map(|i| i.key).collect::<Vec<_>>()
        };
        assert_eq!(found(ns(&["a"])).await, ["1", "2"]);
        assert_eq!(found(ns(&["%"])).await, ["4"]);
        assert_eq!(found(ns(&["a_"])).await, ["5"]);
        assert_eq!(found(ns(&["a", "x"])).await, ["2"]);
        assert_eq!(found(ns(&[])).await.len(), 6);
        assert!(found(ns(&["a", "x", "y"])).await.is_empty());

        clock.store(2000, Ordering::SeqCst);
        store.put(&ns(&["a"]), "1", json!(2)).await.unwrap();
        let item = store.get(&ns(&["a"]), "1").await.unwrap().unwrap();
        assert_eq!((item.value, item.created_at_ms, item.updated_at_ms), (json!(2), 1000, 2000));

        store.delete(&ns(&["a"]), "1").await.unwrap();
        store.delete(&ns(&["a"]), "missing").await.unwrap();
        assert!(store.get(&ns(&["a"]), "1").await.unwrap().is_none());
        assert!(store.get(&ns(&["ab"]), "3").await.unwrap().is_some());
    })
    .await;
}

#[tokio::test]
async fn keys_sort_by_bytes() {
    each(StoreConfig::default, async |store, _| {
        for key in ["b", "B", "a", "é", "Z"] {
            store.put(&ns(&["k"]), key, json!(1)).await.unwrap();
        }
        let items = store.search(&ns(&["k"]), 10, 0).await.unwrap();
        let got: Vec<_> = items.iter().map(|i| i.key.as_str()).collect();
        assert_eq!(got, ["B", "Z", "a", "b", "é"]);
    })
    .await;
}

#[tokio::test]
async fn filter_and_pagination() {
    each(StoreConfig::default, async |store, _| {
        for i in 0..6 {
            let kind = if i % 2 == 0 { "even" } else { "odd" };
            store.put(&ns(&["n"]), &format!("k{i}"), json!({"kind": kind, "i": i})).await.unwrap();
        }
        store.put(&ns(&["n"]), "scalar", json!("even")).await.unwrap();
        store.put(&ns(&["n"]), "float", json!({"kind": "odd", "i": 1.0})).await.unwrap();
        let page = store.search(&ns(&["n"]), 2, 1).await.unwrap();
        assert_eq!(page.iter().map(|i| i.key.as_str()).collect::<Vec<_>>(), ["k0", "k1"]);

        let even = json!({"kind": "even"}).as_object().cloned().unwrap();
        let query = SearchQuery::new(["n"]).filter(even.clone());
        assert_eq!(keys(&store.search_with(&query).await.unwrap()), ["k0", "k2", "k4"]);
        let query = query.offset(1).limit(1);
        let found = store.search_with(&query).await.unwrap();
        assert_eq!((keys(&found), found[0].score), (vec!["k2"], None));
        let both = json!({"kind": "even", "i": 4}).as_object().cloned().unwrap();
        let found = store.search_with(&SearchQuery::new(["n"]).filter(both)).await.unwrap();
        assert_eq!(keys(&found), ["k4"]);
        // 1 and 1.0 differ, as in serde_json.
        let one = json!({"i": 1}).as_object().cloned().unwrap();
        let found = store.search_with(&SearchQuery::new(["n"]).filter(one)).await.unwrap();
        assert_eq!(keys(&found), ["k1"]);
        let nul = json!({"kind": "a\u{0}"}).as_object().cloned().unwrap();
        assert!(store.search_with(&SearchQuery::new(["n"]).filter(nul)).await.unwrap().is_empty());
        assert!(store.search_with(&SearchQuery::new(["n"]).limit(0)).await.unwrap().is_empty());
    })
    .await;
}

#[tokio::test]
async fn semantic_search_ranks_by_similarity() {
    each(indexed, async |store, _| {
        let text = |t: &str| json!({"text": t});
        let animals = ns(&["docs"]);
        store.put(&animals, "dog", text("dogs bark loudly at night")).await.unwrap();
        store.put(&animals, "cat", text("cats purr softly on the mat")).await.unwrap();
        store.put(&animals, "stock", text("the stock market fell sharply")).await.unwrap();
        let off = PutOptions { index: Indexing::Off, ..Default::default() };
        store.put_with(&animals, "hidden", text("cats purr softly"), off).await.unwrap();
        let other =
            PutOptions { index: Indexing::Fields(vec!["title".into()]), ..Default::default() };
        let value = json!({"title": "cats purr", "text": "unrelated"});
        store.put_with(&animals, "titled", value, other).await.unwrap();
        store.put(&ns(&["docsx"]), "cat", text("cats purr softly on the mat")).await.unwrap();

        let query = SearchQuery::new(["docs"]).query("cats purr softly");
        let found = store.search_with(&query).await.unwrap();
        // "titled" embeds only its title, which shares more of its words with the query.
        assert_eq!(keys(&found)[..2], ["titled", "cat"]);
        assert_eq!(keys(&found).last(), Some(&"hidden"));
        assert_eq!(found.len(), 5);
        assert!(found[0].score.unwrap() > found[2].score.unwrap());
        assert!(found[..4].iter().all(|f| f.score.is_some()));
        assert_eq!(found[4].score, None);

        let page = store.search_with(&query.clone().offset(1).limit(1)).await.unwrap();
        assert_eq!(keys(&page), ["cat"]);
        let stock = json!({"text": "the stock market fell sharply"}).as_object().cloned().unwrap();
        let filtered = store.search_with(&query.filter(stock)).await.unwrap();
        assert_eq!(keys(&filtered), ["stock"]);
        let plain = store.search_with(&SearchQuery::new(["docs"])).await.unwrap();
        assert!(plain.iter().all(|f| f.score.is_none()));
    })
    .await;
}

#[tokio::test]
async fn query_without_index_is_unranked() {
    each(StoreConfig::default, async |store, _| {
        store.put(&ns(&["d"]), "b", json!("x")).await.unwrap();
        store.put(&ns(&["d"]), "a", json!("y")).await.unwrap();
        let found = store.search_with(&SearchQuery::new(["d"]).query("x")).await.unwrap();
        assert_eq!(keys(&found), ["a", "b"]);
        assert!(found.iter().all(|f| f.score.is_none()));
    })
    .await;
}

#[tokio::test]
async fn ttl_expires_and_refreshes_on_read() {
    let config = || {
        StoreConfig::default().with_ttl(TtlConfig {
            default_ttl: Some(Duration::from_millis(100)),
            refresh_on_read: true,
        })
    };
    each(config, async |store, clock| {
        let at = |ms: u64| clock.store(ms, Ordering::SeqCst);
        let space = ns(&["t"]);
        let put = |key: &'static str, ttl: Ttl| {
            let space = space.clone();
            async move {
                let options = PutOptions { ttl, ..Default::default() };
                store.put_with(&space, key, Value::from(key), options).await.unwrap();
            }
        };
        put("a", Ttl::Default).await;
        put("b", Ttl::Never).await;
        put("c", Ttl::After(Duration::from_millis(10))).await;

        at(1050);
        assert!(store.get(&space, "c").await.unwrap().is_none());
        assert!(store.get(&space, "a").await.unwrap().is_some()); // now expires at 1150
        at(1140);
        let query = SearchQuery::new(["t"]);
        assert_eq!(keys(&store.search_with(&query).await.unwrap()), ["a", "b"]); // 1240
        at(1230);
        let unrefreshed = query.clone().refresh_ttl(false);
        assert_eq!(keys(&store.search_with(&unrefreshed).await.unwrap()), ["a", "b"]);
        at(1245);
        // The in-memory store drops "c" on the read above; others sweep it now.
        assert!((1..=2).contains(&store.sweep().await.unwrap()));
        assert!(store.get(&space, "a").await.unwrap().is_none());
        assert_eq!(keys(&store.search_with(&query).await.unwrap()), ["b"]);

        // An expired item does not lend its creation time to a new one.
        at(1300);
        put("d", Ttl::After(Duration::from_millis(5))).await;
        at(1400);
        put("d", Ttl::Never).await;
        assert_eq!(store.get(&space, "d").await.unwrap().unwrap().created_at_ms, 1400);
        put("b", Ttl::Never).await;
        assert_eq!(store.get(&space, "b").await.unwrap().unwrap().created_at_ms, 1000);
        assert_eq!(store.sweep().await.unwrap(), 0);
    })
    .await;
}

#[tokio::test]
async fn reads_do_not_refresh_when_disabled() {
    let config = || {
        StoreConfig::default().with_ttl(TtlConfig {
            default_ttl: Some(Duration::from_millis(100)),
            refresh_on_read: false,
        })
    };
    each(config, async |store, clock| {
        store.put(&ns(&["t"]), "a", json!(1)).await.unwrap();
        clock.store(1050, Ordering::SeqCst);
        assert!(store.get(&ns(&["t"]), "a").await.unwrap().is_some());
        clock.store(1100, Ordering::SeqCst);
        assert!(store.get(&ns(&["t"]), "a").await.unwrap().is_none());
    })
    .await;
}

#[tokio::test]
async fn invalid_input_is_refused() {
    let Some(db) = TestDb::new().await else { return };
    let store = PostgresStore::from_pool(db.pool.clone(), StoreConfig::default());
    store.setup().await.unwrap();
    assert!(store.put(&ns(&["n"]), "a\u{0}", json!(1)).await.is_err());
    assert!(store.put(&ns(&["n"]), &"k".repeat(1025), json!(1)).await.is_err());
    assert!(store.put(&ns(&["n"]), "k", json!({"x": "\u{0}"})).await.is_err());
    assert!(store.get(&ns(&["n"]), "a\u{0}").await.unwrap().is_none());
    db.drop_schema().await;
}
