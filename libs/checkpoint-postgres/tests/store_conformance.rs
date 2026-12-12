//! The PostgreSQL store must behave like the in-memory one, with similarity
//! computed in Rust and, where available, by pgvector. The PostgreSQL part
//! runs only when `LANGGRAPH_TEST_POSTGRES_URL` is set (see this crate's
//! `docker-compose.yml`).

#![allow(clippy::unwrap_used)]

mod common;

use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;

use common::TestDb;
use langchain_core::testing::HashEmbeddings;
use langgraph_checkpoint::*;
use langgraph_checkpoint_postgres::{
    AnnIndexConfig, DistanceType, PostgresStore, VectorSearch, VectorType,
};
use serde_json::{Map, Value, json};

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

include!("../../checkpoint/tests/common/store_checks.rs");

#[tokio::test]
async fn invalid_input_is_refused() {
    let Some(db) = TestDb::new().await else { return };
    let store = PostgresStore::from_pool(db.pool.clone(), StoreConfig::default());
    store.setup().await.unwrap();
    assert!(store.put(&ns(&["n"]), "a\u{0}", json!({})).await.is_err());
    assert!(store.put(&ns(&["n"]), &"k".repeat(1025), json!({})).await.is_err());
    assert!(store.put(&ns(&["n"]), "k", json!({"x": "\u{0}"})).await.is_err());
    assert!(store.get(&ns(&["n"]), "a\u{0}").await.unwrap().is_none());
    for filter in [
        json!({"kind": "a\u{0}"}),
        json!({"kind": {"$ne": "a\u{0}"}}),
        json!({"kind": {"$lt": "a\u{0}"}}),
        json!({"a\u{0}": 1}),
    ] {
        let query = SearchQuery::new(["n"]).filter(object(filter));
        assert!(store.search_with(&query).await.is_err());
    }
    nul_filters_match(&InMemoryStore::with_config(StoreConfig::default())).await;
    db.drop_schema().await;
}

#[tokio::test]
async fn distance_types_rank_alike_in_rust_and_pgvector() {
    let Some(db) = TestDb::new().await else { return };
    for distance in [DistanceType::Cosine, DistanceType::L2, DistanceType::InnerProduct] {
        let mut scores = Vec::new();
        for vectors in [VectorSearch::Rust, VectorSearch::Auto] {
            let store = PostgresStore::from_pool(db.pool.clone(), indexed())
                .with_vector_search(vectors)
                .with_distance_type(distance);
            store.setup().await.unwrap();
            store.put(&ns(&["d"]), "a", json!({"text": "cats purr"})).await.unwrap();
            store.put(&ns(&["d"]), "b", json!({"text": "stocks fell"})).await.unwrap();
            let query = SearchQuery::new(["d"]).query("cats purr softly");
            let found = store.search_with(&query).await.unwrap();
            assert_eq!(keys(&found), ["a", "b"], "{distance:?} {vectors:?}");
            scores.push(found.iter().map(|f| f.score.unwrap()).collect::<Vec<_>>());
        }
        for (rust, database) in scores[0].iter().zip(&scores[1]) {
            assert!((rust - database).abs() < 1e-4, "{distance:?}: {scores:?}");
        }
    }
    db.drop_schema().await;
}

/// Python's approximate search: an index per configuration, the best vector
/// per item, items without vectors left out, the same ranking as exact search
/// on data this small.
#[tokio::test]
async fn approximate_indexes_search_like_python() {
    let Some(db) = TestDb::new().await else { return };
    let configs = [
        (AnnIndexConfig::default(), DistanceType::Cosine, "hnsw_vector_cosine_ops_256"),
        (AnnIndexConfig::hnsw(Some(8), Some(32)), DistanceType::L2, "hnsw_vector_l2_ops_256"),
        (
            AnnIndexConfig::ivfflat(Some(1)).with_vector_type(VectorType::HalfVec),
            DistanceType::InnerProduct,
            "ivfflat_halfvec_ip_ops_256",
        ),
        (AnnIndexConfig::flat(), DistanceType::Cosine, ""),
    ];
    let dimensioned = || {
        let embeddings = Arc::new(HashEmbeddings::new(256));
        let index = IndexConfig::new(embeddings).with_fields(["text", "tags[*]"]).with_dims(256);
        StoreConfig::default().with_index(index)
    };
    for (ann, distance, index) in configs {
        let exact = PostgresStore::from_pool(db.pool.clone(), dimensioned())
            .with_vector_search(VectorSearch::Rust)
            .with_distance_type(distance);
        let store = PostgresStore::from_pool(db.pool.clone(), dimensioned())
            .with_ann_index(ann)
            .with_distance_type(distance);
        store.setup().await.unwrap();
        if !store.uses_pgvector().await.unwrap() {
            eprintln!("skipped: pgvector is not installed");
            return;
        }
        let client = db.pool.get().await.unwrap();
        let name = format!("langgraph_store_vectors_{index}");
        let found: i64 = client
            .query_one("SELECT count(*) FROM pg_indexes WHERE indexname = $1", &[&name])
            .await
            .unwrap()
            .get(0);
        assert_eq!(found, i64::from(!index.is_empty()), "{name}");
        drop(client);

        let docs = ns(&["ann"]);
        store.put(&docs, "cat", json!({"text": "cats purr softly on the mat"})).await.unwrap();
        store
            .put(&docs, "dog", json!({"text": "dogs bark loudly", "tags": ["night", "cats purr"]}))
            .await
            .unwrap();
        store.put(&docs, "stock", json!({"text": "the stock market fell"})).await.unwrap();
        let off = PutOptions { index: Indexing::Off, ..Default::default() };
        store.put_with(&docs, "plain", json!({"text": "cats purr softly"}), off).await.unwrap();

        let query = SearchQuery::new(["ann"]).query("cats purr softly");
        let approximate = store.search_with(&query).await.unwrap();
        let reference = exact.search_with(&query).await.unwrap();
        // Items without vectors are left out, as in Python.
        assert_eq!(keys(&approximate), keys(&reference)[..3], "{ann:?} {distance:?}");
        assert_eq!(keys(&reference).last(), Some(&"plain"));
        for (a, r) in approximate.iter().zip(&reference) {
            let (a, r) = (a.score.unwrap(), r.score.unwrap());
            assert!((a - r).abs() < 1e-2 * r.abs().max(1.0), "{ann:?} {distance:?}: {a} vs {r}");
        }
        let page = store.search_with(&query.clone().offset(1).limit(1)).await.unwrap();
        assert_eq!(keys(&page), [keys(&reference)[1]]);
        let filter = json!({"text": "the stock market fell"}).as_object().cloned().unwrap();
        let filtered = store.search_with(&query.clone().filter(filter)).await.unwrap();
        assert_eq!(keys(&filtered), ["stock"]);
        let ranged = json!({"text": {"$gt": "d"}}).as_object().cloned().unwrap();
        let ranged = store.search_with(&query.filter(ranged)).await.unwrap();
        assert_eq!(keys(&ranged).len(), 2);
        for key in ["cat", "dog", "stock", "plain"] {
            store.delete(&docs, key).await.unwrap();
        }
    }
    db.drop_schema().await;
}
