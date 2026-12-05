//! pgvector against the database named by `LANGCHAIN_TEST_POSTGRES_URL`,
//! which needs the `vector` extension available. Skipped when unset.

#![cfg(feature = "pgvector")]
#![allow(clippy::unwrap_used)]

use std::sync::Arc;
use std::sync::atomic::{AtomicU32, Ordering};

use langchain_community::vectorstores::pgvector::{ConnectOptions, connect_pool};
use langchain_community::vectorstores::{
    PgDistance, PgFilter, PgIndex, PgVectorConfig, PgVectorStore,
};
use langchain_core::testing::HashEmbeddings;
use langchain_core::{Document, VectorStore};
use serde_json::json;

const URL_VAR: &str = "LANGCHAIN_TEST_POSTGRES_URL";

/// A store on a table only this test uses, or `None` after a note.
async fn store(distance: PgDistance, index: PgIndex) -> Option<PgVectorStore> {
    static NEXT: AtomicU32 = AtomicU32::new(0);
    let Ok(url) = std::env::var(URL_VAR) else {
        eprintln!("skipped: set {URL_VAR} to run the pgvector tests");
        return None;
    };
    let pool =
        connect_pool(&url, &ConnectOptions::default().with_max_connections(2)).await.unwrap();
    let table = format!("lc_test_{}_{}", std::process::id(), NEXT.fetch_add(1, Ordering::SeqCst));
    let config = PgVectorConfig::new(table, 4).with_distance(distance).with_index(index);
    let store = PgVectorStore::new(pool, Arc::new(HashEmbeddings::new(4)), config).unwrap();
    store.setup().await.unwrap();
    store.setup().await.unwrap();
    Some(store)
}

fn ids(hits: &[langchain_core::vectorstores::ScoredDocument]) -> Vec<&str> {
    hits.iter().map(|h| h.document.id.as_deref().unwrap()).collect()
}

#[tokio::test]
async fn adds_searches_upserts_and_deletes() {
    for (distance, index) in [
        (PgDistance::Cosine, PgIndex::None),
        (PgDistance::L2, PgIndex::hnsw()),
        (PgDistance::InnerProduct, PgIndex::ivfflat(1)),
    ] {
        let Some(store) = store(distance, index).await else { return };
        let vectors =
            vec![vec![1.0, 0.0, 0.0, 0.0], vec![0.0, 1.0, 0.0, 0.0], vec![0.9, 0.1, 0.0, 0.0]];
        let docs = vec![
            Document::new("a").with_id("a").with_metadata("lang", "en").with_metadata("year", 2020),
            Document::new("b").with_id("b").with_metadata("lang", "de").with_metadata("year", 2024),
            Document::new("c")
                .with_id("c")
                .with_metadata("lang", "en")
                .with_metadata("tags", json!(["x"])),
        ];
        store.add_vectors(docs, vectors).await.unwrap();
        let query = [1.0, 0.0, 0.0, 0.0];
        let hits = store.search_by_vector(&query, 3, None).await.unwrap();
        assert_eq!(ids(&hits), ["a", "c", "b"], "{distance:?}");
        assert!(hits[0].score >= hits[1].score && hits[1].score >= hits[2].score);
        assert_eq!(hits[0].document.metadata["lang"], "en");

        let filtered = store.clone().with_filter(PgFilter::new().eq("lang", "en"));
        assert_eq!(ids(&filtered.search_by_vector(&query, 3, None).await.unwrap()), ["a", "c"]);
        let ranged = store.clone().with_filter(PgFilter::new().gte("year", 2021.0));
        assert_eq!(ids(&ranged.search_by_vector(&query, 3, None).await.unwrap()), ["b"]);
        let listed =
            store.clone().with_filter(PgFilter::new().is_in("lang", ["de"]).exists("year"));
        assert_eq!(ids(&listed.search_by_vector(&query, 3, None).await.unwrap()), ["b"]);
        let german = |d: &Document| d.metadata["lang"] == "de";
        assert_eq!(ids(&store.search_by_vector(&query, 1, Some(&german)).await.unwrap()), ["b"]);

        // Upsert: "a" moves away from the query; a duplicate id keeps the last copy.
        store
            .add_vectors(
                vec![Document::new("a1").with_id("a"), Document::new("a2").with_id("a")],
                vec![vec![0.0, 0.0, 1.0, 0.0], vec![-0.5, 0.0, 0.0, 1.0]],
            )
            .await
            .unwrap();
        let found = store.search_by_vector_with_vectors(&query, 3, None).await.unwrap();
        assert_eq!(found[2].document.page_content, "a2");
        assert_eq!(found[2].vector, [-0.5, 0.0, 0.0, 1.0]);

        store.delete(&["a".into(), "missing".into()]).await.unwrap();
        assert_eq!(store.search_by_vector(&query, 9, None).await.unwrap().len(), 2);
        store.drop_table().await.unwrap();
    }
}

#[tokio::test]
async fn embeds_and_supports_mmr() {
    let Some(store) = store(PgDistance::Cosine, PgIndex::None).await else { return };
    store
        .add_documents(vec![
            Document::new("rust ownership borrow").with_id("1"),
            Document::new("rust ownership borrow checker").with_id("2"),
            Document::new("python packaging").with_id("3"),
        ])
        .await
        .unwrap();
    let hits = store.similarity_search("rust ownership", 2, None).await.unwrap();
    assert_eq!(hits.len(), 2);
    let found = store.similarity_search_with_vectors("rust", 3, None).await.unwrap();
    assert_eq!(found.hits.len(), 3);
    assert_eq!(found.hits[0].vector.len(), 4);
    let picked = store.max_marginal_relevance_search("rust", 2, 3, 0.5, None).await.unwrap();
    assert_eq!(picked.len(), 2);
    assert!(store.add_documents(vec![Document::new("nul\0")]).await.is_err());
    store.drop_table().await.unwrap();
}
