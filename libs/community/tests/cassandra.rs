//! Cassandra against the cluster named by `LANGCHAIN_TEST_CASSANDRA_URL`
//! (`host:port`, comma-separated for several; Cassandra 5.0 or later for
//! SAI vector indexes). Tests that need it are skipped when it is unset.

#![cfg(feature = "cassandra")]
#![allow(clippy::unwrap_used)]

use std::sync::Arc;
use std::sync::atomic::{AtomicU32, Ordering};
use std::time::Duration;

use langchain_community::vectorstores::{
    CassandraConnectOptions, CassandraFilter, CassandraSimilarity, CassandraStore,
};
use langchain_core::testing::HashEmbeddings;
use langchain_core::{Document, Error, SecretString, VectorStore};
use serde_json::json;

const URL_VAR: &str = "LANGCHAIN_TEST_CASSANDRA_URL";

/// A store on a table only this test uses, or `None` after a note.
async fn store(similarity: CassandraSimilarity) -> Option<CassandraStore> {
    static NEXT: AtomicU32 = AtomicU32::new(0);
    let Ok(url) = std::env::var(URL_VAR) else {
        eprintln!("skipped: set {URL_VAR} to run the Cassandra tests");
        return None;
    };
    let options = CassandraConnectOptions::new(url.split(','));
    let table = format!("lc_test_{}_{}", std::process::id(), NEXT.fetch_add(1, Ordering::SeqCst));
    let store = CassandraStore::connect(
        &options,
        "langchain_test",
        &table,
        4,
        Arc::new(HashEmbeddings::new(4)),
    )
    .await
    .unwrap()
    .with_similarity(similarity)
    .with_keyspace_replication(1);
    store.setup().await.unwrap();
    store.setup().await.unwrap();
    Some(store)
}

#[tokio::test]
async fn adds_searches_filters_upserts_and_deletes() {
    for similarity in [CassandraSimilarity::Cosine, CassandraSimilarity::Euclidean] {
        let Some(store) = store(similarity).await else { return };
        let vectors =
            vec![vec![1.0, 0.0, 0.0, 0.0], vec![0.0, 1.0, 0.0, 0.0], vec![0.9, 0.1, 0.0, 0.0]];
        let documents = vec![
            Document::new("alpha").with_id("a").with_metadata("lang", "en").with_metadata("n", 1),
            Document::new("beta").with_id("b").with_metadata("lang", "de"),
            Document::new("gamma")
                .with_metadata("lang", "en")
                .with_metadata("nested", json!({"x": 1})),
        ];
        let ids = store.add_vectors(documents, vectors).await.unwrap();
        assert_eq!(ids[2].len(), 36);

        let hits = store.search_by_vector(&[1.0, 0.0, 0.0, 0.0], 3, None).await.unwrap();
        assert_eq!(hits[0].document.id.as_deref(), Some("a"));
        assert_eq!(hits[0].document.metadata["n"], 1);
        assert!(hits[0].score >= hits[1].score && hits[1].score >= hits[2].score);
        assert_eq!(hits[2].document.metadata["nested"], json!({"x": 1}));

        let german = store.clone().with_filter(CassandraFilter::new().eq("lang", "de")).unwrap();
        let hits = german.search_by_vector(&[1.0, 0.0, 0.0, 0.0], 3, None).await.unwrap();
        assert_eq!(hits.len(), 1);
        assert_eq!(hits[0].document.id.as_deref(), Some("b"));
        let numeric = store.clone().with_filter(CassandraFilter::new().eq("n", 1)).unwrap();
        assert_eq!(
            numeric.search_by_vector(&[0.0, 1.0, 0.0, 0.0], 3, None).await.unwrap().len(),
            1
        );

        let found =
            store.search_by_vector_with_vectors(&[1.0, 0.0, 0.0, 0.0], 2, None).await.unwrap();
        assert_eq!(found[0].vector, [1.0, 0.0, 0.0, 0.0]);
        let picked = store.max_marginal_relevance_search("alpha", 2, 3, 0.5, None).await.unwrap();
        assert_eq!(picked.len(), 2);

        store
            .add_vectors(
                vec![Document::new("alpha 2").with_id("a")],
                vec![vec![0.0, 0.0, 1.0, 0.0]],
            )
            .await
            .unwrap();
        let hits = store.search_by_vector(&[0.0, 0.0, 1.0, 0.0], 1, None).await.unwrap();
        assert_eq!(hits[0].document.page_content, "alpha 2");

        store.delete(&["a".into(), "b".into(), "missing".into()]).await.unwrap();
        let hits = store.search_by_vector(&[1.0, 0.0, 0.0, 0.0], 5, None).await.unwrap();
        assert_eq!(hits.len(), 1);
        store.drop_table().await.unwrap();
    }
}

#[tokio::test]
async fn checks_dimensions_before_any_statement() {
    let Some(store) = store(CassandraSimilarity::Cosine).await else { return };
    let wrong = store.add_vectors(vec![Document::new("x")], vec![vec![1.0, 2.0]]).await;
    assert!(matches!(wrong, Err(Error::InvalidInput(_))));
    assert!(store.search_by_vector(&[1.0], 1, None).await.is_err());
    store.drop_table().await.unwrap();
}

#[tokio::test]
async fn unreachable_clusters_fail_without_the_password() {
    // Port 9 (discard) on loopback refuses connections, so no server is
    // needed for this one.
    let options = CassandraConnectOptions::new(["127.0.0.1:9"])
        .with_credentials("cassandra", SecretString::new("pw-cassandra-secret-0123"))
        .with_connect_timeout(Duration::from_secs(2));
    let result =
        CassandraStore::connect(&options, "ks", "docs", 4, Arc::new(HashEmbeddings::new(4))).await;
    let error = result.err().unwrap();
    let text = format!("{error} {error:?}");
    assert!(!text.contains("pw-cassandra-secret-0123"), "{text}");
}

#[tokio::test]
async fn refuses_bad_names_before_connecting() {
    let options = CassandraConnectOptions::new(["127.0.0.1:9"]);
    let embeddings = Arc::new(HashEmbeddings::new(4));
    for (keyspace, table) in [("ks; DROP", "docs"), ("ks", "Docs"), ("ks", "a.b")] {
        let result =
            CassandraStore::connect(&options, keyspace, table, 4, embeddings.clone()).await;
        assert!(matches!(result, Err(Error::InvalidInput(_))), "{keyspace}.{table}");
    }
    let empty = CassandraConnectOptions::new(Vec::<String>::new());
    assert!(CassandraStore::connect(&empty, "ks", "docs", 4, embeddings).await.is_err());
}
