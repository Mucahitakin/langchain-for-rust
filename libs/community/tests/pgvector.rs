//! pgvector against the database named by `LANGCHAIN_TEST_POSTGRES_URL`
//! or `LANGGRAPH_TEST_POSTGRES_URL` (the `pgvector/pgvector` container of
//! `libs/checkpoint-postgres/docker-compose.yml`). Skipped when neither is
//! set.

#![cfg(feature = "pgvector")]
#![allow(clippy::unwrap_used)]

use std::sync::Arc;
use std::sync::atomic::{AtomicU32, Ordering};

use langchain_community::vectorstores::pgvector::{
    ConnectOptions, DistanceStrategy, PGVector, PGVectorOptions, connect_pool,
};
use langchain_core::testing::HashEmbeddings;
use langchain_core::{Document, VectorStore};
use serde_json::json;

fn url() -> Option<String> {
    let url = ["LANGCHAIN_TEST_POSTGRES_URL", "LANGGRAPH_TEST_POSTGRES_URL"]
        .iter()
        .find_map(|var| std::env::var(var).ok());
    if url.is_none() {
        eprintln!(
            "skipped: set LANGCHAIN_TEST_POSTGRES_URL or LANGGRAPH_TEST_POSTGRES_URL to run the \
             pgvector tests"
        );
    }
    url
}

/// Creates the `vector` extension and the shared tables once, before any test touches the
/// database: on a fresh database, concurrent `CREATE EXTENSION IF NOT
/// EXISTS` calls race (the v2 store, like Python's, takes no lock).
async fn extension_ready(url: &str) {
    static READY: tokio::sync::OnceCell<()> = tokio::sync::OnceCell::const_new();
    READY
        .get_or_init(|| async {
            let pool = connect_pool(url, &ConnectOptions::default().with_max_connections(1))
                .await
                .unwrap();
            let setup =
                PGVector::new(pool, Arc::new(HashEmbeddings::new(4)), PGVectorOptions::default())
                    .unwrap();
            setup.create_vector_extension().await.unwrap();
            // The shared collection/embedding tables race the same way
            // (Python's `create_all` takes no lock either).
            setup.create_tables_if_not_exists().await.unwrap();
        })
        .await;
}

/// A store on a collection only this test uses, or `None` after a note.
async fn store(distance: DistanceStrategy) -> Option<PGVector> {
    static NEXT: AtomicU32 = AtomicU32::new(0);
    let url = url()?;
    extension_ready(&url).await;
    let pool =
        connect_pool(&url, &ConnectOptions::default().with_max_connections(2)).await.unwrap();
    let collection =
        format!("lc_test_{}_{}", std::process::id(), NEXT.fetch_add(1, Ordering::SeqCst));
    let options = PGVectorOptions {
        collection_name: collection,
        collection_metadata: Some(json!({"purpose": "test"})),
        distance_strategy: distance,
        pre_delete_collection: true,
        ..PGVectorOptions::default()
    };
    Some(PGVector::new(pool, Arc::new(HashEmbeddings::new(4)), options).unwrap())
}

#[tokio::test]
async fn adds_searches_filters_and_deletes() {
    for distance in
        [DistanceStrategy::Cosine, DistanceStrategy::Euclidean, DistanceStrategy::MaxInnerProduct]
    {
        let Some(store) = store(distance).await else { return };
        let texts = vec!["a".to_owned(), "b".to_owned(), "c".to_owned()];
        let vectors =
            vec![vec![1.0, 0.0, 0.0, 0.0], vec![0.0, 1.0, 0.0, 0.0], vec![0.9, 0.1, 0.0, 0.0]];
        let metadatas = vec![
            json!({"lang": "en", "year": 2020}).as_object().unwrap().clone(),
            json!({"lang": "de", "year": 2024}).as_object().unwrap().clone(),
            json!({"lang": "en", "tags": ["x"]}).as_object().unwrap().clone(),
        ];
        let prefix = format!("{}-{}", std::process::id(), distance.value());
        let ids: Vec<Option<String>> =
            ["a", "b", "c"].iter().map(|i| Some(format!("{prefix}-{i}"))).collect();
        store.add_embeddings(texts, vectors, Some(metadatas), Some(ids)).await.unwrap();
        let query = [1.0, 0.0, 0.0, 0.0];
        let hits = store.similarity_search_with_score_by_vector(&query, 3, None).await.unwrap();
        assert_eq!(hits[0].0.page_content, "a");
        assert_eq!(hits.len(), 3);
        let en = store
            .similarity_search_with_score_by_vector(&query, 3, Some(&json!({"lang": "en"})))
            .await
            .unwrap();
        assert_eq!(en.len(), 2);
        let recent = store
            .similarity_search_with_score_by_vector(
                &query,
                3,
                Some(&json!({"year": {"$gte": 2021}})),
            )
            .await
            .unwrap();
        assert_eq!(recent.len(), 1);
        let got = store.get_by_ids(&[format!("{prefix}-b")]).await.unwrap();
        assert_eq!(got[0].metadata["lang"], "de");
        store.delete(&[format!("{prefix}-a")]).await.unwrap();
        let hits = store.similarity_search_with_score_by_vector(&query, 3, None).await.unwrap();
        assert_eq!(hits.len(), 2);
        store.delete_collection().await.unwrap();
    }
}

#[tokio::test]
async fn embeds_and_supports_mmr() {
    let Some(store) = store(DistanceStrategy::Cosine).await else { return };
    store
        .add_documents(vec![Document::new("apples"), Document::new("cars"), Document::new("apple")])
        .await
        .unwrap();
    let hits = store.max_marginal_relevance_search("apples", 2, 3, 0.5, None).await.unwrap();
    assert_eq!(hits.len(), 2);
    store.delete_collection().await.unwrap();
}

/// langchain-postgres v2: table, upsert, filters on columns and JSON,
/// hybrid search, indexes and `get`.
#[tokio::test]
async fn v2_store_round_trip() {
    use langchain_community::vectorstores::pgvector::v2::{
        Column, HNSWIndex, HybridSearchConfig, PGEngine, PGVectorStore, StoreOptions, TableOptions,
    };

    let Some(url) = url() else { return };
    extension_ready(&url).await;
    let engine = PGEngine::from_connection_string(&url, &ConnectOptions::default()).await.unwrap();
    let table = format!("lc_v2_{}", std::process::id());
    let mut hybrid = HybridSearchConfig::default();
    let options = TableOptions {
        metadata_columns: vec![Column::new("year", "INTEGER")],
        overwrite_existing: true,
        ..TableOptions::default()
    };
    engine.init_vectorstore_table(&table, 4, &options, Some(&mut hybrid)).await.unwrap();
    let store = PGVectorStore::create(
        &engine,
        Arc::new(HashEmbeddings::new(4)),
        &table,
        StoreOptions {
            metadata_columns: vec!["year".into()],
            hybrid_search_config: Some(hybrid),
            ..StoreOptions::default()
        },
    )
    .await
    .unwrap();
    let id = "00000000-0000-4000-8000-000000000001".to_owned();
    let docs = vec![
        Document::new("red apples")
            .with_id(id.clone())
            .with_metadata("year", 2020)
            .with_metadata("kind", "fruit"),
        Document::new("blue cars").with_metadata("year", 2024).with_metadata("kind", "car"),
    ];
    store.add_documents(docs).await.unwrap();
    let hits = store
        .similarity_search_with_score("apples", Some(2), Some(&json!({"kind": "fruit"})))
        .await
        .unwrap();
    assert_eq!(hits[0].0.id.as_deref(), Some(id.as_str()));
    let got = store
        .get(None, Some(&json!({"year": {"$gte": 2021}})), None, None, None, None)
        .await
        .unwrap();
    assert_eq!(got.documents.unwrap(), ["blue cars"]);
    store.apply_vector_index(&HNSWIndex::default(), None, false).await.unwrap();
    assert!(store.is_valid_index(None).await.unwrap());
    assert!(store.delete_where(&[id], None).await.unwrap());
    engine.drop_table(&table, "public").await.unwrap();
}

/// Metadata columns come back as the values asyncpg gives Python, from every
/// read path.
#[tokio::test]
async fn v2_metadata_columns_read_as_asyncpg_s_values() {
    use langchain_community::vectorstores::pgvector::v2::{
        Column, PGEngine, PGVectorStore, StoreOptions, TableOptions,
    };

    let Some(url) = url() else { return };
    extension_ready(&url).await;
    let engine = PGEngine::from_connection_string(&url, &ConnectOptions::default()).await.unwrap();
    let table = format!("lc_v2_types_{}", std::process::id());
    // Column, type, the value put in and the value read back.
    let digits = "0.1234567890123456789012345";
    let columns = [
        ("c_json", "JSON", json!({"bb": [1, null], "a": 1}), json!({"bb": [1, null], "a": 1})),
        ("c_jsonb", "JSONB", json!({"bb": 2, "a": {"x": 1.5}}), json!({"a": {"x": 1.5}, "bb": 2})),
        (
            "c_timestamptz",
            "TIMESTAMPTZ",
            json!("2024-01-02 01:04:05.5+03"),
            json!("2024-01-01T22:04:05.500000+00:00"),
        ),
        ("c_date", "DATE", json!("2024-01-02"), json!("2024-01-02")),
        (
            "c_interval",
            "INTERVAL",
            json!("1 year 2 months 1 day 02:00:00.25"),
            json!("426 days, 2:00:00.250000"),
        ),
        ("c_negative", "INTERVAL", json!("-1.5 seconds"), json!("-1 day, 23:59:58.500000")),
        ("c_bytea", "BYTEA", json!("\\x68690aff"), json!("aGkK/w==")),
        ("c_numeric", "NUMERIC", json!("1.10"), json!(1.1)),
        ("c_digits", "NUMERIC", json!(digits), json!(digits)),
        ("c_nan", "NUMERIC", json!("NaN"), json!("NaN")),
        (
            "c_uuid",
            "UUID",
            json!("A0EEBC99-9C0B-4EF8-BB6D-6BB9BD380A11"),
            json!("a0eebc99-9c0b-4ef8-bb6d-6bb9bd380a11"),
        ),
        ("c_real", "REAL", json!(0.5), json!(0.5)),
        ("c_double", "DOUBLE PRECISION", json!("-Infinity"), json!({"$python_float": "-Infinity"})),
        ("c_null", "DATE", json!(null), json!(null)),
    ];
    let options = TableOptions {
        metadata_columns: columns
            .iter()
            .map(|(name, kind, ..)| Column::new(*name, *kind))
            .collect(),
        overwrite_existing: true,
        ..TableOptions::default()
    };
    engine.init_vectorstore_table(&table, 4, &options, None).await.unwrap();
    let names: Vec<String> = columns.iter().map(|(name, ..)| (*name).to_owned()).collect();
    let store = PGVectorStore::create(
        &engine,
        Arc::new(HashEmbeddings::new(4)),
        &table,
        StoreOptions { metadata_columns: names, ..StoreOptions::default() },
    )
    .await
    .unwrap();
    let id = "00000000-0000-4000-8000-000000000002".to_owned();
    let mut document =
        Document::new("typed").with_id(id.clone()).with_metadata("extra", json!({"z": 1, "y": 2}));
    for (name, _, value, _) in &columns {
        document = document.with_metadata(*name, value.clone());
    }
    store.add_documents(vec![document]).await.unwrap();

    let found = store.similarity_search("typed", 1, None).await.unwrap();
    let by_id = store.get_by_ids(std::slice::from_ref(&id)).await.unwrap();
    let got = store.get(Some(&[id]), None, None, None, None, None).await.unwrap();
    let reads = [
        ("search", found[0].document.metadata.clone()),
        ("get_by_ids", by_id[0].metadata.clone()),
        ("get", got.metadatas.unwrap()[0].clone()),
    ];
    for (path, metadata) in reads {
        for (name, kind, _, expected) in &columns {
            // As text: a `json` value keeps the order of its keys, a `jsonb`
            // value has PostgreSQL's.
            assert_eq!(metadata[*name].to_string(), expected.to_string(), "{path}: {kind}");
        }
        assert_eq!(metadata["extra"], json!({"z": 1, "y": 2}), "{path}");
    }
    engine.drop_table(&table, "public").await.unwrap();
}
