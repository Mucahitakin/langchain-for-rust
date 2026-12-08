//! Against the server named by `LANGCHAIN_TEST_REDIS_URL` (Redis 8 or Redis
//! Stack, with search and JSON). Skipped when unset.

#![allow(clippy::unwrap_used)]

use std::sync::Arc;
use std::sync::atomic::{AtomicU32, Ordering};
use std::time::Duration;

use langchain_core::testing::HashEmbeddings;
use langchain_core::{Document, SecretString, VectorStore};
use langchain_redis::{
    MetadataField, RedisConfig, RedisDistance, RedisFilter, RedisVectorStore, StorageType,
    VectorAlgorithm,
};
use serde_json::json;

const URL_VAR: &str = "LANGCHAIN_TEST_REDIS_URL";

fn url() -> Option<String> {
    let url = std::env::var(URL_VAR).ok();
    if url.is_none() {
        eprintln!("skipped: set {URL_VAR} to run the Redis tests");
    }
    url
}

fn config(storage: StorageType) -> RedisConfig {
    static NEXT: AtomicU32 = AtomicU32::new(0);
    let name = format!("lc_test_{}_{}", std::process::id(), NEXT.fetch_add(1, Ordering::SeqCst));
    RedisConfig::new(name, 4)
        .with_storage(storage)
        .with_metadata_field(MetadataField::Tag("lang".into()))
        .with_metadata_field(MetadataField::Numeric("year".into()))
}

async fn store(url: &str, config: RedisConfig) -> RedisVectorStore {
    let embeddings = Arc::new(HashEmbeddings::new(4));
    let store =
        RedisVectorStore::connect(&SecretString::new(url), embeddings, config).await.unwrap();
    store.create_index().await.unwrap();
    store.create_index().await.unwrap();
    store
}

fn ids(hits: &[langchain_core::vectorstores::ScoredDocument]) -> Vec<&str> {
    hits.iter().map(|h| h.document.id.as_deref().unwrap()).collect()
}

#[tokio::test]
async fn adds_filters_searches_and_deletes() {
    let Some(url) = url() else { return };
    for (storage, algorithm, distance) in [
        (StorageType::Hash, VectorAlgorithm::Flat, RedisDistance::Cosine),
        (
            StorageType::Json,
            VectorAlgorithm::Hnsw { m: 16, ef_construction: 200 },
            RedisDistance::L2,
        ),
        (StorageType::Hash, VectorAlgorithm::Flat, RedisDistance::InnerProduct),
    ] {
        let config = config(storage).with_algorithm(algorithm).with_distance(distance);
        let store = store(&url, config).await;
        let docs = vec![
            Document::new("a").with_id("a").with_metadata("lang", "en").with_metadata("year", 2020),
            Document::new("b")
                .with_id("b")
                .with_metadata("lang", "pt-BR")
                .with_metadata("year", 2024),
            Document::new("c")
                .with_id("c")
                .with_metadata("lang", "en")
                .with_metadata("x", json!({"y": 1})),
        ];
        let vectors =
            vec![vec![1.0, 0.0, 0.0, 0.0], vec![0.0, 1.0, 0.0, 0.0], vec![0.9, 0.1, 0.0, 0.0]];
        store.add_vectors(docs, vectors).await.unwrap();

        let query = [1.0, 0.0, 0.0, 0.0];
        let hits = store.search_by_vector(&query, 3, None).await.unwrap();
        assert_eq!(ids(&hits), ["a", "c", "b"], "{storage:?} {distance:?}");
        assert!(hits[0].score >= hits[1].score && hits[1].score >= hits[2].score);
        assert_eq!(hits[2].document.metadata["lang"], "pt-BR");
        assert_eq!(hits[1].document.metadata["x"], json!({"y": 1}));

        let brazil = store.clone().with_filter(&RedisFilter::new().tag("lang", "pt-BR")).unwrap();
        assert_eq!(ids(&brazil.search_by_vector(&query, 3, None).await.unwrap()), ["b"]);
        let recent = store
            .clone()
            .with_filter(&RedisFilter::new().range("year", Some(2021.0), None))
            .unwrap();
        assert_eq!(ids(&recent.search_by_vector(&query, 3, None).await.unwrap()), ["b"]);
        let english =
            store.clone().with_filter(&RedisFilter::new().not_tag("lang", "pt-BR")).unwrap();
        assert_eq!(ids(&english.search_by_vector(&query, 3, None).await.unwrap()), ["a", "c"]);
        let closure = |d: &Document| d.page_content == "b";
        assert_eq!(ids(&store.search_by_vector(&query, 1, Some(&closure)).await.unwrap()), ["b"]);

        let found = store.search_by_vector_with_vectors(&query, 3, None).await.unwrap();
        assert_eq!(found[0].vector, [1.0, 0.0, 0.0, 0.0]);

        store.delete(&["a".into(), "missing".into()]).await.unwrap();
        assert_eq!(ids(&store.search_by_vector(&query, 3, None).await.unwrap()), ["c", "b"]);
        store.drop_index(true).await.unwrap();
    }
}

#[tokio::test]
async fn embeds_supports_mmr_and_expires() {
    let Some(url) = url() else { return };
    let config = config(StorageType::Hash).with_ttl(Duration::from_secs(600));
    let prefix = config.key_prefix.clone();
    let store = store(&url, config).await;
    store
        .add_documents(vec![
            Document::new("rust ownership borrow").with_id("1"),
            Document::new("rust ownership borrow checker").with_id("2"),
            Document::new("python packaging").with_id("3"),
        ])
        .await
        .unwrap();
    let picked = store.max_marginal_relevance_search("rust", 2, 3, 0.5, None).await.unwrap();
    assert_eq!(picked.len(), 2);

    let client = redis::Client::open(url.as_str()).unwrap();
    let mut connection = client.get_multiplexed_async_connection().await.unwrap();
    let ttl: i64 =
        redis::cmd("PTTL").arg(format!("{prefix}1")).query_async(&mut connection).await.unwrap();
    assert!(ttl > 0 && ttl <= 600_000, "{ttl}");
    store.drop_index(true).await.unwrap();
}

#[tokio::test]
async fn applies_structured_filters() {
    use langchain_core::structured_query::{
        Comparator, Comparison, FilterDirective, Operation, Operator, SelfQueryVectorStore,
    };

    let Some(url) = url() else { return };
    let store = store(&url, config(StorageType::Hash)).await;
    let docs = vec![
        Document::new("a").with_id("a").with_metadata("lang", "en").with_metadata("year", 2020),
        Document::new("b").with_id("b").with_metadata("lang", "en").with_metadata("year", 2024),
    ];
    store
        .add_vectors(docs, vec![vec![1.0, 0.0, 0.0, 0.0], vec![0.0, 1.0, 0.0, 0.0]])
        .await
        .unwrap();
    let filter: FilterDirective = Operation::new(
        Operator::And,
        vec![
            Comparison::new(Comparator::Eq, "lang", "en").into(),
            Comparison::new(Comparator::Gt, "year", 2021).into(),
        ],
    )
    .into();
    let filtered = Arc::new(store.clone()).with_structured_filter(&filter).unwrap();
    let hits = filtered.similarity_search("a", 3, None).await.unwrap();
    assert_eq!(ids(&hits), ["b"]);
    store.drop_index(true).await.unwrap();
}
