//! History, caches and retrievers against the deployment named by
//! `LANGCHAIN_TEST_MONGODB_URI` (MongoDB Atlas, or MongoDB 8.2+ with search
//! for the semantic cache and the retrievers). Skipped when unset. The
//! server-free checks at the bottom always run.

#![allow(clippy::unwrap_used)]

use std::sync::Arc;
use std::time::Duration;

use langchain_core::SecretString;
use langchain_core::caches::{CacheKey, ChatCache};
use langchain_core::chat_history::ChatMessageHistory;
use langchain_core::language_models::ChatRequest;
use langchain_core::messages::{AiMessage, Message};
use langchain_core::testing::HashEmbeddings;
use langchain_mongodb::bson::doc;
use langchain_mongodb::{
    MongoDBAtlasHybridSearchRetriever, MongoDBAtlasSemanticCache, MongoDBAtlasVectorSearch,
    MongoDBCache, MongoDBChatMessageHistory, MongoHistoryOptions,
};

const URI_VAR: &str = "LANGCHAIN_TEST_MONGODB_URI";

fn uri() -> Option<SecretString> {
    let uri = std::env::var(URI_VAR).ok().filter(|u| !u.trim().is_empty());
    if uri.is_none() {
        eprintln!("skipped: set {URI_VAR} to run the MongoDB tests");
    }
    uri.map(SecretString::new)
}

fn unique(prefix: &str) -> String {
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or_default();
    // Tests start in parallel; the counter keeps equal clock readings apart.
    static NEXT: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
    let n = NEXT.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
    format!("{prefix}_{}_{nanos}_{n}", std::process::id())
}

#[tokio::test]
async fn history_stores_python_s_layout_and_keeps_the_last_messages() {
    let Some(uri) = uri() else { return };
    let options = MongoHistoryOptions {
        database_name: "langchain_test".into(),
        collection_name: unique("lc_history"),
        history_size: Some(2),
        ..Default::default()
    };
    let history = MongoDBChatMessageHistory::connect(&uri, "s1", options.clone()).await.unwrap();
    history
        .add_messages(vec![
            Message::human("a"),
            Message::Ai(AiMessage::new("b")),
            Message::human("c"),
        ])
        .await
        .unwrap();
    let messages = history.get_messages().await.unwrap();
    assert_eq!(messages, vec![Message::Ai(AiMessage::new("b")), Message::human("c")]);

    let client = langchain_mongodb_client(&uri).await;
    let stored = client
        .database("langchain_test")
        .collection::<langchain_mongodb::bson::Document>(&options.collection_name)
        .find_one(doc! {"SessionId": "s1"})
        .await
        .unwrap()
        .unwrap();
    let value: serde_json::Value =
        serde_json::from_str(stored.get_str("History").unwrap()).unwrap();
    assert_eq!(value["type"], "human");
    assert_eq!(value["data"]["content"], "a");

    history.clear().await.unwrap();
    assert!(history.get_messages().await.unwrap().is_empty());
}

async fn langchain_mongodb_client(uri: &SecretString) -> mongodb::Client {
    mongodb::Client::with_uri_str(uri.expose()).await.unwrap()
}

#[tokio::test]
async fn the_exact_cache_answers_the_same_request() {
    let Some(uri) = uri() else { return };
    let cache = MongoDBCache::connect(&uri, &unique("lc_cache"), "langchain_test").await.unwrap();
    let key = CacheKey::new("m", &ChatRequest::new(vec![Message::human("hi")]));
    let other = CacheKey::new("m", &ChatRequest::new(vec![Message::human("bye")]));
    assert_eq!(cache.lookup(&key).await.unwrap(), None);
    cache.update(&key, &AiMessage::new("hello")).await.unwrap();
    assert_eq!(cache.lookup(&key).await.unwrap(), Some(AiMessage::new("hello")));
    assert_eq!(cache.lookup(&other).await.unwrap(), None);
    cache.clear().await.unwrap();
    assert_eq!(cache.lookup(&key).await.unwrap(), None);
}

#[tokio::test]
async fn the_semantic_cache_answers_after_indexing() {
    let Some(uri) = uri() else { return };
    let cache = MongoDBAtlasSemanticCache::connect(
        &uri,
        Arc::new(HashEmbeddings::new(8)),
        &unique("lc_semantic"),
        "langchain_test",
    )
    .await
    .unwrap()
    .with_index_name("lc_semantic")
    .with_wait_until_ready(Duration::from_secs(60));
    cache.create_vector_search_index(8, "cosine").await.unwrap();
    let key = CacheKey::new("m", &ChatRequest::new(vec![Message::human("hi")]));
    // Waits until the index serves the entry.
    let mut tries = 0;
    loop {
        match cache.update(&key, &AiMessage::new("hello")).await {
            Ok(()) => break,
            // Atlas builds the index in the background.
            Err(_) if tries < 60 => {
                tries += 1;
                tokio::time::sleep(Duration::from_secs(1)).await;
            }
            Err(error) => panic!("{error}"),
        }
    }
    assert_eq!(cache.lookup(&key).await.unwrap(), Some(AiMessage::new("hello")));
    let other_model = CacheKey::new("n", &ChatRequest::new(vec![Message::human("hi")]));
    assert_eq!(cache.lookup(&other_model).await.unwrap(), None);
}

#[test]
fn the_hybrid_pipeline_is_python_s() {
    // Server-free: a client to an unreachable host only builds pipelines.
    let runtime = tokio::runtime::Builder::new_current_thread().enable_all().build().unwrap();
    runtime.block_on(async {
        let client = mongodb::Client::with_uri_str("mongodb://127.0.0.1:1").await.unwrap();
        let collection = client.database("d").collection("c");
        let retriever = MongoDBAtlasHybridSearchRetriever::new(
            MongoDBAtlasVectorSearch::new(collection, Arc::new(HashEmbeddings::new(2))),
            "text_idx",
        )
        .with_k(2);
        let pipeline = retriever.pipeline("q", &[0.5, 0.5]);
        assert_eq!(
            pipeline[0].get_document("$vectorSearch").unwrap().get_i64("numCandidates").unwrap(),
            20
        );
        let union = pipeline[5].get_document("$unionWith").unwrap();
        assert_eq!(union.get_str("coll").unwrap(), "c");
        let names: Vec<&str> =
            pipeline[6..].iter().map(|s| s.keys().next().unwrap().as_str()).collect();
        assert_eq!(
            names,
            ["$group", "$replaceRoot", "$set", "$addFields", "$sort", "$limit", "$project"]
        );
    });
}
