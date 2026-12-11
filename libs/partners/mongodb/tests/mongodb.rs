//! Against the deployment named by `LANGCHAIN_TEST_MONGODB_URI` (MongoDB
//! Atlas, or MongoDB 8.2+ with search). Skipped when unset. The server-free
//! checks at the bottom always run.

#![allow(clippy::unwrap_used)]

use std::sync::Arc;
use std::time::{Duration, Instant};

use langchain_core::testing::HashEmbeddings;
use langchain_core::{Document, SecretString, VectorStore};
use langchain_mongodb::bson::{Bson, doc};
use langchain_mongodb::{MongoDBAtlasVectorSearch, MongoFilter, MongoSimilarity};

const URI_VAR: &str = "LANGCHAIN_TEST_MONGODB_URI";

fn uri() -> Option<SecretString> {
    let uri = std::env::var(URI_VAR).ok().filter(|u| !u.trim().is_empty());
    if uri.is_none() {
        eprintln!("skipped: set {URI_VAR} to run the MongoDB Atlas tests");
    }
    uri.map(SecretString::new)
}

async fn store(uri: &SecretString) -> MongoDBAtlasVectorSearch {
    let collection = format!("lc_test_{}_{}", std::process::id(), nanos_suffix());
    MongoDBAtlasVectorSearch::connect(
        uri,
        "langchain_test",
        &collection,
        Arc::new(HashEmbeddings::new(4)),
    )
    .await
    .unwrap()
    .with_index_name("lc_vector")
    .unwrap()
}

/// A suffix no other store of this run shares: tests start in parallel,
/// and the clock alone can give two of them the same value.
fn nanos_suffix() -> String {
    static NEXT: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_nanos() as u64)
        .unwrap_or_default();
    format!("{nanos}_{}", NEXT.fetch_add(1, std::sync::atomic::Ordering::SeqCst))
}

#[tokio::test]
async fn upserts_and_deletes_documents() {
    let Some(uri) = uri() else { return };
    let store = store(&uri).await;
    let ids = store
        .add_documents(vec![
            Document::new("hello").with_id("a").with_metadata("lang", "en"),
            Document::new("world").with_metadata("lang", "de"),
        ])
        .await
        .unwrap();
    store.add_documents(vec![Document::new("hello again").with_id("a")]).await.unwrap();
    let collection = store.collection();
    assert_eq!(collection.count_documents(doc! {}).await.unwrap(), 2);
    let a = collection.find_one(doc! {"_id": "a"}).await.unwrap().unwrap();
    assert_eq!(a.get_str("text").unwrap(), "hello again");
    assert!(a.get("lang").is_none(), "an upsert replaces the whole document");
    store.delete(&ids).await.unwrap();
    assert_eq!(collection.count_documents(doc! {}).await.unwrap(), 0);
    collection.drop().await.unwrap();
}

#[tokio::test]
async fn searches_once_the_index_is_ready() {
    let Some(uri) = uri() else { return };
    let store = store(&uri).await.with_filter(MongoFilter::new().eq("lang", "en")).unwrap();
    store
        .add_documents(vec![
            Document::new("alpha").with_id("1").with_metadata("lang", "en"),
            Document::new("beta").with_id("2").with_metadata("lang", "de"),
            Document::new("alpha beta").with_id("3").with_metadata("lang", "en"),
        ])
        .await
        .unwrap();
    store.create_vector_search_index(4, MongoSimilarity::Cosine, &["lang"]).await.unwrap();
    // Atlas builds search indexes in the background.
    let deadline = Instant::now() + Duration::from_secs(120);
    let hits = loop {
        let hits = store.similarity_search("alpha", 3, None).await.unwrap_or_default();
        if hits.len() == 2 || Instant::now() > deadline {
            break hits;
        }
        tokio::time::sleep(Duration::from_secs(2)).await;
    };
    assert_eq!(hits.len(), 2, "only English documents pass the pre-filter");
    assert!(hits.iter().all(|h| h.document.metadata["lang"] == "en"));
    assert!(hits[0].score >= hits[1].score);
    // With 4-dimensional hash embeddings "alpha" and "alpha beta" may tie,
    // so the exact match only has to share the top score.
    let exact = hits.iter().find(|h| h.document.id.as_deref() == Some("1")).unwrap();
    assert!((exact.score - hits[0].score).abs() < 1e-6);
    let picked = store.max_marginal_relevance_search("alpha", 1, 2, 0.5, None).await.unwrap();
    assert_eq!(picked.len(), 1);
    store.collection().drop().await.unwrap();
}

#[test]
fn filters_and_ids_need_no_server() {
    let filter = MongoFilter::new().is_in("lang", ["en", "de"]).lt("year", 2000);
    assert_eq!(
        filter.to_document().unwrap(),
        doc! {"$and": [{"lang": {"$in": ["en", "de"]}}, {"year": {"$lt": 2000_i64}}]}
    );
    assert!(MongoFilter::new().eq("$where", "1").to_document().is_err());
    let values =
        MongoDBAtlasVectorSearch::id_values(&["plain".into(), "65a1b2c3d4e5f60718293a4b".into()]);
    assert_eq!(values.len(), 3);
    assert_eq!(values[0], Bson::String("plain".into()));
    assert!(matches!(values[2], Bson::ObjectId(_)));
}
