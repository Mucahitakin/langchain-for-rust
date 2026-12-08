//! Chroma against a local server.

#![cfg(feature = "chroma")]
#![allow(clippy::unwrap_used)]

use std::sync::Arc;

use langchain_community::HttpConfig;
use langchain_community::vectorstores::{
    ChromaAuth, ChromaDistance, ChromaFilter, ChromaVectorStore,
};
use langchain_core::testing::HashEmbeddings;
use langchain_core::utils::RetryPolicy;
use langchain_core::{Document, Error, VectorStore};
use serde_json::{Value, json};
use wiremock::matchers::{header, method, path};
use wiremock::{Mock, MockServer, ResponseTemplate};

const TOKEN: &str = "ck-chroma-secret-0123";
const BASE: &str = "/api/v2/tenants/acme/databases/prod/collections";
const ID: &str = "8f1b6c3e-2a4d-4e5f-9a7b-1c2d3e4f5a6b";

async fn server(query: Value) -> MockServer {
    let server = MockServer::start().await;
    let routes = [
        ("POST", BASE.to_owned(), json!({"id": ID, "name": "docs"})),
        ("POST", format!("{BASE}/{ID}/upsert"), json!({})),
        ("POST", format!("{BASE}/{ID}/query"), query),
        ("POST", format!("{BASE}/{ID}/delete"), json!({})),
        ("DELETE", format!("{BASE}/docs"), json!({})),
    ];
    for (verb, route, reply) in routes {
        Mock::given(method(verb))
            .and(path(route))
            .and(header("x-chroma-token", TOKEN))
            .respond_with(ResponseTemplate::new(200).set_body_json(reply))
            .mount(&server)
            .await;
    }
    server
}

fn store(server: &MockServer) -> ChromaVectorStore {
    let mut config = HttpConfig::new(server.uri());
    config.retry = RetryPolicy::none();
    let auth = ChromaAuth::Token(TOKEN.into());
    ChromaVectorStore::with_config(config, Some(auth), "docs", Arc::new(HashEmbeddings::new(4)))
        .unwrap()
        .with_tenant("acme")
        .unwrap()
        .with_database("prod")
        .unwrap()
}

async fn bodies(server: &MockServer, route: &str) -> Vec<Value> {
    let all = server.received_requests().await.unwrap();
    all.iter().filter(|r| r.url.path() == route).map(|r| r.body_json().unwrap()).collect()
}

fn reply(with_embeddings: bool) -> Value {
    let mut reply = json!({
        "ids": [["a", "b", "c"]],
        "documents": [["alpha", "beta", null]],
        "metadatas": [[{"lang": "en"}, {"lang": "de"}, null]],
        "distances": [[0.1, 0.2, 0.9]],
        "include": ["documents", "metadatas", "distances"]
    });
    if with_embeddings {
        reply["embeddings"] =
            json!([[[1.0, 0.0, 0.0, 0.0], [1.0, 0.01, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]]]);
    }
    reply
}

#[tokio::test]
async fn creates_the_collection_once_and_upserts() {
    let server = server(reply(false)).await;
    let store = store(&server).with_distance(ChromaDistance::InnerProduct);
    let ids = store
        .add_documents(vec![
            Document::new("alpha").with_id("a").with_metadata("lang", "en"),
            Document::new("beta"),
        ])
        .await
        .unwrap();
    assert_eq!(ids[0], "a");
    assert_eq!(ids[1].len(), 36);
    store.add_documents(vec![Document::new("gamma").with_id("c")]).await.unwrap();

    let created = bodies(&server, BASE).await;
    assert_eq!(
        created,
        [json!({"name": "docs", "metadata": {"hnsw:space": "ip"}, "get_or_create": true})]
    );
    let upserts = bodies(&server, &format!("{BASE}/{ID}/upsert")).await;
    assert_eq!(upserts.len(), 2);
    assert_eq!(upserts[0]["ids"][0], "a");
    assert_eq!(upserts[0]["documents"], json!(["alpha", "beta"]));
    assert_eq!(upserts[0]["metadatas"], json!([{"lang": "en"}, null]));
    assert_eq!(upserts[0]["embeddings"][0].as_array().unwrap().len(), 4);
}

#[tokio::test]
async fn refuses_nested_metadata_before_any_request() {
    let server = server(reply(false)).await;
    let doc = Document::new("x").with_metadata("nested", json!({"a": 1}));
    assert!(matches!(store(&server).add_documents(vec![doc]).await, Err(Error::InvalidInput(_))));
    assert!(server.received_requests().await.unwrap().is_empty());
}

#[tokio::test]
async fn queries_with_where_and_closure_filters() {
    let server = server(reply(false)).await;
    let store = store(&server).with_filter(ChromaFilter::new().is_in("lang", ["en", "de"]));
    let hits = store.similarity_search("alpha", 2, None).await.unwrap();
    assert_eq!(hits.len(), 2);
    assert_eq!(hits[0].document, Document::new("alpha").with_id("a").with_metadata("lang", "en"));
    assert!((hits[0].score - 0.9).abs() < 1e-6, "cosine scores are 1 - distance");
    assert!(hits[0].score > hits[1].score);

    let german = |d: &Document| d.metadata.get("lang") == Some(&json!("de"));
    let hits = store.similarity_search("alpha", 1, Some(&german)).await.unwrap();
    assert_eq!(hits[0].document.id.as_deref(), Some("b"));

    let sent = bodies(&server, &format!("{BASE}/{ID}/query")).await;
    assert_eq!(sent[0]["n_results"], 2);
    assert_eq!(sent[1]["n_results"], 4, "closure filters over-fetch");
    assert_eq!(sent[0]["where"], json!({"lang": {"$in": ["en", "de"]}}));
    assert_eq!(sent[0]["include"], json!(["documents", "metadatas", "distances"]));
    assert_eq!(sent[0]["query_embeddings"][0].as_array().unwrap().len(), 4);
}

#[tokio::test]
async fn returns_embeddings_for_mmr() {
    let server = server(reply(true)).await;
    let store = store(&server);
    let found = store.similarity_search_with_vectors("alpha", 3, None).await.unwrap();
    assert_eq!(found.hits[1].vector, [1.0, 0.01, 0.0, 0.0]);
    assert_eq!(found.hits[2].document.page_content, "");
    let picked = store.max_marginal_relevance_search("alpha", 2, 3, 0.1, None).await.unwrap();
    assert_eq!(picked.len(), 2);
    assert_ne!(picked[1].document.id.as_deref(), Some("b"));
    let sent = bodies(&server, &format!("{BASE}/{ID}/query")).await;
    assert_eq!(sent[0]["include"][3], "embeddings");

    // A reply without the embeddings it was asked for is an error.
    let server = self::server(reply(false)).await;
    assert!(self::store(&server).similarity_search_with_vectors("a", 2, None).await.is_err());
}

#[tokio::test]
async fn deletes_records_and_collections() {
    let server = server(reply(false)).await;
    let store = store(&server);
    store.delete(&["a".into(), "b".into()]).await.unwrap();
    assert_eq!(bodies(&server, &format!("{BASE}/{ID}/delete")).await, [json!({"ids": ["a", "b"]})]);
    store.delete_collection().await.unwrap();
}

#[tokio::test]
async fn errors_are_readable_and_hide_the_token() {
    let server = MockServer::start().await;
    let body = json!({"error": "InvalidArgumentError", "message": format!("bad token {TOKEN}")});
    Mock::given(method("POST"))
        .respond_with(ResponseTemplate::new(400).set_body_json(body))
        .mount(&server)
        .await;
    let error = store(&server).similarity_search("q", 1, None).await.unwrap_err();
    let text = format!("{error} {error:?}");
    assert!(text.contains("InvalidArgumentError: bad token"), "{text}");
    assert!(!text.contains(TOKEN), "{text}");
}

#[test]
fn validates_names_and_urls() {
    let embeddings = Arc::new(HashEmbeddings::new(2));
    let new = |url: &str, name: &str| ChromaVectorStore::new(url, name, embeddings.clone());
    assert!(new("http://localhost:8000", "../x").is_err());
    assert!(new("http://localhost:8000", "a/b").is_err());
    assert!(new("http://chroma.example.com", "docs").is_err());
    let store = new("http://localhost:8000", "docs").unwrap();
    assert!(store.clone().with_tenant("a/b").is_err());
    assert!(store.with_database("").is_err());
    assert!(
        ChromaVectorStore::cloud(&"k".into(), "t", "d", "docs", Arc::new(HashEmbeddings::new(2)))
            .is_ok()
    );
}

#[tokio::test]
async fn structured_filters_travel_as_where() {
    use langchain_core::structured_query::{
        Comparator, Comparison, FilterDirective, Operation, Operator, SelfQueryVectorStore,
    };

    let server = server(reply(false)).await;
    let filter: FilterDirective = Operation::new(
        Operator::Or,
        vec![
            Comparison::new(Comparator::Eq, "lang", "en").into(),
            Comparison::new(Comparator::Gte, "year", 2020).into(),
        ],
    )
    .into();
    let filtered = Arc::new(store(&server)).with_structured_filter(&filter).unwrap();
    filtered.similarity_search("alpha", 2, None).await.unwrap();
    let sent = bodies(&server, &format!("{BASE}/{ID}/query")).await;
    assert_eq!(
        sent[0]["where"],
        json!({"$or": [{"lang": {"$eq": "en"}}, {"year": {"$gte": 2020}}]})
    );
}
