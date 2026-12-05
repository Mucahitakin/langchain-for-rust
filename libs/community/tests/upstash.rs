//! Upstash Vector against a local mock of its REST API.

#![cfg(feature = "upstash")]
#![allow(clippy::unwrap_used)]

use std::sync::Arc;

use langchain_community::HttpConfig;
use langchain_community::vectorstores::{UpstashFilter, UpstashVectorStore};
use langchain_core::testing::HashEmbeddings;
use langchain_core::utils::RetryPolicy;
use langchain_core::{Document, Error, VectorStore};
use serde_json::{Value, json};
use wiremock::matchers::{header, method, path};
use wiremock::{Mock, MockServer, ResponseTemplate};

const TOKEN: &str = "upstash-secret-token-0123";

async fn server(query: Value) -> MockServer {
    let server = MockServer::start().await;
    for (route, reply) in [
        ("/upsert/ns", json!({"result": "Success"})),
        ("/query/ns", query),
        ("/delete/ns", json!({"result": {"deleted": 2}})),
    ] {
        Mock::given(method("POST"))
            .and(path(route))
            .and(header("authorization", format!("Bearer {TOKEN}").as_str()))
            .respond_with(ResponseTemplate::new(200).set_body_json(reply))
            .mount(&server)
            .await;
    }
    server
}

fn store(server: &MockServer) -> UpstashVectorStore {
    let mut config = HttpConfig::new(server.uri());
    config.retry = RetryPolicy::none();
    UpstashVectorStore::with_config(config, &TOKEN.into(), Arc::new(HashEmbeddings::new(4)))
        .unwrap()
        .with_namespace("ns")
        .unwrap()
}

async fn bodies(server: &MockServer, route: &str) -> Vec<Value> {
    let all = server.received_requests().await.unwrap();
    all.iter().filter(|r| r.url.path() == route).map(|r| r.body_json().unwrap()).collect()
}

fn reply(with_vectors: bool) -> Value {
    let mut hits = json!([
        {"id": "a", "score": 0.95, "metadata": {"lang": "en"}, "data": "alpha"},
        {"id": "b", "score": 0.90, "metadata": {"lang": "de"}, "data": "beta"},
        {"id": "c", "score": 0.20, "data": "gamma"}
    ]);
    if with_vectors {
        let vectors = [[1.0, 0.0, 0.0, 0.0], [1.0, 0.01, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]];
        for (hit, vector) in hits.as_array_mut().unwrap().iter_mut().zip(vectors) {
            hit["vector"] = json!(vector);
        }
    }
    json!({ "result": hits })
}

#[tokio::test]
async fn upserts_with_data_and_metadata() {
    let server = server(reply(false)).await;
    let ids = store(&server)
        .add_documents(vec![
            Document::new("alpha").with_id("a").with_metadata("lang", "en"),
            Document::new("beta"),
        ])
        .await
        .unwrap();
    assert_eq!(ids[0], "a");
    assert_eq!(ids[1].len(), 36);
    let sent = bodies(&server, "/upsert/ns").await;
    assert_eq!(sent[0][0]["id"], "a");
    assert_eq!(sent[0][0]["data"], "alpha");
    assert_eq!(sent[0][0]["metadata"], json!({"lang": "en"}));
    assert_eq!(sent[0][0]["vector"].as_array().unwrap().len(), 4);
    assert_eq!(sent[0][1]["metadata"], json!({}));
}

#[tokio::test]
async fn searches_with_escaped_filters_and_closures() {
    let server = server(reply(false)).await;
    let filter = UpstashFilter::new().eq("author", "O'Brien").is_in("lang", ["en", "de"]);
    let store = store(&server).with_filter(&filter).unwrap();
    let hits = store.similarity_search("alpha", 2, None).await.unwrap();
    assert_eq!(hits.len(), 2);
    assert_eq!(hits[0].document, Document::new("alpha").with_id("a").with_metadata("lang", "en"));
    assert!((hits[0].score - 0.95).abs() < 1e-6);

    let german = |d: &Document| d.metadata.get("lang") == Some(&json!("de"));
    let hits = store.similarity_search("alpha", 1, Some(&german)).await.unwrap();
    assert_eq!(hits[0].document.id.as_deref(), Some("b"));

    let sent = bodies(&server, "/query/ns").await;
    assert_eq!(sent[0]["topK"], 2);
    assert_eq!(sent[1]["topK"], 4, "closure filters over-fetch");
    assert_eq!(sent[0]["filter"], "author = \"O'Brien\" AND lang IN ('en', 'de')");
    assert_eq!(sent[0]["includeData"], true);
    assert_eq!(sent[0]["includeVectors"], false);

    // A value that cannot be quoted safely is refused before any request.
    let bad = UpstashFilter::new().eq("a", "x' OR b = \"y");
    assert!(matches!(store.clone().with_filter(&bad), Err(Error::InvalidInput(_))));
}

#[tokio::test]
async fn returns_vectors_for_mmr() {
    let server = server(reply(true)).await;
    let store = store(&server);
    let found = store.similarity_search_with_vectors("alpha", 3, None).await.unwrap();
    assert_eq!(found.hits[1].vector, [1.0, 0.01, 0.0, 0.0]);
    let picked = store.max_marginal_relevance_search("alpha", 2, 3, 0.1, None).await.unwrap();
    assert_eq!(picked.len(), 2);
    assert_ne!(picked[1].document.id.as_deref(), Some("b"));
    assert_eq!(bodies(&server, "/query/ns").await[0]["includeVectors"], true);

    let server = self::server(reply(false)).await;
    assert!(self::store(&server).similarity_search_with_vectors("a", 2, None).await.is_err());
}

#[tokio::test]
async fn deletes_by_id() {
    let server = server(reply(false)).await;
    store(&server).delete(&["a".into(), "b".into()]).await.unwrap();
    assert_eq!(bodies(&server, "/delete/ns").await, [json!({"ids": ["a", "b"]})]);
}

#[tokio::test]
async fn errors_hide_the_token() {
    let server = MockServer::start().await;
    let body = json!({"error": format!("Unauthorized: {TOKEN}"), "status": 401});
    Mock::given(method("POST"))
        .respond_with(ResponseTemplate::new(401).set_body_json(body))
        .mount(&server)
        .await;
    let error = store(&server).similarity_search("q", 1, None).await.unwrap_err();
    let text = format!("{error} {error:?}");
    assert!(text.contains("Unauthorized"), "{text}");
    assert!(!text.contains(TOKEN), "{text}");
}

#[test]
fn validates_namespaces_and_urls() {
    let embeddings = Arc::new(HashEmbeddings::new(2));
    let store = UpstashVectorStore::new("https://x.upstash.io", &"t".into(), embeddings.clone());
    assert!(store.unwrap().with_namespace("a/b").is_err());
    assert!(UpstashVectorStore::new("http://x.upstash.io", &"t".into(), embeddings).is_err());
}
