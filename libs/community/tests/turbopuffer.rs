//! turbopuffer against a local mock of its REST API v2.

#![cfg(feature = "turbopuffer")]
#![allow(clippy::unwrap_used)]

use std::sync::Arc;

use langchain_community::HttpConfig;
use langchain_community::vectorstores::{
    TurbopufferDistance, TurbopufferFilter, TurbopufferVectorStore,
};
use langchain_core::testing::HashEmbeddings;
use langchain_core::utils::RetryPolicy;
use langchain_core::{Document, VectorStore};
use serde_json::{Value, json};
use wiremock::matchers::{header, method, path};
use wiremock::{Mock, MockServer, ResponseTemplate};

const KEY: &str = "tpuf_secret_key_0123";
const NS: &str = "/v2/namespaces/docs";

async fn server(query: Value) -> MockServer {
    let server = MockServer::start().await;
    for (verb, route, reply) in [
        ("POST", NS.to_owned(), json!({"status": "OK", "rows_affected": 2})),
        ("POST", format!("{NS}/query"), query),
        ("DELETE", NS.to_owned(), json!({"status": "OK"})),
    ] {
        Mock::given(method(verb))
            .and(path(route))
            .and(header("authorization", format!("Bearer {KEY}").as_str()))
            .respond_with(ResponseTemplate::new(200).set_body_json(reply))
            .mount(&server)
            .await;
    }
    server
}

fn store(server: &MockServer) -> TurbopufferVectorStore {
    let mut config = HttpConfig::new(server.uri());
    config.retry = RetryPolicy::none();
    TurbopufferVectorStore::with_config(
        config,
        &KEY.into(),
        "docs",
        Arc::new(HashEmbeddings::new(4)),
    )
    .unwrap()
}

async fn bodies(server: &MockServer, verb: &str, route: &str) -> Vec<Value> {
    let all = server.received_requests().await.unwrap();
    all.iter()
        .filter(|r| r.url.path() == route && r.method.as_str() == verb)
        .map(|r| r.body_json().unwrap())
        .collect()
}

fn reply(with_vectors: bool) -> Value {
    let mut rows = json!([
        {"id": "a", "$dist": 0.05, "text": "alpha", "metadata": "{\"lang\":\"en\"}"},
        {"id": "b", "$dist": 0.10, "text": "beta", "metadata": "{\"lang\":\"de\"}"},
        {"id": 7, "$dist": 0.80}
    ]);
    if with_vectors {
        let vectors = [[1.0, 0.0, 0.0, 0.0], [1.0, 0.01, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]];
        for (row, vector) in rows.as_array_mut().unwrap().iter_mut().zip(vectors) {
            row["vector"] = json!(vector);
        }
    }
    json!({ "rows": rows })
}

#[tokio::test]
async fn upserts_rows_with_attributes() {
    let server = server(reply(false)).await;
    let store = store(&server).with_distance(TurbopufferDistance::EuclideanSquared);
    let ids = store
        .add_documents(vec![
            Document::new("alpha")
                .with_id("a")
                .with_metadata("lang", "en")
                .with_metadata("nested", json!({"x": 1}))
                .with_metadata("id", "spoof"),
            Document::new("beta"),
        ])
        .await
        .unwrap();
    assert_eq!(ids[0], "a");
    assert_eq!(ids[1].len(), 36);
    let sent = bodies(&server, "POST", NS).await;
    assert_eq!(sent[0]["distance_metric"], "euclidean_squared");
    let row = &sent[0]["upsert_rows"][0];
    assert_eq!(row["id"], "a", "metadata cannot overwrite the id");
    assert_eq!(row["lang"], "en");
    assert!(row.get("nested").is_none());
    assert_eq!(row["text"], "alpha");
    let metadata: Value = serde_json::from_str(row["metadata"].as_str().unwrap()).unwrap();
    assert_eq!(metadata["nested"], json!({"x": 1}));
    assert_eq!(row["vector"].as_array().unwrap().len(), 4);

    let long = Document::new("x").with_id("x".repeat(65));
    assert!(store.add_documents(vec![long]).await.is_err());
}

#[tokio::test]
async fn queries_with_filters_and_closures() {
    let server = server(reply(false)).await;
    let filter = TurbopufferFilter::new().eq("lang", "en\"]]").gte("year", 2020);
    let store = store(&server).with_filter(filter);
    let hits = store.similarity_search("alpha", 2, None).await.unwrap();
    assert_eq!(hits.len(), 2);
    assert_eq!(hits[0].document, Document::new("alpha").with_id("a").with_metadata("lang", "en"));
    assert!((hits[0].score - 0.95).abs() < 1e-6, "cosine scores are 1 - distance");

    let numeric = |d: &Document| d.id.as_deref() == Some("7");
    let hits = store.similarity_search("alpha", 1, Some(&numeric)).await.unwrap();
    assert_eq!(hits[0].document.page_content, "");

    let sent = bodies(&server, "POST", &format!("{NS}/query")).await;
    assert_eq!(sent[0]["top_k"], 2);
    assert_eq!(sent[1]["top_k"], 4, "closure filters over-fetch");
    assert_eq!(sent[0]["rank_by"][1], "ANN");
    assert_eq!(
        sent[0]["filters"],
        json!(["And", [["lang", "Eq", "en\"]]"], ["year", "Gte", 2020]]]),
        "values travel as JSON"
    );
    assert_eq!(sent[0]["include_attributes"], json!(["text", "metadata"]));
}

#[tokio::test]
async fn returns_vectors_for_mmr_and_deletes() {
    let server = server(reply(true)).await;
    let store = store(&server);
    let found = store.similarity_search_with_vectors("alpha", 3, None).await.unwrap();
    assert_eq!(found.hits[1].vector, [1.0, 0.01, 0.0, 0.0]);
    let picked = store.max_marginal_relevance_search("alpha", 2, 3, 0.1, None).await.unwrap();
    assert_eq!(picked.len(), 2);
    assert_ne!(picked[1].document.id.as_deref(), Some("b"));
    let sent = bodies(&server, "POST", &format!("{NS}/query")).await;
    assert_eq!(sent[0]["include_attributes"][2], "vector");

    store.delete(&["a".into(), "b".into()]).await.unwrap();
    assert_eq!(bodies(&server, "POST", NS).await, [json!({"deletes": ["a", "b"]})]);
    store.delete_namespace().await.unwrap();

    let server = self::server(reply(false)).await;
    assert!(self::store(&server).similarity_search_with_vectors("a", 2, None).await.is_err());
}

#[tokio::test]
async fn errors_hide_the_key() {
    let server = MockServer::start().await;
    let body = json!({"status": "error", "error": format!("bad key {KEY}")});
    Mock::given(method("POST"))
        .respond_with(ResponseTemplate::new(401).set_body_json(body))
        .mount(&server)
        .await;
    let error = store(&server).similarity_search("q", 1, None).await.unwrap_err();
    let text = format!("{error} {error:?}");
    assert!(text.contains("bad key"), "{text}");
    assert!(!text.contains(KEY), "{text}");
}

#[test]
fn validates_namespaces() {
    let embeddings = Arc::new(HashEmbeddings::new(2));
    let new = |ns: &str| {
        TurbopufferVectorStore::new(
            "https://gcp-us-central1.turbopuffer.com",
            &"k".into(),
            ns,
            embeddings.clone(),
        )
    };
    assert!(new("docs-1.v_2").is_ok());
    assert!(new("a/b").is_err());
    assert!(new("..").is_err());
}
