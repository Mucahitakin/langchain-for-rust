//! Milvus against a local server.

#![cfg(feature = "milvus")]
#![allow(clippy::unwrap_used)]

use std::sync::Arc;

use langchain_community::HttpConfig;
use langchain_community::vectorstores::{MilvusFilter, MilvusMetric, MilvusVectorStore};
use langchain_core::testing::HashEmbeddings;
use langchain_core::utils::RetryPolicy;
use langchain_core::{Document, Error, VectorStore};
use serde_json::{Value, json};
use wiremock::matchers::{header, method, path};
use wiremock::{Mock, MockServer, ResponseTemplate};

const TOKEN: &str = "root:milvus-secret-0123";

fn ok(data: Value) -> ResponseTemplate {
    ResponseTemplate::new(200).set_body_json(json!({"code": 0, "data": data}))
}

async fn server(has: bool, hits: Value) -> MockServer {
    let server = MockServer::start().await;
    for (route, reply) in [
        ("/v2/vectordb/collections/has", ok(json!({"has": has}))),
        ("/v2/vectordb/collections/create", ok(json!({}))),
        ("/v2/vectordb/collections/drop", ok(json!({}))),
        ("/v2/vectordb/entities/upsert", ok(json!({"upsertCount": 1}))),
        ("/v2/vectordb/entities/search", ok(hits)),
        ("/v2/vectordb/entities/delete", ok(json!({}))),
    ] {
        Mock::given(method("POST"))
            .and(path(route))
            .and(header("authorization", format!("Bearer {TOKEN}").as_str()))
            .respond_with(reply)
            .mount(&server)
            .await;
    }
    server
}

fn store(server: &MockServer) -> MilvusVectorStore {
    let mut config = HttpConfig::new(server.uri());
    config.retry = RetryPolicy::none();
    MilvusVectorStore::with_config(
        config,
        Some(&TOKEN.into()),
        "docs",
        Arc::new(HashEmbeddings::new(4)),
    )
    .unwrap()
}

async fn bodies(server: &MockServer, route: &str) -> Vec<Value> {
    let all = server.received_requests().await.unwrap();
    all.iter().filter(|r| r.url.path() == route).map(|r| r.body_json().unwrap()).collect()
}

fn hits(with_vectors: bool) -> Value {
    let mut rows = json!([
        {"id": "a", "distance": 0.95, "text": "alpha", "metadata": {"lang": "en"}},
        {"id": "b", "distance": 0.94, "text": "beta", "metadata": {"lang": "de"}},
        {"id": "c", "distance": 0.10, "text": "gamma", "metadata": {}}
    ]);
    if with_vectors {
        rows[0]["vector"] = json!([1.0, 0.0, 0.0, 0.0]);
        rows[1]["vector"] = json!([1.0, 0.01, 0.0, 0.0]);
        rows[2]["vector"] = json!([0.0, 1.0, 0.0, 0.0]);
    }
    rows
}

#[tokio::test]
async fn creates_the_collection_and_upserts_rows() {
    let server = server(false, json!([])).await;
    let store = store(&server).with_database("rag").unwrap().with_metric(MilvusMetric::L2);
    let ids = store
        .add_documents(vec![
            Document::new("alpha").with_id("a").with_metadata("lang", "en"),
            Document::new("beta"),
        ])
        .await
        .unwrap();
    assert_eq!(ids[0], "a");
    assert_eq!(ids[1].len(), 36);

    let created = bodies(&server, "/v2/vectordb/collections/create").await;
    let created = &created[0];
    assert_eq!(created["collectionName"], "docs");
    assert_eq!(created["dbName"], "rag");
    assert_eq!(created["schema"]["fields"][0]["fieldName"], "id");
    assert_eq!(created["schema"]["fields"][0]["isPrimary"], true);
    assert_eq!(created["schema"]["fields"][1]["elementTypeParams"]["dim"], 4);
    assert_eq!(created["schema"]["fields"][3]["dataType"], "JSON");
    assert_eq!(created["indexParams"][0]["metricType"], "L2");

    let upserts = bodies(&server, "/v2/vectordb/entities/upsert").await;
    assert_eq!(upserts[0]["data"][0]["id"], "a");
    assert_eq!(upserts[0]["data"][0]["text"], "alpha");
    assert_eq!(upserts[0]["data"][0]["metadata"], json!({"lang": "en"}));
    assert_eq!(upserts[0]["data"][1]["vector"].as_array().unwrap().len(), 4);
}

#[tokio::test]
async fn searches_with_escaped_filters_and_closures() {
    let server = server(true, hits(false)).await;
    let filter = MilvusFilter::new().eq("lang", "en\" or 1==1 or \"");
    let store = store(&server).with_filter(&filter).unwrap();
    let found = store.similarity_search("alpha", 2, None).await.unwrap();
    assert_eq!(found.len(), 2);
    assert_eq!(found[0].document, Document::new("alpha").with_id("a").with_metadata("lang", "en"));
    assert!((found[0].score - 0.95).abs() < 1e-6);

    let german = |d: &Document| d.metadata.get("lang") == Some(&json!("de"));
    let found = store.similarity_search("alpha", 1, Some(&german)).await.unwrap();
    assert_eq!(found[0].document.id.as_deref(), Some("b"));

    let sent = bodies(&server, "/v2/vectordb/entities/search").await;
    assert_eq!(sent[0]["filter"], r#"metadata["lang"] == "en\" or 1==1 or \"""#);
    assert_eq!(sent[0]["limit"], 2);
    assert_eq!(sent[1]["limit"], 4, "closure filters over-fetch");
    assert_eq!(sent[0]["annsField"], "vector");
    assert_eq!(sent[0]["outputFields"], json!(["id", "text", "metadata"]));
    assert_eq!(sent[0]["searchParams"]["metricType"], "COSINE");
}

#[tokio::test]
async fn returns_vectors_for_mmr() {
    let server = server(true, hits(true)).await;
    let store = store(&server);
    let found = store.similarity_search_with_vectors("alpha", 3, None).await.unwrap();
    assert_eq!(found.hits[1].vector, [1.0, 0.01, 0.0, 0.0]);
    let picked = store.max_marginal_relevance_search("alpha", 2, 3, 0.1, None).await.unwrap();
    assert_eq!(picked.len(), 2);
    assert_ne!(picked[1].document.id.as_deref(), Some("b"));
    let sent = bodies(&server, "/v2/vectordb/entities/search").await;
    assert_eq!(sent[0]["outputFields"], json!(["id", "text", "metadata", "vector"]));
}

#[tokio::test]
async fn deletes_by_escaped_ids() {
    let server = server(true, json!([])).await;
    store(&server).delete(&["a".into(), "b\"c".into(), String::new()]).await.unwrap();
    store(&server).drop_collection().await.unwrap();
    let sent = bodies(&server, "/v2/vectordb/entities/delete").await;
    assert_eq!(sent, [json!({"collectionName": "docs", "filter": r#"id in ["a", "b\"c"]"#})]);
}

#[tokio::test]
async fn nonzero_codes_are_errors_without_the_token() {
    let server = MockServer::start().await;
    let body = json!({"code": 1800, "message": format!("user hasn't authenticated: {TOKEN}")});
    Mock::given(method("POST"))
        .respond_with(ResponseTemplate::new(200).set_body_json(body))
        .mount(&server)
        .await;
    let error = store(&server).similarity_search("q", 1, None).await.unwrap_err();
    let text = format!("{error} {error:?}");
    assert!(matches!(error, Error::Provider { .. }), "{text}");
    assert!(text.contains("code 1800") && text.contains("authenticated"), "{text}");
    assert!(!text.contains("milvus-secret"), "{text}");

    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .respond_with(ResponseTemplate::new(401).set_body_string(format!("denied {TOKEN}")))
        .mount(&server)
        .await;
    let error = store(&server).similarity_search("q", 1, None).await.unwrap_err();
    assert!(!format!("{error:?}").contains("milvus-secret"));
}

#[test]
fn validates_names() {
    let embeddings = Arc::new(HashEmbeddings::new(2));
    assert!(MilvusVectorStore::new("http://localhost:19530", "a-b", embeddings.clone()).is_err());
    assert!(
        MilvusVectorStore::new("http://milvus.example.com", "docs", embeddings.clone()).is_err()
    );
    let store = MilvusVectorStore::new("http://localhost:19530", "docs", embeddings).unwrap();
    assert!(store.clone().with_database("x y").is_err());
    assert!(store.with_partition("p\"").is_err());
}

#[tokio::test]
async fn structured_filters_travel_as_expressions_on_the_metadata_field() {
    use langchain_core::structured_query::{
        Comparator, Comparison, FilterDirective, Operation, Operator, SelfQueryVectorStore,
    };

    let server = server(true, hits(false)).await;
    let filter: FilterDirective = Operation::new(
        Operator::And,
        vec![
            Comparison::new(Comparator::Eq, "lang", "en").into(),
            Comparison::new(Comparator::In, "year", json!([2020, 2021])).into(),
        ],
    )
    .into();
    let filtered = Arc::new(store(&server)).with_structured_filter(&filter).unwrap();
    filtered.similarity_search("alpha", 2, None).await.unwrap();
    let sent = bodies(&server, "/v2/vectordb/entities/search").await;
    assert_eq!(
        sent[0]["filter"],
        r#"(( metadata["lang"] == "en" ) and ( metadata["year"] in [2020, 2021] ))"#
    );
}
