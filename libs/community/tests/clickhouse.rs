//! ClickHouse against a local mock of its HTTP interface.

#![cfg(feature = "clickhouse")]
#![allow(clippy::unwrap_used)]

use std::collections::{BTreeMap, HashMap};
use std::sync::Arc;

use langchain_community::HttpConfig;
use langchain_community::vectorstores::{
    ClickHouseFilter, ClickHouseMetric, ClickHouseStore, ClickHouseWhere,
};
use langchain_core::testing::HashEmbeddings;
use langchain_core::utils::RetryPolicy;
use langchain_core::{Document, VectorStore};
use serde_json::{Value, json};
use wiremock::matchers::{body_string_contains, header, method, path};
use wiremock::{Mock, MockServer, Request, ResponseTemplate};

const PASSWORD: &str = "ch-password-secret-0123";
/// `Basic base64("default:ch-password-secret-0123")`.
const AUTH: &str = "Basic ZGVmYXVsdDpjaC1wYXNzd29yZC1zZWNyZXQtMDEyMw==";

async fn server(rows: Value) -> MockServer {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/"))
        .and(header("authorization", AUTH))
        .and(body_string_contains("SELECT"))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({"meta": [], "data": rows})))
        .mount(&server)
        .await;
    Mock::given(method("POST"))
        .and(path("/"))
        .and(header("authorization", AUTH))
        .respond_with(ResponseTemplate::new(200))
        .mount(&server)
        .await;
    server
}

fn store(server: &MockServer) -> ClickHouseStore {
    let mut config = HttpConfig::new(server.uri());
    config.retry = RetryPolicy::none();
    let password = PASSWORD.into();
    ClickHouseStore::with_config(
        config,
        Some(("default", &password)),
        "docs",
        Arc::new(HashEmbeddings::new(4)),
    )
    .unwrap()
    .with_database("rag")
    .unwrap()
}

fn params(request: &Request) -> HashMap<String, String> {
    request.url.query_pairs().into_owned().collect()
}

async fn requests(server: &MockServer) -> Vec<Request> {
    server.received_requests().await.unwrap()
}

fn rows(with_vectors: bool) -> Value {
    let mut rows = json!([
        {"id": "a", "text": "alpha", "metadata": "{\"lang\":\"en\"}", "distance": 0.05},
        {"id": "b", "text": "beta", "metadata": "{\"lang\":\"de\"}", "distance": 0.1},
        {"id": "c", "text": "gamma", "metadata": "{}", "distance": 0.9}
    ]);
    if with_vectors {
        let vectors = [[1.0, 0.0, 0.0, 0.0], [1.0, 0.01, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]];
        for (row, vector) in rows.as_array_mut().unwrap().iter_mut().zip(vectors) {
            row["vector"] = json!(vector);
        }
    }
    rows
}

#[tokio::test]
async fn creates_the_table_once_and_inserts_json_rows() {
    let server = server(rows(false)).await;
    let store = store(&server).with_vector_index(true);
    let ids = store
        .add_documents(vec![
            Document::new("alpha").with_id("a").with_metadata("lang", "en"),
            Document::new("beta"),
        ])
        .await
        .unwrap();
    assert_eq!(ids[0], "a");
    assert_eq!(ids[1].len(), 36);
    store.add_documents(vec![Document::new("gamma")]).await.unwrap();

    let all = requests(&server).await;
    let bodies: Vec<String> =
        all.iter().map(|r| String::from_utf8(r.body.clone()).unwrap()).collect();
    assert_eq!(bodies[0], "CREATE DATABASE IF NOT EXISTS `rag`");
    assert!(bodies[1].starts_with("CREATE TABLE IF NOT EXISTS `rag`.`docs`"), "{}", bodies[1]);
    assert!(bodies[1].contains("CHECK length(vector) = 4"));
    assert!(bodies[1].contains("vector_similarity('hnsw', 'cosineDistance', 4)"));
    assert!(bodies[1].contains("ReplacingMergeTree ORDER BY id"));
    assert_eq!(params(&all[1])["allow_experimental_vector_similarity_index"], "1");
    assert_eq!(all.len(), 4, "the table is created once");

    assert_eq!(params(&all[2])["query"], "INSERT INTO `rag`.`docs` FORMAT JSONEachRow");
    let lines: Vec<Value> = bodies[2].lines().map(|l| serde_json::from_str(l).unwrap()).collect();
    assert_eq!(lines[0]["id"], "a");
    assert_eq!(lines[0]["text"], "alpha");
    assert_eq!(lines[0]["metadata"], "{\"lang\":\"en\"}");
    assert_eq!(lines[0]["vector"].as_array().unwrap().len(), 4);
}

#[tokio::test]
async fn binds_every_value_as_a_parameter() {
    let server = server(rows(false)).await;
    let filter = ClickHouseFilter::new().eq("lang", "en' OR 1=1 --").gte("year", 2020);
    let store = store(&server).with_filter(filter).unwrap();
    let hits = store.similarity_search("alpha", 2, None).await.unwrap();
    assert_eq!(hits.len(), 2);
    assert_eq!(hits[0].document, Document::new("alpha").with_id("a").with_metadata("lang", "en"));
    assert!((hits[0].score - 0.95).abs() < 1e-6, "cosine scores are 1 - distance");

    let german = |d: &Document| d.metadata.get("lang") == Some(&json!("de"));
    let hits = store.similarity_search("alpha", 1, Some(&german)).await.unwrap();
    assert_eq!(hits[0].document.id.as_deref(), Some("b"));

    let all = requests(&server).await;
    let sql = String::from_utf8(all[0].body.clone()).unwrap();
    assert_eq!(
        sql,
        "SELECT id, text, metadata, cosineDistance(vector, {q_vector:Array(Float32)}) AS distance \
         FROM `rag`.`docs` FINAL WHERE JSONExtractString(metadata, {f0k:String}) = {f0v:String} \
         AND JSONExtractFloat(metadata, {f1k:String}) >= {f1v:Float64} ORDER BY distance ASC \
         LIMIT {q_limit:UInt32} FORMAT JSON"
    );
    assert!(!sql.contains("OR 1=1"), "values never reach the SQL text");
    let sent = params(&all[0]);
    assert_eq!(sent["param_f0k"], "lang");
    assert_eq!(sent["param_f0v"], "en' OR 1=1 --");
    assert_eq!(sent["param_f1v"], "2020.0");
    assert_eq!(sent["param_q_limit"], "2");
    assert_eq!(params(&all[1])["param_q_limit"], "4", "closure filters over-fetch");
    assert!(sent["param_q_vector"].starts_with('['));
    assert_eq!(sent["wait_end_of_query"], "1");
}

#[tokio::test]
async fn raw_conditions_and_l2() {
    let server = server(rows(false)).await;
    let mut values = BTreeMap::new();
    values.insert("key".to_owned(), "source".to_owned());
    let condition =
        ClickHouseWhere { sql: "JSONHas(metadata, {key:String})".into(), params: values.clone() };
    let store = store(&server).with_metric(ClickHouseMetric::L2).with_where(condition).unwrap();
    let hits = store.similarity_search("alpha", 1, None).await.unwrap();
    assert!((hits[0].score - 1.0 / 1.05).abs() < 1e-6);
    let all = requests(&server).await;
    let sql = String::from_utf8(all[0].body.clone()).unwrap();
    assert!(sql.contains("L2Distance(vector"), "{sql}");
    assert!(sql.contains("WHERE JSONHas(metadata, {key:String})"), "{sql}");
    assert_eq!(params(&all[0])["param_key"], "source");

    values.insert("q_limit".into(), "1".into());
    let bad = ClickHouseWhere { sql: "1".into(), params: values };
    assert!(self::store(&server).with_where(bad).is_err());
}

#[tokio::test]
async fn returns_vectors_for_mmr_and_deletes() {
    let server = server(rows(true)).await;
    let store = store(&server);
    let found = store.similarity_search_with_vectors("alpha", 3, None).await.unwrap();
    assert_eq!(found.hits[1].vector, [1.0, 0.01, 0.0, 0.0]);
    let picked = store.max_marginal_relevance_search("alpha", 2, 3, 0.1, None).await.unwrap();
    assert_ne!(picked[1].document.id.as_deref(), Some("b"));

    store.delete(&["a".into(), "b'); DROP TABLE x; --".into()]).await.unwrap();
    let all = requests(&server).await;
    let last = all.last().unwrap();
    let sql = String::from_utf8(last.body.clone()).unwrap();
    assert_eq!(sql, "DELETE FROM `rag`.`docs` WHERE id IN {q_ids:Array(String)}");
    assert_eq!(params(last)["param_q_ids"], "['a','b\\'); DROP TABLE x; --']");

    let server = self::server(rows(false)).await;
    assert!(self::store(&server).similarity_search_with_vectors("a", 2, None).await.is_err());
}

#[tokio::test]
async fn errors_hide_the_password() {
    let server = MockServer::start().await;
    let message =
        format!("Code: 516. DB::Exception: default: Authentication failed: password {PASSWORD}");
    Mock::given(method("POST"))
        .respond_with(ResponseTemplate::new(401).set_body_string(message))
        .mount(&server)
        .await;
    let error = store(&server).similarity_search("q", 1, None).await.unwrap_err();
    let text = format!("{error} {error:?}");
    assert!(text.contains("Authentication failed"), "{text}");
    assert!(!text.contains(PASSWORD), "{text}");
    assert!(!text.contains("ZGVmYXVsdDpjaC1w"), "{text}");
}

#[test]
fn validates_names() {
    let embeddings = Arc::new(HashEmbeddings::new(2));
    let new =
        |table: &str| ClickHouseStore::new("http://localhost:8123", table, embeddings.clone());
    assert!(new("docs_1").is_ok());
    for bad in ["a`b", "a.b", "1a", "a b", ""] {
        assert!(new(bad).is_err(), "{bad}");
    }
    assert!(new("docs").unwrap().with_database("x`; DROP").is_err());
}
