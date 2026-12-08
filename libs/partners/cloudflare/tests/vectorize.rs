//! Vectorize and D1 requests against a local server.

#![allow(clippy::unwrap_used)]

use std::sync::Arc;
use std::time::Duration;

use langchain_cloudflare::{
    AddOptions, CloudflareVectorize, D1Database, DeleteOptions, HttpConfig, IndexConfig,
    ReturnMetadata, SearchOptions, VectorizeCredentials,
};
use langchain_core::testing::HashEmbeddings;
use langchain_core::utils::RetryPolicy;
use langchain_core::{Document, Error, SecretString, VectorStore};
use serde_json::{Value, json};
use wiremock::matchers::{header, method, path};
use wiremock::{Mock, MockServer, Request, ResponseTemplate};

const ACCOUNT: &str = "acc123";
const VECTORIZE_TOKEN: &str = "vec-token-123";
const D1_TOKEN: &str = "d1-token-456";
const INDEX: &str = "my-index";

fn config(server: &MockServer) -> HttpConfig {
    let mut config = HttpConfig::new(server.uri());
    config.retry = RetryPolicy::none();
    config
}

fn credentials() -> VectorizeCredentials {
    VectorizeCredentials {
        api_token: Some(SecretString::new("global")),
        vectorize_api_token: Some(SecretString::new(VECTORIZE_TOKEN)),
        d1_api_token: Some(SecretString::new(D1_TOKEN)),
    }
}

fn store(server: &MockServer, d1: bool) -> CloudflareVectorize {
    CloudflareVectorize::with_config(
        Arc::new(HashEmbeddings::new(4)),
        ACCOUNT,
        credentials(),
        d1.then_some("db1"),
        config(server),
    )
    .unwrap()
    .with_index_name(INDEX)
    .unwrap()
    .with_wait_interval(Duration::from_millis(5))
}

fn index_path(endpoint: &str) -> String {
    format!("/accounts/{ACCOUNT}/vectorize/v2/indexes/{INDEX}/{endpoint}")
}

const D1_PATH: &str = "/accounts/acc123/d1/database/db1/query";

async fn mount_vectorize(server: &MockServer, endpoint: &str, http_method: &str, result: Value) {
    Mock::given(method(http_method))
        .and(path(index_path(endpoint)))
        .and(header("authorization", format!("Bearer {VECTORIZE_TOKEN}").as_str()))
        .respond_with(
            ResponseTemplate::new(200)
                .set_body_json(json!({"success": true, "errors": [], "result": result})),
        )
        .mount(server)
        .await;
}

/// D1 answers every statement with these rows.
async fn mount_d1(server: &MockServer, rows: Value) {
    Mock::given(method("POST"))
        .and(path(D1_PATH))
        .and(header("authorization", format!("Bearer {D1_TOKEN}").as_str()))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({
            "success": true, "errors": [], "messages": [],
            "result": [{"results": rows, "success": true, "meta": {}}]
        })))
        .mount(server)
        .await;
}

async fn requests(server: &MockServer, route: &str) -> Vec<Request> {
    let all = server.received_requests().await.unwrap();
    all.into_iter().filter(|r| r.url.path() == route).collect()
}

#[tokio::test]
async fn inserts_ndjson_and_writes_texts_to_d1() {
    let server = MockServer::start().await;
    mount_vectorize(&server, "insert", "POST", json!({"mutationId": "m1"})).await;
    mount_vectorize(
        &server,
        "info",
        "GET",
        json!({"dimensions": 4, "processedUpToMutation": "m1"}),
    )
    .await;
    mount_d1(&server, json!([])).await;
    let store = store(&server, true);
    let metadatas = vec![
        serde_json::from_value(json!({"lang": "en", "_values": [1]})).unwrap(),
        serde_json::Map::new(),
    ];
    let options = AddOptions {
        ids: Some(vec!["a".into(), "b".into()]),
        namespaces: Some(vec!["ns".into()]),
        wait: true,
        ..AddOptions::default()
    };
    let ids =
        store.add_texts(&["one".into(), "two".into()], Some(&metadatas), &options).await.unwrap();
    assert_eq!(ids, vec!["a", "b"]);

    let insert = &requests(&server, &index_path("insert")).await[0];
    assert_eq!(insert.headers.get("content-type").unwrap(), "application/x-ndjson");
    let lines: Vec<Value> = String::from_utf8(insert.body.clone())
        .unwrap()
        .lines()
        .map(|l| serde_json::from_str(l).unwrap())
        .collect();
    assert_eq!(lines.len(), 2);
    assert_eq!(lines[0]["id"], "a");
    assert_eq!(lines[0]["namespace"], "ns");
    assert_eq!(lines[0]["metadata"], json!({"lang": "en"}));
    assert_eq!(lines[0]["values"].as_array().unwrap().len(), 4);
    assert_eq!(lines[1]["namespace"], Value::Null);

    let d1: Vec<Value> =
        requests(&server, D1_PATH).await.iter().map(|r| r.body_json().unwrap()).collect();
    assert_eq!(d1.len(), 2);
    assert_eq!(
        d1[0]["sql"],
        "CREATE TABLE IF NOT EXISTS \"my-index\" (id TEXT NOT NULL, text TEXT, namespace TEXT, \
         metadata TEXT, PRIMARY KEY (id))"
    );
    assert_eq!(
        d1[1]["sql"],
        "INSERT INTO \"my-index\" (id, text, namespace, metadata) VALUES (?, ?, ?, ?), (?, ?, ?, ?)"
    );
    assert_eq!(
        d1[1]["params"],
        json!(["a", "one", "ns", "{\"lang\": \"en\"}", "b", "two", "", "{}"])
    );
    assert_eq!(requests(&server, &index_path("info")).await.len(), 1);
}

#[tokio::test]
async fn upserts_with_on_conflict() {
    let server = MockServer::start().await;
    mount_vectorize(&server, "upsert", "POST", json!({"mutationId": "m"})).await;
    mount_d1(&server, json!([])).await;
    let options = AddOptions { upsert: true, ..AddOptions::default() };
    let ids = store(&server, true).add_texts(&["x".into()], None, &options).await.unwrap();
    assert_eq!(ids[0].len(), 36);
    let d1 = requests(&server, D1_PATH).await;
    let sql = d1[1].body_json::<Value>().unwrap()["sql"].as_str().unwrap().to_owned();
    assert!(sql.ends_with(
        "ON CONFLICT (id) DO UPDATE SET text = excluded.text, namespace = excluded.namespace, \
         metadata = excluded.metadata"
    ));
}

#[tokio::test]
async fn searches_and_joins_texts_from_d1() {
    let server = MockServer::start().await;
    mount_vectorize(
        &server,
        "query",
        "POST",
        json!({"count": 2, "matches": [
            {"id": "a", "score": 0.9, "metadata": {"lang": "en"}, "namespace": "ns"},
            {"id": "b", "score": 0.5, "metadata": {"lang": "fr"}}
        ]}),
    )
    .await;
    mount_d1(&server, json!([{"id": "a", "text": "one", "namespace": "ns", "metadata": "{}"}]))
        .await;
    let store = store(&server, true);
    let options = SearchOptions {
        filter: Some(json!({"lang": {"$eq": "en"}})),
        namespace: Some("ns".into()),
        ..SearchOptions::default()
    };
    let hits = store.similarity_search_with_options("q", 50, &options).await.unwrap();
    assert_eq!(hits.len(), 2);
    assert_eq!(hits[0].document.page_content, "one");
    assert_eq!(hits[0].document.id.as_deref(), Some("a"));
    assert_eq!(hits[0].document.metadata["_namespace"], "ns");
    assert_eq!(hits[1].document.page_content, "");
    assert!((hits[0].score - 0.9).abs() < 1e-6);
    let query: Value = requests(&server, &index_path("query")).await[0].body_json().unwrap();
    assert_eq!(query["topK"], 20);
    assert_eq!(query["returnMetadata"], "all");
    assert_eq!(query["filter"], json!({"lang": {"$eq": "en"}}));
    assert_eq!(query["namespace"], "ns");
    assert!(query.get("returnValues").is_none());
    let d1: Value = requests(&server, D1_PATH).await[0].body_json().unwrap();
    assert_eq!(
        d1["sql"],
        "SELECT id, text, namespace, metadata FROM \"my-index\" WHERE id IN (?, ?)"
    );
    assert_eq!(d1["params"], json!(["a", "b"]));

    // The trait search: k is honored, a closure filters the matches.
    let keep_en = |d: &Document| d.metadata["lang"] == "en";
    let hits = store.similarity_search("q", 3, Some(&keep_en)).await.unwrap();
    assert_eq!(hits.len(), 1);
    let query: Value = requests(&server, &index_path("query")).await[1].body_json().unwrap();
    assert_eq!(query["topK"], 3);
}

#[tokio::test]
async fn search_without_metadata_allows_100_and_mmr_reads_values() {
    let server = MockServer::start().await;
    mount_vectorize(
        &server,
        "query",
        "POST",
        json!({"matches": [{"id": "a", "score": 1.0, "values": [1.0, 0.0, 0.0, 0.0]}]}),
    )
    .await;
    let store = store(&server, false);
    let options =
        SearchOptions { return_metadata: ReturnMetadata::None, ..SearchOptions::default() };
    store.similarity_search_with_options("q", 500, &options).await.unwrap();
    let query: Value = requests(&server, &index_path("query")).await[0].body_json().unwrap();
    assert_eq!(
        (query["topK"].clone(), query["returnMetadata"].clone()),
        (json!(100), json!("none"))
    );

    let picked = store.max_marginal_relevance_search("q", 1, 5, 0.5, None).await.unwrap();
    assert_eq!(picked.len(), 1);
    let query: Value = requests(&server, &index_path("query")).await[1].body_json().unwrap();
    assert_eq!(query["returnValues"], true);
}

#[tokio::test]
async fn deletes_and_gets_by_ids() {
    let server = MockServer::start().await;
    mount_vectorize(&server, "delete_by_ids", "POST", json!({"mutationId": "m"})).await;
    mount_vectorize(
        &server,
        "get_by_ids",
        "POST",
        json!([{"id": "a", "metadata": {"k": 1}, "values": [0.1]}]),
    )
    .await;
    mount_d1(&server, json!([{"id": "a", "text": "one"}])).await;
    let store = store(&server, true);
    store.delete(&["a".into(), "b".into()]).await.unwrap();
    let body: Value = requests(&server, &index_path("delete_by_ids")).await[0].body_json().unwrap();
    assert_eq!(body, json!({"ids": ["a", "b"]}));
    let documents = store.get_by_ids(&["a".into()]).await.unwrap();
    assert_eq!(documents[0].page_content, "one");
    assert_eq!(documents[0].metadata["k"], 1);
    assert_eq!(documents[0].metadata["_values"], json!([0.1]));
    let d1: Vec<Value> =
        requests(&server, D1_PATH).await.iter().map(|r| r.body_json().unwrap()).collect();
    assert_eq!(d1[0]["sql"], "DELETE FROM \"my-index\" WHERE id IN (?, ?)");

    // Without D1 the rows are left alone.
    let server = MockServer::start().await;
    mount_vectorize(&server, "delete_by_ids", "POST", json!({})).await;
    store_without_index(&server)
        .delete_with(
            &["a".into()],
            &DeleteOptions { index_name: Some(INDEX.into()), ..DeleteOptions::default() },
        )
        .await
        .unwrap();
    assert!(requests(&server, D1_PATH).await.is_empty());
}

fn store_without_index(server: &MockServer) -> CloudflareVectorize {
    CloudflareVectorize::with_config(
        Arc::new(HashEmbeddings::new(4)),
        ACCOUNT,
        VectorizeCredentials::global(SecretString::new(VECTORIZE_TOKEN)),
        None,
        config(server),
    )
    .unwrap()
}

#[tokio::test]
async fn manages_indexes_and_metadata_indexes() {
    let server = MockServer::start().await;
    let indexes = format!("/accounts/{ACCOUNT}/vectorize/v2/indexes");
    Mock::given(method("GET"))
        .and(path(format!("{indexes}/{INDEX}")))
        .respond_with(ResponseTemplate::new(404).set_body_json(
            json!({"success": false, "errors": [{"code": 3000, "message": "not found"}]}),
        ))
        .up_to_n_times(1)
        .mount(&server)
        .await;
    Mock::given(method("POST"))
        .and(path(indexes.as_str()))
        .respond_with(
            ResponseTemplate::new(200)
                .set_body_json(json!({"success": true, "result": {"name": INDEX}})),
        )
        .mount(&server)
        .await;
    Mock::given(method("GET"))
        .and(path(indexes.as_str()))
        .respond_with(
            ResponseTemplate::new(200)
                .set_body_json(json!({"success": true, "result": [{"name": INDEX}]})),
        )
        .mount(&server)
        .await;
    Mock::given(method("DELETE"))
        .and(path(format!("{indexes}/{INDEX}")))
        .respond_with(
            ResponseTemplate::new(200).set_body_json(json!({"success": true, "result": null})),
        )
        .mount(&server)
        .await;
    mount_vectorize(&server, "metadata_index/create", "POST", json!({"mutationId": "m2"})).await;
    mount_vectorize(
        &server,
        "metadata_index/list",
        "GET",
        json!({"metadataIndexes": [{"propertyName": "lang", "indexType": "string"}]}),
    )
    .await;
    mount_vectorize(&server, "metadata_index/delete", "POST", json!({"mutationId": "m3"})).await;
    mount_vectorize(
        &server,
        "info",
        "GET",
        json!({"dimensions": 8, "processedUpToMutation": "m2"}),
    )
    .await;
    mount_d1(&server, json!([])).await;
    let store = store(&server, true);

    let config = IndexConfig {
        dimensions: 8,
        description: Some("docs".into()),
        wait: true,
        ..IndexConfig::default()
    };
    store.create_index(None, &config).await.unwrap();
    let create: Value = requests(&server, &indexes)
        .await
        .iter()
        .find(|r| r.method.as_str() == "POST")
        .unwrap()
        .body_json()
        .unwrap();
    assert_eq!(
        create,
        json!({"name": INDEX, "description": "docs", "config": {"dimensions": 8, "metric": "cosine"}})
    );
    // The index exists now (the 404 was answered once).
    Mock::given(method("GET"))
        .and(path(format!("{indexes}/{INDEX}")))
        .respond_with(
            ResponseTemplate::new(200)
                .set_body_json(json!({"success": true, "result": {"name": INDEX}})),
        )
        .mount(&server)
        .await;
    assert!(matches!(store.create_index(None, &config).await, Err(Error::InvalidInput(_))));

    assert_eq!(store.list_indexes().await.unwrap().len(), 1);
    store.create_metadata_index("lang", "string", None, true).await.unwrap();
    let body: Value =
        requests(&server, &index_path("metadata_index/create")).await[0].body_json().unwrap();
    assert_eq!(body, json!({"propertyName": "lang", "indexType": "string"}));
    assert_eq!(store.list_metadata_indexes(None).await.unwrap().len(), 1);
    store.delete_metadata_index("lang", None).await.unwrap();
    let body: Value =
        requests(&server, &index_path("metadata_index/delete")).await[0].body_json().unwrap();
    assert_eq!(body, json!({"propertyName": "lang"}));
    store.delete_index(None, true).await.unwrap();
    let d1: Vec<Value> =
        requests(&server, D1_PATH).await.iter().map(|r| r.body_json().unwrap()).collect();
    assert_eq!(d1.last().unwrap()["sql"], "DROP TABLE IF EXISTS \"my-index\"");
}

#[tokio::test]
async fn waiting_times_out() {
    let server = MockServer::start().await;
    mount_vectorize(&server, "delete_by_ids", "POST", json!({"mutationId": "m9"})).await;
    mount_vectorize(
        &server,
        "info",
        "GET",
        json!({"dimensions": 4, "processedUpToMutation": "m1"}),
    )
    .await;
    let store = store(&server, false).with_max_wait(Duration::from_millis(30));
    let options = DeleteOptions { wait: true, ..DeleteOptions::default() };
    assert!(matches!(store.delete_with(&["a".into()], &options).await, Err(Error::Timeout(_))));
}

#[tokio::test]
async fn metadata_query_builds_json_each_clauses() {
    let server = MockServer::start().await;
    mount_d1(
        &server,
        json!([{"id": "a", "text": "t", "namespace": "", "metadata": "{\"lang\": \"en\"}"}]),
    )
    .await;
    let store = store(&server, true);
    let rows = store
        .d1_metadata_query(
            INDEX,
            &[("lang".into(), vec!["en".into(), "fr".into()]), ("kind".into(), vec!["doc".into()])],
            "OR",
        )
        .await
        .unwrap();
    assert_eq!(rows.len(), 1);
    let body: Value = requests(&server, D1_PATH).await[0].body_json().unwrap();
    assert_eq!(
        body["sql"],
        "SELECT * FROM \"my-index\" WHERE EXISTS (SELECT 1 FROM json_each(\"my-index\".metadata, ?) \
         WHERE json_each.value IN (?,?)) OR EXISTS (SELECT 1 FROM json_each(\"my-index\".metadata, ?) \
         WHERE json_each.value IN (?))"
    );
    assert_eq!(body["params"], json!(["$.lang", "en", "fr", "$.kind", "doc"]));
    assert!(
        store.d1_metadata_query(INDEX, &[("a;b".into(), vec!["x".into()])], "AND").await.is_err()
    );
    assert!(store.d1_metadata_query(INDEX, &[], "XOR").await.is_err());
    assert!(store.d1_create_table("bad name").await.is_err());
}

#[tokio::test]
async fn d1_reports_failed_statements_and_hides_tokens() {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .respond_with(ResponseTemplate::new(400).set_body_json(json!({
            "success": false, "errors": [{"code": 7500, "message": format!("no such table {D1_TOKEN}")}]
        })))
        .mount(&server)
        .await;
    let d1 = D1Database::with_config(ACCOUNT, "db1", &SecretString::new(D1_TOKEN), config(&server))
        .unwrap();
    match d1.query("SELECT 1", &[]).await.unwrap_err() {
        Error::Provider { status, message, .. } => {
            assert_eq!(status, Some(400));
            assert!(!message.contains(D1_TOKEN), "{message}");
        }
        other => unreachable!("unexpected {other:?}"),
    }
}

#[test]
fn checks_tokens_and_names() {
    let embeddings = Arc::new(HashEmbeddings::new(4));
    let none = VectorizeCredentials::default();
    assert!(CloudflareVectorize::new(embeddings.clone(), ACCOUNT, none, None).is_err());
    let vectorize_only = VectorizeCredentials {
        vectorize_api_token: Some(SecretString::new("v")),
        ..VectorizeCredentials::default()
    };
    assert!(
        CloudflareVectorize::new(embeddings.clone(), ACCOUNT, vectorize_only.clone(), None).is_ok()
    );
    assert!(
        CloudflareVectorize::new(embeddings.clone(), ACCOUNT, vectorize_only, Some("db")).is_err()
    );
    let store = CloudflareVectorize::new(embeddings.clone(), ACCOUNT, credentials(), None).unwrap();
    assert!(store.clone().with_index_name("../x").is_err());
    assert!(!format!("{:?}", credentials()).contains(VECTORIZE_TOKEN));
    assert!(CloudflareVectorize::new(embeddings, "", credentials(), None).is_err());
}

#[tokio::test]
async fn rejects_too_many_texts_and_missing_index() {
    let server = MockServer::start().await;
    let store = store_without_index(&server);
    assert!(matches!(
        store.add_documents(vec![Document::new("x")]).await,
        Err(Error::InvalidInput(_))
    ));
    let texts: Vec<String> = (0..5001).map(|i| i.to_string()).collect();
    let store = store.with_index_name(INDEX).unwrap();
    assert!(matches!(
        store.add_texts(&texts, None, &AddOptions::default()).await,
        Err(Error::InvalidInput(_))
    ));
    assert!(server.received_requests().await.unwrap().is_empty());
}
