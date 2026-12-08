//! Astra DB against a local mock of the Data API.

#![cfg(feature = "astradb")]
#![allow(clippy::unwrap_used)]

use std::sync::Arc;

use langchain_community::HttpConfig;
use langchain_community::vectorstores::{AstraDBFilter, AstraDBMetric, AstraDBVectorStore};
use langchain_core::testing::HashEmbeddings;
use langchain_core::utils::RetryPolicy;
use langchain_core::{Document, Error, VectorStore};
use serde_json::{Value, json};
use wiremock::matchers::{body_partial_json, header, method, path};
use wiremock::{Mock, MockServer, ResponseTemplate};

const TOKEN: &str = "AstraCS:secret-token-0123";
const KEYSPACE: &str = "/api/json/v1/ks";
const COLLECTION: &str = "/api/json/v1/ks/docs";

async fn mount(server: &MockServer, route: &str, command: Value, reply: Value) {
    Mock::given(method("POST"))
        .and(path(route))
        .and(header("token", TOKEN))
        .and(body_partial_json(command))
        .respond_with(ResponseTemplate::new(200).set_body_json(reply))
        .mount(server)
        .await;
}

async fn server(found: Value) -> MockServer {
    let server = MockServer::start().await;
    mount(&server, KEYSPACE, json!({"createCollection": {}}), json!({"status": {"ok": 1}})).await;
    mount(&server, KEYSPACE, json!({"deleteCollection": {}}), json!({"status": {"ok": 1}})).await;
    // "a" exists already: insertMany reports it and inserts only the other.
    let partial = json!({
        "status": {"insertedIds": []},
        "errors": [{"errorCode": "DOCUMENT_ALREADY_EXISTS", "message": "exists"}]
    });
    mount(&server, COLLECTION, json!({"insertMany": {}}), partial).await;
    mount(
        &server,
        COLLECTION,
        json!({"findOneAndReplace": {}}),
        json!({"status": {"matchedCount": 1}}),
    )
    .await;
    mount(&server, COLLECTION, json!({"find": {}}), json!({"data": {"documents": found}})).await;
    mount(&server, COLLECTION, json!({"deleteMany": {}}), json!({"status": {"deletedCount": 2}}))
        .await;
    server
}

fn store(server: &MockServer) -> AstraDBVectorStore {
    let mut config = HttpConfig::new(server.uri());
    config.retry = RetryPolicy::none();
    AstraDBVectorStore::with_config(config, &TOKEN.into(), "docs", Arc::new(HashEmbeddings::new(4)))
        .unwrap()
        .with_keyspace("ks")
        .unwrap()
}

async fn commands(server: &MockServer, name: &str) -> Vec<Value> {
    let all = server.received_requests().await.unwrap();
    all.iter()
        .map(|r| r.body_json::<Value>().unwrap())
        .filter_map(|body| body.get(name).cloned())
        .collect()
}

fn found(with_vectors: bool) -> Value {
    let mut documents = json!([
        {"_id": "a", "content": "alpha", "metadata": {"lang": "en"}, "$similarity": 0.97},
        {"_id": "b", "content": "beta", "metadata": {"lang": "de"}, "$similarity": 0.95},
        {"_id": "c", "$similarity": 0.5}
    ]);
    if with_vectors {
        let vectors = [[1.0, 0.0, 0.0, 0.0], [1.0, 0.01, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]];
        for (document, vector) in documents.as_array_mut().unwrap().iter_mut().zip(vectors) {
            document["$vector"] = json!(vector);
        }
    }
    documents
}

#[tokio::test]
async fn creates_the_collection_and_upserts() {
    let server = server(found(false)).await;
    let store = store(&server).with_metric(AstraDBMetric::DotProduct);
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

    let created = commands(&server, "createCollection").await;
    assert_eq!(created.len(), 1, "the collection is created once");
    assert_eq!(
        created[0],
        json!({"name": "docs", "options": {"vector": {"dimension": 4, "metric": "dot_product"}}})
    );
    let inserts = commands(&server, "insertMany").await;
    assert_eq!(inserts[0]["options"], json!({"ordered": false}));
    let first = &inserts[0]["documents"][0];
    assert_eq!(first["_id"], "a");
    assert_eq!(first["content"], "alpha");
    assert_eq!(first["metadata"], json!({"lang": "en"}));
    assert_eq!(first["$vector"].as_array().unwrap().len(), 4);
    let replaced = commands(&server, "findOneAndReplace").await;
    assert_eq!(replaced.len(), 3, "documents not inserted are replaced");
    assert_eq!(replaced[0]["filter"], json!({"_id": "a"}));
    assert_eq!(replaced[0]["options"], json!({"upsert": true}));
    assert_eq!(replaced[0]["replacement"]["content"], "alpha");
}

#[tokio::test]
async fn finds_with_filters_and_closures() {
    let server = server(found(false)).await;
    let store = store(&server).with_filter(AstraDBFilter::new().is_in("lang", ["en", "de"]));
    let hits = store.similarity_search("alpha", 2, None).await.unwrap();
    assert_eq!(hits.len(), 2);
    assert_eq!(hits[0].document, Document::new("alpha").with_id("a").with_metadata("lang", "en"));
    assert!((hits[0].score - 0.97).abs() < 1e-6);

    let german = |d: &Document| d.metadata.get("lang") == Some(&json!("de"));
    let hits = store.similarity_search("alpha", 1, Some(&german)).await.unwrap();
    assert_eq!(hits[0].document.id.as_deref(), Some("b"));

    let finds = commands(&server, "find").await;
    assert_eq!(finds[0]["options"], json!({"limit": 2, "includeSimilarity": true}));
    assert_eq!(finds[1]["options"]["limit"], 4, "closure filters over-fetch");
    assert_eq!(finds[0]["filter"], json!({"metadata.lang": {"$in": ["en", "de"]}}));
    assert_eq!(finds[0]["projection"]["$vector"], 0);
    assert_eq!(finds[0]["sort"]["$vector"].as_array().unwrap().len(), 4);
}

#[tokio::test]
async fn returns_vectors_for_mmr_and_deletes() {
    let server = server(found(true)).await;
    let store = store(&server);
    let result = store.similarity_search_with_vectors("alpha", 3, None).await.unwrap();
    assert_eq!(result.hits[1].vector, [1.0, 0.01, 0.0, 0.0]);
    let picked = store.max_marginal_relevance_search("alpha", 2, 3, 0.1, None).await.unwrap();
    assert_ne!(picked[1].document.id.as_deref(), Some("b"));
    assert_eq!(commands(&server, "find").await[0]["projection"]["$vector"], 1);

    store.delete(&["a".into(), "b".into()]).await.unwrap();
    assert_eq!(
        commands(&server, "deleteMany").await,
        [json!({"filter": {"_id": {"$in": ["a", "b"]}}})]
    );
    store.delete_collection().await.unwrap();

    let server = self::server(found(false)).await;
    assert!(self::store(&server).similarity_search_with_vectors("a", 2, None).await.is_err());
}

#[tokio::test]
async fn errors_in_replies_and_statuses_hide_the_token() {
    // The Data API reports most errors in a 200 reply.
    let server = MockServer::start().await;
    let reply =
        json!({"errors": [{"errorCode": "UNAUTHENTICATED", "message": format!("bad {TOKEN}")}]});
    Mock::given(method("POST"))
        .respond_with(ResponseTemplate::new(200).set_body_json(reply))
        .mount(&server)
        .await;
    let error = store(&server).similarity_search("q", 1, None).await.unwrap_err();
    assert!(matches!(error, Error::Provider { .. }));
    let text = format!("{error} {error:?}");
    assert!(text.contains("UNAUTHENTICATED: bad"), "{text}");
    assert!(!text.contains(TOKEN), "{text}");

    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .respond_with(ResponseTemplate::new(401).set_body_string(format!("denied {TOKEN}")))
        .mount(&server)
        .await;
    let error = store(&server).similarity_search("q", 1, None).await.unwrap_err();
    assert!(!format!("{error} {error:?}").contains(TOKEN));
}

#[test]
fn validates_names() {
    let embeddings = Arc::new(HashEmbeddings::new(2));
    let new = |name: &str| {
        AstraDBVectorStore::new(
            "https://db.apps.astra.datastax.com",
            &"t".into(),
            name,
            embeddings.clone(),
        )
    };
    assert!(new("docs_1").is_ok());
    assert!(new("a/b").is_err());
    assert!(new("1docs").is_err());
    assert!(new("docs").unwrap().with_keyspace("ks-1").is_err());
}

#[tokio::test]
async fn structured_filters_travel_under_metadata() {
    use langchain_core::structured_query::{
        Comparator, Comparison, FilterDirective, Operation, Operator, SelfQueryVectorStore,
    };

    let server = server(found(false)).await;
    let filter: FilterDirective = Operation::new(
        Operator::And,
        vec![
            Comparison::new(Comparator::In, "lang", "en").into(),
            Comparison::new(Comparator::Gte, "year", 2020).into(),
        ],
    )
    .into();
    let filtered = Arc::new(store(&server)).with_structured_filter(&filter).unwrap();
    filtered.similarity_search("alpha", 2, None).await.unwrap();
    let finds = commands(&server, "find").await;
    assert_eq!(
        finds[0]["filter"],
        json!({"$and": [{"metadata.lang": {"$in": ["en"]}}, {"metadata.year": {"$gte": 2020}}]})
    );
}
