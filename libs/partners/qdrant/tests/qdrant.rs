//! Wire format against a local server.

#![allow(clippy::unwrap_used)]

use std::sync::Arc;

use langchain_core::testing::HashEmbeddings;
use langchain_core::utils::RetryPolicy;
use langchain_core::{Document, Error, VectorStore};
use langchain_qdrant::{
    Distance, HttpConfig, QdrantFilter, QdrantVectorStore, RetrievalMode, SparseEmbeddings,
    SparseVector,
};
use serde_json::{Value, json};
use wiremock::matchers::{header, method, path};
use wiremock::{Mock, MockServer, ResponseTemplate};

const KEY: &str = "qdrant-secret-key-123";
const ID_A: &str = "550e8400-e29b-41d4-a716-446655440000";

fn ok(result: Value) -> ResponseTemplate {
    ResponseTemplate::new(200)
        .set_body_json(json!({"status": "ok", "time": 0.001, "result": result}))
}

async fn mount(server: &MockServer, verb: &str, route: &str, reply: ResponseTemplate) {
    Mock::given(method(verb))
        .and(path(route))
        .and(header("api-key", KEY))
        .respond_with(reply)
        .mount(server)
        .await;
}

async fn server(exists: bool, points: Value) -> MockServer {
    let server = MockServer::start().await;
    mount(&server, "GET", "/collections/docs/exists", ok(json!({"exists": exists}))).await;
    mount(&server, "PUT", "/collections/docs", ok(json!(true))).await;
    mount(&server, "PUT", "/collections/docs/points", ok(json!({"status": "completed"}))).await;
    mount(&server, "POST", "/collections/docs/points/query", ok(json!({"points": points}))).await;
    mount(&server, "POST", "/collections/docs/points/delete", ok(json!({"status": "completed"})))
        .await;
    server
}

fn store(server: &MockServer) -> QdrantVectorStore {
    let mut config = HttpConfig::new(server.uri());
    config.retry = RetryPolicy::none();
    QdrantVectorStore::with_config(
        config,
        Some(&KEY.into()),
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

fn hit(id: Value, score: f32, text: &str, lang: &str, vector: Value) -> Value {
    json!({
        "id": id, "version": 1, "score": score,
        "payload": {"page_content": text, "metadata": {"lang": lang}},
        "vector": vector
    })
}

#[tokio::test]
async fn creates_the_collection_and_upserts_payloads() {
    let server = server(false, json!([])).await;
    let store = store(&server).with_distance(Distance::Dot);
    let ids = store
        .add_documents(vec![
            Document::new("hello").with_id(ID_A).with_metadata("lang", "en"),
            Document::new("world").with_id("7"),
            Document::new("fresh"),
        ])
        .await
        .unwrap();
    assert_eq!(ids[..2], [ID_A, "7"]);
    // `uuid.uuid4().hex`, as langchain-qdrant generates it.
    assert_eq!(ids[2].len(), 32);

    let created = bodies(&server, "PUT", "/collections/docs").await;
    assert_eq!(created, [json!({"vectors": {"size": 4, "distance": "Dot"}})]);
    let upserts = bodies(&server, "PUT", "/collections/docs/points").await;
    let points = upserts[0]["points"].as_array().unwrap();
    assert_eq!(points[0]["id"], ID_A);
    assert_eq!(points[1]["id"], 7);
    assert_eq!(points[0]["payload"], json!({"page_content": "hello", "metadata": {"lang": "en"}}));
    assert_eq!(points[0]["vector"].as_array().unwrap().len(), 4);
    let requests = server.received_requests().await.unwrap();
    assert!(requests.iter().any(|r| r.url.query() == Some("wait=true")));

    // The collection is known to exist now: no second check.
    store.add_documents(vec![Document::new("again")]).await.unwrap();
    assert_eq!(bodies(&server, "PUT", "/collections/docs").await.len(), 1);
}

#[tokio::test]
async fn refuses_unusable_ids_before_embedding() {
    let server = server(true, json!([])).await;
    let error = store(&server).add_documents(vec![Document::new("x").with_id("doc-1")]).await;
    assert!(matches!(error, Err(Error::InvalidInput(_))));
    assert!(server.received_requests().await.unwrap().is_empty());
}

#[tokio::test]
async fn searches_with_server_and_closure_filters() {
    let points = json!([
        hit(json!(ID_A), 0.9, "hello", "en", Value::Null),
        hit(json!(7), 0.5, "hallo", "de", Value::Null),
    ]);
    let server = server(true, points).await;
    let store = store(&server).with_filter(QdrantFilter::new().any("lang", ["en", "de"]));
    let hits = store.similarity_search("hello", 1, None).await.unwrap();
    assert_eq!(hits.len(), 1);
    assert_eq!(hits[0].document.id.as_deref(), Some(ID_A));
    assert_eq!(hits[0].document.metadata["lang"], "en");
    assert_eq!(hits[0].score, 0.9);

    let german = |d: &Document| d.metadata["lang"] == "de";
    let hits = store.similarity_search("hello", 1, Some(&german)).await.unwrap();
    assert_eq!(hits[0].document.id.as_deref(), Some("7"));
    assert_eq!(hits[0].document.page_content, "hallo");

    let sent = bodies(&server, "POST", "/collections/docs/points/query").await;
    assert_eq!(sent[0]["limit"], 1);
    assert_eq!(sent[1]["limit"], 4, "closure filters over-fetch");
    assert_eq!(sent[0]["with_payload"], true);
    assert_eq!(sent[0]["with_vector"], false);
    assert_eq!(
        sent[0]["filter"]["must"][0],
        json!({"key": "metadata.lang", "match": {"any": ["en", "de"]}})
    );
    assert_eq!(sent[0]["query"].as_array().unwrap().len(), 4);
}

#[tokio::test]
async fn returns_vectors_for_mmr_with_named_vectors() {
    let points = json!([
        hit(json!(1), 0.99, "a", "en", json!({"dense": [1.0, 0.0, 0.0, 0.0]})),
        hit(json!(2), 0.98, "b", "en", json!({"dense": [1.0, 0.01, 0.0, 0.0]})),
        hit(json!(3), 0.5, "c", "en", json!({"dense": [0.0, 1.0, 0.0, 0.0]})),
    ]);
    let server = server(true, points).await;
    let store = store(&server).with_vector_name("dense").unwrap();
    let found = store.similarity_search_with_vectors("a", 3, None).await.unwrap();
    assert_eq!(found.hits.len(), 3);
    assert_eq!(found.hits[1].vector, [1.0, 0.01, 0.0, 0.0]);
    assert_eq!(found.query_vector.len(), 4);

    let picked = store.max_marginal_relevance_search("a", 2, 3, 0.25, None).await.unwrap();
    assert_eq!(picked.len(), 2);

    let sent = bodies(&server, "POST", "/collections/docs/points/query").await;
    assert_eq!(sent[0]["using"], "dense");
    assert_eq!(sent[0]["with_vector"], json!(["dense"]));
    // Qdrant's own MMR, as langchain-qdrant asks for it.
    assert_eq!(sent[1]["query"]["mmr"], json!({"diversity": 0.25, "candidates_limit": 3}));
    assert_eq!(sent[1]["query"]["nearest"].as_array().unwrap().len(), 4);
    assert_eq!(sent[1]["using"], "dense");
    assert_eq!(sent[1]["limit"], 2);
}

struct Sparse;

#[async_trait::async_trait]
impl SparseEmbeddings for Sparse {
    async fn embed_documents(&self, texts: &[String]) -> langchain_core::Result<Vec<SparseVector>> {
        Ok(texts
            .iter()
            .map(|t| SparseVector { indices: vec![t.len() as u32], values: vec![1.0] })
            .collect())
    }
    async fn embed_query(&self, text: &str) -> langchain_core::Result<SparseVector> {
        Ok(SparseVector { indices: vec![text.len() as u32, 7], values: vec![0.5, 0.25] })
    }
}

#[tokio::test]
async fn hybrid_and_sparse_modes_match_langchain_qdrant() {
    let points = json!([hit(json!(ID_A), 0.5, "hi", "en", json!(null))]);
    let server = server(false, points).await;
    let store = store(&server)
        .with_retrieval_mode(RetrievalMode::Hybrid)
        .with_sparse_embeddings(Arc::new(Sparse));
    store.add_documents(vec![Document::new("hi").with_id(ID_A)]).await.unwrap();
    let created = bodies(&server, "PUT", "/collections/docs").await;
    assert_eq!(
        created[0],
        json!({"vectors": {"": {"size": 4, "distance": "Cosine"}},
               "sparse_vectors": {"langchain-sparse": {}}})
    );
    let upserted = bodies(&server, "PUT", "/collections/docs/points").await;
    let vector = &upserted[0]["points"][0]["vector"];
    assert_eq!(vector[""].as_array().unwrap().len(), 4);
    assert_eq!(vector["langchain-sparse"], json!({"indices": [2], "values": [1.0]}));

    let native = json!({"must": [{"key": "metadata.lang", "match": {"value": "en"}}]});
    let hits = store.similarity_search_with_native_filter("hi", 3, &native).await.unwrap();
    assert_eq!(hits[0].document.metadata["_id"], ID_A);
    assert_eq!(hits[0].document.metadata["_collection_name"], "docs");
    let sent = bodies(&server, "POST", "/collections/docs/points/query").await;
    assert_eq!(sent[0]["query"], json!({"fusion": "rrf"}));
    assert_eq!(sent[0]["filter"], native);
    let prefetch = sent[0]["prefetch"].as_array().unwrap();
    assert_eq!(prefetch[0]["using"], "");
    assert_eq!(prefetch[0]["limit"], 3);
    assert_eq!(prefetch[0]["filter"], native);
    assert_eq!(prefetch[1]["using"], "langchain-sparse");
    assert_eq!(prefetch[1]["query"], json!({"indices": [2, 7], "values": [0.5, 0.25]}));
    assert!(sent[0].get("using").is_none());

    let sparse = store.clone().with_retrieval_mode(RetrievalMode::Sparse);
    sparse.similarity_search("abc", 1, None).await.unwrap();
    let sent = bodies(&server, "POST", "/collections/docs/points/query").await;
    assert_eq!(sent[1]["using"], "langchain-sparse");
    assert_eq!(sent[1]["query"], json!({"indices": [3, 7], "values": [0.5, 0.25]}));
    assert!(sparse.max_marginal_relevance_search("a", 1, 2, 0.5, None).await.is_err());
    let no_sparse = self::store(&server).with_retrieval_mode(RetrievalMode::Sparse);
    assert!(no_sparse.similarity_search("a", 1, None).await.is_err());
}

#[tokio::test]
async fn gets_by_ids_and_relevance_scores() {
    let points = json!([hit(json!(ID_A), 0.5, "hi", "en", json!(null))]);
    let server = server(true, points.clone()).await;
    mount(&server, "POST", "/collections/docs/points", ok(points)).await;
    let store = store(&server);
    let found = store.get_by_ids(&[ID_A.into(), "not-a-point".into()]).await.unwrap();
    assert_eq!(found[0].page_content, "hi");
    let sent = bodies(&server, "POST", "/collections/docs/points").await;
    assert_eq!(sent[0], json!({"ids": [ID_A], "with_payload": true}));

    // Cosine relevance is (s + 1) / 2.
    let scored = store.similarity_search_with_relevance_scores("hi", 1, None, None).await.unwrap();
    assert!((scored[0].score - 0.75).abs() < 1e-6);
    let none = store.similarity_search_with_relevance_scores("hi", 1, Some(0.8), None).await;
    assert!(none.unwrap().is_empty());
    let by_vector = store.similarity_search_by_vector(&[1.0, 0.0, 0.0, 0.0], 1, None).await;
    assert_eq!(by_vector.unwrap().len(), 1);
}

#[tokio::test]
async fn deletes_only_possible_ids() {
    let server = server(true, json!([])).await;
    let store = store(&server);
    store.delete(&["5".into(), "not-a-point".into(), ID_A.into()]).await.unwrap();
    store.delete(&["nope".into()]).await.unwrap();
    let sent = bodies(&server, "POST", "/collections/docs/points/delete").await;
    assert_eq!(sent, [json!({"points": [5, ID_A]})]);
}

#[tokio::test]
async fn errors_are_readable_and_hide_the_key() {
    let server = MockServer::start().await;
    let body =
        json!({"status": {"error": format!("Wrong input: key {KEY} rejected")}, "time": 0.0});
    Mock::given(method("POST"))
        .and(path("/collections/docs/points/query"))
        .respond_with(ResponseTemplate::new(400).set_body_json(body))
        .mount(&server)
        .await;
    let error = store(&server).similarity_search("q", 2, None).await.unwrap_err();
    let text = format!("{error} {error:?}");
    assert!(matches!(error, Error::Provider { status: Some(400), .. }), "{text}");
    assert!(text.contains("Wrong input") && !text.contains(KEY), "{text}");
}

#[tokio::test]
async fn creates_named_collections_and_deletes_them() {
    let server = server(false, json!([])).await;
    mount(&server, "DELETE", "/collections/docs", ok(json!(true))).await;
    let store = store(&server).with_vector_name("dense").unwrap().with_distance(Distance::Euclid);
    store.create_collection(3).await.unwrap();
    assert_eq!(
        bodies(&server, "PUT", "/collections/docs").await,
        [json!({"vectors": {"dense": {"size": 3, "distance": "Euclid"}}})]
    );
    store.delete_collection().await.unwrap();
    assert!(store.create_collection(0).await.is_err());
}

#[test]
fn rejects_bad_settings() {
    let embeddings = Arc::new(HashEmbeddings::new(2));
    assert!(QdrantVectorStore::new("http://localhost:6333", "../x", embeddings.clone()).is_err());
    assert!(
        QdrantVectorStore::new("http://qdrant.example.com", "docs", embeddings.clone()).is_err()
    );
    let store = QdrantVectorStore::new("http://localhost:6333", "docs", embeddings).unwrap();
    assert!(store.with_vector_name("").is_err());
}

#[tokio::test]
async fn structured_filters_travel_with_searches() {
    use langchain_core::structured_query::{
        Comparator, Comparison, FilterDirective, SelfQueryVectorStore,
    };

    let server = server(true, json!([])).await;
    let filter: FilterDirective = Comparison::new(Comparator::Eq, "lang", "en").into();
    let store = store(&server).with_metadata_payload_key("meta");
    let filtered = Arc::new(store).with_structured_filter(&filter).unwrap();
    filtered.similarity_search("hello", 1, None).await.unwrap();
    let sent = bodies(&server, "POST", "/collections/docs/points/query").await;
    assert_eq!(
        sent[0]["filter"],
        json!({"must": [{"key": "meta.lang", "match": {"value": "en"}}]})
    );
}
