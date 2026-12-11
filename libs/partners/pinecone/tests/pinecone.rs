//! Wire format and batching against a local server.

#![allow(clippy::unwrap_used)]

use std::sync::Arc;
use std::time::Duration;

use langchain_core::testing::HashEmbeddings;
use langchain_core::utils::RetryPolicy;
use langchain_core::vectorstores::Filter;
use langchain_core::{Document, Error, VectorStore};
use langchain_pinecone::{
    DistanceStrategy, HttpConfig, PineconeVectorStore, SparseEmbeddings, SparseValues,
};
use serde_json::{Value, json};
use wiremock::matchers::{header, method, path};
use wiremock::{Mock, MockServer, Request, ResponseTemplate};

const KEY: &str = "pc-secret-key-123";

/// Mounts every data plane route; requests without the right headers get 404.
async fn server_with(query: Value) -> MockServer {
    let server = MockServer::start().await;
    for (route, reply) in [
        ("/vectors/upsert", json!({"upsertedCount": 1})),
        ("/query", query),
        ("/vectors/delete", json!({})),
    ] {
        Mock::given(method("POST"))
            .and(path(route))
            .and(header("api-key", KEY))
            .and(header("x-pinecone-api-version", "2026-07"))
            .and(header("content-type", "application/json"))
            .respond_with(ResponseTemplate::new(200).set_body_json(reply))
            .mount(&server)
            .await;
    }
    server
}

fn store(server: &MockServer) -> PineconeVectorStore {
    let mut config = HttpConfig::new(server.uri());
    config.retry = RetryPolicy::none();
    PineconeVectorStore::with_config(config, &KEY.into(), Arc::new(HashEmbeddings::new(4))).unwrap()
}

async fn requests(server: &MockServer, route: &str) -> Vec<Request> {
    let all = server.received_requests().await.unwrap();
    all.into_iter().filter(|r| r.url.path() == route).collect()
}

async fn bodies(server: &MockServer, route: &str) -> Vec<Value> {
    requests(server, route).await.iter().map(|r| r.body_json().unwrap()).collect()
}

fn docs(n: usize) -> Vec<Document> {
    (0..n).map(|i| Document::new(format!("doc {i}")).with_id(format!("d{i}"))).collect()
}

#[tokio::test]
async fn sends_headers_and_namespace_everywhere() {
    let server = server_with(json!({"matches": []})).await;
    let store = store(&server).with_namespace("ns");
    store.add_documents(docs(1)).await.unwrap();
    store.similarity_search("q", 3, None).await.unwrap();
    store.delete(&["d0".into()]).await.unwrap();

    let all = server.received_requests().await.unwrap();
    assert_eq!(all.len(), 3);
    for request in &all {
        assert_eq!(request.headers.get("api-key").unwrap(), KEY);
        assert_eq!(request.headers.get("x-pinecone-api-version").unwrap(), "2026-07");
        assert_eq!(request.body_json::<Value>().unwrap()["namespace"], "ns");
    }
}

#[tokio::test]
async fn omits_the_default_namespace() {
    let server = server_with(json!({"matches": []})).await;
    store(&server).add_documents(docs(1)).await.unwrap();
    assert!(bodies(&server, "/vectors/upsert").await[0].get("namespace").is_none());
}

#[tokio::test]
async fn upserts_records_with_text_and_metadata() {
    let server = server_with(json!({})).await;
    let doc = Document::new("hello world").with_id("a").with_metadata("tags", json!(["x"]));
    let ids = store(&server).with_text_key("body").add_documents(vec![doc]).await.unwrap();
    assert_eq!(ids, ["a"]);
    let vector = &bodies(&server, "/vectors/upsert").await[0]["vectors"][0];
    assert_eq!(vector["id"], "a");
    assert_eq!(vector["metadata"], json!({"tags": ["x"], "body": "hello world"}));
    assert_eq!(vector["values"].as_array().unwrap().len(), 4);
}

#[tokio::test]
async fn batches_upserts_by_count() {
    let server = server_with(json!({})).await;
    let ids = store(&server).add_documents(docs(1001)).await.unwrap();
    assert_eq!(ids.len(), 1001);
    let sizes: Vec<usize> = bodies(&server, "/vectors/upsert")
        .await
        .iter()
        .map(|b| b["vectors"].as_array().unwrap().len())
        .collect();
    assert_eq!(sizes, [1000, 1]);
}

#[tokio::test]
async fn batches_upserts_by_size() {
    let server = server_with(json!({})).await;
    let big = "word ".repeat(120_000); // 600 KB each, so three fit under 2 MiB.
    let documents = (0..5).map(|i| Document::new(big.clone()).with_id(format!("b{i}"))).collect();
    store(&server).add_documents(documents).await.unwrap();

    let sent = requests(&server, "/vectors/upsert").await;
    assert_eq!(sent.len(), 2);
    assert!(sent.iter().all(|r| r.body.len() <= 2 * 1024 * 1024));
    let ids: Vec<Value> = sent
        .iter()
        .flat_map(|r| {
            let body: Value = r.body_json().unwrap();
            body["vectors"].as_array().unwrap().iter().map(|v| v["id"].clone()).collect::<Vec<_>>()
        })
        .collect();
    assert_eq!(ids, ["b0", "b1", "b2", "b3", "b4"]);
}

#[tokio::test]
async fn rejects_a_document_too_large_for_one_request() {
    let server = server_with(json!({})).await;
    let doc = Document::new("x".repeat(3 * 1024 * 1024));
    let error = store(&server).add_documents(vec![doc]).await.unwrap_err();
    assert!(matches!(error, Error::LimitExceeded(_)), "{error}");
    assert!(server.received_requests().await.unwrap().is_empty());
}

#[tokio::test]
async fn generates_and_validates_ids() {
    let server = server_with(json!({})).await;
    let store = store(&server);
    let ids = store.add_documents(vec![Document::new("a"), docs(1).remove(0)]).await.unwrap();
    assert_eq!(ids[0].len(), 32);
    assert_eq!(ids[1], "d0");
    let sent: Vec<Value> =
        bodies(&server, "/vectors/upsert").await[0]["vectors"].as_array().unwrap().clone();
    assert_eq!(sent[0]["id"], ids[0].as_str());

    for bad in ["", "caf\u{e9}", &"x".repeat(513)] {
        let error = store.add_documents(vec![Document::new("a").with_id(bad)]).await.unwrap_err();
        assert!(matches!(error, Error::InvalidInput(_)), "{error}");
    }
    assert_eq!(requests(&server, "/vectors/upsert").await.len(), 1);
}

#[tokio::test]
async fn rejects_unsupported_metadata_without_sending() {
    let server = server_with(json!({})).await;
    let store = store(&server);
    for (key, value) in [("$and", json!("x")), ("nested", json!({"a": 1})), ("n", Value::Null)] {
        let doc = Document::new("t").with_metadata(key, value);
        let error = store.add_documents(vec![docs(1).remove(0), doc]).await.unwrap_err();
        assert!(error.to_string().contains(key), "{error}");
    }
    let clash = Document::new("t").with_metadata("text", "other");
    assert!(store.add_documents(vec![clash]).await.is_err());
    assert!(server.received_requests().await.unwrap().is_empty());
}

#[tokio::test]
async fn maps_query_results() {
    let server = server_with(json!({"matches": [
        {"id": "a", "score": 0.9, "metadata": {"body": "first", "source": "s.txt"}},
        {"id": "b", "score": 0.5, "metadata": {"body": "second"}},
        {"id": "c", "score": 0.1}
    ], "namespace": "", "usage": {"readUnits": 5}}))
    .await;
    let filter = json!({"source": {"$eq": "s.txt"}});
    let store = store(&server).with_text_key("body").with_metadata_filter(filter.clone());
    let hits = store.similarity_search("query", 3, None).await.unwrap();

    // Matches without the text key are skipped, as langchain-pinecone does.
    assert_eq!(hits.len(), 2);
    assert_eq!(
        hits[0].document,
        Document::new("first").with_id("a").with_metadata("source", "s.txt")
    );
    assert_eq!(hits[0].score, 0.9);
    assert_eq!(hits[1].document.page_content, "second");
    assert!(hits[1].document.metadata.is_empty());

    let body = &bodies(&server, "/query").await[0];
    assert_eq!(body["topK"], 3);
    assert_eq!(body["includeMetadata"], true);
    assert_eq!(body["includeValues"], false);
    assert_eq!(body["filter"], filter);
    assert_eq!(body["vector"].as_array().unwrap().len(), 4);
}

#[tokio::test]
async fn over_fetches_for_closure_filters() {
    let matches: Vec<Value> = (0..8)
        .map(|i| {
            json!({"id": format!("m{i}"), "score": 1.0 - f64::from(i) / 10.0,
                        "metadata": {"text": format!("t{i}"), "even": i % 2 == 0}})
        })
        .collect();
    let server = server_with(json!({ "matches": matches })).await;
    let store = store(&server);
    let even: &Filter = &|d: &Document| d.metadata["even"] == true;
    let hits = store.similarity_search("q", 2, Some(even)).await.unwrap();

    let ids: Vec<_> = hits.iter().map(|h| h.document.id.as_deref().unwrap()).collect();
    assert_eq!(ids, ["m0", "m2"]);
    assert_eq!(bodies(&server, "/query").await[0]["topK"], 8);

    store.similarity_search("q", 5000, Some(even)).await.unwrap();
    assert_eq!(bodies(&server, "/query").await[1]["topK"], 10_000);
    assert!(store.similarity_search("q", 0, None).await.unwrap().is_empty());
    assert_eq!(requests(&server, "/query").await.len(), 2);
}

#[tokio::test]
async fn batches_deletes_and_skips_impossible_ids() {
    let server = server_with(json!({})).await;
    let mut ids: Vec<String> = (0..2001).map(|i| format!("d{i}")).collect();
    ids.push(String::new());
    store(&server).delete(&ids).await.unwrap();
    let sizes: Vec<usize> = bodies(&server, "/vectors/delete")
        .await
        .iter()
        .map(|b| b["ids"].as_array().unwrap().len())
        .collect();
    assert_eq!(sizes, [1000, 1000, 1]);
    store(&server).delete(&[]).await.unwrap();
    assert_eq!(requests(&server, "/vectors/delete").await.len(), 3);
}

#[tokio::test]
async fn surfaces_error_messages_without_the_key() {
    let server = MockServer::start().await;
    Mock::given(path("/query"))
        .respond_with(ResponseTemplate::new(400).set_body_json(json!({
            "code": 3,
            "message": format!("Vector dimension 4 does not match the dimension of the index 8 ({KEY})"),
            "details": []
        })))
        .mount(&server)
        .await;
    Mock::given(path("/vectors/delete"))
        .respond_with(ResponseTemplate::new(401).set_body_string("Invalid API Key"))
        .mount(&server)
        .await;
    let store = store(&server);

    let error = store.similarity_search("q", 1, None).await.unwrap_err();
    let text = error.to_string();
    assert!(matches!(error, Error::Provider { status: Some(400), .. }), "{text}");
    assert!(text.contains("Vector dimension 4 does not match"), "{text}");
    assert!(!text.contains(KEY) && !text.contains("details"), "{text}");

    let error = store.delete(&["a".into()]).await.unwrap_err().to_string();
    assert!(error.contains("401") && error.contains("Invalid API Key"), "{error}");
}

fn quick(uri: String) -> HttpConfig {
    let mut config = HttpConfig::new(uri);
    config.retry = RetryPolicy::none();
    config.timeout = Duration::from_secs(10);
    config
}

async fn control_plane(host: &str) -> MockServer {
    let control = MockServer::start().await;
    Mock::given(method("GET"))
        .and(path("/indexes/my-index"))
        .and(header("api-key", KEY))
        .and(header("x-pinecone-api-version", "2026-07"))
        .respond_with(
            ResponseTemplate::new(200).set_body_json(json!({"name": "my-index", "host": host})),
        )
        .mount(&control)
        .await;
    control
}

#[tokio::test]
async fn finds_the_host_by_index_name() {
    let control = control_plane("my-index-abc.svc.aped-1.pinecone.io").await;
    let data = server_with(json!({"matches": []})).await;
    let store = PineconeVectorStore::from_index_name_with_configs(
        quick(control.uri()),
        quick(data.uri()),
        "my-index",
        &KEY.into(),
        Arc::new(HashEmbeddings::new(4)),
    )
    .await
    .unwrap();
    store.add_documents(docs(1)).await.unwrap();
    assert_eq!(control.received_requests().await.unwrap().len(), 1);
    assert_eq!(requests(&data, "/vectors/upsert").await.len(), 1);
}

#[tokio::test]
async fn uses_https_for_the_described_host() {
    // Without an override the store connects to https://{host}; the address
    // below refuses connections, so the upsert must fail without reaching the
    // plain-HTTP mock.
    let control = control_plane("127.0.0.1").await;
    let data = server_with(json!({"matches": []})).await;
    let store = PineconeVectorStore::from_index_name_with_config(
        quick(control.uri()),
        "my-index",
        &KEY.into(),
        Arc::new(HashEmbeddings::new(4)),
    )
    .await
    .unwrap();
    assert!(store.add_documents(docs(1)).await.is_err());
    assert!(data.received_requests().await.unwrap().is_empty());
}

#[tokio::test]
async fn rejects_bad_index_names_before_any_request() {
    let control = control_plane("idx.pinecone.io").await;
    for name in ["../admin", "my-index/../x", "My-Index", "a?b=1", ""] {
        let result = PineconeVectorStore::from_index_name_with_config(
            quick(control.uri()),
            name,
            &KEY.into(),
            Arc::new(HashEmbeddings::new(4)),
        )
        .await;
        assert!(matches!(result, Err(Error::InvalidInput(_))), "{name}");
    }
    assert!(control.received_requests().await.unwrap().is_empty());
}

#[tokio::test]
async fn rejects_bad_hosts() {
    for host in ["https://evil.com", "evil.com/x", "evil.com:8080", "user@evil.com", "a b", ""] {
        let control = control_plane(host).await;
        let data = server_with(json!({"matches": []})).await;
        let result = PineconeVectorStore::from_index_name_with_configs(
            quick(control.uri()),
            quick(data.uri()),
            "my-index",
            &KEY.into(),
            Arc::new(HashEmbeddings::new(4)),
        )
        .await;
        assert!(result.is_err(), "{host}");
        assert!(data.received_requests().await.unwrap().is_empty());
    }
}

#[tokio::test]
async fn hides_the_key_in_control_plane_errors() {
    let control = MockServer::start().await;
    Mock::given(method("GET"))
        .respond_with(
            ResponseTemplate::new(404)
                .set_body_json(json!({"error": {"message": format!("no index for {KEY}")}})),
        )
        .mount(&control)
        .await;
    let error = PineconeVectorStore::from_index_name_with_config(
        quick(control.uri()),
        "my-index",
        &KEY.into(),
        Arc::new(HashEmbeddings::new(4)),
    )
    .await
    .err()
    .unwrap();
    assert!(matches!(error, Error::Provider { status: Some(404), .. }));
    assert!(!format!("{error:?}").contains(KEY));
}

#[tokio::test]
async fn structured_filters_travel_with_queries() {
    use langchain_core::structured_query::{
        Comparator, Comparison, FilterDirective, Operation, Operator, SelfQueryVectorStore,
    };

    let server = server_with(json!({"matches": []})).await;
    let filter: FilterDirective = Operation::new(
        Operator::And,
        vec![
            Comparison::new(Comparator::Gt, "year", 2000).into(),
            Comparison::new(Comparator::In, "genre", "drama").into(),
        ],
    )
    .into();
    let filtered = Arc::new(store(&server)).with_structured_filter(&filter).unwrap();
    filtered.similarity_search("q", 2, None).await.unwrap();
    assert_eq!(
        bodies(&server, "/query").await[0]["filter"],
        json!({"$and": [{"year": {"$gt": 2000}}, {"genre": {"$in": ["drama"]}}]})
    );
    let like: FilterDirective = Comparison::new(Comparator::Like, "genre", "d").into();
    assert!(Arc::new(store(&server)).with_structured_filter(&like).is_err());
}

#[tokio::test]
async fn mmr_native_filters_and_relevance_scores() {
    let server = server_with(json!({"matches": [
        {"id": "a", "score": 0.9, "values": [1.0, 0.0, 0.0, 0.0], "metadata": {"text": "a"}},
        {"id": "b", "score": 0.8, "values": [1.0, 0.0, 0.0, 0.0], "metadata": {"text": "b"}},
        {"id": "c", "score": 0.2, "values": [0.0, 1.0, 0.0, 0.0], "metadata": {"text": "c"}}
    ]}))
    .await;
    let store = store(&server);
    let picked = store.max_marginal_relevance_search("q", 2, 3, 0.0, None).await.unwrap();
    assert_eq!(picked.len(), 2);
    let body = &bodies(&server, "/query").await[0];
    assert_eq!(body["topK"], 3);
    assert_eq!(body["includeValues"], true);

    let native = json!({"genre": {"$eq": "drama"}});
    store.similarity_search_with_native_filter("q", 1, &native).await.unwrap();
    assert_eq!(bodies(&server, "/query").await[1]["filter"], native);

    let scored = store.similarity_search_with_relevance_scores("q", 3, Some(0.9), None).await;
    let scored = scored.unwrap();
    assert_eq!(scored.len(), 2, "(0.9 + 1) / 2 and (0.8 + 1) / 2 pass 0.9");
    assert!((scored[0].score - 0.95).abs() < 1e-6);
    let dot = self::store(&server).with_distance_strategy(DistanceStrategy::MaxInnerProduct);
    assert!((dot.relevance_score(0.9) - 0.1).abs() < 1e-6);
}

struct Sparse;

#[async_trait::async_trait]
impl SparseEmbeddings for Sparse {
    async fn embed_documents(&self, texts: &[String]) -> langchain_core::Result<Vec<SparseValues>> {
        Ok(texts.iter().map(|_| SparseValues { indices: vec![3], values: vec![0.5] }).collect())
    }
    async fn embed_query(&self, _: &str) -> langchain_core::Result<SparseValues> {
        Ok(SparseValues { indices: vec![1, 3], values: vec![0.5, 0.5] })
    }
}

#[tokio::test]
async fn sparse_store_matches_pinecone_sparse_vector_store() {
    let server = server_with(json!({"matches": [
        {"id": "a", "score": 3.0, "sparseValues": {"indices": [3], "values": [1.0]},
         "metadata": {"text": "a"}},
        {"id": "b", "score": 2.0, "sparseValues": {"indices": [3], "values": [1.0]},
         "metadata": {"text": "b"}},
        {"id": "c", "score": 1.0, "sparseValues": {"indices": [1], "values": [1.0]},
         "metadata": {"text": "c"}}
    ]}))
    .await;
    let store = store(&server).with_sparse_embeddings(Arc::new(Sparse));
    store.add_documents(docs(1)).await.unwrap();
    let upsert = &bodies(&server, "/vectors/upsert").await[0];
    let record = &upsert["vectors"][0];
    assert!(record.get("values").is_none());
    assert_eq!(record["sparseValues"], json!({"indices": [3], "values": [0.5]}));

    let hits = store.similarity_search("q", 2, None).await.unwrap();
    assert_eq!(hits.len(), 2);
    let query = &bodies(&server, "/query").await[0];
    assert_eq!(query["sparseVector"], json!({"indices": [1, 3], "values": [0.5, 0.5]}));
    assert!(query.get("vector").is_none());

    let picked = store.max_marginal_relevance_search("q", 2, 3, 0.0, None).await.unwrap();
    let ids: Vec<_> = picked.iter().map(|h| h.document.id.clone().unwrap()).collect();
    assert_eq!(ids, ["a", "c"], "the duplicate of a is skipped");
}

#[tokio::test]
async fn gets_by_ids_with_fetch() {
    let server = server_with(json!({"matches": []})).await;
    Mock::given(method("GET"))
        .and(path("/vectors/fetch"))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({"vectors": {
            "x": {"id": "x", "values": [0.1], "metadata": {"text": "hello", "k": "v"}}
        }, "namespace": "ns"})))
        .mount(&server)
        .await;
    let store = store(&server).with_namespace("ns");
    let found = store.get_by_ids(&["x".into(), "y".into()]).await.unwrap();
    assert_eq!(found, [Document::new("hello").with_id("x").with_metadata("k", "v")]);
    let sent = requests(&server, "/vectors/fetch").await;
    assert_eq!(sent[0].url.query(), Some("ids=x&ids=y&namespace=ns"));
}

#[tokio::test]
async fn mmr_asks_for_fetch_k_even_below_k() {
    let server = server_with(json!({"matches": [
        {"id": "a", "score": 0.9, "values": [1.0, 0.0, 0.0, 0.0], "metadata": {"text": "a"}}
    ]}))
    .await;
    let picked = store(&server).max_marginal_relevance_search("q", 5, 2, 0.5, None).await.unwrap();
    assert_eq!(picked.len(), 1);
    // langchain-pinecone queries `top_k=fetch_k`.
    assert_eq!(bodies(&server, "/query").await[0]["topK"], 2);
}
