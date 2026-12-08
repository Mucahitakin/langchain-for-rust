//! OpenSearch against a local mock server.

#![cfg(feature = "opensearch")]
#![allow(clippy::unwrap_used)]

use std::sync::Arc;

use langchain_community::HttpConfig;
use langchain_community::vectorstores::{
    OpenSearchAuth, OpenSearchEngine, OpenSearchFilter, OpenSearchSpace, OpenSearchVectorStore,
};
use langchain_core::testing::HashEmbeddings;
use langchain_core::utils::RetryPolicy;
use langchain_core::{Document, Error, VectorStore};
use serde_json::{Value, json};
use wiremock::matchers::{header, method, path};
use wiremock::{Mock, MockServer, ResponseTemplate};

const BASIC: &str = "Basic YWRtaW46YWRtaW4tcHctNzc3";
const PASSWORD: &str = "admin-pw-777";

async fn server(index_exists: bool, hits: Value) -> MockServer {
    let server = MockServer::start().await;
    let get = if index_exists {
        ResponseTemplate::new(200).set_body_json(json!({"docs": {}}))
    } else {
        ResponseTemplate::new(404)
            .set_body_json(json!({"error": {"type": "index_not_found_exception"}, "status": 404}))
    };
    let routes = [
        ("GET", "/docs", get),
        ("PUT", "/docs", ResponseTemplate::new(200).set_body_json(json!({"acknowledged": true}))),
        (
            "POST",
            "/docs/_bulk",
            ResponseTemplate::new(200).set_body_json(json!({"errors": false, "items": []})),
        ),
        (
            "POST",
            "/docs/_search",
            ResponseTemplate::new(200).set_body_json(json!({"hits": {"hits": hits}})),
        ),
    ];
    for (verb, route, reply) in routes {
        Mock::given(method(verb))
            .and(path(route))
            .and(header("authorization", BASIC))
            .respond_with(reply)
            .mount(&server)
            .await;
    }
    server
}

fn store(server: &MockServer) -> OpenSearchVectorStore {
    let mut config = HttpConfig::new(server.uri());
    config.retry = RetryPolicy::none();
    let auth = OpenSearchAuth::Basic { username: "admin".into(), password: PASSWORD.into() };
    OpenSearchVectorStore::with_config(config, Some(auth), "docs", Arc::new(HashEmbeddings::new(4)))
        .unwrap()
}

async fn requests(server: &MockServer, verb: &str, route: &str) -> Vec<wiremock::Request> {
    let all = server.received_requests().await.unwrap();
    all.into_iter().filter(|r| r.url.path() == route && r.method.as_str() == verb).collect()
}

fn ndjson(request: &wiremock::Request) -> Vec<Value> {
    String::from_utf8(request.body.clone())
        .unwrap()
        .lines()
        .map(|line| serde_json::from_str(line).unwrap())
        .collect()
}

#[tokio::test]
async fn creates_a_knn_index_and_bulk_upserts() {
    let server = server(false, json!([])).await;
    let store = store(&server)
        .with_engine(OpenSearchEngine::Lucene)
        .with_space_type(OpenSearchSpace::CosineSimil)
        .with_hnsw(Some(16), Some(128));
    let ids = store
        .add_documents(vec![Document::new("hello").with_id("a").with_metadata("lang", "en")])
        .await
        .unwrap();
    assert_eq!(ids, ["a"]);
    let mapping: Value = requests(&server, "PUT", "/docs").await[0].body_json().unwrap();
    assert_eq!(mapping["settings"]["index"]["knn"], true);
    assert_eq!(
        mapping["mappings"]["properties"]["embedding"],
        json!({"type": "knn_vector", "dimension": 4, "method": {
            "name": "hnsw", "engine": "lucene", "space_type": "cosinesimil",
            "parameters": {"m": 16, "ef_construction": 128}
        }})
    );
    let bulk = requests(&server, "POST", "/docs/_bulk").await;
    let lines = ndjson(&bulk[0]);
    assert_eq!(lines[0], json!({"index": {"_id": "a"}}));
    assert_eq!(lines[1]["metadata"]["lang"], "en");
    assert_eq!(bulk[0].url.query(), Some("refresh=wait_for"));

    let quiet = store.clone().with_refresh(false);
    quiet.add_vectors(vec![Document::new("x")], vec![vec![0.0, 1.0, 0.0, 0.0]]).await.unwrap();
    let bulk = requests(&server, "POST", "/docs/_bulk").await;
    assert_eq!(bulk[1].url.query(), None);
}

#[tokio::test]
async fn default_mapping_is_faiss_l2_without_parameters() {
    let server = server(false, json!([])).await;
    store(&server).create_index(3).await.unwrap();
    let mapping: Value = requests(&server, "PUT", "/docs").await[0].body_json().unwrap();
    assert_eq!(
        mapping["mappings"]["properties"]["embedding"]["method"],
        json!({"name": "hnsw", "engine": "faiss", "space_type": "l2"})
    );
    assert!(store(&server).create_index(0).await.is_err());
}

#[tokio::test]
async fn searches_with_knn_filter_and_closure() {
    let hits = json!([
        {"_id": "a", "_score": 0.9, "_source": {"text": "hello", "metadata": {"lang": "en"}}},
        {"_id": "b", "_score": 0.7, "_source": {"text": "hallo", "metadata": {"lang": "de"}}},
    ]);
    let server = server(true, hits).await;
    let store =
        store(&server).with_filter(OpenSearchFilter::new().eq("lang", "en").lte("year", 2024));
    let found = store.similarity_search("hello", 2, None).await.unwrap();
    assert_eq!(found.len(), 2);
    assert_eq!(found[0].score, 0.9);
    assert_eq!(found[1].document.page_content, "hallo");
    let german = |d: &Document| d.metadata["lang"] == "de";
    let found = store.similarity_search("hello", 1, Some(&german)).await.unwrap();
    assert_eq!(found[0].document.id.as_deref(), Some("b"));

    let sent: Vec<Value> = requests(&server, "POST", "/docs/_search")
        .await
        .iter()
        .map(|r| r.body_json().unwrap())
        .collect();
    let knn = &sent[0]["query"]["knn"]["embedding"];
    assert_eq!(knn["k"], 2);
    assert_eq!(knn["vector"].as_array().unwrap().len(), 4);
    assert_eq!(
        knn["filter"],
        json!({"bool": {"filter": [
            {"term": {"metadata.lang": "en"}},
            {"range": {"metadata.year": {"lte": 2024}}}
        ]}})
    );
    assert_eq!(sent[0]["size"], 2);
    assert_eq!(sent[0]["_source"], json!({"excludes": ["embedding"]}));
    assert_eq!(sent[1]["query"]["knn"]["embedding"]["k"], 4);
}

#[tokio::test]
async fn returns_vectors_for_mmr() {
    let hits = json!([
        {"_id": "1", "_score": 0.99, "_source": {"text": "a", "embedding": [1.0, 0.0, 0.0, 0.0]}},
        {"_id": "2", "_score": 0.98, "_source": {"text": "b", "embedding": [1.0, 0.01, 0.0, 0.0]}},
        {"_id": "3", "_score": 0.5, "_source": {"text": "c", "embedding": [0.0, 1.0, 0.0, 0.0]}},
    ]);
    let server = server(true, hits).await;
    let store = store(&server);
    let picked = store.max_marginal_relevance_search("a", 2, 3, 0.1, None).await.unwrap();
    let ids: Vec<_> = picked.iter().map(|d| d.document.id.clone().unwrap()).collect();
    assert_eq!(ids, ["1", "3"]);
    let sent: Value = requests(&server, "POST", "/docs/_search").await[0].body_json().unwrap();
    assert!(sent.get("_source").is_none(), "vectors come back in _source");

    // A hit without its vector is an error, not a zero vector.
    let server =
        self::server(true, json!([{"_id": "1", "_score": 1.0, "_source": {"text": "a"}}])).await;
    let error =
        self::store(&server).similarity_search_with_vectors("a", 1, None).await.unwrap_err();
    assert!(matches!(error, Error::Parse(_)));
}

#[tokio::test]
async fn deletes_with_bulk() {
    let server = server(true, json!([])).await;
    store(&server).delete(&["a".into(), "b".into()]).await.unwrap();
    let bulk = requests(&server, "POST", "/docs/_bulk").await;
    assert_eq!(
        ndjson(&bulk[0]),
        [json!({"delete": {"_id": "a"}}), json!({"delete": {"_id": "b"}})]
    );
}

#[tokio::test]
async fn errors_hide_the_password() {
    let server = MockServer::start().await;
    let body = json!({"error": {"type": "security_exception",
        "reason": format!("bad password {PASSWORD} in {BASIC}")}, "status": 401});
    Mock::given(method("POST"))
        .and(path("/docs/_search"))
        .respond_with(ResponseTemplate::new(401).set_body_json(body))
        .mount(&server)
        .await;
    let error = store(&server).similarity_search("q", 2, None).await.unwrap_err();
    let text = format!("{error} {error:?}");
    assert!(matches!(error, Error::Provider { status: Some(401), .. }), "{text}");
    assert!(!text.contains(PASSWORD) && !text.contains("YWRtaW46YWRtaW4tcHctNzc3"), "{text}");
}

#[tokio::test]
async fn structured_filters_travel_as_the_knn_filter() {
    use langchain_core::structured_query::{
        Comparator, Comparison, FilterDirective, Operation, Operator, SelfQueryVectorStore,
    };

    let hits = json!([{"_id": "a", "_score": 0.9, "_source": {"text": "hello", "metadata": {}}}]);
    let server = server(true, hits).await;
    let filter: FilterDirective =
        Operation::new(Operator::Not, vec![Comparison::new(Comparator::Like, "lang", "en").into()])
            .into();
    let filtered = Arc::new(store(&server)).with_structured_filter(&filter).unwrap();
    filtered.similarity_search("hello", 1, None).await.unwrap();
    let sent = requests(&server, "POST", "/docs/_search").await[0].body_json::<Value>().unwrap();
    assert_eq!(
        sent["query"]["knn"]["embedding"]["filter"],
        json!({"bool": {"must_not": [{"fuzzy": {"metadata.lang": {"value": "en"}}}]}})
    );
}
