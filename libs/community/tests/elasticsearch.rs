//! Elasticsearch against a local mock server.

#![cfg(feature = "elasticsearch")]
#![allow(clippy::unwrap_used)]

use std::sync::Arc;

use langchain_community::HttpConfig;
use langchain_community::vectorstores::{
    ElasticAuth, ElasticFilter, ElasticHybrid, ElasticIndexOptions, ElasticIndexType,
    ElasticSimilarity, ElasticVectorSearch,
};
use langchain_core::testing::HashEmbeddings;
use langchain_core::utils::RetryPolicy;
use langchain_core::{Document, Error, SecretString, VectorStore};
use serde_json::{Value, json};
use wiremock::matchers::{header, method, path};
use wiremock::{Mock, MockServer, ResponseTemplate};

const KEY: &str = "ZXMtYXBpLWtleS1zZWNyZXQ=";

async fn server(index_exists: bool, hits: Value) -> MockServer {
    let server = MockServer::start().await;
    let get = if index_exists {
        ResponseTemplate::new(200).set_body_json(json!({"docs": {}}))
    } else {
        ResponseTemplate::new(404).set_body_json(json!({
            "error": {"type": "index_not_found_exception", "reason": "no such index [docs]"},
            "status": 404
        }))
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
        (
            "DELETE",
            "/docs",
            ResponseTemplate::new(200).set_body_json(json!({"acknowledged": true})),
        ),
    ];
    for (verb, route, reply) in routes {
        Mock::given(method(verb))
            .and(path(route))
            .and(header("authorization", format!("ApiKey {KEY}").as_str()))
            .respond_with(reply)
            .mount(&server)
            .await;
    }
    server
}

fn store(server: &MockServer) -> ElasticVectorSearch {
    let mut config = HttpConfig::new(server.uri());
    config.retry = RetryPolicy::none();
    let auth = ElasticAuth::ApiKey(KEY.into());
    ElasticVectorSearch::with_config(config, Some(auth), "docs", Arc::new(HashEmbeddings::new(4)))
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

fn hit(id: &str, score: f32, text: &str, lang: &str) -> Value {
    json!({"_index": "docs", "_id": id, "_score": score,
           "_source": {"text": text, "metadata": {"lang": lang}}})
}

#[tokio::test]
async fn creates_the_index_and_bulk_upserts() {
    let server = server(false, json!([])).await;
    let store = store(&server).with_similarity(ElasticSimilarity::DotProduct).with_index_options(
        ElasticIndexOptions { kind: ElasticIndexType::Hnsw, m: Some(24), ef_construction: None },
    );
    let ids = store
        .add_documents(vec![
            Document::new("hello").with_id("a").with_metadata("lang", "en"),
            Document::new("line\nbreak \"quoted\""),
        ])
        .await
        .unwrap();
    assert_eq!(ids[0], "a");
    assert_eq!(ids[1].len(), 36);

    let created = requests(&server, "PUT", "/docs").await;
    let mapping: Value = created[0].body_json().unwrap();
    let vector = &mapping["mappings"]["properties"]["embedding"];
    assert_eq!(
        vector,
        &json!({"type": "dense_vector", "dims": 4, "index": true, "similarity": "dot_product",
                "index_options": {"type": "hnsw", "m": 24}})
    );
    assert_eq!(mapping["mappings"]["properties"]["text"]["type"], "text");
    assert_eq!(
        mapping["mappings"]["dynamic_templates"][0]["metadata_strings"]["mapping"]["type"],
        "keyword"
    );

    let bulk = requests(&server, "POST", "/docs/_bulk").await;
    assert_eq!(bulk[0].url.query(), Some("refresh=wait_for"));
    assert_eq!(bulk[0].headers["content-type"], "application/x-ndjson");
    let lines = ndjson(&bulk[0]);
    assert_eq!(lines.len(), 4);
    assert_eq!(lines[0], json!({"index": {"_id": "a"}}));
    assert_eq!(lines[1]["text"], "hello");
    assert_eq!(lines[1]["metadata"], json!({"lang": "en"}));
    assert_eq!(lines[1]["embedding"].as_array().unwrap().len(), 4);
    assert_eq!(lines[3]["text"], "line\nbreak \"quoted\"");

    // The index is known now: no second lookup.
    store.add_vectors(vec![Document::new("x")], vec![vec![1.0, 0.0, 0.0, 0.0]]).await.unwrap();
    assert_eq!(requests(&server, "GET", "/docs").await.len(), 1);
    assert_eq!(requests(&server, "PUT", "/docs").await.len(), 1);
}

#[tokio::test]
async fn refuses_bad_writes_before_sending() {
    let server = server(true, json!([])).await;
    let store = store(&server);
    let error = store.add_vectors(vec![Document::new("x")], vec![vec![f32::INFINITY]]).await;
    assert!(matches!(error, Err(Error::InvalidInput(_))));
    let error = store
        .add_vectors(vec![Document::new("x"), Document::new("y")], vec![vec![1.0], vec![1.0, 2.0]])
        .await;
    assert!(matches!(error, Err(Error::InvalidInput(_))));
    let error = store.add_documents(vec![Document::new("x").with_id("")]).await;
    assert!(matches!(error, Err(Error::InvalidInput(_))));
    assert!(server.received_requests().await.unwrap().is_empty());
}

#[tokio::test]
async fn reports_bulk_item_errors() {
    let server = MockServer::start().await;
    Mock::given(method("GET"))
        .and(path("/docs"))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({})))
        .mount(&server)
        .await;
    let reply = json!({"errors": true, "items": [
        {"index": {"_id": "a", "status": 201}},
        {"index": {"_id": "b", "status": 400,
                   "error": {"type": "document_parsing_exception", "reason": "bad vector"}}}
    ]});
    Mock::given(method("POST"))
        .and(path("/docs/_bulk"))
        .respond_with(ResponseTemplate::new(200).set_body_json(reply))
        .mount(&server)
        .await;
    let error = store(&server)
        .add_vectors(vec![Document::new("x").with_id("b")], vec![vec![1.0]])
        .await
        .unwrap_err();
    let text = error.to_string();
    assert!(matches!(error, Error::Provider { status: Some(400), .. }), "{text}");
    assert!(text.contains("document_parsing_exception") && text.contains("\"b\""), "{text}");
}

#[tokio::test]
async fn searches_with_knn_filters_and_closures() {
    let hits = json!([hit("a", 0.9, "hello", "en"), hit("b", 0.8, "hallo", "de")]);
    let server = server(true, hits).await;
    let store = store(&server)
        .with_filter(ElasticFilter::new().is_in("lang", ["en", "de"]))
        .with_num_candidates(50);
    let found = store.similarity_search("hello", 1, None).await.unwrap();
    assert_eq!(found.len(), 1);
    assert_eq!(found[0].document.id.as_deref(), Some("a"));
    assert_eq!(found[0].document.page_content, "hello");
    assert_eq!(found[0].document.metadata["lang"], "en");
    assert_eq!(found[0].score, 0.9);

    let german = |d: &Document| d.metadata["lang"] == "de";
    let found = store.similarity_search("hello", 1, Some(&german)).await.unwrap();
    assert_eq!(found[0].document.id.as_deref(), Some("b"));

    let sent: Vec<Value> = requests(&server, "POST", "/docs/_search")
        .await
        .iter()
        .map(|r| r.body_json().unwrap())
        .collect();
    let knn = &sent[0]["knn"];
    assert_eq!(knn["field"], "embedding");
    assert_eq!(knn["k"], 1);
    assert_eq!(knn["num_candidates"], 50);
    assert_eq!(knn["query_vector"].as_array().unwrap().len(), 4);
    assert_eq!(
        knn["filter"],
        json!({"bool": {"filter": [{"terms": {"metadata.lang": ["en", "de"]}}]}})
    );
    assert_eq!(sent[0]["size"], 1);
    assert_eq!(sent[0]["_source"], json!({"excludes": ["embedding"]}));
    assert_eq!(sent[1]["knn"]["k"], 4, "closure filters over-fetch");
}

#[tokio::test]
async fn hybrid_search_uses_an_rrf_retriever() {
    let server = server(true, json!([hit("a", 0.03, "hello", "en")])).await;
    let store = store(&server)
        .with_hybrid(ElasticHybrid { rank_constant: 20, rank_window_size: 10 })
        .with_query_filter(json!({"term": {"metadata.lang": "en"}}));
    store.similarity_search("hello world", 3, None).await.unwrap();
    store.search_by_vector(&[1.0, 0.0, 0.0, 0.0], 3, None).await.unwrap();
    let sent: Vec<Value> = requests(&server, "POST", "/docs/_search")
        .await
        .iter()
        .map(|r| r.body_json().unwrap())
        .collect();
    let rrf = &sent[0]["retriever"]["rrf"];
    assert_eq!(rrf["rank_constant"], 20);
    assert_eq!(rrf["rank_window_size"], 10);
    let lexical = &rrf["retrievers"][0]["standard"]["query"]["bool"];
    assert_eq!(lexical["must"]["match"]["text"], "hello world");
    assert_eq!(lexical["filter"], json!({"term": {"metadata.lang": "en"}}));
    assert_eq!(rrf["retrievers"][1]["knn"]["filter"], json!({"term": {"metadata.lang": "en"}}));
    assert!(sent[0].get("knn").is_none());
    // Searches by vector have no text, so they stay kNN.
    assert!(sent[1].get("retriever").is_none() && sent[1].get("knn").is_some());
}

#[tokio::test]
async fn returns_vectors_for_mmr() {
    let hits = json!([
        {"_id": "1", "_score": 0.99, "_source": {"text": "a", "metadata": {}},
         "fields": {"embedding": [1.0, 0.0, 0.0, 0.0]}},
        {"_id": "2", "_score": 0.98, "_source": {"text": "b", "metadata": {}, "embedding": [1.0, 0.01, 0.0, 0.0]}},
        {"_id": "3", "_score": 0.5, "_source": {"text": "c", "metadata": {}},
         "fields": {"embedding": [[0.0, 1.0, 0.0, 0.0]]}},
    ]);
    let server = server(true, hits).await;
    let store = store(&server);
    let found = store.similarity_search_with_vectors("a", 3, None).await.unwrap();
    assert_eq!(found.hits.len(), 3);
    assert_eq!(found.hits[1].vector, [1.0, 0.01, 0.0, 0.0]);
    assert_eq!(found.hits[2].vector, [0.0, 1.0, 0.0, 0.0]);
    let picked = store.max_marginal_relevance_search("a", 2, 3, 0.1, None).await.unwrap();
    let ids: Vec<_> = picked.iter().map(|d| d.document.id.clone().unwrap()).collect();
    assert_eq!(ids, ["1", "3"], "the near-duplicate is skipped");
    let sent: Value = requests(&server, "POST", "/docs/_search").await[0].body_json().unwrap();
    assert_eq!(sent["fields"], json!(["embedding"]));
    assert!(sent.get("_source").is_none());
}

#[tokio::test]
async fn deletes_with_bulk_and_ignores_unknown_ids() {
    let server = server(true, json!([])).await;
    let store = store(&server);
    store.delete(&["a".into(), String::new(), "b\"c".into()]).await.unwrap();
    store.delete(&[]).await.unwrap();
    let bulk = requests(&server, "POST", "/docs/_bulk").await;
    assert_eq!(bulk.len(), 1);
    assert_eq!(
        ndjson(&bulk[0]),
        [json!({"delete": {"_id": "a"}}), json!({"delete": {"_id": "b\"c"}})]
    );
    store.delete_index().await.unwrap();
    assert_eq!(requests(&server, "DELETE", "/docs").await.len(), 1);
}

#[tokio::test]
async fn deleting_from_a_missing_index_is_fine() {
    let server = MockServer::start().await;
    let reply = json!({"errors": true, "items": [{"delete": {"_id": "a", "status": 404,
        "error": {"type": "index_not_found_exception", "reason": "no such index"}}}]});
    Mock::given(method("POST"))
        .and(path("/docs/_bulk"))
        .respond_with(ResponseTemplate::new(200).set_body_json(reply))
        .mount(&server)
        .await;
    store(&server).delete(&["a".into()]).await.unwrap();
}

#[tokio::test]
async fn errors_hide_credentials() {
    const ENCODED: &str = "ZWxhc3RpYzpwdy1odW50ZXIyLXNlY3JldA==";
    let basic = ElasticAuth::Basic {
        username: "elastic".into(),
        password: SecretString::new("pw-hunter2-secret"),
    };
    for (auth, hidden) in
        [(ElasticAuth::ApiKey(KEY.into()), vec![KEY]), (basic, vec!["pw-hunter2-secret", ENCODED])]
    {
        let server = MockServer::start().await;
        let body = json!({"error": {"root_cause": [], "type": "security_exception",
            "reason": format!("unable to authenticate with {KEY} or pw-hunter2-secret or ZWxhc3RpYzpwdy1odW50ZXIyLXNlY3JldA==")},
            "status": 401});
        Mock::given(method("POST"))
            .and(path("/docs/_search"))
            .respond_with(ResponseTemplate::new(401).set_body_json(body))
            .mount(&server)
            .await;
        let mut config = HttpConfig::new(server.uri());
        config.retry = RetryPolicy::none();
        let store = ElasticVectorSearch::with_config(
            config,
            Some(auth),
            "docs",
            Arc::new(HashEmbeddings::new(4)),
        )
        .unwrap();
        let error = store.similarity_search("q", 2, None).await.unwrap_err();
        let text = format!("{error} {error:?}");
        assert!(matches!(error, Error::Provider { status: Some(401), .. }), "{text}");
        assert!(text.contains("security_exception"), "{text}");
        for secret in hidden {
            assert!(!text.contains(secret), "{text}");
        }
    }
}

#[tokio::test]
async fn basic_auth_sends_the_encoded_header() {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/docs/_search"))
        .and(header("authorization", "Basic ZWxhc3RpYzpjaGFuZ2VtZQ=="))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({"hits": {"hits": []}})))
        .expect(1)
        .mount(&server)
        .await;
    let auth = ElasticAuth::Basic { username: "elastic".into(), password: "changeme".into() };
    let store = ElasticVectorSearch::with_config(
        HttpConfig::new(server.uri()),
        Some(auth),
        "docs",
        Arc::new(HashEmbeddings::new(4)),
    )
    .unwrap();
    assert!(store.similarity_search("q", 1, None).await.unwrap().is_empty());
}

#[test]
fn rejects_bad_settings() {
    let embeddings = Arc::new(HashEmbeddings::new(2));
    for index in ["Docs", "../x", "a b", "_x", ""] {
        assert!(
            ElasticVectorSearch::new("http://localhost:9200", index, embeddings.clone()).is_err()
        );
    }
    assert!(ElasticVectorSearch::new("http://es.example.com", "docs", embeddings.clone()).is_err());
    let auth = ElasticAuth::ApiKey("k".into());
    assert!(ElasticVectorSearch::cloud("bad", auth, "docs", embeddings).is_err());
}

#[tokio::test]
async fn structured_filters_travel_as_a_knn_filter_list() {
    use langchain_core::structured_query::{
        Comparator, Comparison, FilterDirective, Operation, Operator, SelfQueryVectorStore,
    };

    let server = server(true, json!([hit("a", 0.9, "hello", "en")])).await;
    let filter: FilterDirective = Operation::new(
        Operator::And,
        vec![
            Comparison::new(Comparator::Eq, "lang", "en").into(),
            Comparison::new(Comparator::Lt, "year", 2020).into(),
        ],
    )
    .into();
    let filtered = Arc::new(store(&server)).with_structured_filter(&filter).unwrap();
    filtered.similarity_search("hello", 1, None).await.unwrap();
    let sent = requests(&server, "POST", "/docs/_search").await[0].body_json::<Value>().unwrap();
    assert_eq!(
        sent["knn"]["filter"],
        json!([{"bool": {"must": [
            {"term": {"metadata.lang.keyword": "en"}},
            {"range": {"metadata.year": {"lt": 2020}}},
        ]}}])
    );
}
