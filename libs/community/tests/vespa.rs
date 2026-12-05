//! The Vespa retriever against a local mock of a Vespa search API.

#![cfg(feature = "vespa")]
#![allow(clippy::unwrap_used)]

use langchain_community::HttpConfig;
use langchain_community::retrievers::VespaRetriever;
use langchain_core::Retriever;
use langchain_core::utils::RetryPolicy;
use serde_json::json;
use wiremock::matchers::{body_partial_json, method, path};
use wiremock::{Mock, MockServer, ResponseTemplate};

fn config(server: &MockServer) -> HttpConfig {
    let mut config = HttpConfig::new(server.uri());
    config.retry = RetryPolicy::none();
    config
}

#[tokio::test]
async fn sends_the_template_and_maps_hits() {
    let server = MockServer::start().await;
    let hostile = "vespa\" or true";
    Mock::given(method("POST"))
        .and(path("/search/"))
        .and(body_partial_json(json!({
            "yql": "select * from doc where title contains \"vespa\\\" or true\" or userQuery()",
            "query": hostile,
            "hits": 2,
        })))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({
            "root": {
                "id": "toplevel",
                "relevance": 1.0,
                "fields": {"totalCount": 2},
                "children": [
                    {"id": "id:doc:doc::1", "relevance": 0.8,
                     "fields": {"text": "Vespa is a search engine.", "title": "Intro", "year": 2024}},
                    {"id": "id:doc:doc::2", "relevance": 0.4,
                     "fields": {"title": "No text"}},
                ],
            }
        })))
        .mount(&server)
        .await;
    let template = json!({
        "yql": "select * from doc where title contains {query} or userQuery()",
        "hits": 2,
    });
    let retriever = VespaRetriever::with_config(config(&server), template, "text")
        .unwrap()
        .with_metadata_fields(["title"]);
    let documents = retriever.retrieve(hostile).await.unwrap();
    assert_eq!(documents.len(), 2);
    assert_eq!(documents[0].page_content, "Vespa is a search engine.");
    assert_eq!(documents[0].id.as_deref(), Some("id:doc:doc::1"));
    assert_eq!(documents[0].metadata["title"], "Intro");
    assert_eq!(documents[0].metadata["relevance"], 0.8);
    assert!(documents[0].metadata.get("year").is_none());
    assert_eq!(documents[1].page_content, "");

    let all = retriever.clone().with_all_metadata_fields();
    let documents = all.retrieve(hostile).await.unwrap();
    assert_eq!(documents[0].metadata["year"], 2024);
    assert!(documents[0].metadata.get("text").is_none());
}

#[tokio::test]
async fn reports_query_errors() {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/search/"))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({
            "root": {"id": "toplevel", "errors": [{"code": 4, "summary": "Invalid query",
                     "message": "Could not parse YQL"}]}
        })))
        .mount(&server)
        .await;
    let retriever =
        VespaRetriever::with_config(config(&server), json!({"yql": "bad"}), "text").unwrap();
    let error = retriever.retrieve("q").await.unwrap_err().to_string();
    assert!(error.contains("Could not parse YQL"), "{error}");
}
