//! The Tavily retriever against a local mock of the Tavily API.

#![cfg(feature = "tavily")]
#![allow(clippy::unwrap_used)]

use langchain_community::HttpConfig;
use langchain_community::retrievers::{TavilySearchApiRetriever, TavilySearchDepth};
use langchain_core::Retriever;
use langchain_core::utils::RetryPolicy;
use serde_json::{Value, json};
use wiremock::matchers::{body_partial_json, header, method, path};
use wiremock::{Mock, MockServer, ResponseTemplate};

fn config(server: &MockServer) -> HttpConfig {
    let mut config = HttpConfig::new(server.uri());
    config.retry = RetryPolicy::none();
    config
}

const KEY: &str = "tvly-secret-key-0123";

fn reply() -> Value {
    json!({
        "query": "q",
        "answer": "Tokio is an async runtime.",
        "images": [],
        "results": [
            {"title": "Tokio", "url": "https://tokio.rs", "content": "snippet one",
             "raw_content": "full page one", "score": 0.9},
            {"title": "Docs", "url": "https://docs.rs/tokio", "content": "snippet two",
             "raw_content": null, "score": 0.5},
        ],
    })
}

#[tokio::test]
async fn sends_options_and_builds_documents() {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/search"))
        .and(header("authorization", format!("Bearer {KEY}").as_str()))
        .and(body_partial_json(json!({
            "query": "what is tokio",
            "search_depth": "advanced",
            "max_results": 2,
            "include_domains": ["tokio.rs", "docs.rs"],
            "exclude_domains": ["example.com"],
            "include_answer": true,
            "include_raw_content": true,
        })))
        .respond_with(ResponseTemplate::new(200).set_body_json(reply()))
        .mount(&server)
        .await;
    let retriever = TavilySearchApiRetriever::with_config(&KEY.into(), config(&server))
        .unwrap()
        .with_max_results(2)
        .with_search_depth(TavilySearchDepth::Advanced)
        .with_include_domains(["tokio.rs", "docs.rs"])
        .with_exclude_domains(["example.com"])
        .with_answer(true)
        .with_raw_content(true);
    let documents = retriever.retrieve("what is tokio").await.unwrap();
    assert_eq!(documents.len(), 3);
    assert_eq!(documents[0].page_content, "full page one");
    assert_eq!(documents[0].metadata["source"], "https://tokio.rs");
    assert_eq!(documents[0].metadata["title"], "Tokio");
    assert_eq!(documents[0].metadata["score"], 0.9);
    // Without raw content, the snippet is used.
    assert_eq!(documents[1].page_content, "snippet two");
    assert_eq!(documents[2].page_content, "Tokio is an async runtime.");
    assert_eq!(documents[2].metadata["title"], "Suggested Answer");
}

#[tokio::test]
async fn errors_do_not_leak_the_key() {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/search"))
        .respond_with(
            ResponseTemplate::new(401)
                .set_body_json(json!({"detail": {"error": format!("Unauthorized: {KEY}")}})),
        )
        .mount(&server)
        .await;
    let retriever = TavilySearchApiRetriever::with_config(&KEY.into(), config(&server)).unwrap();
    let error = retriever.retrieve("q").await.unwrap_err().to_string();
    assert!(error.contains("401"), "{error}");
    assert!(!error.contains(KEY), "{error}");
    assert!(retriever.retrieve("  ").await.is_err());
}
