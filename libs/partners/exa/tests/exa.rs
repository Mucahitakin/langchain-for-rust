//! Exa retriever and tools against a local mock of the Exa API: request
//! bodies, auth, reply parsing and errors.
#![allow(clippy::unwrap_used)]

use langchain_core::utils::RetryPolicy;
use langchain_core::{Error, Retriever, SecretString, Tool};
use langchain_exa::{
    ExaFindSimilarResults, ExaSearchResults, ExaSearchRetriever, HttpConfig, Livecrawl,
};
use serde_json::{Value, json};
use wiremock::matchers::{body_json, header, method, path};
use wiremock::{Mock, MockServer, ResponseTemplate};

const KEY: &str = "exa-secret-key-0123";

fn config(server: &MockServer) -> HttpConfig {
    let mut config = HttpConfig::new(server.uri());
    config.retry = RetryPolicy::none();
    config
}

fn key() -> SecretString {
    SecretString::new(KEY)
}

fn reply() -> Value {
    json!({
        "requestId": "r",
        "resolvedSearchType": "neural",
        "results": [
            {"title": "Rust", "url": "https://rust-lang.org", "id": "https://rust-lang.org",
             "score": 0.9, "publishedDate": "2024-01-01", "author": null, "text": "Rust is fast",
             "highlights": ["fast"], "highlightScores": [0.5], "summary": "A language"},
            {"title": "Other", "url": "https://o.org", "id": "o", "text": null}
        ]
    })
}

#[tokio::test]
async fn retriever_sends_python_defaults_and_builds_documents() {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/search"))
        .and(header("x-api-key", KEY))
        .and(body_json(json!({
            "query": "rust",
            "numResults": 10,
            "type": "auto",
            "contents": {"text": true},
        })))
        .respond_with(ResponseTemplate::new(200).set_body_json(reply()))
        .expect(1)
        .mount(&server)
        .await;
    let retriever = ExaSearchRetriever::with_config(&key(), config(&server)).unwrap();
    let documents = retriever.retrieve("rust").await.unwrap();
    assert_eq!(documents.len(), 2);
    assert_eq!(documents[0].page_content, "Rust is fast");
    let metadata = &documents[0].metadata;
    assert_eq!(metadata["title"], "Rust");
    assert_eq!(metadata["published_date"], "2024-01-01");
    assert_eq!(metadata["author"], Value::Null);
    assert_eq!(metadata["highlights"], json!(["fast"]));
    assert_eq!(metadata["highlight_scores"], json!([0.5]));
    assert_eq!(metadata["summary"], "A language");
    let other = &documents[1];
    assert_eq!(other.page_content, "");
    assert_eq!(other.metadata["score"], Value::Null);
    assert!(!other.metadata.contains_key("summary"));
    assert!(!format!("{retriever:?}").contains(KEY));
}

#[tokio::test]
async fn retriever_sends_every_option() {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/search"))
        .and(body_json(json!({
            "query": "rust",
            "numResults": 3,
            "includeDomains": ["rust-lang.org"],
            "excludeDomains": ["x.com"],
            "startCrawlDate": "2024-01-01",
            "endCrawlDate": "2024-02-01",
            "startPublishedDate": "2023-01-01",
            "endPublishedDate": "2023-02-01",
            "useAutoprompt": true,
            "type": "deep",
            "contents": {
                "text": {"maxCharacters": 500},
                "highlights": {"numSentences": 2},
                "livecrawl": "fallback",
                "summary": {"query": "what"},
            },
        })))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({"results": []})))
        .expect(1)
        .mount(&server)
        .await;
    let retriever = ExaSearchRetriever::with_config(&key(), config(&server))
        .unwrap()
        .with_k(3)
        .with_include_domains(vec!["rust-lang.org".into()])
        .with_exclude_domains(vec!["x.com".into()])
        .with_start_crawl_date("2024-01-01")
        .with_end_crawl_date("2024-02-01")
        .with_start_published_date("2023-01-01")
        .with_end_published_date("2023-02-01")
        .with_use_autoprompt(true)
        .with_type("deep")
        .with_text_contents_options(json!({"max_characters": 500}))
        .unwrap()
        .with_highlights(json!({"num_sentences": 2}))
        .unwrap()
        .with_livecrawl(Livecrawl::Fallback)
        .with_summary(json!({"query": "what"}))
        .unwrap();
    assert!(retriever.retrieve("rust").await.unwrap().is_empty());
    let base = ExaSearchRetriever::with_config(&key(), config(&server)).unwrap();
    assert!(base.clone().with_text_contents_options(json!(false)).is_err());
    assert!(base.with_highlights(json!("yes")).is_err());
}

#[tokio::test]
async fn search_tool_defaults_to_limited_text_and_formats_like_exa_py() {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/search"))
        .and(header("x-api-key", KEY))
        .and(body_json(json!({
            "query": "rust",
            "numResults": 10,
            "contents": {"text": {"maxCharacters": 10_000}, "highlights": true},
        })))
        .respond_with(ResponseTemplate::new(200).set_body_json(reply()))
        .expect(1)
        .mount(&server)
        .await;
    let tool = ExaSearchResults::with_config(&key(), config(&server)).unwrap();
    assert_eq!(tool.definition().name, "exa_search_results_json");
    assert!(!tool.requires_approval());
    let parameters = &tool.definition().parameters;
    assert_eq!(parameters["required"], json!(["query"]));
    assert!(parameters["properties"].get("type").is_some());
    let text = tool.call(json!({"query": "rust", "highlights": true})).await.unwrap();
    assert!(
        text.starts_with(
            "Title: Rust\nURL: https://rust-lang.org\nID: https://rust-lang.org\nScore: 0.9\n\
             Published Date: 2024-01-01\nAuthor: None\nImage: None\n"
        ),
        "{text}"
    );
    assert!(text.contains("Text: Rust is fast\nSummary: A language\nHighlights: ['fast']\n"));
    assert!(text.contains("\n\nTitle: Other\n"));
    assert!(text.ends_with("\nResolved Search Type: neural"), "{text}");
    assert!(matches!(
        tool.call(json!({"query": "q", "type": "slow"})).await,
        Err(Error::InvalidInput(_))
    ));
    assert!(matches!(tool.call(json!({"q": "x"})).await, Err(Error::InvalidInput(_))));
}

#[tokio::test]
async fn find_similar_tool_sends_its_options() {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/findSimilar"))
        .and(body_json(json!({
            "url": "https://rust-lang.org",
            "numResults": 2,
            "excludeSourceDomain": true,
            "category": "company",
            "contents": {"summary": true, "livecrawl": "never"},
        })))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({"results": []})))
        .expect(1)
        .mount(&server)
        .await;
    let tool = ExaFindSimilarResults::with_config(&key(), config(&server)).unwrap();
    assert_eq!(tool.definition().name, "exa_find_similar_results_json");
    let text = tool
        .call(json!({
            "url": "https://rust-lang.org",
            "num_results": 2,
            "exclude_source_domain": true,
            "category": "company",
            "summary": true,
            "livecrawl": "never",
        }))
        .await
        .unwrap();
    assert_eq!(text, "");
}

#[tokio::test]
async fn errors_reach_the_model_without_the_key() {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/search"))
        .respond_with(
            ResponseTemplate::new(401).set_body_json(json!({"error": format!("bad key {KEY}")})),
        )
        .mount(&server)
        .await;
    let tool = ExaSearchResults::with_config(&key(), config(&server)).unwrap();
    let error = tool.call(json!({"query": "q"})).await.unwrap_err();
    let shown = format!("{error} {error:?}");
    assert!(matches!(error, Error::Tool(_)), "{shown}");
    assert!(shown.contains("401") && !shown.contains(KEY), "{shown}");
    let retriever = ExaSearchRetriever::with_config(&key(), config(&server)).unwrap();
    let error = retriever.retrieve("q").await.unwrap_err();
    assert!(matches!(error, Error::Provider { status: Some(401), .. }));
    assert!(!format!("{error:?}").contains(KEY));
    assert!(matches!(
        ExaSearchResults::with_config(&SecretString::new(""), config(&server)),
        Err(Error::Config(_))
    ));
}
