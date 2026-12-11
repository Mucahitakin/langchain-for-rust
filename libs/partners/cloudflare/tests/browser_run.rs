//! Cloudflare Browser Run loader and tool against a local mock of the
//! Browser Rendering REST API.
#![allow(clippy::unwrap_used)]

use std::time::Duration;

use langchain_cloudflare::{
    BrowserRunLoaderMode, BrowserRunOptions, BrowserRunToolMode, CloudflareBrowserRunLoader,
    CloudflareBrowserRunTool, HttpConfig,
};
use langchain_core::utils::RetryPolicy;
use langchain_core::{BaseLoader, Error, SecretString, Tool};
use serde_json::{Map, Value, json};
use wiremock::matchers::{body_json, header, method, path, query_param, query_param_is_missing};
use wiremock::{Mock, MockServer, ResponseTemplate};

const BASE: &str = "/accounts/acc1/browser-rendering";

fn config(server: &MockServer) -> HttpConfig {
    let mut config = HttpConfig::new(server.uri());
    config.retry = RetryPolicy::none();
    config
}

fn token() -> SecretString {
    SecretString::new("cf-token-123")
}

fn object(value: Value) -> Map<String, Value> {
    value.as_object().unwrap().clone()
}

#[tokio::test]
async fn loader_markdown_content_and_scrape() {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path(format!("{BASE}/markdown")))
        .and(query_param("browser", "kitesurf"))
        .and(header("authorization", "Bearer cf-token-123"))
        .and(body_json(json!({"url": "https://a", "viewport": {"width": 800}})))
        .respond_with(
            ResponseTemplate::new(200).set_body_json(json!({"success": true, "result": "# A"})),
        )
        .expect(1)
        .mount(&server)
        .await;
    let options = BrowserRunOptions {
        viewport: Some(object(json!({"width": 800}))),
        ..BrowserRunOptions::default()
    };
    let loader = CloudflareBrowserRunLoader::with_config(
        vec!["https://a".into()],
        "acc1",
        &token(),
        BrowserRunLoaderMode::Markdown,
        config(&server),
    )
    .unwrap()
    .with_options(options)
    .with_browser(Some("kitesurf"))
    .unwrap();
    let docs = loader.load().await.unwrap();
    assert_eq!(docs[0].page_content, "# A");
    assert_eq!(
        Value::Object(docs[0].metadata.clone()),
        json!({"source": "https://a", "mode": "markdown"})
    );

    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path(format!("{BASE}/scrape")))
        .and(body_json(json!({"url": "https://a", "elements": [{"selector": "body"}]})))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({"success": true, "result": [
            {"selector": "body", "results": [{"text": "x"}, {"text": "y"}]}
        ]})))
        .mount(&server)
        .await;
    Mock::given(method("POST"))
        .and(path(format!("{BASE}/content")))
        .respond_with(
            ResponseTemplate::new(200).set_body_json(
                json!({"success": false, "errors": [{"code": 7, "message": "bad"}]}),
            ),
        )
        .mount(&server)
        .await;
    let scrape = CloudflareBrowserRunLoader::with_config(
        vec!["https://a".into()],
        "acc1",
        &token(),
        BrowserRunLoaderMode::Scrape,
        config(&server),
    )
    .unwrap()
    .with_elements(Vec::new());
    let docs = scrape.load().await.unwrap();
    assert_eq!(docs[0].page_content, "x\ny");
    assert_eq!(docs[0].metadata["selector"], "body");
    let content = CloudflareBrowserRunLoader::with_config(
        vec!["https://a".into()],
        "acc1",
        &token(),
        BrowserRunLoaderMode::Content,
        config(&server),
    )
    .unwrap();
    let error = content.load().await.unwrap_err();
    assert_eq!(error.to_string(), "Browser Run API error: [{'code': 7, 'message': 'bad'}]");
}

#[tokio::test]
async fn loader_crawl_polls_and_pages() {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path(format!("{BASE}/crawl")))
        .and(body_json(json!({
            "url": "https://a",
            "limit": 3,
            "depth": 2,
            "formats": ["markdown"],
            "render": false
        })))
        .respond_with(
            ResponseTemplate::new(200).set_body_json(json!({"success": true, "result": "job1"})),
        )
        .expect(1)
        .mount(&server)
        .await;
    Mock::given(method("GET"))
        .and(path(format!("{BASE}/crawl/job1")))
        .and(query_param_is_missing("cursor"))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({"result": {
            "status": "completed",
            "cursor": 5,
            "records": [{"status": "completed", "url": "https://a", "markdown": "one", "metadata": {"title": "A", "status": 200}}]
        }})))
        .expect(2)
        .mount(&server)
        .await;
    Mock::given(method("GET"))
        .and(path(format!("{BASE}/crawl/job1")))
        .and(query_param("cursor", "5"))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({"result": {
            "status": "completed",
            "cursor": 5,
            "records": [{"status": "completed", "url": "https://a/b", "html": "<p>two</p>"}]
        }})))
        .expect(1)
        .mount(&server)
        .await;
    let loader = CloudflareBrowserRunLoader::with_config(
        vec!["https://a".into()],
        "acc1",
        &token(),
        BrowserRunLoaderMode::Crawl,
        config(&server),
    )
    .unwrap()
    .with_crawl_limit(3)
    .with_crawl_options(object(json!({"render": false})))
    .with_crawl_poll_interval(Duration::from_millis(1));
    let docs = loader.load().await.unwrap();
    assert_eq!(docs.len(), 2);
    assert_eq!(
        Value::Object(docs[0].metadata.clone()),
        json!({"source": "https://a", "mode": "crawl", "title": "A", "status_code": 200})
    );
    assert_eq!(docs[1].page_content, "<p>two</p>");
}

#[tokio::test]
async fn tool_modes_format_like_python() {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path(format!("{BASE}/links")))
        .respond_with(
            ResponseTemplate::new(200)
                .set_body_json(json!({"success": true, "result": ["https://a/1", "https://a/2"]})),
        )
        .mount(&server)
        .await;
    Mock::given(method("POST"))
        .and(path(format!("{BASE}/accessibilityTree")))
        .and(body_json(json!({"url": "https://a", "interestingOnly": true})))
        .respond_with(
            ResponseTemplate::new(200)
                .set_body_json(json!({"success": true, "result": {"role": "é", "children": []}})),
        )
        .mount(&server)
        .await;
    Mock::given(method("POST"))
        .and(path(format!("{BASE}/screenshot")))
        .respond_with(
            ResponseTemplate::new(200)
                .insert_header("content-type", "image/png")
                .set_body_bytes(b"PNG".to_vec()),
        )
        .mount(&server)
        .await;
    Mock::given(method("POST"))
        .and(path(format!("{BASE}/pdf")))
        .respond_with(
            ResponseTemplate::new(200).set_body_json(json!({"success": true, "result": null})),
        )
        .mount(&server)
        .await;
    let tool = |mode| {
        CloudflareBrowserRunTool::with_config("acc1", &token(), mode, config(&server)).unwrap()
    };
    let links = tool(BrowserRunToolMode::Links);
    assert_eq!(links.definition().name, "cloudflare_browser_run_links");
    assert_eq!(links.call(json!({"url": "https://a"})).await.unwrap(), "https://a/1\nhttps://a/2");
    let tree =
        tool(BrowserRunToolMode::AccessibilityTree).with_accessibility_tree_interesting_only(true);
    assert_eq!(
        tree.call(json!({"url": "https://a"})).await.unwrap(),
        "{\n  \"role\": \"\\u00e9\",\n  \"children\": []\n}"
    );
    assert_eq!(
        tool(BrowserRunToolMode::Screenshot).call(json!("https://a")).await.unwrap(),
        "UE5H"
    );
    let error = tool(BrowserRunToolMode::Pdf).call(json!({"url": "https://a"})).await.unwrap_err();
    assert_eq!(
        error.to_string(),
        "Browser Run returned application/json instead of binary data: {'success': True, 'result': None}"
    );
    assert!(matches!(
        tool(BrowserRunToolMode::Markdown).call(json!({"u": 1})).await,
        Err(Error::InvalidInput(_))
    ));
}

#[test]
fn needs_account_and_token() {
    let error =
        CloudflareBrowserRunTool::new("", &token(), BrowserRunToolMode::Markdown).unwrap_err();
    assert!(error.to_string().contains("A Cloudflare account ID must be provided"));
    let error =
        CloudflareBrowserRunTool::new("acc1", &SecretString::new(""), BrowserRunToolMode::Markdown)
            .unwrap_err();
    assert!(error.to_string().contains("Browser Rendering – Edit permission"));
}
