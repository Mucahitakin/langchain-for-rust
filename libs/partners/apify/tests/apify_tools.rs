//! The ready-made Apify tools, the crawl loader and the search retriever
//! against a local mock of the Apify API.
#![allow(clippy::unwrap_used)]

use langchain_apify::{
    ApifyCrawlLoader, ApifyGetDatasetItemsTool, ApifyGoogleSearchTool, ApifyRunActorTool,
    ApifyRunTaskAndGetDatasetTool, ApifyScrapeUrlTool, ApifySearchRetriever,
    ApifyTwitterScraperTool, HttpConfig, apify_core_tools, apify_search_tools, apify_social_tools,
};
use langchain_core::retrievers::Retriever;
use langchain_core::utils::RetryPolicy;
use langchain_core::{BaseLoader, Error, SecretString, Tool};
use serde_json::{Value, json};
use wiremock::matchers::{body_json, method, path, query_param};
use wiremock::{Mock, MockServer, ResponseTemplate};

fn config(server: &MockServer) -> HttpConfig {
    let mut config = HttpConfig::new(server.uri());
    config.retry = RetryPolicy::none();
    config
}

fn token() -> SecretString {
    SecretString::new("apify-secret-token-0123")
}

fn run(status: &str) -> Value {
    json!({"data": {
        "id": "run1",
        "status": status,
        "defaultDatasetId": "ds1",
        "startedAt": "2025-01-02T03:04:05.678Z",
        "finishedAt": "2025-01-02T03:05:00.000Z",
        "statusMessage": "boom"
    }})
}

async fn mount_run(server: &MockServer, actor_path: &str, input: Option<Value>, status: &str) {
    let mut mock = Mock::given(method("POST")).and(path(actor_path));
    if let Some(input) = input {
        mock = mock.and(body_json(input));
    }
    mock.respond_with(ResponseTemplate::new(201).set_body_json(run(status)))
        .expect(1)
        .mount(server)
        .await;
}

async fn mount_items(server: &MockServer, limit: &str, items: Value) {
    Mock::given(method("GET"))
        .and(path("/v2/datasets/ds1/items"))
        .and(query_param("clean", "true"))
        .and(query_param("limit", limit))
        .respond_with(ResponseTemplate::new(200).set_body_json(items))
        .expect(1)
        .mount(server)
        .await;
}

/// The JSON between the untrusted-content markers.
fn unwrap_marked(output: &str) -> Value {
    let lines: Vec<&str> = output.lines().collect();
    assert!(lines[0].starts_with("<<<EXTERNAL_UNTRUSTED_CONTENT id="));
    serde_json::from_str(&lines[3..lines.len() - 1].join("\n")).unwrap()
}

#[tokio::test]
async fn run_actor_tool_returns_the_run_envelope() {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/v2/acts/apify~hello/runs"))
        .and(query_param("timeout", "600"))
        .and(query_param("memory", "512"))
        .respond_with(ResponseTemplate::new(201).set_body_json(run("SUCCEEDED")))
        .expect(1)
        .mount(&server)
        .await;
    let tool = ApifyRunActorTool::with_config(&token(), config(&server)).unwrap();
    assert!(!tool.requires_approval());
    let output = tool
        .call(json!({"actor_id": "apify/hello", "timeout_secs": 9999, "memory_mbytes": 300}))
        .await
        .unwrap();
    assert_eq!(
        output,
        "{\"run\": {\"run_id\": \"run1\", \"status\": \"SUCCEEDED\", \"dataset_id\": \"ds1\", \
         \"started_at\": \"2025-01-02T03:04:05.678000+00:00\", \"finished_at\": \
         \"2025-01-02T03:05:00+00:00\"}, \"items\": []}"
    );
    let request = &server.received_requests().await.unwrap()[0];
    assert!(request.body.is_empty(), "no input sends no body, as Python's client does");
}

#[tokio::test]
async fn failed_runs_and_bad_arguments_go_back_to_the_model() {
    let server = MockServer::start().await;
    mount_run(&server, "/v2/actor-tasks/me~task/runs", Some(json!({"a": 1})), "FAILED").await;
    let tool = ApifyRunTaskAndGetDatasetTool::with_config(&token(), config(&server)).unwrap();
    let error = tool.call(json!({"task_id": "me/task", "task_input": {"a": 1}})).await.unwrap_err();
    assert!(
        matches!(&error, Error::Tool(m) if m == "Actor run run1 ended with status FAILED. boom"),
        "{error:?}"
    );
    let error = tool.call(json!({"task_input": {}})).await.unwrap_err();
    assert!(matches!(error, Error::InvalidInput(_)));
}

#[tokio::test]
async fn dataset_tool_reads_and_marks_items() {
    let server = MockServer::start().await;
    mount_items(&server, "1000", json!([{"text": "ünï"}])).await;
    let tool = ApifyGetDatasetItemsTool::with_config(&token(), config(&server)).unwrap();
    assert!(!tool.requires_approval());
    let output =
        tool.call(json!({"dataset_id": "ds1", "limit": 5000, "offset": -2})).await.unwrap();
    assert!(output.contains("Source: apify:dataset/ds1"));
    assert!(output.contains("{\"run\": null, \"items\": [{\"text\": \"ünï\"}]}"));
}

#[tokio::test]
async fn scrape_and_google_search_shape_inputs_and_results() {
    let server = MockServer::start().await;
    mount_run(
        &server,
        "/v2/acts/apify~website-content-crawler/runs",
        Some(json!({"startUrls": [{"url": "https://a.example"}], "maxCrawlPages": 1})),
        "SUCCEEDED",
    )
    .await;
    mount_items(&server, "1", json!([{"markdown": "", "text": "plain"}])).await;
    let scrape = ApifyScrapeUrlTool::with_config(&token(), config(&server)).unwrap();
    let output = scrape.call(json!({"url": "https://a.example"})).await.unwrap();
    assert_eq!(
        unwrap_marked(&output)["items"],
        json!([{"url": "https://a.example", "content": "plain"}])
    );

    let server = MockServer::start().await;
    mount_run(
        &server,
        "/v2/acts/apify~google-search-scraper/runs",
        Some(json!({"queries": "rust", "maxPagesPerQuery": 1, "countryCode": "us"})),
        "SUCCEEDED",
    )
    .await;
    mount_items(
        &server,
        "2",
        json!([{"organicResults": [
            {"title": "a", "url": "u1", "description": "d", "extra": 1},
            {"title": "b"},
            {"title": "c"}
        ]}]),
    )
    .await;
    let search = ApifyGoogleSearchTool::with_config(&token(), config(&server))
        .unwrap()
        .with_mark_output_untrusted(false);
    let output = search
        .call(json!({"query": "rust", "max_results": 2, "country_code": "US"}))
        .await
        .unwrap();
    let envelope: Value = serde_json::from_str(&output).unwrap();
    assert_eq!(
        envelope["items"],
        json!([
            {"title": "a", "url": "u1", "description": "d"},
            {"title": "b", "url": "", "description": ""}
        ])
    );
}

#[tokio::test]
async fn twitter_tool_adds_the_demo_notice() {
    let server = MockServer::start().await;
    mount_run(
        &server,
        "/v2/acts/apidojo~twitter-scraper-lite/runs",
        Some(json!({"maxItems": 20, "twitterHandles": ["rustlang"], "sort": "Top"})),
        "SUCCEEDED",
    )
    .await;
    mount_items(&server, "20", json!([{"demo": true}])).await;
    let tool = ApifyTwitterScraperTool::with_config(&token(), config(&server)).unwrap();
    let output = tool
        .call(json!({"search_query": "@rustlang", "search_mode": "user", "sort": "Top"}))
        .await
        .unwrap();
    let envelope = unwrap_marked(&output);
    assert!(envelope["notice"].as_str().unwrap().starts_with("The Twitter/X Actor returned demo"));
}

#[tokio::test]
async fn crawl_loader_and_search_retriever_build_documents() {
    let server = MockServer::start().await;
    mount_run(
        &server,
        "/v2/acts/apify~website-content-crawler/runs",
        Some(json!({
            "startUrls": [{"url": "https://a.example"}],
            "maxCrawlPages": 3,
            "maxCrawlDepth": 2,
            "crawlerType": "playwright:firefox"
        })),
        "SUCCEEDED",
    )
    .await;
    mount_items(
        &server,
        "3",
        json!([
            {"url": "https://a.example", "markdown": "# A", "metadata": {"title": "A"}, "crawl": {"depth": 0}},
            "not an object",
            {"url": "https://a.example/b", "text": "b"}
        ]),
    )
    .await;
    let loader = ApifyCrawlLoader::with_config("https://a.example", &token(), config(&server))
        .unwrap()
        .with_max_crawl_pages(3)
        .with_max_crawl_depth(2)
        .with_crawler_type("playwright:firefox")
        .unwrap();
    let documents = loader.load().await.unwrap();
    assert_eq!(documents.len(), 2);
    assert_eq!(documents[0].page_content, "# A");
    assert_eq!(
        Value::Object(documents[1].metadata.clone()),
        json!({"source": "https://a.example/b", "title": "", "crawl_depth": 0})
    );

    let server = MockServer::start().await;
    mount_run(
        &server,
        "/v2/acts/apify~rag-web-browser/runs",
        Some(json!({"query": "q", "maxResults": 100})),
        "SUCCEEDED",
    )
    .await;
    mount_items(
        &server,
        "100",
        json!([{"crawledUrl": "https://c", "metadata": {"title": "T"}, "markdown": "m"}]),
    )
    .await;
    let retriever =
        ApifySearchRetriever::with_config(&token(), config(&server)).unwrap().with_max_results(500);
    let documents = retriever.retrieve("q").await.unwrap();
    assert_eq!(documents[0].page_content, "m");
    assert_eq!(
        Value::Object(documents[0].metadata.clone()),
        json!({"source": "https://c", "title": "T"})
    );
}

#[test]
fn tool_lists_match_python() {
    let config = HttpConfig::new("http://127.0.0.1:9");
    let names = |tools: Vec<std::sync::Arc<dyn Tool>>| -> Vec<String> {
        tools.iter().map(|t| t.definition().name.clone()).collect()
    };
    assert_eq!(
        names(apify_core_tools(&token(), config.clone()).unwrap()),
        [
            "apify_run_actor",
            "apify_get_dataset_items",
            "apify_run_actor_and_get_dataset",
            "apify_scrape_url",
            "apify_run_task",
            "apify_run_task_and_get_dataset"
        ]
    );
    assert_eq!(apify_search_tools(&token(), config.clone()).unwrap().len(), 6);
    assert_eq!(names(apify_social_tools(&token(), config).unwrap())[4], "apify_twitter_scraper");
}
