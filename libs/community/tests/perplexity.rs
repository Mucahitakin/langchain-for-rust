//! Perplexity against a local server.

#![cfg(feature = "perplexity")]
#![allow(clippy::unwrap_used)]

mod common;

use common::*;
use langchain_community::HttpConfig;
use langchain_community::chat_models::ChatPerplexity;
use langchain_community::chat_models::perplexity::{
    SearchContextSize, SearchMode, SearchRecency, citations, related_questions, response_fields,
    search_results,
};
use langchain_core::utils::OutputSchema;
use langchain_core::*;
use serde_json::json;
use wiremock::ResponseTemplate;

fn model(server: &wiremock::MockServer) -> ChatPerplexity {
    ChatPerplexity::with_config("sonar", &KEY.into(), HttpConfig::new(server.uri())).unwrap()
}

fn sourced_reply() -> ResponseTemplate {
    let mut body =
        completion_json(json!({"role": "assistant", "content": "Oslo is sunny [1][2]."}), "stop");
    body["citations"] = json!(["https://a.example/1", "https://b.example/2"]);
    body["search_results"] = json!([
        {"title": "A", "url": "https://a.example/1", "date": "2026-11-30", "snippet": "sun"},
        {"title": "B", "url": "https://b.example/2", "date": null},
        {"title": "no url"}
    ]);
    body["related_questions"] = json!(["And tomorrow?"]);
    ResponseTemplate::new(200).set_body_json(body)
}

#[tokio::test]
async fn replies_with_citations_and_search_options() {
    let server = serve("/chat/completions", Some(KEY), sourced_reply()).await;
    let model = model(&server)
        .with_search_domain_filter(["a.example", "-c.example"])
        .unwrap()
        .with_search_recency_filter(SearchRecency::Week)
        .unwrap()
        .with_search_mode(SearchMode::Academic)
        .unwrap()
        .with_search_after_date_filter("01/01/2026")
        .unwrap()
        .with_search_context_size(SearchContextSize::High)
        .unwrap()
        .with_return_related_questions(true)
        .unwrap()
        .with_return_images(false)
        .unwrap();
    assert_eq!(model.provider(), "perplexity");
    assert!(model.supports_native_structured_output());
    assert!(model.supports_media("image/*"));

    let reply = model.generate(&ask("Weather in Oslo?").with_max_tokens(64)).await.unwrap();
    assert_eq!(reply.text(), "Oslo is sunny [1][2].");
    assert_eq!(citations(&reply), ["https://a.example/1", "https://b.example/2"]);
    let results = search_results(&reply);
    assert_eq!(results.len(), 2);
    assert_eq!(results[0].title, "A");
    assert_eq!(results[0].date.as_deref(), Some("2026-11-30"));
    assert_eq!(results[0].snippet.as_deref(), Some("sun"));
    assert_eq!(results[1].url, "https://b.example/2");
    assert_eq!(results[1].date, None);
    assert_eq!(related_questions(&reply), ["And tomorrow?"]);
    assert!(response_fields(&reply).unwrap().get("images").is_none());

    let body = sent(&server, 0).await;
    assert_eq!(body["max_tokens"], 64);
    assert_eq!(body["search_domain_filter"], json!(["a.example", "-c.example"]));
    assert_eq!(body["search_recency_filter"], "week");
    assert_eq!(body["search_mode"], "academic");
    assert_eq!(body["search_after_date_filter"], "01/01/2026");
    assert_eq!(body["web_search_options"], json!({"search_context_size": "high"}));
    assert_eq!(body["return_related_questions"], true);
    assert_eq!(body["return_images"], false);

    // The sources stay out of the next request.
    let followup =
        ChatRequest::new(vec![Message::human("q"), Message::Ai(reply), Message::human("more")]);
    model.generate(&followup).await.unwrap();
    let body = sent(&server, 1).await;
    assert_eq!(
        body["messages"][1],
        json!({"role": "assistant", "content": "Oslo is sunny [1][2]."})
    );
}

#[tokio::test]
async fn replies_without_sources() {
    let server = serve("/chat/completions", Some(KEY), text_reply("Hi there")).await;
    let model = model(&server).with_disable_search(true).unwrap();
    let body = check_reply(&model, &server, 0).await;
    assert_eq!(body["disable_search"], true);
    let reply = model.generate(&ask("Hi")).await.unwrap();
    assert!(citations(&reply).is_empty());
    assert!(search_results(&reply).is_empty());
    assert_eq!(reply.content, vec![ContentBlock::text("Hi there")]);
}

#[tokio::test]
async fn streams_citations() {
    let mut first = delta(json!({"role": "assistant", "content": "Sunny"}), None);
    first["citations"] = json!(["https://a.example/1"]);
    let mut last = delta(json!({"content": " [1]."}), Some("stop"));
    last["citations"] = json!(["https://a.example/1"]);
    last["search_results"] = json!([{"title": "A", "url": "https://a.example/1"}]);
    last["usage"] = json!({"prompt_tokens": 3, "completion_tokens": 2, "total_tokens": 5});
    let server = serve("/chat/completions", Some(KEY), sse(&[first, last])).await;
    let stream = model(&server).stream(&ask("Hi")).await.unwrap();
    let reply = language_models::collect_stream(stream).await.unwrap();
    assert_eq!(reply.text(), "Sunny [1].");
    assert_eq!(citations(&reply), ["https://a.example/1"]);
    assert_eq!(search_results(&reply)[0].title, "A");
    assert_eq!(reply.usage.unwrap().total(), 5);
    assert!(sent(&server, 0).await.get("stream_options").is_none());
}

#[tokio::test]
async fn streams_citations_sent_after_the_finish() {
    let finish = delta(json!({"content": "Sunny."}), Some("stop"));
    let mut late = json!({"id": "r", "model": "served-model", "choices": []});
    late["citations"] = json!(["https://late.example"]);
    let server = serve("/chat/completions", Some(KEY), sse(&[finish, late])).await;
    let stream = model(&server).stream(&ask("Hi")).await.unwrap();
    let reply = language_models::collect_stream(stream).await.unwrap();
    assert_eq!(reply.text(), "Sunny.");
    assert_eq!(citations(&reply), ["https://late.example"]);
}

#[tokio::test]
async fn streams() {
    let server = serve("/chat/completions", Some(KEY), text_stream()).await;
    check_stream(&model(&server), &server, 0).await;
}

#[tokio::test]
async fn sends_json_schema() {
    let server = serve("/chat/completions", Some(KEY), text_reply("{}")).await;
    let schema = OutputSchema { name: "out".into(), schema: json!({"type": "object"}) };
    model(&server).generate(&ask("Hi").with_output_schema(schema)).await.unwrap();
    let body = sent(&server, 0).await;
    assert_eq!(body["response_format"]["json_schema"]["schema"], json!({"type": "object"}));
}

#[tokio::test]
async fn structured_output_sends_python_payload() {
    use langchain_core::language_models::{
        StructuredOutputOptions, StructuredSchema, with_structured_output,
    };
    use langchain_core::runnables::Runnable;
    let server = serve("/chat/completions", Some(KEY), text_reply("{\"a\": 1}")).await;
    let schema = json!({"title": "A", "type": "object", "properties": {"a": {"type": "integer"}}});
    let structured = with_structured_output::<serde_json::Value>(
        std::sync::Arc::new(model(&server)),
        StructuredSchema::from_value(schema).unwrap(),
        // Every method is JSON schema; `strict` is dropped.
        StructuredOutputOptions::default().strict(true),
    )
    .unwrap();
    let parsed = structured.invoke(vec![Message::human("Hi")]).await.unwrap();
    assert_eq!(parsed, Some(json!({"a": 1})));
    let body = sent(&server, 0).await;
    assert_eq!(
        body["response_format"],
        json!({"type": "json_schema", "json_schema": {"schema": {
            "title": "A", "type": "object", "properties": {"a": {"type": "integer"}}
        }}})
    );
}

#[tokio::test]
async fn refuses_tools_before_sending() {
    let server = serve("/chat/completions", Some(KEY), text_reply("x")).await;
    let model = model(&server);
    let request = ask("Hi").with_tools(vec![tool()]);
    assert!(matches!(model.generate(&request).await, Err(Error::InvalidInput(_))));
    assert!(matches!(model.stream(&request).await, Err(Error::InvalidInput(_))));
    assert!(server.received_requests().await.unwrap().is_empty());
}

#[tokio::test]
async fn errors_hide_the_key() {
    let server = serve("/chat/completions", None, unauthorized()).await;
    check_error_hides_key(&model(&server), "perplexity").await;
}

#[tokio::test]
async fn running_stream_usage_totals_are_summed_once() {
    let mut first = delta(json!({"role": "assistant", "content": "a"}), None);
    first["usage"] = json!({"prompt_tokens": 3, "completion_tokens": 1, "total_tokens": 4});
    let mut last = delta(json!({"content": "b"}), Some("stop"));
    last["usage"] = json!({"prompt_tokens": 3, "completion_tokens": 2, "total_tokens": 5});
    let server = serve("/chat/completions", Some(KEY), sse(&[first, last])).await;
    let stream = model(&server).stream(&ask("Hi")).await.unwrap();
    let reply = language_models::collect_stream(stream).await.unwrap();
    let usage = reply.usage.unwrap();
    assert_eq!((usage.input_tokens, usage.output_tokens, usage.total_tokens), (3, 2, 5));
}
