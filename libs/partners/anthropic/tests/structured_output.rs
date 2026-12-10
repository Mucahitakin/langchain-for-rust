//! `ChatAnthropic.bind_tools(strict=..., parallel_tool_calls=...)` and
//! `with_structured_output`, checked against LangChain's request payloads.

#![allow(clippy::unwrap_used)]

use std::sync::Arc;

use langchain_anthropic::{ChatAnthropic, HttpConfig, Thinking};
use langchain_core::language_models::{
    StructuredOutputMethod, StructuredOutputOptions, StructuredSchema, ToolChoice,
    with_structured_output,
};
use langchain_core::runnables::Runnable;
use langchain_core::tools::ToolDefinition;
use langchain_core::utils::OutputSchema;
use langchain_core::*;
use serde_json::{Value, json};
use wiremock::matchers::path;
use wiremock::{Mock, MockServer, ResponseTemplate};

async fn serve(content: Value, stop_reason: &str) -> MockServer {
    let server = MockServer::start().await;
    Mock::given(path("/v1/messages"))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({
            "id": "msg", "model": "m", "role": "assistant", "type": "message",
            "content": content,
            "stop_reason": stop_reason,
            "usage": {"input_tokens": 1, "output_tokens": 1}
        })))
        .mount(&server)
        .await;
    server
}

fn model(server: &MockServer, name: &str) -> ChatAnthropic {
    ChatAnthropic::with_config(name, &"k".into(), HttpConfig::new(server.uri())).unwrap()
}

async fn sent(server: &MockServer) -> Value {
    server.received_requests().await.unwrap().last().unwrap().body_json().unwrap()
}

fn tool() -> ToolDefinition {
    ToolDefinition {
        name: "t".into(),
        description: "d".into(),
        parameters: json!({"type": "object", "properties": {"x": {"type": "string"}}}),
    }
}

#[tokio::test]
async fn strict_tools_and_parallel_tool_calls() {
    let server = serve(json!([{"type": "text", "text": "ok"}]), "end_turn").await;
    let model = model(&server, "claude-haiku-4-5");
    let request = ChatRequest::new(vec![Message::human("h")])
        .with_tools(vec![tool()])
        .with_strict(true)
        .with_parallel_tool_calls(false);
    model.generate(&request).await.unwrap();
    let body = sent(&server).await;
    assert_eq!(body["tools"][0]["strict"], true);
    assert_eq!(body["tools"][0]["input_schema"]["additionalProperties"], false);
    assert_eq!(body["tools"][0]["input_schema"]["required"], json!(["x"]));
    assert_eq!(body["tool_choice"], json!({"type": "auto", "disable_parallel_tool_use": true}));

    let request = request.with_tool_choice(ToolChoice::Tool("t".into()));
    model.generate(&request).await.unwrap();
    let body = sent(&server).await;
    assert_eq!(
        body["tool_choice"],
        json!({"type": "tool", "name": "t", "disable_parallel_tool_use": true})
    );
}

#[tokio::test]
async fn forced_tool_choice_is_dropped_with_thinking() {
    let server = serve(json!([{"type": "text", "text": "ok"}]), "end_turn").await;
    let model =
        model(&server, "claude-haiku-4-5").with_thinking(Thinking::Enabled { budget_tokens: 1024 });
    let request = ChatRequest::new(vec![Message::human("h")])
        .with_tools(vec![tool()])
        .with_tool_choice(ToolChoice::Required);
    model.unwrap().generate(&request).await.unwrap();
    assert!(sent(&server).await.get("tool_choice").is_none());
}

#[tokio::test]
async fn output_schemas_go_through_transform_schema() {
    let server = serve(json!([{"type": "text", "text": "{}"}]), "end_turn").await;
    let schema = json!({
        "title": "A",
        "type": "object",
        "properties": {"n": {"type": "integer", "minimum": 1}},
    });
    let request = ChatRequest::new(vec![Message::human("h")])
        .with_output_schema(OutputSchema { name: "A".into(), schema });
    model(&server, "claude-haiku-4-5").generate(&request).await.unwrap();
    let format = &sent(&server).await["output_config"]["format"];
    assert_eq!(format["type"], "json_schema");
    assert_eq!(
        format["schema"],
        json!({
            "type": "object",
            "title": "A",
            "properties": {"n": {"type": "integer", "description": "{minimum: 1}"}},
            "additionalProperties": false,
        })
    );
}

#[tokio::test]
async fn structured_output_forces_the_named_tool_or_requires_a_call() {
    let call = json!([{"type": "tool_use", "id": "c", "name": "A", "input": {"x": "1"}}]);
    let server = serve(call, "tool_use").await;
    let schema = || {
        StructuredSchema::from_value(json!({
            "title": "A",
            "description": "An A.",
            "type": "object",
            "properties": {"x": {"type": "string"}},
        }))
        .unwrap()
    };
    let structured = with_structured_output::<Value>(
        Arc::new(model(&server, "claude-haiku-4-5")),
        schema(),
        StructuredOutputOptions::default(),
    )
    .unwrap();
    let parsed = structured.invoke(vec![Message::human("h")]).await.unwrap();
    assert_eq!(parsed, Some(json!({"x": "1"})));
    let body = sent(&server).await;
    assert_eq!(body["tool_choice"], json!({"type": "tool", "name": "A"}));
    assert_eq!(body["tools"][0]["description"], "An A.");

    // Models without forced tool choice are not forced.
    let structured = with_structured_output::<Value>(
        Arc::new(model(&server, "claude-opus-5-5")),
        schema(),
        StructuredOutputOptions::default(),
    )
    .unwrap();
    structured.invoke(vec![Message::human("h")]).await.unwrap();
    assert!(sent(&server).await.get("tool_choice").is_none());

    // JSON mode is JSON schema.
    let structured = with_structured_output::<Value>(
        Arc::new(model(&server, "claude-haiku-4-5")),
        schema(),
        StructuredOutputOptions::default().method(StructuredOutputMethod::JsonMode),
    )
    .unwrap();
    let _ = structured.invoke(vec![Message::human("h")]).await;
    let body = sent(&server).await;
    assert_eq!(body["output_config"]["format"]["schema"]["title"], "A");
    assert!(body.get("tools").is_none());
}

#[tokio::test]
async fn an_unforced_reply_without_the_call_fails() {
    let server = serve(json!([{"type": "text", "text": "no"}]), "end_turn").await;
    let structured = with_structured_output::<Value>(
        Arc::new(model(&server, "claude-sonnet-5-5")),
        StructuredSchema::from_value(json!({"title": "A", "type": "object", "properties": {}}))
            .unwrap(),
        StructuredOutputOptions::default(),
    )
    .unwrap();
    let error = structured.invoke(vec![Message::human("h")]).await.unwrap_err();
    assert!(error.to_string().contains("on claude-sonnet-5-5. This method will raise"), "{error}");
}
