//! Standard request fields and `with_structured_output`, checked against the
//! payloads `ChatOpenAI` sends.

#![allow(clippy::unwrap_used)]

use std::sync::Arc;

use langchain_core::language_models::{
    StructuredOutputMethod, StructuredOutputOptions, StructuredSchema, with_structured_output,
};
use langchain_core::runnables::Runnable;
use langchain_core::tools::ToolDefinition;
use langchain_core::*;
use langchain_openai::{ChatOpenAi, HttpConfig};
use serde_json::{Value, json};
use wiremock::matchers::path;
use wiremock::{Mock, MockServer, ResponseTemplate};

async fn serve(message: Value) -> MockServer {
    let server = MockServer::start().await;
    Mock::given(path("/chat/completions"))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({
            "id": "r", "model": "m",
            "choices": [{"index": 0, "finish_reason": "stop", "message": message}],
            "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2}
        })))
        .mount(&server)
        .await;
    server
}

fn model(server: &MockServer, name: &str) -> ChatOpenAi {
    ChatOpenAi::with_config(name, &"k".into(), HttpConfig::new(server.uri())).unwrap()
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
async fn standard_fields_are_sent() {
    let server = serve(json!({"role": "assistant", "content": "ok"})).await;
    let request = ChatRequest::new(vec![Message::human("h")])
        .with_tools(vec![tool()])
        .with_strict(true)
        .with_parallel_tool_calls(false)
        .with_logprobs(true)
        .with_top_logprobs(3)
        .with_reasoning_effort("low");
    let model = model(&server, "gpt-5").with_body_field("logprobs", json!(false)).unwrap();
    model.generate(&request).await.unwrap();
    let body = sent(&server).await;
    let function = &body["tools"][0]["function"];
    assert_eq!(function["strict"], true);
    assert_eq!(function["parameters"]["additionalProperties"], false);
    assert_eq!(function["parameters"]["required"], json!(["x"]));
    assert_eq!(body["parallel_tool_calls"], false);
    // The request's value replaces the model-level one.
    assert_eq!(body["logprobs"], true);
    assert_eq!(body["top_logprobs"], 3);
    assert_eq!(body["reasoning_effort"], "low");

    // Unset, none of them is sent.
    model
        .generate(&ChatRequest::new(vec![Message::human("h")]).with_tools(vec![tool()]))
        .await
        .unwrap();
    let body = sent(&server).await;
    assert!(body["tools"][0]["function"].get("strict").is_none());
    assert!(body.get("parallel_tool_calls").is_none());
    assert_eq!(body["logprobs"], false);
    assert!(body.get("reasoning_effort").is_none());
}

#[tokio::test]
async fn json_schema_is_the_default_with_typed_schemas_strict() {
    let server = serve(json!({"role": "assistant", "content": "{\"x\": \"1\"}"})).await;
    let schema = json!({
        "title": "A",
        "description": "An A.",
        "type": "object",
        "properties": {"x": {"type": "string"}},
    });
    let structured = with_structured_output::<Value>(
        Arc::new(model(&server, "gpt-5")),
        StructuredSchema::from_value(schema.clone()).unwrap(),
        StructuredOutputOptions::default(),
    )
    .unwrap();
    let parsed = structured.invoke(vec![Message::human("h")]).await.unwrap();
    assert_eq!(parsed, Some(json!({"x": "1"})));
    let body = sent(&server).await;
    assert_eq!(
        body["response_format"],
        json!({"type": "json_schema", "json_schema": {
            "name": "A",
            "description": "An A.",
            "strict": false,
            "schema": {"type": "object", "properties": {"x": {"type": "string"}}},
        }})
    );

    // `gpt-4` has no Structured Outputs: function calling instead.
    let structured = with_structured_output::<Value>(
        Arc::new(model(&server, "gpt-4")),
        StructuredSchema::from_value(schema.clone()).unwrap(),
        StructuredOutputOptions::default(),
    )
    .unwrap();
    let _ = structured.invoke(vec![Message::human("h")]).await;
    let body = sent(&server).await;
    assert_eq!(body["tool_choice"], json!({"type": "function", "function": {"name": "A"}}));
    assert_eq!(body["parallel_tool_calls"], false);
    assert!(body.get("response_format").is_none());

    // JSON mode.
    let structured = with_structured_output::<Value>(
        Arc::new(model(&server, "gpt-5")),
        StructuredSchema::from_value(schema).unwrap(),
        StructuredOutputOptions::default().method(StructuredOutputMethod::JsonMode),
    )
    .unwrap();
    structured.invoke(vec![Message::human("h")]).await.unwrap();
    assert_eq!(sent(&server).await["response_format"], json!({"type": "json_object"}));
}

#[tokio::test]
async fn refusals_raise() {
    let server = serve(json!({"role": "assistant", "content": null, "refusal": "I can't."})).await;
    let structured = with_structured_output::<Value>(
        Arc::new(model(&server, "gpt-5")),
        StructuredSchema::from_value(json!({"title": "A", "type": "object", "properties": {}}))
            .unwrap(),
        StructuredOutputOptions::default(),
    )
    .unwrap();
    let error = structured.invoke(vec![Message::human("h")]).await.unwrap_err();
    assert_eq!(error.to_string(), "I can't.");
    assert_eq!(error.model_error_kind(), Some(ModelErrorKind::Refusal));
}
