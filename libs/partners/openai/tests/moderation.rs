//! The moderation client and tool search options against a local server.

#![allow(clippy::unwrap_used)]

use langchain_core::tools::ToolDefinition;
use langchain_core::*;
use langchain_openai::{ChatOpenAi, HttpConfig, ModerationClient};
use serde_json::{Value, json};
use wiremock::matchers::{body_json, header, method, path};
use wiremock::{Mock, MockServer, ResponseTemplate};

#[tokio::test]
async fn moderates_inputs_in_order() {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/moderations"))
        .and(header("authorization", "Bearer k"))
        .and(body_json(json!({"model": "omni-moderation-latest", "input": ["a", "b"]})))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({
            "id": "modr", "model": "omni-moderation-latest",
            "results": [
                {"flagged": false, "categories": {"violence": false},
                 "category_scores": {"violence": 0.01}},
                {"flagged": true, "categories": {"violence": true, "hate": false, "self-harm": true},
                 "category_scores": {"violence": 0.9, "hate": 0.0, "self-harm": 0.7}}
            ]
        })))
        .expect(1)
        .mount(&server)
        .await;
    let client = ModerationClient::with_config(&"k".into(), HttpConfig::new(server.uri())).unwrap();
    let results = client.moderate(&["a".into(), "b".into()]).await.unwrap();
    assert!(!results[0].flagged);
    assert!(results[1].flagged);
    assert_eq!(results[1].flagged_categories(), ["self-harm", "violence"]);
    assert!(client.moderate(&[]).await.unwrap().is_empty());
}

#[tokio::test]
async fn a_short_or_failed_response_is_an_error() {
    let server = MockServer::start().await;
    Mock::given(path("/moderations"))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({"results": []})))
        .mount(&server)
        .await;
    let client = ModerationClient::with_config(&"k".into(), HttpConfig::new(server.uri()))
        .unwrap()
        .with_model("text-moderation-latest");
    assert!(matches!(client.moderate(&["a".into()]).await, Err(Error::Parse(_))));
    let sent: Value = server.received_requests().await.unwrap()[0].body_json().unwrap();
    assert_eq!(sent["model"], "text-moderation-latest");
}

#[tokio::test]
async fn sends_deferred_and_hosted_tools() {
    let server = MockServer::start().await;
    Mock::given(path("/chat/completions"))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({
            "id": "r", "model": "m",
            "choices": [{"index": 0, "finish_reason": "stop",
                         "message": {"role": "assistant", "content": "ok"}}]
        })))
        .mount(&server)
        .await;
    // Hosted tools send OpenAI requests to the Responses API unless told otherwise.
    let model = ChatOpenAi::with_config("m", &"k".into(), HttpConfig::new(server.uri()))
        .unwrap()
        .with_responses_api(false);
    let tool = |name: &str| ToolDefinition {
        name: name.into(),
        description: "d".into(),
        parameters: json!({"type": "object"}),
    };
    let mut request =
        ChatRequest::new(vec![Message::human("h")]).with_tools(vec![tool("a"), tool("b")]);
    request.provider_options.insert(
        "openai".into(),
        json!({"defer_loading": ["b"], "server_tools": [{"type": "tool_search"}]}),
    );
    model.generate(&request).await.unwrap();
    let sent: Value = server.received_requests().await.unwrap()[0].body_json().unwrap();
    let function =
        |name: &str| json!({"name": name, "description": "d", "parameters": {"type": "object"}});
    assert_eq!(
        sent["tools"],
        json!([
            {"type": "function", "function": function("a")},
            {"type": "function", "function": function("b"), "defer_loading": true},
            {"type": "tool_search"}
        ])
    );

    request.provider_options.insert("openai".into(), json!({"defer_loading": ["zzz"]}));
    assert!(matches!(model.generate(&request).await, Err(Error::InvalidInput(_))));
}
