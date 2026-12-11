//! `ChatAnthropicVertex` against a local server.

#![allow(clippy::unwrap_used)]

use std::sync::Arc;

use langchain_anthropic::{ChatAnthropicVertex, HttpConfig, VertexRetry, vertex_endpoint};
use langchain_core::*;
use langchain_http::StaticToken;
use serde_json::{Value, json};
use wiremock::matchers::{header, method, path};
use wiremock::{Mock, MockServer, ResponseTemplate};

const MODELS: &str = "/projects/my-proj/locations/us-east5/publishers/anthropic/models";

fn reply() -> ResponseTemplate {
    ResponseTemplate::new(200).set_body_json(json!({
        "id": "msg_1", "type": "message", "role": "assistant", "model": "claude-sonnet-4-5",
        "content": [{"type": "text", "text": "Hi"}],
        "stop_reason": "end_turn", "stop_sequence": null,
        "usage": {"input_tokens": 3, "output_tokens": 1}
    }))
}

#[tokio::test]
async fn posts_raw_predict_without_model_and_with_version() {
    let server = MockServer::start().await;
    let route = format!("{MODELS}/claude-sonnet-4-5@20250929:rawPredict");
    Mock::given(method("POST"))
        .and(path(route.as_str()))
        .and(header("authorization", "Bearer ya29.token"))
        .respond_with(reply())
        .mount(&server)
        .await;
    let token = Arc::new(StaticToken::new("ya29.token".into()));
    let model = ChatAnthropicVertex::with_config(
        "claude-sonnet-4-5@20250929",
        "my-proj",
        "us-east5",
        token,
        HttpConfig::new(server.uri()),
    )
    .unwrap();
    let request = ChatRequest::new(vec![Message::human("Hello")]);
    let message = model.generate(&request).await.unwrap();
    assert_eq!(message.text(), "Hi");
    // No token counting API: the base model's approximation, tools ignored.
    let messages = [Message::human("Hello")];
    let tokens = model.get_num_tokens_from_messages(&messages, &[]).await.unwrap();
    // GPT-2 tokens of "Human: Hello": Human, :, Ġ Hello.
    assert_eq!(tokens, 3);
    let gpt2 = langchain_core::language_models::gpt2_num_tokens_from_messages(&messages);
    assert_eq!(tokens, u64::try_from(gpt2.unwrap()).unwrap());

    let received = server.received_requests().await.unwrap();
    let body: Value = received[0].body_json().unwrap();
    assert!(body.get("model").is_none());
    assert_eq!(body["anthropic_version"], "vertex-2023-10-16");
    assert_eq!(body["messages"][0]["content"][0]["text"], "Hello");
    assert!(received[0].headers.get("anthropic-version").is_none());
    assert_eq!(received.len(), 1);
}

#[test]
fn picks_endpoints_and_checks_names() {
    assert_eq!(vertex_endpoint("global").unwrap(), "https://aiplatform.googleapis.com/v1");
    assert_eq!(
        vertex_endpoint("europe-west1").unwrap(),
        "https://europe-west1-aiplatform.googleapis.com/v1"
    );
    let token = Arc::new(StaticToken::new("t".into()));
    assert!(ChatAnthropicVertex::model("m", "a/b", "us-east5", token.clone()).is_err());
    assert!(ChatAnthropicVertex::model("m/../x", "p", "us-east5", token).is_err());
}

async fn vertex_model(server: &MockServer, name: &str) -> langchain_anthropic::ChatAnthropic {
    let token = Arc::new(StaticToken::new("t".into()));
    ChatAnthropicVertex::with_config(
        name,
        "my-proj",
        "us-east5",
        token,
        HttpConfig::new(server.uri()),
    )
    .unwrap()
}

async fn serve_raw_predict(name: &str, response: ResponseTemplate) -> MockServer {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path(format!("{MODELS}/{name}:rawPredict").as_str()))
        .respond_with(response)
        .mount(&server)
        .await;
    server
}

/// `ChatAnthropicVertex` sends only the betas it is given and none of
/// `ChatAnthropic`'s own fields, and has no model checks.
#[tokio::test]
async fn sends_only_what_chat_anthropic_vertex_sends() {
    let server = serve_raw_predict("claude-fable-5-1", reply()).await;
    let model = vertex_model(&server, "claude-fable-5-1")
        .await
        .with_effort(langchain_anthropic::Effort::High)
        .with_context_management(json!({"edits": []}))
        .with_mcp_servers(vec![json!({"type": "url", "url": "https://m", "name": "m"})])
        .with_container(json!("ctr_1"))
        .with_user_profile_id("uprof_1")
        .with_inference_geo("us")
        .with_temperature(0.5)
        .with_top_k(3);
    let mut request = ChatRequest::new(vec![Message::human("Hello")]);
    request.provider_options.insert(
        "anthropic".into(),
        json!({"server_tools": [{"type": "web_fetch_20250910", "name": "web_fetch"}]}),
    );
    model.generate(&request).await.unwrap();
    let received = server.received_requests().await.unwrap();
    let body: Value = received[0].body_json().unwrap();
    for key in [
        "output_config",
        "context_management",
        "mcp_servers",
        "container",
        "user_profile_id",
        "inference_geo",
        "thinking",
    ] {
        assert!(body.get(key).is_none(), "{key}: {body}");
    }
    // No model checks: Fable's sampling settings are sent as set.
    assert_eq!(body["temperature"], 0.5);
    assert_eq!(body["top_k"], 3);
    assert!(received[0].headers.get("anthropic-beta").is_none());

    // Explicit betas are sent.
    let model = vertex_model(&server, "claude-fable-5-1").await.with_beta("my-beta").unwrap();
    model.generate(&ChatRequest::new(vec![Message::human("Hi")])).await.unwrap();
    let received = server.received_requests().await.unwrap();
    assert_eq!(received[1].headers.get("anthropic-beta").unwrap(), "my-beta");
}

/// `cache_control` goes on the last block of the last message.
#[tokio::test]
async fn cache_control_goes_on_the_last_message() {
    let name = "claude-sonnet-4-5";
    let server = serve_raw_predict(name, reply()).await;
    let model = vertex_model(&server, name).await;
    let mut request = ChatRequest::new(vec![
        Message::system("Be brief."),
        Message::human("one"),
        Message::ai("two"),
        Message::human("three"),
    ]);
    request
        .provider_options
        .insert("anthropic".into(), json!({"cache_control": {"type": "ephemeral"}}));
    model.generate(&request).await.unwrap();
    let body: Value = server.received_requests().await.unwrap()[0].body_json().unwrap();
    assert!(body.get("cache_control").is_none(), "{body}");
    assert_eq!(body["system"], "Be brief.");
    let last = body["messages"].as_array().unwrap().last().unwrap().clone();
    let block = last["content"].as_array().unwrap().last().unwrap().clone();
    assert_eq!(block["text"], "three");
    assert_eq!(block["cache_control"], json!({"type": "ephemeral"}));
}

/// Failed API calls, a 400 included, are retried up to `max_retries`
/// attempts in all, as `anthropic.APIError` covers every status.
#[tokio::test]
async fn retries_api_errors_up_to_max_retries_attempts() {
    let name = "claude-sonnet-4-5";
    let server = MockServer::start().await;
    let route = format!("{MODELS}/{name}:rawPredict");
    Mock::given(method("POST"))
        .and(path(route.as_str()))
        .respond_with(ResponseTemplate::new(400).set_body_json(json!({
            "type": "error", "error": {"type": "invalid_request_error", "message": "bad"}
        })))
        .up_to_n_times(2)
        .mount(&server)
        .await;
    Mock::given(method("POST"))
        .and(path(route.as_str()))
        .respond_with(reply())
        .mount(&server)
        .await;
    let fast = VertexRetry { min: 0.0, max: 0.0, ..VertexRetry::default() };
    let model = vertex_model(&server, name).await.with_vertex_retry(fast);
    let message = model.generate(&ChatRequest::new(vec![Message::human("Hi")])).await.unwrap();
    assert_eq!(message.text(), "Hi");
    assert_eq!(server.received_requests().await.unwrap().len(), 3);

    // With one attempt the error is returned at once.
    server.reset().await;
    Mock::given(method("POST")).respond_with(ResponseTemplate::new(500)).mount(&server).await;
    let once = VertexRetry { max_retries: 1, ..fast };
    let model = vertex_model(&server, name).await.with_vertex_retry(once);
    assert!(model.generate(&ChatRequest::new(vec![Message::human("Hi")])).await.is_err());
    assert_eq!(server.received_requests().await.unwrap().len(), 1);
}

#[test]
fn waits_like_tenacity_wait_exponential() {
    let retry = VertexRetry::default();
    let waits: Vec<u64> = (1..=6).map(|n| retry.wait(n).as_secs()).collect();
    assert_eq!(waits, [4, 4, 4, 8, 10, 10]);
}

/// `parallel_tool_calls` is passed on raw, and showing thinking as updates
/// turns on no beta, as `ChatAnthropicVertex` adds none.
#[tokio::test]
async fn passes_parallel_tool_calls_raw_and_adds_no_thinking_beta() {
    let name = "claude-sonnet-4-5";
    let server = serve_raw_predict(name, reply()).await;
    let model = vertex_model(&server, name)
        .await
        .with_thinking(langchain_anthropic::Thinking::Adaptive {
            display: Some(langchain_anthropic::ThinkingDisplay::Updates),
        })
        .unwrap();
    let mut request = ChatRequest::new(vec![Message::human("Hi")]);
    request.parallel_tool_calls = Some(false);
    model.generate(&request).await.unwrap();
    let received = server.received_requests().await.unwrap();
    let body: Value = received[0].body_json().unwrap();
    assert_eq!(body["parallel_tool_calls"], false);
    assert!(body.get("tool_choice").is_none(), "{body}");
    assert!(received[0].headers.get("anthropic-beta").is_none());
}
