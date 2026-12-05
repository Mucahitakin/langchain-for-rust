//! Provider options: cache breakpoints, deferred tools, server tools, pause turns.

#![allow(clippy::unwrap_used)]

use langchain_anthropic::{ChatAnthropic, HttpConfig};
use langchain_core::tools::ToolDefinition;
use langchain_core::*;
use serde_json::{Value, json};
use wiremock::matchers::path;
use wiremock::{Mock, MockServer, ResponseTemplate};

async fn serve(stop_reason: &str) -> (MockServer, ChatAnthropic) {
    let server = MockServer::start().await;
    Mock::given(path("/v1/messages"))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({
            "id": "msg", "model": "m", "role": "assistant", "type": "message",
            "content": [
                {"type": "server_tool_use", "id": "s", "name": "web_search", "input": {}},
                {"type": "text", "text": "ok"}
            ],
            "stop_reason": stop_reason,
            "usage": {"input_tokens": 1, "output_tokens": 1}
        })))
        .mount(&server)
        .await;
    let model = ChatAnthropic::with_config("m", &"k".into(), HttpConfig::new(server.uri()));
    (server, model.unwrap())
}

async fn sent(server: &MockServer) -> Value {
    server.received_requests().await.unwrap().last().unwrap().body_json().unwrap()
}

fn tool(name: &str) -> ToolDefinition {
    ToolDefinition {
        name: name.into(),
        description: "d".into(),
        parameters: json!({"type": "object"}),
    }
}

fn request(options: Value) -> ChatRequest {
    let mut request = ChatRequest::new(vec![Message::system("s"), Message::human("h")])
        .with_tools(vec![tool("a"), tool("b")]);
    request.provider_options.insert("anthropic".into(), options);
    request.provider_options.insert("openai".into(), json!({"ignored": true}));
    request
}

#[tokio::test]
async fn maps_cache_control_deferred_and_server_tools() {
    let (server, model) = serve("end_turn").await;
    let cache = json!({"type": "ephemeral", "ttl": "1h"});
    let search = json!({"type": "tool_search_tool_bm25_20251119", "name": "tool_search_tool_bm25"});
    let options = json!({
        "cache_control": cache,
        "defer_loading": ["b"],
        "server_tools": [search]
    });
    model.generate(&request(options)).await.unwrap();
    let body = sent(&server).await;
    assert_eq!(body["system"], json!([{"type": "text", "text": "s", "cache_control": cache}]));
    assert_eq!(body["cache_control"], cache);
    assert_eq!(
        body["tools"],
        json!([
            // The breakpoint goes on the last tool that is not deferred.
            {"name": "a", "description": "d", "input_schema": {"type": "object"},
             "cache_control": cache},
            {"name": "b", "description": "d", "input_schema": {"type": "object"},
             "defer_loading": true},
            search
        ])
    );
}

#[tokio::test]
async fn without_options_the_request_is_unchanged() {
    let (server, model) = serve("end_turn").await;
    let request = ChatRequest::new(vec![Message::system("s"), Message::human("h")]);
    model.generate(&request).await.unwrap();
    let body = sent(&server).await;
    assert_eq!(body["system"], "s");
    assert!(body.get("cache_control").is_none());
}

#[tokio::test]
async fn bad_options_fail_before_sending() {
    let (server, model) = serve("end_turn").await;
    for options in [
        json!({"cache_control": "yes"}),
        json!({"defer_loading": ["missing"]}),
        json!({"defer_loading": "a"}),
        json!({"server_tools": ["x"]}),
    ] {
        let result = model.generate(&request(options.clone())).await;
        assert!(matches!(result, Err(Error::InvalidInput(_))), "{options}");
    }
    assert!(server.received_requests().await.unwrap().is_empty());
}

#[tokio::test]
async fn a_paused_turn_keeps_its_stop_reason_and_can_be_sent_back() {
    let (server, model) = serve(langchain_anthropic::PAUSE_TURN).await;
    let first = ChatRequest::new(vec![Message::human("h")]);
    let reply = model.generate(&first).await.unwrap();
    assert_eq!(reply.stop_reason, Some(StopReason::Other("pause_turn".into())));
    let again = ChatRequest::new(vec![Message::human("h"), Message::Ai(reply)]);
    model.generate(&again).await.unwrap();
    let body = sent(&server).await;
    assert_eq!(
        body["messages"][1],
        json!({"role": "assistant", "content": [
            {"type": "server_tool_use", "id": "s", "name": "web_search", "input": {}},
            {"type": "text", "text": "ok"}
        ]})
    );
}
