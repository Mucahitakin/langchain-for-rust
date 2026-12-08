//! Wire format and decoding against a local server.

#![allow(clippy::unwrap_used)]

use langchain_anthropic::{ChatAnthropic, Effort, HttpConfig};
use langchain_core::language_models::collect_stream;
use langchain_core::tools::ToolDefinition;
use langchain_core::*;
use serde_json::{Value, json};
use wiremock::matchers::{header, path};
use wiremock::{Mock, MockServer, ResponseTemplate};

async fn serve(response: ResponseTemplate) -> (MockServer, ChatAnthropic) {
    let server = MockServer::start().await;
    Mock::given(path("/v1/messages"))
        .and(header("x-api-key", "k"))
        .and(header("anthropic-version", "2026-10-21"))
        .respond_with(response)
        .mount(&server)
        .await;
    let config = HttpConfig::new(server.uri());
    (server, ChatAnthropic::with_config("m", &"k".into(), config).unwrap())
}

async fn sent(server: &MockServer) -> Value {
    server.received_requests().await.unwrap().last().unwrap().body_json().unwrap()
}

fn tool() -> ToolDefinition {
    ToolDefinition {
        name: "t".into(),
        description: "d".into(),
        parameters: json!({"type": "object"}),
    }
}

fn result(id: &str, is_error: bool) -> Message {
    Message::Tool(ToolMessage {
        tool_call_id: id.into(),
        name: "t".into(),
        content: "r".into(),
        content_blocks: Vec::new(),
        is_error,
        artifact: None,
    })
}

#[tokio::test]
async fn replays_a_reply_exactly_and_groups_tool_results() {
    let content = json!([
        {"type": "thinking", "thinking": "", "signature": "sig=="},
        {"type": "text", "text": "ok"},
        {"type": "tool_use", "id": "a", "name": "t", "input": {"x": 1}},
        {"type": "tool_use", "id": "b", "name": "t", "input": {}}
    ]);
    let (server, model) = serve(ResponseTemplate::new(200).set_body_json(json!({
        "id": "msg", "model": "m", "role": "assistant", "type": "message",
        "content": content, "stop_reason": "tool_use",
        "usage": {"input_tokens": 1, "cache_creation_input_tokens": 2,
                  "cache_read_input_tokens": 3, "output_tokens": 4}
    })))
    .await;
    let model = model.with_effort(Effort::High).with_prompt_caching();
    let first = ChatRequest::new(vec![Message::human("h")]);
    let reply = model.generate(&first).await.unwrap();
    assert_eq!(reply.stop_reason, Some(StopReason::ToolUse));
    let usage = Usage { input_tokens: 6, output_tokens: 4, cached_input_tokens: 3 };
    assert_eq!(reply.usage, Some(usage));

    let second = ChatRequest::new(vec![
        Message::system("s1"),
        Message::system("s2"),
        Message::human("h"),
        reply.into(),
        result("a", false),
        result("b", true),
        Message::system("later"),
    ])
    .with_tools(vec![tool()]);
    model.generate(&second).await.unwrap();
    assert_eq!(
        sent(&server).await,
        json!({
            "model": "m",
            "max_tokens": 16000,
            "system": "s1\n\ns2",
            "messages": [
                {"role": "user", "content": [{"type": "text", "text": "h"}]},
                {"role": "assistant", "content": content},
                {"role": "user", "content": [
                    {"type": "tool_result", "tool_use_id": "a", "content": "r", "is_error": false},
                    {"type": "tool_result", "tool_use_id": "b", "content": "r", "is_error": true}]},
                {"role": "system", "content": [{"type": "text", "text": "later"}]}
            ],
            "tools": [{"name": "t", "description": "d", "input_schema": {"type": "object"}}],
            "output_config": {"effort": "high"},
            "cache_control": {"type": "ephemeral"}
        })
    );
}

#[tokio::test]
async fn refuses_temperature_before_sending() {
    let (server, model) = serve(ResponseTemplate::new(200)).await;
    let request = ChatRequest { temperature: Some(0.2), ..Default::default() };
    assert!(matches!(model.generate(&request).await, Err(Error::InvalidInput(_))));
    assert!(server.received_requests().await.unwrap().is_empty());
}

fn sse(events: &[Value]) -> ResponseTemplate {
    let body: String = events
        .iter()
        .map(|e| format!("event: {}\ndata: {e}\n\n", e["type"].as_str().unwrap()))
        .collect();
    ResponseTemplate::new(200).set_body_raw(body, "text/event-stream")
}

fn start(index: u32, block: Value) -> Value {
    json!({"type": "content_block_start", "index": index, "content_block": block})
}

fn delta(index: u32, delta: Value) -> Value {
    json!({"type": "content_block_delta", "index": index, "delta": delta})
}

fn stop(index: u32) -> Value {
    json!({"type": "content_block_stop", "index": index})
}

#[tokio::test]
async fn streams_thinking_text_and_tools() {
    let (server, model) = serve(sse(&[
        json!({"type": "message_start", "message": {"id": "msg", "model": "m",
            "usage": {"input_tokens": 5, "output_tokens": 1}}}),
        start(0, json!({"type": "thinking", "thinking": "", "signature": ""})),
        json!({"type": "ping"}),
        delta(0, json!({"type": "thinking_delta", "thinking": "hm"})),
        delta(0, json!({"type": "signature_delta", "signature": "sig"})),
        stop(0),
        start(1, json!({"type": "text", "text": ""})),
        delta(1, json!({"type": "text_delta", "text": "Mer"})),
        delta(1, json!({"type": "text_delta", "text": "haba"})),
        stop(1),
        start(2, json!({"type": "tool_use", "id": "a", "name": "t", "input": {}})),
        delta(2, json!({"type": "input_json_delta", "partial_json": "{\"x\":"})),
        delta(2, json!({"type": "input_json_delta", "partial_json": "1}"})),
        stop(2),
        json!({"type": "message_delta", "delta": {"stop_reason": "tool_use"},
            "usage": {"output_tokens": 9}}),
        json!({"type": "message_stop"}),
    ]))
    .await;
    let request = ChatRequest::new(vec![Message::human("h")]).with_tools(vec![tool()]);
    let reply = collect_stream(model.stream(&request).await.unwrap()).await.unwrap();
    assert_eq!(
        reply.content,
        [
            ContentBlock::Provider {
                provider: "anthropic".into(),
                data: json!({"type": "thinking", "thinking": "hm", "signature": "sig"}),
            },
            ContentBlock::text("Merhaba"),
            ContentBlock::ToolCall(ToolCall {
                id: "a".into(),
                name: "t".into(),
                args: json!({"x": 1}),
            }),
        ]
    );
    assert_eq!(reply.usage.unwrap().total(), 14);
    let body = sent(&server).await;
    assert_eq!(body["stream"], true);
    assert_eq!(body["tools"][0]["eager_input_streaming"], true);
}

#[tokio::test]
async fn failed_or_cut_off_streams_are_errors() {
    let request = ChatRequest::new(vec![Message::human("h")]);
    let begin = [start(0, json!({"type": "text", "text": ""}))];
    let (_server, model) = serve(sse(&begin)).await;
    let error = collect_stream(model.stream(&request).await.unwrap()).await.unwrap_err();
    assert!(matches!(error, Error::Transport { .. }));

    let failure = json!({"type": "error", "error": {"type": "overloaded_error", "message": "x"}});
    let (_server, model) = serve(sse(&[failure])).await;
    let error = collect_stream(model.stream(&request).await.unwrap()).await.unwrap_err();
    assert!(error.is_retryable());
}
