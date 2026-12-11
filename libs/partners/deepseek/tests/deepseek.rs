//! Wire format and decoding against a local server.

#![allow(clippy::unwrap_used)]

use langchain_core::language_models::collect_stream;
use langchain_core::tools::ToolDefinition;
use langchain_core::utils::OutputSchema;
use langchain_core::*;
use langchain_deepseek::{ChatDeepSeek, HttpConfig, reasoning_text};
use serde_json::{Value, json};
use wiremock::matchers::{header, path};
use wiremock::{Mock, MockServer, ResponseTemplate};

const KEY: &str = "sk-deepseek-secret";

async fn serve(response: ResponseTemplate) -> (MockServer, ChatDeepSeek) {
    let server = MockServer::start().await;
    Mock::given(path("/chat/completions"))
        .and(header("authorization", format!("Bearer {KEY}").as_str()))
        .respond_with(response)
        .mount(&server)
        .await;
    let model =
        ChatDeepSeek::with_config("deepseek-reasoner", &KEY.into(), HttpConfig::new(server.uri()))
            .unwrap();
    (server, model)
}

async fn sent(server: &MockServer) -> Value {
    server.received_requests().await.unwrap()[0].body_json().unwrap()
}

fn sse(events: &[Value]) -> ResponseTemplate {
    let mut body: String = events.iter().map(|e| format!("data: {e}\n\n")).collect();
    body.push_str("data: [DONE]\n\n");
    ResponseTemplate::new(200).set_body_raw(body, "text/event-stream")
}

fn delta(delta: Value, finish: Option<&str>) -> Value {
    json!({"id": "r", "model": "m", "choices": [{"index": 0, "delta": delta, "finish_reason": finish}]})
}

fn tool() -> ToolDefinition {
    ToolDefinition {
        name: "weather".into(),
        description: "d".into(),
        parameters: json!({"type": "object"}),
    }
}

#[tokio::test]
async fn replies_with_reasoning_and_json_mode() {
    let (server, model) = serve(ResponseTemplate::new(200).set_body_json(json!({
        "id": "r1", "model": "deepseek-reasoner",
        "choices": [{"index": 0, "finish_reason": "stop", "message": {
            "role": "assistant", "content": "{\"a\":1}", "reasoning_content": "Let me see."}}],
        "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15,
                  "prompt_cache_hit_tokens": 6, "prompt_cache_miss_tokens": 4}
    })))
    .await;
    let model = model.with_thinking(true).unwrap();
    let schema = OutputSchema { name: "out".into(), schema: json!({"type": "object"}) };
    let request =
        ChatRequest::new(vec![Message::human("h")]).with_output_schema(schema).with_max_tokens(7);
    let reply = model.generate(&request).await.unwrap();
    assert_eq!(model.provider(), "deepseek");
    assert!(!model.supports_native_structured_output());
    assert!(!model.supports_media("image/png"));
    assert_eq!(reply.text(), "{\"a\":1}");
    assert_eq!(reasoning_text(&reply.content[0], "deepseek"), Some("Let me see."));
    assert_eq!(reply.usage.unwrap().cached_input_tokens(), 6);

    let body = sent(&server).await;
    assert_eq!(body["response_format"], json!({"type": "json_object"}));
    assert_eq!(body["max_tokens"], 7);
    assert!(body.get("max_completion_tokens").is_none());
    assert_eq!(body["thinking"], json!({"type": "enabled"}));
    let messages = body["messages"].as_array().unwrap();
    assert_eq!(messages[0]["role"], "system");
    assert!(messages[0]["content"].as_str().unwrap().contains("JSON"));
    assert_eq!(messages[1], json!({"role": "user", "content": "h"}));
}

#[tokio::test]
async fn sends_reasoning_back_during_a_tool_turn() {
    let (server, model) = serve(ResponseTemplate::new(200).set_body_json(json!({
        "id": "r2", "model": "deepseek-reasoner",
        "choices": [{"index": 0, "finish_reason": "tool_calls", "message": {
            "role": "assistant", "content": "", "reasoning_content": "Need weather.",
            "tool_calls": [{"id": "call_0", "type": "function",
                            "function": {"name": "weather", "arguments": "{\"city\":\"Oslo\"}"}}]}}]
    })))
    .await;
    let request = ChatRequest::new(vec![Message::human("weather?")]).with_tools(vec![tool()]);
    let first = model.generate(&request).await.unwrap();
    assert_eq!(first.stop_reason, Some(StopReason::ToolUse));
    let call = first.tool_calls().next().unwrap().clone();
    assert_eq!(call.args, json!({"city": "Oslo"}));

    // Second request of the same turn: the reasoning goes back.
    let followup = ChatRequest::new(vec![
        Message::human("weather?"),
        Message::Ai(first),
        Message::Tool(ToolMessage {
            tool_call_id: call.id,
            name: call.name,
            content: "sunny".into(),
            content_blocks: Vec::new(),
            is_error: false,
            artifact: None,
            ..ToolMessage::default()
        }),
    ])
    .with_tools(vec![tool()]);
    model.generate(&followup).await.unwrap();
    let requests = server.received_requests().await.unwrap();
    let body: Value = requests[1].body_json().unwrap();
    let assistant = &body["messages"][1];
    assert_eq!(assistant["reasoning_content"], "Need weather.");
    assert_eq!(assistant["tool_calls"][0]["id"], "call_0");
    assert!(assistant["content"].is_null());
    // Reasoning from another provider is never sent.
    assert!(body["messages"][2].get("reasoning_content").is_none());
}

#[tokio::test]
async fn streams_reasoning_text_and_tool_calls() {
    let mut last = delta(json!({}), Some("tool_calls"));
    last["usage"] = json!({"prompt_tokens": 4, "completion_tokens": 6, "total_tokens": 10});
    let events = [
        delta(json!({"role": "assistant", "content": null, "reasoning_content": "Hm"}), None),
        delta(json!({"content": null, "reasoning_content": "m."}), None),
        delta(json!({"content": "Checking."}), None),
        delta(
            json!({"tool_calls": [{"index": 0, "id": "call_0", "type": "function",
                                   "function": {"name": "weather", "arguments": "{\"city\""}}]}),
            None,
        ),
        delta(json!({"tool_calls": [{"index": 0, "function": {"arguments": ":\"Oslo\"}"}}]}), None),
        last,
    ];
    let (_server, model) = serve(sse(&events)).await;
    let request = ChatRequest::new(vec![Message::human("h")]).with_tools(vec![tool()]);
    let reply = collect_stream(model.stream(&request).await.unwrap()).await.unwrap();
    assert_eq!(reasoning_text(&reply.content[0], "deepseek"), Some("Hmm."));
    assert_eq!(reply.content[1], ContentBlock::text("Checking."));
    assert_eq!(reply.tool_calls().next().unwrap().args, json!({"city": "Oslo"}));
    assert_eq!(reply.stop_reason, Some(StopReason::ToolUse));
    assert_eq!(reply.usage.unwrap().total(), 10);
}

#[tokio::test]
async fn errors_name_deepseek_and_hide_the_key() {
    let server = MockServer::start().await;
    Mock::given(path("/chat/completions"))
        .respond_with(ResponseTemplate::new(401).set_body_json(json!({
            "error": {"message": format!("Authentication Fails, Your api key: {KEY} is invalid"),
                      "type": "authentication_error", "code": "invalid_request_error"}
        })))
        .mount(&server)
        .await;
    let model = ChatDeepSeek::with_config("m", &KEY.into(), HttpConfig::new(server.uri())).unwrap();
    let error = model.generate(&ChatRequest::new(vec![Message::human("h")])).await.unwrap_err();
    assert!(matches!(&error, Error::Provider { provider, status: Some(401), .. }
        if provider == "deepseek"));
    let shown = format!("{error} {error:?}");
    assert!(!shown.contains(KEY), "{shown}");

    // `ChatDeepSeek` raises on no finish reason: running out of capacity
    // part way is a reply with that reason.
    let events = [delta(json!({"content": "x"}), Some("insufficient_system_resource"))];
    let (_server, model) = serve(sse(&events)).await;
    let stream = model.stream(&ChatRequest::new(vec![Message::human("h")])).await.unwrap();
    let reply = langchain_core::language_models::collect_stream(stream).await.unwrap();
    assert_eq!(reply.stop_reason, Some(StopReason::Other("insufficient_system_resource".into())));
}

/// Sends image, file and audio blocks with every source in a user message and
/// in a tool result; returns the two `content` values sent.
async fn send_media(blocks: Vec<ContentBlock>) -> (Value, Value) {
    let (server, model) = serve(ResponseTemplate::new(200).set_body_json(json!({
        "id": "r", "model": "m",
        "choices": [{"index": 0, "finish_reason": "stop",
                     "message": {"role": "assistant", "content": "ok"}}]
    })))
    .await;
    let call =
        ToolCall { extras: Default::default(), id: "c1".into(), name: "t".into(), args: json!({}) };
    let ai = Message::Ai(AiMessage {
        content: vec![ContentBlock::ToolCall(call)],
        ..AiMessage::default()
    });
    let result = ToolMessage::new("c1", "t", "").with_blocks(blocks.clone());
    let request = ChatRequest::new(vec![Message::human_blocks(blocks), ai, result.into()]);
    model.generate(&request).await.unwrap();
    let body: Value = server.received_requests().await.unwrap()[0].body_json().unwrap();
    (body["messages"][0]["content"].clone(), body["messages"][2]["content"].clone())
}

#[tokio::test]
async fn media_blocks_go_as_openai_content_parts() {
    use langchain_core::messages::DataContent;
    let blocks = vec![
        ContentBlock::image_url("https://x.test/a.png"),
        ContentBlock::image_base64("image/png", "AAAA"),
        ContentBlock::File(
            DataContent::from_base64("application/pdf", "JVBE").with_filename("a.pdf"),
        ),
        ContentBlock::File(DataContent::from_file_id("file-1")),
        ContentBlock::Audio(DataContent::from_base64("audio/wav", "UklG")),
    ];
    let expected = json!([
        {"type": "image_url", "image_url": {"url": "https://x.test/a.png"}},
        {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}},
        {"type": "file", "file": {"file_data": "data:application/pdf;base64,JVBE", "filename": "a.pdf"}},
        {"type": "file", "file": {"file_id": "file-1"}},
        {"type": "input_audio", "input_audio": {"data": "UklG", "format": "wav"}},
    ]);
    let (user, tool) = send_media(blocks).await;
    assert_eq!(user, expected);
    // `ChatDeepSeek` sends the parts of a tool result as their JSON.
    let text = tool.as_str().unwrap();
    assert!(text.starts_with("[{\"type\": \"image_url\", \"image_url\": {\"url\": "), "{text}");
    assert_eq!(serde_json::from_str::<Value>(text).unwrap(), expected);
}
