//! Wire format and decoding against a local server.

#![allow(clippy::unwrap_used)]

use futures::StreamExt;
use langchain_core::language_models::collect_stream;
use langchain_core::messages::{ContentDelta, MessageAccumulator};
use langchain_core::tools::ToolDefinition;
use langchain_core::*;
use langchain_xai::{ChatXai, HttpConfig, reasoning_text};
use serde_json::{Value, json};
use wiremock::matchers::{header, path};
use wiremock::{Mock, MockServer, ResponseTemplate};

const KEY: &str = "xai-secret-value";

async fn serve(response: ResponseTemplate) -> (MockServer, ChatXai) {
    let server = MockServer::start().await;
    Mock::given(path("/chat/completions"))
        .and(header("authorization", format!("Bearer {KEY}").as_str()))
        .respond_with(response)
        .mount(&server)
        .await;
    let model = ChatXai::with_config("grok-4", &KEY.into(), HttpConfig::new(server.uri())).unwrap();
    (server, model)
}

async fn sent(server: &MockServer) -> Value {
    server.received_requests().await.unwrap()[0].body_json().unwrap()
}

fn sse(events: &[Value], done: bool) -> ResponseTemplate {
    let mut body: String = events.iter().map(|e| format!("data: {e}\n\n")).collect();
    if done {
        body.push_str("data: [DONE]\n\n");
    }
    ResponseTemplate::new(200).set_body_raw(body, "text/event-stream")
}

fn delta(delta: Value, finish: Option<&str>) -> Value {
    json!({"id": "r", "model": "grok-4", "choices": [{"index": 0, "delta": delta, "finish_reason": finish}]})
}

#[tokio::test]
async fn replies_with_native_structured_output() {
    let (server, model) = serve(ResponseTemplate::new(200).set_body_json(json!({
        "id": "r1", "model": "grok-3-mini",
        "choices": [{"index": 0, "finish_reason": "stop", "message": {
            "role": "assistant", "content": "{\"a\":1}", "reasoning_content": "hmm"}}],
        "usage": {"prompt_tokens": 3, "completion_tokens": 4, "total_tokens": 7,
                  "completion_tokens_details": {"reasoning_tokens": 2}}
    })))
    .await;
    let model = model.with_reasoning_effort("low").unwrap();
    let schema = langchain_core::utils::OutputSchema {
        name: "out".into(),
        schema: json!({"type": "object"}),
    };
    let request = ChatRequest::new(vec![Message::human("h")]).with_output_schema(schema);
    let reply = model.generate(&request).await.unwrap();
    assert_eq!(model.provider(), "xai");
    assert!(model.supports_native_structured_output());
    assert_eq!(reply.text(), "{\"a\":1}");
    assert_eq!(reasoning_text(&reply.content[0], "xai"), Some("hmm"));
    let body = sent(&server).await;
    assert_eq!(body["response_format"]["type"], "json_schema");
    assert_eq!(body["reasoning_effort"], "low");
    assert_eq!(body["messages"].as_array().unwrap().len(), 1);
}

#[tokio::test]
async fn returns_tool_calls_and_keeps_reasoning_out_of_requests() {
    let (server, model) = serve(ResponseTemplate::new(200).set_body_json(json!({
        "id": "r1", "model": "grok-4",
        "choices": [{"index": 0, "finish_reason": "tool_calls", "message": {
            "role": "assistant", "content": "",
            "tool_calls": [{"id": "call_9", "type": "function",
                            "function": {"name": "search", "arguments": "{\"q\":\"x\"}"}}]}}]
    })))
    .await;
    let earlier = AiMessage {
        content: vec![langchain_openai::reasoning_block("xai", "old"), ContentBlock::text("a")],
        ..Default::default()
    };
    let request =
        ChatRequest::new(vec![Message::human("h"), Message::Ai(earlier)]).with_tools(vec![
            ToolDefinition {
                name: "search".into(),
                description: "d".into(),
                parameters: json!({"type": "object"}),
            },
        ]);
    let reply = model.generate(&request).await.unwrap();
    assert_eq!(reply.tool_calls().next().unwrap().id, "call_9");
    let body = sent(&server).await;
    assert_eq!(body["messages"][1], json!({"role": "assistant", "content": "a"}));
}

#[tokio::test]
async fn streams_reasoning_then_text() {
    let events = [
        delta(json!({"role": "assistant", "reasoning_content": "a"}), None),
        delta(json!({"reasoning_content": "b"}), None),
        delta(json!({"content": "Hi"}), None),
        delta(json!({"content": "!"}), Some("stop")),
        json!({"id": "r", "choices": [], "usage": {"prompt_tokens": 1, "completion_tokens": 1}}),
    ];
    let (server, model) = serve(sse(&events, true)).await;
    let request = ChatRequest::new(vec![Message::human("h")]);
    let mut stream = model.stream(&request).await.unwrap();
    let mut chunks = Vec::new();
    while let Some(chunk) = stream.next().await {
        chunks.push(chunk.unwrap());
    }
    // Reasoning streams as deltas before the text, as in LangChain v1.
    assert!(
        matches!(&chunks[0].deltas[0], ContentDelta::Reasoning { reasoning, .. } if reasoning == "a")
    );
    let mut accumulator = MessageAccumulator::default();
    for chunk in chunks {
        accumulator.push(chunk).unwrap();
    }
    let reply = accumulator.finish();
    assert_eq!(reply.text(), "Hi!");
    assert_eq!(reasoning_text(&reply.content[0], "xai"), Some("ab"));
    assert_eq!(reply.usage.unwrap().total(), 2);
    assert_eq!(sent(&server).await["stream_options"]["include_usage"], true);

    // Reasoning without a finish reason still arrives with `[DONE]`.
    let events =
        [delta(json!({"reasoning_content": "x"}), None), delta(json!({"content": "y"}), None)];
    let (_server, model) = serve(sse(&events, true)).await;
    let reply = collect_stream(model.stream(&request).await.unwrap()).await.unwrap();
    assert_eq!(reasoning_text(&reply.content[0], "xai"), Some("x"));
}

#[tokio::test]
async fn errors_name_xai_and_hide_the_key() {
    let server = MockServer::start().await;
    Mock::given(path("/chat/completions"))
        .respond_with(ResponseTemplate::new(400).set_body_json(json!({
            "code": "Client specified an invalid argument",
            "error": format!("Incorrect API key provided: {KEY}")
        })))
        .mount(&server)
        .await;
    let model = ChatXai::with_config("grok-4", &KEY.into(), HttpConfig::new(server.uri())).unwrap();
    let error = model.generate(&ChatRequest::new(vec![Message::human("h")])).await.unwrap_err();
    assert!(matches!(&error, Error::Provider { provider, status: Some(400), .. }
        if provider == "xai"));
    let shown = format!("{error} {error:?}");
    assert!(!shown.contains(KEY), "{shown}");

    let (_server, model) = serve(sse(&[json!({"error": {"message": "overloaded"}})], false)).await;
    let request = ChatRequest::new(vec![Message::human("h")]);
    let error = collect_stream(model.stream(&request).await.unwrap()).await.unwrap_err();
    assert!(matches!(&error, Error::Provider { provider, .. } if provider == "xai"));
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
    assert_eq!(tool, expected);
}
