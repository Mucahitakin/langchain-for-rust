//! Wire format and decoding against a local server.

#![allow(clippy::unwrap_used)]

use langchain_core::language_models::{ToolChoice, collect_stream};
use langchain_core::tools::ToolDefinition;
use langchain_core::*;
use langchain_groq::{ChatGroq, HttpConfig, ReasoningFormat, reasoning_text};
use serde_json::{Value, json};
use wiremock::matchers::{header, path};
use wiremock::{Mock, MockServer, ResponseTemplate};

const KEY: &str = "gsk_secret_value";

async fn serve(response: ResponseTemplate) -> (MockServer, ChatGroq) {
    let server = MockServer::start().await;
    Mock::given(path("/chat/completions"))
        .and(header("authorization", format!("Bearer {KEY}").as_str()))
        .respond_with(response)
        .mount(&server)
        .await;
    let model =
        ChatGroq::with_config("openai/gpt-oss-20b", &KEY.into(), HttpConfig::new(server.uri()))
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

#[tokio::test]
async fn replies_with_reasoning_first() {
    let (server, model) = serve(ResponseTemplate::new(200).set_body_json(json!({
        "id": "r1", "model": "openai/gpt-oss-20b",
        "choices": [{"index": 0, "finish_reason": "stop", "message": {
            "role": "assistant", "content": "4", "reasoning": "2 plus 2"}}],
        "usage": {"prompt_tokens": 3, "completion_tokens": 5, "total_tokens": 8},
        "x_groq": {"id": "req_1"}
    })))
    .await;
    let model = model.with_reasoning_format(ReasoningFormat::Parsed).unwrap();
    let reply = model.generate(&ChatRequest::new(vec![Message::human("2+2?")])).await.unwrap();
    assert_eq!(model.provider(), "groq");
    assert!(!model.supports_native_structured_output());
    assert_eq!(reply.text(), "4");
    assert_eq!(reasoning_text(&reply.content[0], "groq"), Some("2 plus 2"));
    assert_eq!(reply.usage.unwrap().total(), 8);
    let body = sent(&server).await;
    assert_eq!(body["reasoning_format"], "parsed");
    assert_eq!(body["model"], "openai/gpt-oss-20b");
}

#[tokio::test]
async fn calls_tools_without_message_names() {
    let (server, model) = serve(ResponseTemplate::new(200).set_body_json(json!({
        "id": "r1", "model": "m",
        "choices": [{"index": 0, "finish_reason": "tool_calls", "message": {
            "role": "assistant",
            "tool_calls": [{"id": "call_x", "type": "function",
                            "function": {"name": "add", "arguments": "{\"a\":1}"}}]}}]
    })))
    .await;
    let earlier = ToolCall {
        extras: Default::default(),
        id: "c0".into(),
        name: "add".into(),
        args: json!({}),
    };
    let request = ChatRequest::new(vec![
        Message::human("h").with_name("ada"),
        Message::Ai(AiMessage {
            content: vec![ContentBlock::ToolCall(earlier)],
            name: Some("agent".into()),
            ..Default::default()
        }),
        Message::Tool(ToolMessage {
            tool_call_id: "c0".into(),
            name: "add".into(),
            content: "0".into(),
            content_blocks: Vec::new(),
            is_error: false,
            artifact: None,
            ..ToolMessage::default()
        }),
    ])
    .with_tools(vec![ToolDefinition {
        name: "add".into(),
        description: "d".into(),
        parameters: json!({"type": "object"}),
    }])
    .with_tool_choice(ToolChoice::Required)
    .with_max_tokens(9);
    let reply = model.generate(&request).await.unwrap();
    let call = reply.tool_calls().next().unwrap();
    assert_eq!((call.id.as_str(), &call.args), ("call_x", &json!({"a": 1})));
    assert_eq!(reply.stop_reason, Some(StopReason::ToolUse));
    let body = sent(&server).await;
    assert_eq!(body["tool_choice"], "required");
    assert_eq!(body["max_completion_tokens"], 9);
    // LangChain's ChatGroq sends no message names either.
    for message in body["messages"].as_array().unwrap() {
        assert!(message.get("name").is_none(), "{message}");
    }
}

#[tokio::test]
async fn streams_reasoning_text_and_usage() {
    let mut last = delta(json!({}), Some("stop"));
    last["x_groq"] = json!({"id": "req", "usage": {"prompt_tokens": 2, "completion_tokens": 3}});
    let events = [
        delta(json!({"role": "assistant", "reasoning": "think"}), None),
        delta(json!({"reasoning": "ing"}), None),
        delta(json!({"content": "Mer"}), None),
        delta(json!({"content": "haba"}), None),
        last,
    ];
    let (_server, model) = serve(sse(&events)).await;
    let request = ChatRequest::new(vec![Message::human("h")]);
    let reply = collect_stream(model.stream(&request).await.unwrap()).await.unwrap();
    assert_eq!(reply.text(), "Merhaba");
    assert_eq!(reasoning_text(&reply.content[0], "groq"), Some("thinking"));
    assert_eq!(reply.usage.unwrap().total(), 5);
    assert_eq!(reply.stop_reason, Some(StopReason::EndTurn));
}

#[tokio::test]
async fn errors_name_groq_and_hide_the_key() {
    let body = json!({"error": {"message": format!("Invalid API Key {KEY}"),
                                "type": "invalid_request_error", "code": "invalid_api_key"}});
    let server = MockServer::start().await;
    Mock::given(path("/chat/completions"))
        .respond_with(ResponseTemplate::new(401).set_body_json(body))
        .mount(&server)
        .await;
    let model = ChatGroq::with_config("m", &KEY.into(), HttpConfig::new(server.uri())).unwrap();
    let error = model.generate(&ChatRequest::new(vec![Message::human("h")])).await.unwrap_err();
    assert!(matches!(&error, Error::Provider { provider, status: Some(401), .. }
        if provider == "groq"));
    let shown = format!("{error} {error:?}");
    assert!(!shown.contains(KEY), "{shown}");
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

/// The `response_format` sent for JSON schema with `strict` on `model`.
async fn json_schema_format(model: &str, strict: Option<bool>) -> Value {
    use langchain_core::language_models::{
        StructuredOutputMethod, StructuredOutputOptions, StructuredSchema, with_structured_output,
    };
    use langchain_core::runnables::Runnable;
    let reply = json!({"id": "r", "model": model, "choices": [{"index": 0,
        "message": {"role": "assistant", "content": "{\"a\": 1}"}, "finish_reason": "stop"}]});
    let server = MockServer::start().await;
    Mock::given(path("/chat/completions"))
        .respond_with(ResponseTemplate::new(200).set_body_json(reply))
        .mount(&server)
        .await;
    let chat = ChatGroq::with_config(model, &KEY.into(), HttpConfig::new(server.uri())).unwrap();
    let schema = json!({"title": "A", "type": "object",
        "properties": {"a": {"type": "integer"}}, "required": ["a"]});
    let options =
        StructuredOutputOptions { method: Some(StructuredOutputMethod::JsonSchema), strict };
    let structured = with_structured_output::<Value>(
        std::sync::Arc::new(chat),
        StructuredSchema::from_value(schema).unwrap(),
        options,
    )
    .unwrap();
    structured.invoke(vec![Message::human("h")]).await.unwrap();
    sent(&server).await["response_format"].clone()
}

#[tokio::test]
async fn json_schema_ignores_only_strict_true_on_other_models() {
    // `strict=True` is ignored: no `strict`, and the schema is not closed.
    let format = json_schema_format("llama-3.3-70b-versatile", Some(true)).await;
    assert!(format["json_schema"].get("strict").is_none(), "{format}");
    assert!(format["json_schema"]["schema"].get("additionalProperties").is_none());
    // An explicit `false` is kept.
    let format = json_schema_format("llama-3.3-70b-versatile", Some(false)).await;
    assert_eq!(format["json_schema"]["strict"], false);
    // The models that take it get `strict=True` and a closed schema.
    let format = json_schema_format("openai/gpt-oss-20b", Some(true)).await;
    assert_eq!(format["json_schema"]["strict"], true);
    assert_eq!(format["json_schema"]["schema"]["additionalProperties"], false);
}
