//! Wire format and decoding against a local server.

#![allow(clippy::unwrap_used)]

use futures::StreamExt;
use langchain_core::language_models::collect_stream;
use langchain_core::tools::ToolDefinition;
use langchain_core::*;
use langchain_openrouter::{ChatOpenRouter, HttpConfig, ProviderPreferences, reasoning_text};
use serde_json::{Value, json};
use wiremock::matchers::{header, path};
use wiremock::{Mock, MockServer, ResponseTemplate};

const KEY: &str = "sk-or-v1-secret";

async fn serve(response: ResponseTemplate) -> (MockServer, ChatOpenRouter) {
    let server = MockServer::start().await;
    Mock::given(path("/chat/completions"))
        .and(header("authorization", format!("Bearer {KEY}").as_str()))
        .respond_with(response)
        .mount(&server)
        .await;
    let model = ChatOpenRouter::with_config(
        "anthropic/claude-sonnet-4.5",
        &KEY.into(),
        HttpConfig::new(server.uri()),
    )
    .unwrap();
    (server, model)
}

async fn sent(server: &MockServer) -> Value {
    server.received_requests().await.unwrap()[0].body_json().unwrap()
}

fn sse(body: String) -> ResponseTemplate {
    ResponseTemplate::new(200).set_body_raw(body, "text/event-stream")
}

fn delta(delta: Value, finish: Option<&str>) -> Value {
    json!({"id": "gen-1", "model": "m", "choices": [{"index": 0, "delta": delta, "finish_reason": finish}]})
}

#[tokio::test]
async fn sends_attribution_and_routing() {
    let (server, model) = serve(ResponseTemplate::new(200).set_body_json(json!({
        "id": "gen-1", "model": "anthropic/claude-sonnet-4.5", "provider": "Anthropic",
        "choices": [{"index": 0, "finish_reason": "stop", "native_finish_reason": "end_turn",
                     "message": {"role": "assistant", "content": "hi", "reasoning": "short",
                                 "reasoning_details": [{"type": "reasoning.text", "text": "short"}]}}],
        "usage": {"prompt_tokens": 3, "completion_tokens": 1, "total_tokens": 4}
    })))
    .await;
    let preferences = ProviderPreferences {
        order: vec!["anthropic".into()],
        allow_fallbacks: Some(false),
        data_collection: Some("deny".into()),
        ..Default::default()
    };
    let model = model
        .with_app(Some("https://example.com"), Some("My App"))
        .unwrap()
        .with_provider_preferences(&preferences)
        .unwrap()
        .with_fallback_models(&["openai/gpt-4o".into()])
        .unwrap()
        .with_reasoning_effort("high")
        .unwrap();
    let reply = model.generate(&ChatRequest::new(vec![Message::human("h")])).await.unwrap();
    assert_eq!(model.provider(), "openrouter");
    assert_eq!(model.model_name(), "anthropic/claude-sonnet-4.5");
    assert!(!model.supports_native_structured_output());
    assert_eq!(reply.text(), "hi");
    assert_eq!(reasoning_text(&reply.content[0], "openrouter"), Some("short"));

    let request = &server.received_requests().await.unwrap()[0];
    let header = |name: &str| request.headers.get(name).unwrap().to_str().unwrap().to_owned();
    assert_eq!(header("http-referer"), "https://example.com");
    assert_eq!(header("x-openrouter-title"), "My App");
    assert_eq!(header("x-title"), "My App");
    let body = sent(&server).await;
    assert_eq!(
        body["provider"],
        json!({"order": ["anthropic"], "allow_fallbacks": false, "data_collection": "deny"})
    );
    assert_eq!(body["models"], json!(["openai/gpt-4o"]));
    assert_eq!(body["reasoning"], json!({"effort": "high"}));
}

#[tokio::test]
async fn refuses_to_replace_request_fields() {
    let (_server, model) = serve(ResponseTemplate::new(500)).await;
    assert!(matches!(model.clone().with_body_field("messages", json!([])), Err(Error::Config(_))));
    assert!(matches!(model.clone().with_body_field("max_tokens", json!(1)), Err(Error::Config(_))));
    assert!(model.with_body_field("plugins", json!([{"id": "web"}])).is_ok());
}

#[tokio::test]
async fn returns_tool_calls() {
    let (_server, model) = serve(ResponseTemplate::new(200).set_body_json(json!({
        "id": "gen-2", "model": "m",
        "choices": [{"index": 0, "finish_reason": "tool_calls", "message": {
            "role": "assistant", "content": "",
            "tool_calls": [{"id": "toolu_1", "type": "function",
                            "function": {"name": "lookup", "arguments": "{\"id\":7}"}}]}}]
    })))
    .await;
    let request = ChatRequest::new(vec![Message::human("h")]).with_tools(vec![ToolDefinition {
        name: "lookup".into(),
        description: "d".into(),
        parameters: json!({"type": "object"}),
    }]);
    let reply = model.generate(&request).await.unwrap();
    let call = reply.tool_calls().next().unwrap();
    assert_eq!((call.id.as_str(), &call.args), ("toolu_1", &json!({"id": 7})));
    assert_eq!(reply.stop_reason, Some(StopReason::ToolUse));
}

#[tokio::test]
async fn streams_past_processing_comments() {
    let mut body = String::from(": OPENROUTER PROCESSING\n\n");
    for event in [
        delta(json!({"role": "assistant", "content": "", "reasoning": "r"}), None),
        delta(json!({"content": "Mer"}), None),
        delta(json!({"content": "haba"}), Some("stop")),
    ] {
        body.push_str(&format!("data: {event}\n\n"));
    }
    body.push_str(": OPENROUTER PROCESSING\n\n");
    body.push_str(&format!(
        "data: {}\n\n",
        json!({"id": "gen-1", "choices": [], "usage": {"prompt_tokens": 1, "completion_tokens": 2}})
    ));
    body.push_str("data: [DONE]\n\n");
    let (server, model) = serve(sse(body)).await;
    let request = ChatRequest::new(vec![Message::human("h")]);
    let reply = collect_stream(model.stream(&request).await.unwrap()).await.unwrap();
    assert_eq!(reply.text(), "Merhaba");
    assert_eq!(reasoning_text(&reply.content[0], "openrouter"), Some("r"));
    assert_eq!(reply.usage.unwrap().total(), 3);
    assert_eq!(sent(&server).await["stream"], true);
}

#[tokio::test]
async fn errors_name_openrouter_and_hide_the_key() {
    let server = MockServer::start().await;
    Mock::given(path("/chat/completions"))
        .respond_with(ResponseTemplate::new(401).set_body_json(json!({
            "error": {"code": 401, "message": format!("No auth credentials found for {KEY}")}
        })))
        .mount(&server)
        .await;
    let model =
        ChatOpenRouter::with_config("m", &KEY.into(), HttpConfig::new(server.uri())).unwrap();
    let error = model.generate(&ChatRequest::new(vec![Message::human("h")])).await.unwrap_err();
    assert!(matches!(&error, Error::Provider { provider, status: Some(401), .. }
        if provider == "openrouter"));
    let shown = format!("{error} {error:?}");
    assert!(!shown.contains(KEY), "{shown}");

    // An error after the stream began ends it with an error.
    let body = format!(
        "data: {}\n\ndata: {}\n\n",
        delta(json!({"content": "x"}), None),
        json!({"id": "gen-1", "error": {"code": 502, "message": "upstream failed"},
               "choices": [{"index": 0, "delta": {"content": ""}, "finish_reason": "error"}]})
    );
    let (_server, model) = serve(sse(body)).await;
    let results: Vec<_> =
        model.stream(&ChatRequest::new(vec![Message::human("h")])).await.unwrap().collect().await;
    let error = results.into_iter().find_map(Result::err).unwrap();
    assert!(error.to_string().contains("upstream failed"), "{error}");
    assert!(matches!(&error, Error::Provider { provider, .. } if provider == "openrouter"));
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
async fn media_blocks_go_as_chat_openrouter_sends_them() {
    use langchain_core::messages::DataContent;
    let blocks = vec![
        ContentBlock::image_url("https://x.test/a.png"),
        ContentBlock::image_base64("image/png", "AAAA"),
        ContentBlock::File(DataContent::from_url("https://x.test/a.pdf").with_filename("a.pdf")),
        ContentBlock::File(DataContent::from_base64("application/pdf", "JVBE")),
        ContentBlock::Audio(DataContent::from_base64("audio/mp3", "SUQz")),
        ContentBlock::Video(DataContent::from_url("https://x.test/v.mp4")),
        ContentBlock::Video(DataContent::from_base64("video/webm", "GkXf")),
    ];
    let expected = json!([
        {"type": "image_url", "image_url": {"url": "https://x.test/a.png"}},
        {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}},
        {"type": "file", "file": {"file_data": "https://x.test/a.pdf", "filename": "a.pdf"}},
        {"type": "file", "file": {"file_data": "data:application/pdf;base64,JVBE"}},
        {"type": "input_audio", "input_audio": {"data": "SUQz", "format": "mp3"}},
        {"type": "video_url", "video_url": {"url": "https://x.test/v.mp4"}},
        {"type": "video_url", "video_url": {"url": "data:video/webm;base64,GkXf"}},
    ]);
    let (user, tool) = send_media(blocks).await;
    assert_eq!(user, expected);
    assert_eq!(tool, expected);
    assert!(ChatModel::supports_media(
        &ChatOpenRouter::new("m", &KEY.into()).unwrap(),
        "application/pdf"
    ));
}
