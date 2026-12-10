//! Wire format and decoding against a local server.

#![allow(clippy::unwrap_used)]

use futures::StreamExt;
use langchain_core::language_models::{ToolChoice, collect_stream};
use langchain_core::tools::ToolDefinition;
use langchain_core::*;
use langchain_mistralai::{ChatMistralAi, HttpConfig, MistralAiEmbeddings};
use serde_json::{Value, json};
use wiremock::matchers::{body_partial_json, header, path};
use wiremock::{Mock, MockServer, Request, ResponseTemplate};

async fn serve(response: ResponseTemplate) -> (MockServer, ChatMistralAi) {
    let server = MockServer::start().await;
    Mock::given(path("/chat/completions"))
        .and(header("authorization", "Bearer k"))
        .respond_with(response)
        .mount(&server)
        .await;
    let model =
        ChatMistralAi::with_config("m", &"k".into(), HttpConfig::new(server.uri())).unwrap();
    (server, model)
}

async fn sent(server: &MockServer) -> Value {
    server.received_requests().await.unwrap()[0].body_json().unwrap()
}

fn reply(finish: &str) -> ResponseTemplate {
    ResponseTemplate::new(200).set_body_json(json!({
        "id": "r1", "model": "m-1",
        "choices": [{"index": 0, "finish_reason": finish,
                     "message": {"role": "assistant", "content": "hi"}}],
        "usage": {"prompt_tokens": 3, "completion_tokens": 1, "total_tokens": 4}
    }))
}

fn tool_turn(id: &str) -> [Message; 2] {
    let call = ToolCall { id: id.into(), name: "t".into(), args: json!({"y": 2}) };
    [
        Message::Ai(AiMessage {
            content: vec![ContentBlock::ToolCall(call)],
            ..Default::default()
        }),
        Message::Tool(ToolMessage {
            tool_call_id: id.into(),
            name: "t".into(),
            content: "ok".into(),
            content_blocks: Vec::new(),
            is_error: false,
            artifact: None,
            ..ToolMessage::default()
        }),
    ]
}

#[tokio::test]
async fn sends_mistral_fields() {
    let (server, model) = serve(ResponseTemplate::new(200).set_body_json(json!({
        "id": "r1", "model": "m-1",
        "choices": [{"index": 0, "finish_reason": "tool_calls", "message": {
            "role": "assistant", "content": "",
            "tool_calls": [{"id": "Ab3De6Gh9", "type": "function",
                            "function": {"name": "t", "arguments": "{\"x\":1}"}}]}}],
        "usage": {"prompt_tokens": 9, "completion_tokens": 2, "total_tokens": 11}
    })))
    .await;
    let mut messages = vec![Message::human("h")];
    messages.extend(tool_turn("call_abc123"));
    messages.extend(tool_turn("xY7zW8vU1"));
    let request = ChatRequest::new(messages)
        .with_tools(vec![ToolDefinition {
            name: "t".into(),
            description: "d".into(),
            parameters: json!({"type": "object"}),
        }])
        .with_tool_choice(ToolChoice::Required)
        .with_max_tokens(5);
    let reply = model.generate(&request).await.unwrap();

    assert_eq!(model.provider(), "mistralai");
    assert_eq!(model.model_name(), "m");
    assert_eq!(reply.stop_reason, Some(StopReason::ToolUse));
    assert_eq!(reply.tool_calls().next().unwrap().id, "Ab3De6Gh9");
    assert_eq!(reply.usage.unwrap().total(), 11);

    let body = sent(&server).await;
    assert_eq!(body["max_tokens"], 5);
    assert!(body.get("max_completion_tokens").is_none());
    assert!(body.get("stream").is_none() && body.get("stream_options").is_none());
    // `ChatMistralAI` passes the string on: `"required"` stays.
    assert_eq!(body["tool_choice"], "required");
    let messages = body["messages"].as_array().unwrap();
    let foreign = messages[1]["tool_calls"][0]["id"].as_str().unwrap();
    assert_eq!(foreign.len(), 9);
    assert!(foreign.bytes().all(|b| b.is_ascii_alphanumeric()));
    assert_eq!(
        messages[2],
        json!({"role": "tool", "content": "ok", "tool_call_id": foreign, "name": "t"})
    );
    assert_eq!(messages[3]["tool_calls"][0]["id"], "xY7zW8vU1");
    assert_eq!(messages[4]["tool_call_id"], "xY7zW8vU1");
    assert_eq!(messages[4]["name"], "t");
}

#[tokio::test]
async fn maps_finish_reasons() {
    let request = ChatRequest::new(vec![Message::human("h")]);
    let (_server, model) = serve(reply("model_length")).await;
    let message = model.generate(&request).await.unwrap();
    assert_eq!(message.stop_reason, Some(StopReason::MaxTokens));

    let (_server, model) = serve(reply("error")).await;
    let error = model.generate(&request).await.unwrap_err();
    assert!(matches!(&error, Error::Provider { provider, .. } if provider == "mistralai"));
}

#[tokio::test]
async fn names_mistral_in_errors() {
    let request = ChatRequest::new(vec![Message::human("h")]);
    let body = json!({"object": "error", "message": "bad key", "type": "invalid_request"});
    let (_server, model) = serve(ResponseTemplate::new(401).set_body_json(body)).await;
    let error = model.generate(&request).await.unwrap_err();
    assert!(matches!(&error, Error::Provider { provider, status: Some(401), .. }
        if provider == "mistralai"));
    assert!(error.to_string().starts_with("mistralai"));

    // A request without the expected key is not matched by the mock.
    let server = MockServer::start().await;
    Mock::given(path("/chat/completions"))
        .and(header("authorization", "Bearer k"))
        .respond_with(reply("stop"))
        .mount(&server)
        .await;
    let wrong =
        ChatMistralAi::with_config("m", &"x".into(), HttpConfig::new(server.uri())).unwrap();
    assert!(wrong.generate(&request).await.is_err());
}

fn sse(events: &[Value], done: bool) -> ResponseTemplate {
    let mut body: String = events.iter().map(|e| format!("data: {e}\n\n")).collect();
    if done {
        body.push_str("data: [DONE]\n\n");
    }
    ResponseTemplate::new(200).set_body_raw(body, "text/event-stream")
}

fn delta(delta: Value, finish: Option<&str>) -> Value {
    json!({"id": "r", "model": "m", "choices": [{"index": 0, "delta": delta, "finish_reason": finish}]})
}

#[tokio::test]
async fn streams_with_usage_in_the_last_chunk() {
    let mut last = delta(json!({"content": ""}), Some("tool_calls"));
    last["usage"] = json!({"prompt_tokens": 1, "completion_tokens": 2, "total_tokens": 3});
    let events = [
        delta(json!({"role": "assistant", "content": ""}), None),
        delta(json!({"content": "Mer"}), None),
        delta(json!({"content": "haba"}), None),
        // Mistral sends each call whole, possibly without an index.
        delta(
            json!({"tool_calls": [
                {"id": "Ab3De6Gh9", "function": {"name": "t", "arguments": "{\"x\":1}"}},
                {"id": "Zz9Yy8Xx7", "function": {"name": "u", "arguments": "{}"}}]}),
            None,
        ),
        last,
    ];
    let (server, model) = serve(sse(&events, true)).await;
    let request = ChatRequest::new(vec![Message::human("h")]);
    let reply = collect_stream(model.stream(&request).await.unwrap()).await.unwrap();
    assert_eq!(reply.text(), "Merhaba");
    let calls: Vec<_> = reply.tool_calls().map(|c| (c.id.as_str(), c.name.as_str())).collect();
    assert_eq!(calls, [("Ab3De6Gh9", "t"), ("Zz9Yy8Xx7", "u")]);
    assert_eq!(reply.stop_reason, Some(StopReason::ToolUse));
    assert_eq!(reply.usage.unwrap().total(), 3);
    let body = sent(&server).await;
    assert_eq!(body["stream"], true);
    assert!(body.get("stream_options").is_none());
}

#[tokio::test]
async fn stream_errors_name_mistral() {
    let request = ChatRequest::new(vec![Message::human("h")]);
    let (_server, model) = serve(sse(&[delta(json!({"content": "x"}), Some("error"))], true)).await;
    let results: Vec<_> = model.stream(&request).await.unwrap().collect().await;
    let error = results.into_iter().find_map(Result::err).unwrap();
    assert!(matches!(&error, Error::Provider { provider, .. } if provider == "mistralai"));

    let (_server, model) = serve(sse(&[json!({"error": {"message": "overloaded"}})], false)).await;
    let error = collect_stream(model.stream(&request).await.unwrap()).await.unwrap_err();
    assert!(error.to_string().contains("overloaded"));
    assert!(matches!(&error, Error::Provider { provider, .. } if provider == "mistralai"));
}

#[tokio::test]
async fn embeds_in_order() {
    let server = MockServer::start().await;
    Mock::given(path("/embeddings"))
        .and(header("authorization", "Bearer k"))
        .and(body_partial_json(json!({"model": "mistral-embed", "encoding_format": "float"})))
        .respond_with(|request: &Request| {
            let body: Value = request.body_json().unwrap();
            assert!(body.get("dimensions").is_none());
            let inputs = body["input"].as_array().unwrap();
            let data: Vec<_> = inputs
                .iter()
                .enumerate()
                .rev()
                .map(|(index, text)| {
                    let value: f32 = text.as_str().unwrap().parse().unwrap();
                    json!({"object": "embedding", "index": index, "embedding": [value]})
                })
                .collect();
            ResponseTemplate::new(200).set_body_json(json!({"data": data}))
        })
        .expect(3)
        .mount(&server)
        .await;
    let embeddings = MistralAiEmbeddings::with_config(
        "mistral-embed",
        &"k".into(),
        HttpConfig::new(server.uri()),
    )
    .unwrap();
    let texts: Vec<String> = (0..300).map(|i| i.to_string()).collect();
    let vectors = embeddings.embed_documents(&texts).await.unwrap();
    assert_eq!(vectors.len(), 300);
    assert!(vectors.iter().enumerate().all(|(i, v)| v == &[i as f32]));
    assert_eq!(embeddings.embed_query("7").await.unwrap(), [7.0]);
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
    let call = ToolCall { id: "c1".into(), name: "t".into(), args: json!({}) };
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
