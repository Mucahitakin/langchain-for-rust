//! Wire format and decoding against a local server.

#![allow(clippy::unwrap_used)]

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
    let call = ToolCall {
        extras: Default::default(),
        id: id.into(),
        name: "t".into(),
        args: json!({"y": 2}),
    };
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
    assert!(body["stream"] == false && body.get("stream_options").is_none());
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

    // `ChatMistralAI` returns the message, with `finish_reason="error"`.
    let (_server, model) = serve(reply("error")).await;
    let message = model.generate(&request).await.unwrap();
    assert_eq!(message.stop_reason, Some(StopReason::Other("error".into())));
    assert_eq!(message.response_metadata["finish_reason"], "error");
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
    let reply = collect_stream(model.stream(&request).await.unwrap()).await.unwrap();
    assert_eq!(reply.stop_reason, Some(StopReason::Other("error".into())));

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

#[tokio::test]
async fn sends_chatmistralai_defaults_settings_and_call_fields() {
    let (server, model) = serve(reply("stop")).await;
    model.generate(&ChatRequest::new(vec![Message::human("h")])).await.unwrap();
    let body = sent(&server).await;
    // LangChain always sends its temperature and top_p defaults.
    assert_eq!(body["temperature"], 0.7);
    assert_eq!(body["top_p"], 1);
    assert!(body.get("random_seed").is_none() && body.get("safe_prompt").is_none());

    let (server, model) = serve(reply("stop")).await;
    let model = model
        .with_temperature(0.2)
        .unwrap()
        .with_top_p(0.5)
        .unwrap()
        .with_random_seed(42)
        .unwrap()
        .with_safe_mode(true)
        .unwrap()
        .with_reasoning_effort("high")
        .unwrap()
        .with_stop(["END"]);
    let mut request = ChatRequest::new(vec![Message::human("h")]);
    request.provider_options.insert("mistralai".into(), json!({"prompt_mode": "reasoning"}));
    model.generate(&request).await.unwrap();
    let body = sent(&server).await;
    assert_eq!(body["temperature"].as_f64().unwrap() as f32, 0.2);
    assert_eq!(body["top_p"], 0.5);
    assert_eq!(body["random_seed"], 42);
    assert_eq!(body["safe_prompt"], true);
    assert_eq!(body["reasoning_effort"], "high");
    assert_eq!(body["stop"], json!(["END"]));
    assert_eq!(body["prompt_mode"], "reasoning");

    let (_server, model) = serve(reply("stop")).await;
    assert!(model.clone().with_temperature(1.5).is_err());
    assert!(model.clone().with_top_p(-0.1).is_err());
    let model = model.with_body_field("safe_mode", json!(false)).unwrap();
    let model = model.with_body_field("temperature", json!(0.1)).unwrap();
    drop(model);
}

#[tokio::test]
async fn sends_messages_as_chatmistralai_formats_them() {
    let (server, model) = serve(reply("stop")).await;
    let mut messages = vec![Message::system("s"), Message::human("h")];
    let call = ToolCall {
        extras: Default::default(),
        id: "call_abc123".into(),
        name: "t".into(),
        args: json!({"y": 2, "s": "é"}),
    };
    let mut prefixed = AiMessage::new("Sure");
    prefixed.additional_kwargs.insert("prefix".into(), json!(true));
    messages.extend([
        // Text and tool calls: only the tool calls go.
        Message::Ai(AiMessage {
            content: vec![ContentBlock::text("thinking"), ContentBlock::ToolCall(call)],
            ..Default::default()
        }),
        Message::Tool(ToolMessage::new("call_abc123", "t", "ok")),
        Message::Ai(prefixed),
    ]);
    model.generate(&ChatRequest::new(messages)).await.unwrap();
    let body = sent(&server).await;
    // `completion_with_retry` sets `stream`.
    assert_eq!(body["stream"], false);
    assert_eq!(
        body["messages"],
        json!([
            {"role": "system", "content": "s"},
            {"role": "user", "content": "h"},
            // No `type`, `json.dumps(args, ensure_ascii=False)`, and the id
            // `_convert_tool_call_id_to_mistral_compatible` gives.
            {"role": "assistant", "content": "", "tool_calls": [{"id": "eyvxv1det",
                "function": {"name": "t", "arguments": "{\"y\": 2, \"s\": \"é\"}"}}]},
            {"role": "tool", "content": "ok", "tool_call_id": "eyvxv1det", "name": "t"},
            {"role": "assistant", "content": "Sure", "prefix": true}
        ])
    );
}

#[tokio::test]
async fn reads_thinking_and_reference_chunks_and_sends_them_back() {
    let content = json!([
        {"type": "thinking", "thinking": [{"type": "text", "text": "Let me "}, {"type": "text", "text": "see."}]},
        {"type": "text", "text": "Paris"},
        {"type": "reference", "text": " is the capital", "reference_ids": [1]},
        {"type": "image_url", "image_url": "u"}
    ]);
    let (server, model) = serve(ResponseTemplate::new(200).set_body_json(json!({
        "id": "r1", "model": "magistral",
        "choices": [{"index": 0, "finish_reason": "stop",
                     "message": {"role": "assistant", "content": content}}]
    })))
    .await;
    let reply = model.generate(&ChatRequest::new(vec![Message::human("h")])).await.unwrap();
    // `_normalize_mistral_content` and `_convert_to_v1_from_mistral`.
    assert_eq!(reply.text(), "Paris is the capital");
    let ContentBlock::Reasoning(reasoning) = &reply.content[0] else {
        panic!("{:?}", reply.content)
    };
    assert_eq!(reasoning.reasoning, "Let me see.");
    let ContentBlock::Text { annotations, .. } = &reply.content[2] else { panic!() };
    let langchain_core::messages::Annotation::Citation(citation) = &annotations[0] else {
        panic!()
    };
    assert_eq!(citation.extras, json!({"reference_ids": [1]}).as_object().unwrap().clone());
    assert!(matches!(&reply.content[3], ContentBlock::NonStandard { value, .. }
        if value["type"] == "image_url"));

    // Sent back as the list it came as: thinking chunks, and text chunks
    // without their references (`_clean_block`).
    let request =
        ChatRequest::new(vec![Message::human("h"), Message::Ai(reply), Message::human("?")]);
    model.generate(&request).await.unwrap();
    let body: Value = server.received_requests().await.unwrap()[1].body_json().unwrap();
    assert_eq!(
        body["messages"][1]["content"],
        json!([
            {"type": "thinking", "thinking": [{"type": "text", "text": "Let me see."}]},
            {"type": "text", "text": "Paris"},
            {"type": "text", "text": " is the capital"}
        ])
    );
}

#[tokio::test]
async fn streams_typed_chunks_with_langchain_indexes() {
    let events = [
        delta(
            json!({"role": "assistant", "content": [
            {"type": "thinking", "thinking": [{"type": "text", "text": "Hm"}]}]}),
            None,
        ),
        delta(
            json!({"content": [{"type": "thinking", "thinking": [{"type": "text", "text": "m."}]}]}),
            None,
        ),
        // Plain text after a list goes as a text chunk with the next index.
        delta(json!({"content": "Par"}), None),
        delta(json!({"content": [{"type": "text", "text": "is"}]}), None),
        delta(
            json!({"tool_calls": [
            {"id": "Ab3De6Gh9", "function": {"name": "t", "arguments": "{}"}}]}),
            Some("tool_calls"),
        ),
    ];
    let (_server, model) = serve(sse(&events, true)).await;
    let reply =
        collect_stream(model.stream(&ChatRequest::new(vec![Message::human("h")])).await.unwrap())
            .await
            .unwrap();
    assert_eq!(reply.text(), "Paris");
    let ContentBlock::Reasoning(reasoning) = &reply.content[0] else {
        panic!("{:?}", reply.content)
    };
    assert_eq!(reasoning.reasoning, "Hmm.");
    assert!(matches!(&reply.content[1], ContentBlock::Text { text, .. } if text == "Paris"));
    assert!(matches!(&reply.content[2], ContentBlock::ToolCall(call) if call.id == "Ab3De6Gh9"));
}

#[tokio::test]
async fn leaves_out_an_empty_tool_call_id() {
    let (server, model) = serve(reply("stop")).await;
    let mut messages = vec![Message::human("h")];
    messages.extend(tool_turn(""));
    model.generate(&ChatRequest::new(messages)).await.unwrap();
    let body = sent(&server).await;
    // `if _id := tool_call.get("id")`; the result still gets the hashed id.
    assert!(body["messages"][1]["tool_calls"][0].get("id").is_none());
    assert_eq!(body["messages"][2]["tool_call_id"], "RZwTDmWjE");
}

#[test]
fn uses_chatmistralai_client_settings() {
    let config = ChatMistralAi::http_config("https://api.mistral.ai/v1");
    assert_eq!(config.timeout, std::time::Duration::from_secs(120));
    assert_eq!(config.retry.max_retries, 4);
    assert_eq!(config.retry.retry_on, langchain_core::utils::RetryOn::Transport);
}

#[test]
fn embeddings_use_mistralaiembeddings_client_settings() {
    let config = MistralAiEmbeddings::http_config("https://api.mistral.ai/v1");
    assert_eq!(config.timeout, std::time::Duration::from_secs(120));
    assert_eq!(config.retry.max_retries, 4);
    assert_eq!(config.retry.retry_on, langchain_core::utils::RetryOn::TimeoutsAndBusyStatuses);
}
