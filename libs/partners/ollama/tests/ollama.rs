//! Wire format and decoding against a local server.

#![allow(clippy::unwrap_used)]

use langchain_core::language_models::{ToolChoice, collect_stream};
use langchain_core::messages::DataContent;
use langchain_core::tools::ToolDefinition;
use langchain_core::*;
use langchain_ollama::{ChatOllama, HttpConfig, OllamaEmbeddings};
use serde_json::{Value, json};
use wiremock::matchers::path;
use wiremock::{Mock, MockServer, ResponseTemplate};

async fn serve(at: &str, response: ResponseTemplate) -> MockServer {
    let server = MockServer::start().await;
    Mock::given(path(at)).respond_with(response).mount(&server).await;
    server
}

fn model(server: &MockServer) -> ChatOllama {
    ChatOllama::with_config("m", HttpConfig::new(server.uri())).unwrap()
}

fn ndjson(lines: &[Value]) -> ResponseTemplate {
    let body: String = lines.iter().map(|l| format!("{l}\n")).collect();
    ResponseTemplate::new(200).set_body_raw(body, "application/x-ndjson")
}

#[tokio::test]
async fn sends_images_tools_and_results() {
    let reply = json!({"model": "m", "done": true, "done_reason": "stop",
        "prompt_eval_count": 3, "eval_count": 4,
        "message": {"role": "assistant", "content": "", "tool_calls": [
            {"function": {"name": "t", "arguments": {"x": 1}}},
            {"function": {"name": "t", "arguments": {"x": 2}}}]}});
    let server = serve("/api/chat", ResponseTemplate::new(200).set_body_json(reply)).await;
    let mut request = ChatRequest::new(vec![
        Message::human_blocks(vec![
            ContentBlock::text("h"),
            ContentBlock::image_base64("image/png", "AAAA"),
        ]),
        Message::Tool(ToolMessage {
            tool_call_id: "c".into(),
            name: "t".into(),
            content: "r".into(),
            content_blocks: Vec::new(),
            // Sent as it is, as `ChatOllama` sends a `status="error"` result.
            is_error: true,
            artifact: None,
            ..ToolMessage::default()
        }),
    ])
    .with_tools(vec![ToolDefinition {
        name: "t".into(),
        description: "d".into(),
        parameters: json!({"type": "object"}),
    }])
    .with_max_tokens(7);
    let reply = model(&server).generate(&request).await.unwrap();
    let calls: Vec<_> = reply.tool_calls().collect();
    assert!(calls.len() == 2 && calls[0].id != calls[1].id);
    assert_eq!(reply.usage.unwrap().total(), 7);
    assert_eq!(
        server.received_requests().await.unwrap()[0].body_json::<Value>().unwrap(),
        json!({
            "model": "m",
            "messages": [
                {"role": "user", "content": "h", "images": ["AAAA"]},
                {"role": "tool", "content": "r", "tool_name": "t"}
            ],
            "tools": [{"type": "function", "function":
                {"name": "t", "description": "d", "parameters": {"type": "object"}}}],
            "options": {"num_predict": 7},
            // `ChatOllama._generate` streams and aggregates.
            "stream": true
        })
    );
    // As in `ChatOllama.bind_tools`, a forced choice is ignored.
    request.tool_choice = Some(ToolChoice::Required);
    model(&server).generate(&request).await.unwrap();
    let sent: Value =
        server.received_requests().await.unwrap().last().unwrap().body_json().unwrap();
    assert_eq!(sent["tools"][0]["function"]["name"], "t");
    assert!(sent.get("tool_choice").is_none());

    // JSON mode is `format="json"`.
    let mut json_mode = ChatRequest::new(vec![Message::human("h")]);
    json_mode.json_mode = true;
    model(&server).generate(&json_mode).await.unwrap();
    let sent: Value =
        server.received_requests().await.unwrap().last().unwrap().body_json().unwrap();
    assert_eq!(sent["format"], "json");
}

#[tokio::test]
async fn streams_lines() {
    let server = serve(
        "/api/chat",
        ndjson(&[
            json!({"model": "m", "message": {"content": "Mer"}, "done": false}),
            json!({"model": "m", "message": {"content": "haba", "tool_calls": [
                {"function": {"name": "t", "arguments": {}}}]}, "done": false}),
            json!({"model": "m", "message": {"content": ""}, "done": true,
                "done_reason": "length", "eval_count": 2}),
        ]),
    )
    .await;
    let request = ChatRequest::new(vec![Message::human("h")]);
    let reply = collect_stream(model(&server).stream(&request).await.unwrap()).await.unwrap();
    assert_eq!((reply.text().as_str(), reply.tool_calls().count()), ("Merhaba", 1));
    assert_eq!(reply.stop_reason, Some(StopReason::MaxTokens));
}

#[tokio::test]
async fn failed_or_cut_off_streams_are_errors() {
    let request = ChatRequest::new(vec![Message::human("h")]);
    let first = json!({"message": {"content": "a"}, "done": false});
    let server = serve("/api/chat", ndjson(&[first.clone(), json!({"error": "boom"})])).await;
    let stream = model(&server).stream(&request).await.unwrap();
    assert!(collect_stream(stream).await.is_err());
    // A stream cut off before its `done` line is aggregated as it is, as
    // `_chat_stream_with_aggregation` does.
    let cut = json!({"message": {"content": "b"}, "done": false});
    let server = serve("/api/chat", ndjson(&[first, cut])).await;
    let stream = model(&server).stream(&request).await.unwrap();
    assert_eq!(collect_stream(stream).await.unwrap().text(), "ab");
    assert_eq!(model(&server).generate(&request).await.unwrap().text(), "ab");
}

#[tokio::test]
async fn checks_the_number_of_embeddings() {
    let body = json!({"embeddings": [[1.0, 2.0]]});
    let server = serve("/api/embed", ResponseTemplate::new(200).set_body_json(body)).await;
    let embeddings = OllamaEmbeddings::with_config("e", HttpConfig::new(server.uri())).unwrap();
    assert_eq!(embeddings.embed_query("a").await.unwrap(), [1.0, 2.0]);
    assert!(embeddings.embed_documents(&["a".into(), "b".into()]).await.is_err());
}

#[tokio::test]
async fn a_multimodal_result_sends_its_text_and_images() {
    let reply = json!({"model": "m", "done": true, "done_reason": "stop",
        "message": {"role": "assistant", "content": "ok"}});
    let server = serve("/api/chat", ResponseTemplate::new(200).set_body_json(reply)).await;
    let image = ContentBlock::image_base64("image/png", "AAAA");
    let result = ToolMessage::new("c1", "t", "").with_blocks(vec![
        ContentBlock::text("a"),
        image,
        ContentBlock::text("b"),
    ]);
    let request = ChatRequest::new(vec![Message::human("h"), result.into()]);
    model(&server).generate(&request).await.unwrap();
    let body: Value = server.received_requests().await.unwrap()[0].body_json().unwrap();
    assert_eq!(
        body["messages"][1],
        json!({"role": "tool", "content": "a\nb", "images": ["AAAA"], "tool_name": "t"})
    );
}

#[tokio::test]
async fn user_text_is_joined_by_line_breaks_and_only_base64_images_are_sent() {
    let reply = json!({"model": "m", "done": true, "done_reason": "stop",
        "message": {"role": "assistant", "content": "ok"}});
    let server = serve("/api/chat", ResponseTemplate::new(200).set_body_json(reply)).await;
    let blocks = vec![
        ContentBlock::text("a"),
        ContentBlock::image_base64("image/png", "AAAA"),
        ContentBlock::text("b"),
    ];
    let request = ChatRequest::new(vec![Message::human_blocks(blocks)]);
    model(&server).generate(&request).await.unwrap();
    let body: Value = server.received_requests().await.unwrap()[0].body_json().unwrap();
    assert_eq!(body["messages"][0], json!({"role": "user", "content": "a\nb", "images": ["AAAA"]}));

    let cases = [
        (ContentBlock::image_url("https://x.test/a.png"), "in-line base64"),
        (ContentBlock::Image(DataContent::from_file_id("f")), "in-line base64"),
        (ContentBlock::Audio(DataContent::from_base64("audio/wav", "UklG")), "audio not supported"),
        (
            ContentBlock::File(DataContent::from_base64("application/pdf", "JVBE")),
            "file not supported",
        ),
    ];
    for (block, message) in cases {
        let user = ChatRequest::new(vec![Message::human_blocks(vec![block.clone()])]);
        let tool = ChatRequest::new(vec![
            Message::human("h"),
            ToolMessage::new("c1", "t", "").with_blocks(vec![block]).into(),
        ]);
        for request in [user, tool] {
            let error = model(&server).generate(&request).await.unwrap_err().to_string();
            assert!(error.contains(message), "{error}");
        }
    }
    assert_eq!(server.received_requests().await.unwrap().len(), 1);
}

#[tokio::test]
async fn thinking_and_metadata_like_python() {
    let server = serve(
        "/api/chat",
        ndjson(&[
            json!({"model": "qwen3", "message": {"content": "", "thinking": "Hm"}, "done": false}),
            json!({"model": "qwen3", "message": {"content": "", "thinking": "m."}, "done": false}),
            json!({"model": "qwen3", "message": {"content": "Yes"}, "done": false}),
            json!({"model": "qwen3", "message": {"content": ""}, "done": true,
                "done_reason": "stop", "prompt_eval_count": 3, "eval_count": 4,
                "total_duration": 10, "created_at": "2025-01-01T00:00:00Z"}),
        ]),
    )
    .await;
    let request = ChatRequest::new(vec![Message::human("h")]);
    // Without `reasoning`, LangChain keeps no thinking.
    let plain = collect_stream(model(&server).stream(&request).await.unwrap()).await.unwrap();
    assert_eq!(plain.content, vec![ContentBlock::text("Yes")]);
    let thinking = model(&server).with_reasoning(true);
    let reply = collect_stream(thinking.stream(&request).await.unwrap()).await.unwrap();
    assert_eq!(reply.content[0], ContentBlock::reasoning("Hmm."));
    assert_eq!(reply.text(), "Yes");
    let usage = reply.usage.unwrap();
    assert_eq!((usage.input_tokens, usage.output_tokens, usage.total_tokens), (3, 4, 7));
    let metadata = Value::Object(reply.response_metadata);
    assert_eq!(metadata["model_provider"], "ollama");
    assert_eq!(metadata["model_name"], "qwen3");
    assert_eq!(metadata["done_reason"], "stop");
    assert_eq!(metadata["total_duration"], 10);
    assert_eq!(metadata["eval_count"], 4);
}

#[tokio::test]
async fn sends_options_think_keep_alive_and_call_overrides() {
    let server = serve(
        "/api/chat",
        ResponseTemplate::new(200).set_body_json(json!({
            "model": "m", "message": {"role": "assistant", "content": "ok", "thinking": "t"},
            "done": true, "done_reason": "stop", "logprobs": [{"token": "ok", "logprob": -0.1}]
        })),
    )
    .await;
    let chat = model(&server)
        .with_num_ctx(8192)
        .with_top_k(40)
        .with_top_p(0.9)
        .with_seed(7)
        .with_option("mirostat", 2)
        .with_reasoning_level("high")
        .with_keep_alive("5m")
        .with_top_logprobs(3)
        .unwrap();
    let mut request = ChatRequest::new(vec![
        Message::human("h"),
        Message::Ai(AiMessage {
            content: vec![ContentBlock::reasoning("earlier"), ContentBlock::text("a")],
            ..AiMessage::default()
        }),
        Message::human("again"),
    ]);
    request.temperature = Some(0.5);
    let reply = chat.generate(&request).await.unwrap();
    let body: Value = server.received_requests().await.unwrap()[0].body_json().unwrap();
    assert_eq!(
        body["options"],
        json!({"num_ctx": 8192, "top_k": 40, "top_p": 0.9, "seed": 7, "mirostat": 2,
               "temperature": 0.5})
    );
    assert_eq!(body["think"], "high");
    assert_eq!(body["keep_alive"], "5m");
    assert_eq!((body["logprobs"].clone(), body["top_logprobs"].clone()), (json!(true), json!(3)));
    assert_eq!(body["messages"][1]["thinking"], "earlier");
    assert_eq!(reply.content[0], ContentBlock::reasoning("t"));
    assert_eq!(reply.response_metadata["logprobs"][0]["token"], "ok");

    // Call-time options replace the model's; other fields pass through.
    let mut request = ChatRequest::new(vec![Message::human("h")]);
    request.provider_options.insert(
        "ollama".into(),
        json!({"options": {"num_ctx": 1024}, "reasoning": false, "keep_alive": 0, "strict": true,
               "custom": 1}),
    );
    let reply = chat.generate(&request).await.unwrap();
    let body: Value = server.received_requests().await.unwrap()[1].body_json().unwrap();
    assert_eq!(body["options"], json!({"num_ctx": 1024}));
    assert_eq!(body["think"], false);
    assert_eq!(body["keep_alive"], 0);
    assert_eq!(body["custom"], 1);
    assert!(body.get("strict").is_none());
    assert_eq!(reply.content, vec![ContentBlock::text("ok")]);

    let stopping = model(&server).with_stop(["END"]);
    let mut request = ChatRequest::new(vec![Message::human("h")]);
    stopping.generate(&request).await.unwrap();
    let body: Value = server.received_requests().await.unwrap()[2].body_json().unwrap();
    assert_eq!(body["options"]["stop"], json!(["END"]));
    request.stop = vec!["X".into()];
    let error = stopping.generate(&request).await.unwrap_err();
    assert!(error.to_string().contains("`stop` found in both the input and default params."));

    let error = model(&server).with_logprobs(false).with_top_logprobs(2).err().unwrap();
    assert!(error.to_string().contains("explicitly `False`"));
}

#[tokio::test]
async fn generate_aggregates_a_stream_and_parses_arguments_like_python() {
    let server = serve(
        "/api/chat",
        ndjson(&[
            // Only says the model was loaded: skipped, the stream goes on.
            json!({"model": "m", "message": {"content": ""}, "done": true, "done_reason": "load"}),
            json!({"model": "m", "message": {"content": "Hi"}, "done": false}),
            json!({"model": "m", "message": {"content": "", "tool_calls": [
                {"id": "server-id", "function": {"name": "t", "arguments": {
                    "functionName": "t", "nested": "{\"a\": 1}", "py": "['x', 'y']",
                    "plain": "42", "text": "hello"}}},
                {"function": {"name": "u", "arguments": "{'k': True}"}},
                {"function": {"name": "v", "arguments": "{}"}}]}, "done": false}),
            json!({"model": "m", "message": {"content": ""}, "done": true,
                "done_reason": "stop", "prompt_eval_count": 1, "eval_count": 2}),
        ]),
    )
    .await;
    let reply =
        model(&server).generate(&ChatRequest::new(vec![Message::human("h")])).await.unwrap();
    assert_eq!(reply.text(), "Hi");
    assert_eq!(reply.stop_reason, Some(StopReason::EndTurn));
    let calls: Vec<_> = reply.tool_calls().collect();
    // `_parse_arguments_from_tool_call`: the echoed `functionName` dropped,
    // strings holding a dict or list decoded (JSON or a Python literal).
    assert_eq!(
        calls[0].args,
        json!({"nested": {"a": 1}, "py": ["x", "y"], "plain": "42", "text": "hello"})
    );
    assert_eq!(calls[1].args, json!({"k": true}));
    // `... or {}`.
    assert_eq!(calls[2].args, json!({}));
    // A new `uuid4`, not the server's id.
    assert_ne!(calls[0].id, "server-id");
    assert_eq!(calls[0].id.len(), 36);
    let sent: Value = server.received_requests().await.unwrap()[0].body_json().unwrap();
    assert_eq!(sent["stream"], true);

    // Arguments that are neither JSON nor a Python literal fail the call.
    let server = serve(
        "/api/chat",
        ndjson(&[json!({"model": "m", "message": {"content": "", "tool_calls": [
            {"function": {"name": "t", "arguments": "not json"}}]}, "done": true})]),
    )
    .await;
    let error = model(&server).generate(&ChatRequest::new(vec![Message::human("h")])).await;
    let error = error.unwrap_err().to_string();
    assert!(error.contains("are not valid JSON or a Python literal. Received error: "), "{error}");
    // A bare name: `ast.literal_eval`'s `ValueError`.
    let server = serve(
        "/api/chat",
        ndjson(&[json!({"model": "m", "message": {"content": "", "tool_calls": [
            {"function": {"name": "t", "arguments": "nope"}}]}, "done": true})]),
    )
    .await;
    let error = model(&server).generate(&ChatRequest::new(vec![Message::human("h")])).await;
    assert!(error.unwrap_err().to_string().ends_with(
        "are not valid JSON or a Python literal. Received error: malformed node or string \
             on line 1: <ast.Name object>"
    ));

    // `stream=False` at call time asks for one object.
    let server = serve(
        "/api/chat",
        ResponseTemplate::new(200).set_body_json(json!({"model": "m", "done": true,
            "message": {"content": "ok"}})),
    )
    .await;
    let mut request = ChatRequest::new(vec![Message::human("h")]);
    request.provider_options.insert("ollama".into(), json!({"stream": false}));
    assert_eq!(model(&server).generate(&request).await.unwrap().text(), "ok");
    let sent: Value = server.received_requests().await.unwrap()[0].body_json().unwrap();
    assert_eq!(sent["stream"], false);

    // Nothing but a load response: LangChain's error.
    let server = serve(
        "/api/chat",
        ndjson(&[json!({"model": "m", "message": {"content": ""}, "done": true,
            "done_reason": "load"})]),
    )
    .await;
    let error = model(&server).generate(&ChatRequest::new(vec![Message::human("h")])).await;
    let error = error.unwrap_err();
    assert!(error.to_string().contains("No data received from Ollama stream."), "{error:?}");
}
