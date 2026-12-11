//! Wire format and decoding against a local server.

#![allow(clippy::unwrap_used)]

use futures::StreamExt;
use langchain_core::language_models::{ToolChoice, collect_stream};
use langchain_core::tools::ToolDefinition;
use langchain_core::*;
use langchain_openai::{ChatOpenAi, HttpConfig, OpenAiEmbeddings};
use serde_json::{Value, json};
use wiremock::matchers::{body_partial_json, header, path};
use wiremock::{Mock, MockServer, Request, ResponseTemplate};

async fn serve(response: ResponseTemplate) -> (MockServer, ChatOpenAi) {
    let server = MockServer::start().await;
    Mock::given(path("/chat/completions"))
        .and(header("authorization", "Bearer k"))
        .respond_with(response)
        .mount(&server)
        .await;
    let model = ChatOpenAi::with_config("m", &"k".into(), HttpConfig::new(server.uri())).unwrap();
    (server, model)
}

async fn sent(server: &MockServer) -> Value {
    server.received_requests().await.unwrap()[0].body_json().unwrap()
}

#[tokio::test]
async fn sends_a_tool_conversation() {
    let (server, model) = serve(ResponseTemplate::new(200).set_body_json(json!({
        "id": "r1", "model": "m-1",
        "choices": [{"index": 0, "finish_reason": "tool_calls", "message": {
            "role": "assistant", "content": null,
            "tool_calls": [
                {"id": "a", "type": "function", "function": {"name": "t", "arguments": "{\"x\":1}"}},
                {"id": "b", "type": "function", "function": {"name": "t", "arguments": "{oops"}}
            ]}}],
        "usage": {"prompt_tokens": 9, "completion_tokens": 2,
                  "prompt_tokens_details": {"cached_tokens": 4}}
    })))
    .await;
    let call = ToolCall {
        extras: Default::default(),
        id: "c".into(),
        name: "t".into(),
        args: json!({"y": 2}),
    };
    let mut request = ChatRequest::new(vec![
        Message::system("s"),
        Message::human("h"),
        Message::Ai(AiMessage {
            content: vec![
                ContentBlock::Provider { provider: "anthropic".into(), data: json!({}) },
                ContentBlock::ToolCall(call),
            ],
            ..Default::default()
        }),
        Message::Tool(ToolMessage {
            tool_call_id: "c".into(),
            name: "t".into(),
            content: "no".into(),
            content_blocks: Vec::new(),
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
    .with_tool_choice(ToolChoice::Required)
    .with_max_tokens(5);
    request.stop = vec!["END".into()];
    let reply = model.generate(&request).await.unwrap();

    assert_eq!(reply.stop_reason, Some(StopReason::ToolUse));
    assert_eq!(reply.tool_calls().map(|c| c.id.as_str()).collect::<Vec<_>>(), ["a"]);
    assert!(matches!(&reply.content[1], ContentBlock::InvalidToolCall { id, .. } if id == "b"));
    let usage = Usage::new(9, 2).with_cache_read(4);
    assert_eq!(reply.usage, Some(usage));
    assert_eq!(
        sent(&server).await,
        json!({
            "model": "m",
            "messages": [
                {"role": "system", "content": "s"},
                {"role": "user", "content": "h"},
                {"role": "assistant", "content": null, "tool_calls": [
                    {"id": "c", "type": "function",
                     // `json.dumps(args, ensure_ascii=False)`.
                     "function": {"name": "t", "arguments": "{\"y\": 2}"}}]},
                {"role": "tool", "content": "no", "tool_call_id": "c"}
            ],
            "tools": [{"type": "function", "function":
                {"name": "t", "description": "d", "parameters": {"type": "object"}}}],
            "tool_choice": "required",
            "max_completion_tokens": 5,
            "stop": ["END"]
        })
    );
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
async fn streams_text_and_tool_calls() {
    let events = [
        delta(json!({"role": "assistant", "content": ""}), None),
        delta(json!({"content": "Mer"}), None),
        delta(json!({"content": "haba"}), None),
        delta(
            json!({"tool_calls": [{"index": 0, "id": "a", "type": "function",
            "function": {"name": "t", "arguments": ""}}]}),
            None,
        ),
        delta(json!({"tool_calls": [{"index": 0, "function": {"arguments": "{\"x\""}}]}), None),
        delta(json!({"tool_calls": [{"index": 0, "function": {"arguments": ":1}"}}]}), None),
        delta(json!({}), Some("tool_calls")),
        json!({"id": "r", "choices": [], "usage": {"prompt_tokens": 1, "completion_tokens": 2}}),
    ];
    let (server, model) = serve(sse(&events, true)).await;
    let request = ChatRequest::new(vec![Message::human("h")]);
    let reply = collect_stream(model.stream(&request).await.unwrap()).await.unwrap();
    assert_eq!(reply.text(), "Merhaba");
    assert_eq!(reply.tool_calls().next().unwrap().args, json!({"x": 1}));
    assert_eq!(reply.usage.unwrap().total(), 3);
    assert_eq!(sent(&server).await["stream_options"]["include_usage"], true);
}

#[tokio::test]
async fn a_cut_off_stream_is_an_error() {
    let request = ChatRequest::new(vec![Message::human("h")]);
    let (_server, model) = serve(sse(&[delta(json!({"content": "half"}), None)], false)).await;
    let results: Vec<_> = model.stream(&request).await.unwrap().collect().await;
    assert!(results[0].is_ok() && matches!(results[1], Err(Error::Transport { .. })));

    let (_server, model) = serve(sse(&[json!({"error": {"message": "overloaded"}})], false)).await;
    let error = collect_stream(model.stream(&request).await.unwrap()).await.unwrap_err();
    assert!(error.to_string().contains("overloaded"));
}

#[tokio::test]
async fn embeds_in_order_across_batches() {
    let server = MockServer::start().await;
    Mock::given(path("/embeddings"))
        .and(body_partial_json(json!({"model": "e", "dimensions": 1})))
        .respond_with(|request: &Request| {
            let body: Value = request.body_json().unwrap();
            let inputs = body["input"].as_array().unwrap();
            let data: Vec<_> = inputs
                .iter()
                .enumerate()
                .rev()
                .map(|(index, text)| {
                    let value: f32 = text.as_str().unwrap().parse().unwrap();
                    json!({"index": index, "embedding": [value]})
                })
                .collect();
            ResponseTemplate::new(200).set_body_json(json!({"data": data}))
        })
        .expect(3)
        .mount(&server)
        .await;
    let embeddings = OpenAiEmbeddings::with_config("e", &"k".into(), HttpConfig::new(server.uri()))
        .unwrap()
        .with_dimensions(1);
    let texts: Vec<String> = (0..600).map(|i| i.to_string()).collect();
    let vectors = embeddings.embed_documents(&texts).await.unwrap();
    assert!(vectors.iter().enumerate().all(|(i, v)| v == &[i as f32]));
    assert_eq!(vectors.len(), 600);
}

#[tokio::test]
async fn keeps_listed_response_fields() {
    use langchain_openai::{Compatibility, response_fields};
    const COMPAT: Compatibility = Compatibility {
        provider: "search",
        response_fields: &["citations"],
        ..Compatibility::openai()
    };
    let server = MockServer::start().await;
    Mock::given(path("/chat/completions"))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({
            "id": "r", "model": "m", "citations": ["https://a.example"], "other": 1,
            "choices": [{"index": 0, "finish_reason": "stop",
                         "message": {"role": "assistant", "content": "hi"}}]
        })))
        .mount(&server)
        .await;
    let model =
        ChatOpenAi::compatible("m", &"k".into(), HttpConfig::new(server.uri()), COMPAT).unwrap();
    let reply = model.generate(&ChatRequest::new(vec![Message::human("h")])).await.unwrap();
    assert_eq!(reply.text(), "hi");
    let fields = response_fields(&reply.content, "search").unwrap();
    assert_eq!(fields.get("citations").unwrap(), &json!(["https://a.example"]));
    assert!(fields.get("other").is_none());

    // OpenAI itself keeps nothing.
    let plain = ChatOpenAi::with_config("m", &"k".into(), HttpConfig::new(server.uri())).unwrap();
    let reply = plain.generate(&ChatRequest::new(vec![Message::human("h")])).await.unwrap();
    assert_eq!(reply.content, vec![ContentBlock::text("hi")]);
}

#[tokio::test]
async fn custom_paths_clients_and_tool_choice_option() {
    use langchain_openai::Compatibility;
    let server = MockServer::start().await;
    Mock::given(path("/api/chat"))
        .and(wiremock::matchers::query_param("version", "1"))
        .and(header("authorization", "Bearer dyn"))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({
            "id": "r", "model": "m",
            "choices": [{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": "ok"}}]
        })))
        .mount(&server)
        .await;
    Mock::given(path("/api/chat_stream"))
        .respond_with(sse(&[delta(json!({"content": "streamed"}), Some("stop"))], false))
        .mount(&server)
        .await;
    let source = std::sync::Arc::new(langchain_http::StaticToken::new("dyn".into()));
    let http = langchain_http::HttpClient::new("x", HttpConfig::new(server.uri()))
        .unwrap()
        .with_token_source("authorization", "Bearer ", source);
    let compat =
        Compatibility { provider: "x", tool_choice_option: true, ..Compatibility::openai() };
    let model = ChatOpenAi::from_client(http, "m", compat)
        .with_path("/api/chat?version=1")
        .unwrap()
        .with_stream_path("/api/chat_stream?version=1")
        .unwrap();
    let tool = ToolDefinition {
        name: "t".into(),
        description: "d".into(),
        parameters: json!({"type": "object"}),
    };
    let request = ChatRequest::new(vec![Message::human("hi")]).with_tools(vec![tool]);
    let reply =
        model.generate(&request.clone().with_tool_choice(ToolChoice::Required)).await.unwrap();
    assert_eq!(reply.text(), "ok");
    let body = sent(&server).await;
    assert_eq!(body["tool_choice_option"], "required");
    assert!(body.get("tool_choice").is_none());
    model.generate(&request.with_tool_choice(ToolChoice::Tool("t".into()))).await.unwrap();
    let body: Value = server.received_requests().await.unwrap()[1].body_json().unwrap();
    assert_eq!(body["tool_choice"]["function"]["name"], "t");
    assert!(body.get("tool_choice_option").is_none());
    let reply =
        collect_stream(model.stream(&ChatRequest::new(vec![Message::human("hi")])).await.unwrap())
            .await
            .unwrap();
    assert_eq!(reply.text(), "streamed");
    for bad in ["chat", "//evil.com/x", "/a/../b", "/a#b", "/a b"] {
        assert!(ChatOpenAi::new("m", &"k".into()).unwrap().with_path(bad).is_err(), "{bad}");
    }
}

#[tokio::test]
async fn sends_message_names_but_never_artifacts() {
    let (server, model) = serve(ResponseTemplate::new(200).set_body_json(json!({
        "choices": [{"finish_reason": "stop", "message": {"role": "assistant", "content": "ok"}}]
    })))
    .await;
    let call =
        ToolCall { extras: Default::default(), id: "c".into(), name: "t".into(), args: json!({}) };
    let reply = AiMessage {
        content: vec![ContentBlock::ToolCall(call)],
        name: Some("agent".into()),
        ..Default::default()
    };
    let request = ChatRequest::new(vec![
        Message::system("s").with_name("rules"),
        Message::human("h").with_name("ada"),
        Message::Ai(reply),
        Message::Tool(ToolMessage {
            tool_call_id: "c".into(),
            name: "t".into(),
            content: "done".into(),
            artifact: Some(json!({"secret": 1})),
            ..Default::default()
        }),
    ]);
    model.generate(&request).await.unwrap();
    let messages = &sent(&server).await["messages"];
    assert_eq!(messages[0]["name"], "rules");
    assert_eq!(messages[1]["name"], "ada");
    assert_eq!(messages[2]["name"], "agent");
    // As in LangChain's ChatOpenAI, tool messages carry neither name nor artifact.
    assert_eq!(messages[3], json!({"role": "tool", "content": "done", "tool_call_id": "c"}));
}

#[test]
fn embeddings_refuse_own_fields_with_pythons_message() {
    let embeddings =
        OpenAiEmbeddings::with_config("e", &"k".into(), HttpConfig::new("https://x.test")).unwrap();
    let Err(langchain_core::Error::InvalidInput(message)) =
        embeddings.with_body_field("input", serde_json::json!("x"))
    else {
        panic!("not refused as invalid input");
    };
    assert_eq!(
        message,
        "Parameters {'input'} should be specified explicitly. Instead they were passed in as part of `model_kwargs` parameter."
    );
}

#[tokio::test]
async fn a_stream_that_does_not_open_in_time_fails_like_stream_chunk_timeout() {
    let reply = sse(&[delta(json!({"content": "x"}), Some("stop"))], true)
        .set_delay(std::time::Duration::from_millis(1500));
    let (_server, model) = serve(reply).await;
    let model = model.with_stream_chunk_timeout(Some(0.2));
    let request = ChatRequest::new(vec![Message::human("h")]);
    let error = match model.stream(&request).await {
        Ok(_) => panic!("the stream opened"),
        Err(error) => error,
    };
    assert!(matches!(error, Error::StreamChunkTimeout { chunks_received: 0, .. }), "{error:?}");
    assert!(
        error.to_string().starts_with(
            "No streaming chunk received for 0.2s (model=m, chunks_received=0). The connection \
             may be alive at the TCP layer"
        ),
        "{error}"
    );
    // `None` (or `0`) turns it off.
    let (_server, model) = serve(
        sse(&[delta(json!({"content": "x"}), Some("stop"))], true)
            .set_delay(std::time::Duration::from_millis(300)),
    )
    .await;
    let model = model.with_stream_chunk_timeout(Some(0.1)).with_stream_chunk_timeout(None);
    let reply = collect_stream(model.stream(&request).await.unwrap()).await.unwrap();
    assert_eq!(reply.text(), "x");
}

#[tokio::test]
async fn raw_tool_calls_are_kept_and_sent_back_as_the_server_gave_them() {
    let server = MockServer::start().await;
    let raw = json!([{"id": "a", "type": "function", "index": 0,
                      "function": {"name": "t", "arguments": "{ \"x\" :1}"}}]);
    Mock::given(path("/chat/completions"))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({
            "id": "r", "model": "m",
            "choices": [{"index": 0, "finish_reason": "tool_calls",
                         "message": {"role": "assistant", "content": null, "tool_calls": raw}}]
        })))
        .mount(&server)
        .await;
    let compat = langchain_openai::Compatibility {
        provider: "nvidia",
        raw_tool_calls: true,
        ..langchain_openai::Compatibility::openai()
    };
    let model =
        ChatOpenAi::compatible("m", &"k".into(), HttpConfig::new(server.uri()), compat).unwrap();
    let reply = model.generate(&ChatRequest::new(vec![Message::human("h")])).await.unwrap();
    assert_eq!(reply.additional_kwargs["tool_calls"], raw);
    assert_eq!(reply.tool_calls().count(), 1);
    // Sent back from `additional_kwargs` alone.
    let mut without_kwargs = reply.clone();
    without_kwargs.additional_kwargs.clear();
    let messages = vec![Message::human("h"), Message::Ai(reply), Message::Ai(without_kwargs)];
    model.generate(&ChatRequest::new(messages)).await.unwrap();
    let body: Value = server.received_requests().await.unwrap()[1].body_json().unwrap();
    assert_eq!(body["messages"][1]["tool_calls"], raw);
    assert_eq!(body["messages"][1]["content"], Value::Null);
    assert!(body["messages"][2].get("tool_calls").is_none());
}

#[tokio::test]
async fn a_stall_between_events_fails_even_while_keepalives_arrive() {
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let address = listener.local_addr().unwrap();
    tokio::spawn(async move {
        let (mut socket, _) = listener.accept().await.unwrap();
        let mut request = vec![0u8; 65536];
        let _ = socket.read(&mut request).await.unwrap();
        let chunk = |text: &str| format!("{:x}\r\n{text}\r\n", text.len());
        let first = format!("data: {}\n\n", delta(json!({"content": "x"}), None));
        let head = "HTTP/1.1 200 OK\r\ncontent-type: text/event-stream\r\n\
                    transfer-encoding: chunked\r\n\r\n";
        socket.write_all(format!("{head}{}", chunk(&first)).as_bytes()).await.unwrap();
        // Comments only: the SDK's parser never yields them as chunks.
        for _ in 0..40 {
            tokio::time::sleep(std::time::Duration::from_millis(50)).await;
            if socket.write_all(chunk(": keepalive\n\n").as_bytes()).await.is_err() {
                return;
            }
        }
    });
    let model =
        ChatOpenAi::with_config("m", &"k".into(), HttpConfig::new(format!("http://{address}")))
            .unwrap()
            .with_stream_chunk_timeout(Some(0.3));
    let started = std::time::Instant::now();
    let stream = model.stream(&ChatRequest::new(vec![Message::human("h")])).await.unwrap();
    let results: Vec<_> = stream.collect().await;
    let error = results.into_iter().find_map(Result::err).unwrap();
    assert!(matches!(error, Error::StreamChunkTimeout { chunks_received: 1, .. }), "{error:?}");
    assert!(started.elapsed() < std::time::Duration::from_millis(1500));
}
