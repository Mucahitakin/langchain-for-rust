//! Wire format and decoding against a local server.

#![allow(clippy::unwrap_used)]

use futures::StreamExt;
use langchain_core::language_models::{ToolChoice, collect_stream};
use langchain_core::messages::{AiMessageChunk, DataContent, PlainTextContent};
use langchain_core::tools::ToolDefinition;
use langchain_core::utils::OutputSchema;
use langchain_core::*;
use langchain_google_genai::{
    ChatGoogleGenerativeAi, GoogleGenerativeAiEmbeddings, HttpConfig, TaskType, ThinkingLevel,
};
use serde_json::{Value, json};
use wiremock::matchers::{body_partial_json, header, method, path, query_param};
use wiremock::{Mock, MockServer, Request, ResponseTemplate};

const KEY: &str = "test-key-123";
const GENERATE: &str = "/models/m:generateContent";
const STREAM: &str = "/models/m:streamGenerateContent";

async fn serve(at: &str, response: ResponseTemplate) -> (MockServer, ChatGoogleGenerativeAi) {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path(at))
        .and(header("x-goog-api-key", KEY))
        .respond_with(response)
        .mount(&server)
        .await;
    let config = HttpConfig::new(server.uri());
    (server, ChatGoogleGenerativeAi::with_config("models/m", &KEY.into(), config).unwrap())
}

async fn sent(server: &MockServer) -> Value {
    server.received_requests().await.unwrap().last().unwrap().body_json().unwrap()
}

fn reply(parts: Value, finish: &str) -> ResponseTemplate {
    ResponseTemplate::new(200).set_body_json(json!({
        "candidates": [{"content": {"role": "model", "parts": parts}, "finishReason": finish}],
        "usageMetadata": {"promptTokenCount": 10, "candidatesTokenCount": 3,
                          "thoughtsTokenCount": 2, "cachedContentTokenCount": 4},
        "responseId": "r1",
        "modelVersion": "m-001"
    }))
}

fn tool() -> ToolDefinition {
    ToolDefinition {
        name: "t".into(),
        description: "d".into(),
        parameters: json!({"type": "object"}),
    }
}

fn result(id: &str, content: &str, is_error: bool) -> Message {
    Message::Tool(ToolMessage {
        tool_call_id: id.into(),
        name: "t".into(),
        content: content.into(),
        content_blocks: Vec::new(),
        is_error,
        artifact: None,
        ..ToolMessage::default()
    })
}

fn call(id: &str) -> ContentBlock {
    ContentBlock::ToolCall(ToolCall {
        extras: Default::default(),
        id: id.into(),
        name: "t".into(),
        args: json!({"y": 2}),
    })
}

#[tokio::test]
async fn sends_a_tool_conversation_and_replays_signatures() {
    let parts = json!([
        {"text": "thinking...", "thought": true},
        {"text": "ok"},
        {"functionCall": {"name": "t", "args": {"x": 1}}, "thoughtSignature": "sig=="},
        {"functionCall": {"name": "t", "args": [1], "id": "given"}}
    ]);
    let (server, model) = serve(GENERATE, reply(parts, "STOP")).await;
    Mock::given(method("GET"))
        .and(path("/a.JPG"))
        .respond_with(ResponseTemplate::new(200).set_body_bytes(&b"JPG"[..]))
        .mount(&server)
        .await;

    let earlier = AiMessage {
        content: vec![
            ContentBlock::Provider { provider: "anthropic".into(), data: json!({"x": 1}) },
            ContentBlock::text("ignored"),
            call("lc_0_ab"),
            ContentBlock::Provider {
                provider: "google_genai".into(),
                data: json!({"parts": [
                    {"text": "a"},
                    {"functionCall": {"name": "t", "args": {"y": 2}}, "thoughtSignature": "s1"}
                ]}),
            },
        ],
        ..Default::default()
    };
    let rebuilt = AiMessage { content: vec![call("call-1")], ..Default::default() };
    let request = ChatRequest::new(vec![
        Message::system("s1"),
        Message::Human {
            content: vec![
                ContentBlock::text("look"),
                ContentBlock::image_base64("image/png", "AAA"),
                ContentBlock::image_url(format!("{}/a.JPG?s=1", server.uri())),
            ],
            name: None,
            additional_kwargs: Default::default(),
            id: None,
            response_metadata: Default::default(),
        },
        Message::Ai(earlier),
        result("lc_0_ab", "fine", false),
        Message::system("s2"),
        Message::Ai(rebuilt),
        result("call-1", "boom", true),
        result("lc_1_cd", "also", false),
        Message::human("next"),
    ])
    .with_tools(vec![tool()]);
    let reply = model.generate(&request).await.unwrap();

    assert_eq!(
        sent(&server).await,
        json!({
            "contents": [
                {"role": "user", "parts": [
                    {"text": "look"},
                    {"inlineData": {"mimeType": "image/png", "data": "AAA"}},
                    {"inlineData": {"mimeType": "image/jpeg", "data": "SlBH"}}
                ]},
                {"role": "model", "parts": [
                    {"text": "a"},
                    {"functionCall": {"name": "t", "args": {"y": 2}}, "thoughtSignature": "s1"}
                ]},
                {"role": "user", "parts": [
                    {"functionResponse": {"name": "t", "response": {"output": "fine"}}}
                ]},
                {"role": "model", "parts": [
                    {"functionCall": {"name": "t", "args": {"y": 2}, "id": "call-1"}}
                ]},
                {"role": "user", "parts": [
                    {"functionResponse":
                        {"name": "t", "id": "call-1", "response": {"output": "boom"}}},
                    {"functionResponse": {"name": "t", "response": {"output": "also"}}},
                    {"text": "next"}
                ]}
            ],
            "systemInstruction": {"parts": [{"text": "s1"}, {"text": "s2"}]},
            "tools": [{"functionDeclarations": [
                {"name": "t", "description": "d", "parametersJsonSchema": {"type": "object"}}
            ]}],
            // LangChain's `n=1`, always sent.
            "generationConfig": {"candidateCount": 1}
        })
    );

    assert_eq!(reply.text(), "ok");
    assert_eq!(reply.stop_reason, Some(StopReason::ToolUse));
    assert_eq!((reply.id.as_deref(), reply.model.as_deref()), (Some("r1"), Some("m-001")));
    // LangChain: thoughts count as output and as reasoning tokens.
    let usage = Usage { input_tokens: 10, output_tokens: 5, ..Usage::default() }
        .with_cache_read(4)
        .with_reasoning(2);
    assert_eq!(reply.usage, Some(usage));
    assert_eq!(reply.response_metadata["model_provider"], "google_genai");
    assert_eq!(reply.response_metadata["model_name"], "m-001");
    let calls: Vec<_> = reply.tool_calls().collect();
    assert_eq!(calls.len(), 1);
    assert!(calls[0].id.starts_with("lc_0_"), "{}", calls[0].id);
    assert_eq!(calls[0].args, json!({"x": 1}));
    // The thought is a reasoning block first, as in LangChain v1.
    assert_eq!(reply.content[0], ContentBlock::reasoning("thinking..."));
    assert!(matches!(&reply.content[3], ContentBlock::InvalidToolCall { id, .. } if id == "given"));
    let ContentBlock::Provider { provider, data } = &reply.content[4] else { panic!() };
    assert_eq!(provider, "google_genai");
    assert_eq!(data["parts"].as_array().unwrap().len(), 3, "the thought is dropped");
    assert_eq!(data["parts"][1]["thoughtSignature"], "sig==");

    // Sending the reply back reproduces the model's own parts.
    let mut messages = request.messages.clone();
    let parts = data["parts"].clone();
    messages.push(Message::Ai(reply));
    model.generate(&ChatRequest::new(messages)).await.unwrap();
    let body = sent(&server).await;
    let last = body["contents"].as_array().unwrap().last().unwrap().clone();
    assert_eq!(last, json!({"role": "model", "parts": parts}));
}

#[derive(serde::Deserialize, schemars::JsonSchema)]
#[allow(dead_code)]
struct Answer {
    value: u32,
}

#[tokio::test]
async fn maps_tool_choice_and_structured_output() {
    let (server, model) = serve(GENERATE, reply(json!([{"text": "{}"}]), "STOP")).await;
    let mut request = ChatRequest::new(vec![Message::human("h")])
        .with_tools(vec![tool()])
        .with_tool_choice(ToolChoice::Tool("t".into()))
        .with_output_schema(OutputSchema::of::<Answer>("answer").unwrap())
        .with_max_tokens(5);
    request.temperature = Some(0.5);
    request.stop = vec!["END".into()];
    model.generate(&request).await.unwrap();
    let body = sent(&server).await;
    assert_eq!(
        body["toolConfig"],
        json!({"functionCallingConfig": {"mode": "ANY", "allowedFunctionNames": ["t"]}})
    );
    let config = &body["generationConfig"];
    assert_eq!(config["maxOutputTokens"], 5);
    assert_eq!(config["temperature"], 0.5);
    assert_eq!(config["stopSequences"], json!(["END"]));
    assert_eq!(config["responseMimeType"], "application/json");
    assert_eq!(config["responseJsonSchema"]["properties"]["value"]["type"], "integer");

    for (choice, config) in [
        (ToolChoice::Auto, json!({"mode": "AUTO"})),
        (ToolChoice::None, json!({"mode": "NONE"})),
        // LangChain's `_tool_choice_to_tool_config` names every function.
        (ToolChoice::Required, json!({"mode": "ANY", "allowedFunctionNames": ["t"]})),
        (ToolChoice::Any, json!({"mode": "ANY", "allowedFunctionNames": ["t"]})),
    ] {
        let request = ChatRequest::new(vec![Message::human("h")])
            .with_tools(vec![tool()])
            .with_tool_choice(choice.clone());
        model.generate(&request).await.unwrap();
        let body = sent(&server).await;
        assert_eq!(body["toolConfig"], json!({"functionCallingConfig": config}));
        assert_eq!(body["generationConfig"], json!({"candidateCount": 1}));
        // As in LangChain, a tool choice needs tools.
        let request = ChatRequest::new(vec![Message::human("h")]).with_tool_choice(choice);
        let error = model.generate(&request).await.unwrap_err().to_string();
        assert!(
            error.contains("but no formatted_tools=None. 'tool_choice' can only be specified"),
            "{error}"
        );
    }
}

#[tokio::test]
async fn sends_the_key_only_in_a_header() {
    let (server, model) = serve(GENERATE, reply(json!([{"text": "hi"}]), "STOP")).await;
    model.generate(&ChatRequest::new(vec![Message::human("h")])).await.unwrap();
    let request = &server.received_requests().await.unwrap()[0];
    assert!(request.url.query().is_none());
    assert!(!request.url.as_str().contains(KEY));
    assert_eq!(model.model_name(), "m");
    assert!(ChatGoogleGenerativeAi::new("m/../x", &KEY.into()).is_err());
}

#[tokio::test]
async fn maps_stop_reasons_and_blocked_prompts() {
    let request = ChatRequest::new(vec![Message::human("h")]);
    for (finish, expected) in [
        ("STOP", StopReason::EndTurn),
        ("MAX_TOKENS", StopReason::MaxTokens),
        ("SAFETY", StopReason::Refusal),
        ("PROHIBITED_CONTENT", StopReason::Refusal),
        ("MALFORMED_FUNCTION_CALL", StopReason::Other("MALFORMED_FUNCTION_CALL".into())),
    ] {
        let (_server, model) = serve(GENERATE, reply(json!([{"text": "x"}]), finish)).await;
        let reply = model.generate(&request).await.unwrap();
        assert_eq!(reply.stop_reason, Some(expected), "{finish}");
    }

    let blocked = ResponseTemplate::new(200).set_body_json(json!({
        "promptFeedback": {"blockReason": "SAFETY"},
        "usageMetadata": {"promptTokenCount": 7}
    }));
    let (_server, model) = serve(GENERATE, blocked).await;
    let reply = model.generate(&request).await.unwrap();
    assert_eq!(reply.stop_reason, Some(StopReason::Refusal));
    assert!(reply.content.is_empty());
    assert_eq!(reply.usage.unwrap().input_tokens, 7);
}

#[tokio::test]
async fn reports_google_errors() {
    let failure = ResponseTemplate::new(400).set_body_json(json!({
        "error": {"code": 400, "message": "API key not valid", "status": "INVALID_ARGUMENT"}
    }));
    let (_server, model) = serve(GENERATE, failure).await;
    let error = model.generate(&ChatRequest::new(vec![Message::human("h")])).await.unwrap_err();
    assert!(
        matches!(&error, Error::Provider { status: Some(400), message, retryable: false, .. }
            if message == "API key not valid"),
        "{error:?}"
    );
}

fn sse(events: &[Value]) -> ResponseTemplate {
    let body: String = events.iter().map(|e| format!("data: {e}\r\n\r\n")).collect();
    ResponseTemplate::new(200).set_body_raw(body, "text/event-stream")
}

fn fragment(parts: Value, finish: Option<&str>) -> Value {
    let mut candidate = json!({"content": {"role": "model", "parts": parts}});
    if let Some(finish) = finish {
        candidate["finishReason"] = finish.into();
    }
    json!({"candidates": [candidate], "responseId": "r", "modelVersion": "m-001"})
}

#[tokio::test]
async fn streams_text_and_function_calls() {
    let mut last = fragment(json!([{"text": "!"}]), Some("STOP"));
    last["usageMetadata"] = json!({"promptTokenCount": 1, "candidatesTokenCount": 2});
    let events = [
        fragment(json!([{"text": "plan", "thought": true}]), None),
        fragment(json!([{"text": "Mer"}]), None),
        fragment(json!([{"text": "haba", "thoughtSignature": "s0"}]), None),
        fragment(
            json!([{"functionCall": {"name": "t", "args": {"x": 1}, "id": "c1"},
                    "thoughtSignature": "s1"}]),
            None,
        ),
        last,
    ];
    let server = MockServer::start().await;
    Mock::given(path(STREAM))
        .and(query_param("alt", "sse"))
        .and(header("x-goog-api-key", KEY))
        .respond_with(sse(&events))
        .mount(&server)
        .await;
    let model =
        ChatGoogleGenerativeAi::with_config("m", &KEY.into(), HttpConfig::new(server.uri()))
            .unwrap();
    let request = ChatRequest::new(vec![Message::human("h")]);
    let reply = collect_stream(model.stream(&request).await.unwrap()).await.unwrap();

    assert_eq!(reply.text(), "Merhaba!");
    // Thoughts are reasoning blocks, as in LangChain v1.
    assert_eq!(reply.content[0], ContentBlock::reasoning("plan"));
    assert_eq!(reply.response_metadata["finish_reason"], "STOP");
    assert_eq!(reply.response_metadata["model_provider"], "google_genai");
    assert_eq!(reply.tool_calls().next().unwrap().id, "c1");
    assert_eq!(reply.stop_reason, Some(StopReason::ToolUse));
    assert_eq!(reply.usage.unwrap().total(), 3);
    assert_eq!(reply.id.as_deref(), Some("r"));
    let Some(ContentBlock::Provider { data, .. }) = reply.content.last() else { panic!() };
    assert_eq!(
        data["parts"],
        json!([
            {"text": "Merhaba", "thoughtSignature": "s0"},
            {"functionCall": {"name": "t", "args": {"x": 1}, "id": "c1"}, "thoughtSignature": "s1"},
            {"text": "!"}
        ])
    );
}

#[tokio::test]
async fn a_cut_off_stream_is_an_error() {
    let request = ChatRequest::new(vec![Message::human("h")]);
    let (_server, model) = serve(STREAM, sse(&[fragment(json!([{"text": "half"}]), None)])).await;
    let results: Vec<_> = model.stream(&request).await.unwrap().collect().await;
    assert!(results[0].is_ok() && matches!(results[1], Err(Error::Transport { .. })));

    let failure = json!({"error": {"code": 503, "message": "overloaded", "status": "UNAVAILABLE"}});
    let (_server, model) = serve(STREAM, sse(&[failure])).await;
    let error = collect_stream(model.stream(&request).await.unwrap()).await.unwrap_err();
    assert!(
        matches!(&error, Error::Provider { message, retryable: true, .. }
            if message == "overloaded"),
        "{error:?}"
    );
}

#[tokio::test]
async fn embeds_in_order_across_batches() {
    let server = MockServer::start().await;
    Mock::given(path("/models/e:batchEmbedContents"))
        .and(header("x-goog-api-key", KEY))
        .respond_with(|request: &Request| {
            let body: Value = request.body_json().unwrap();
            let embeddings: Vec<_> = body["requests"]
                .as_array()
                .unwrap()
                .iter()
                .map(|r| {
                    assert_eq!(r["model"], "models/e");
                    assert_eq!(r["outputDimensionality"], 1);
                    let text = r["content"]["parts"][0]["text"].as_str().unwrap();
                    let task = if r["taskType"] == "RETRIEVAL_QUERY" { 1000.0 } else { 0.0 };
                    json!({"values": [text.parse::<f32>().unwrap() + task]})
                })
                .collect();
            ResponseTemplate::new(200).set_body_json(json!({"embeddings": embeddings}))
        })
        .mount(&server)
        .await;
    let embeddings =
        GoogleGenerativeAiEmbeddings::with_config("e", &KEY.into(), HttpConfig::new(server.uri()))
            .unwrap()
            .with_dimensions(1);
    let texts: Vec<String> = (0..250).map(|i| i.to_string()).collect();
    let vectors = embeddings.embed_documents(&texts).await.unwrap();
    assert_eq!(vectors.len(), 250);
    assert!(vectors.iter().enumerate().all(|(i, v)| v == &[i as f32]));
    // Batches may arrive in any order: each holds its own run of texts.
    let mut batches: Vec<Vec<u32>> = server
        .received_requests()
        .await
        .unwrap()
        .iter()
        .map(|r| {
            let body: Value = r.body_json().unwrap();
            assert_eq!(body["requests"][0]["taskType"], "RETRIEVAL_DOCUMENT");
            body["requests"]
                .as_array()
                .unwrap()
                .iter()
                .map(|r| r["content"]["parts"][0]["text"].as_str().unwrap().parse().unwrap())
                .collect()
        })
        .collect();
    batches.sort_by_key(|batch| batch[0]);
    let expected: Vec<Vec<u32>> =
        vec![(0..100).collect(), (100..200).collect(), (200..250).collect()];
    assert_eq!(batches, expected);

    assert_eq!(embeddings.embed_query("7").await.unwrap(), [1007.0]);
    let clustering = embeddings.clone().with_task_type(TaskType::Clustering);
    assert_eq!(clustering.embed_query("7").await.unwrap(), [7.0]);
}

#[tokio::test]
async fn rejects_a_short_embedding_response() {
    let server = MockServer::start().await;
    Mock::given(path("/models/e:batchEmbedContents"))
        .and(body_partial_json(json!({"requests": [{"taskType": "CLUSTERING"}]})))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({"embeddings": []})))
        .mount(&server)
        .await;
    let embeddings =
        GoogleGenerativeAiEmbeddings::with_config("e", &KEY.into(), HttpConfig::new(server.uri()))
            .unwrap()
            .with_task_type(TaskType::Clustering);
    assert!(matches!(embeddings.embed_documents(&["a".into()]).await, Err(Error::Parse(_))));
}

#[tokio::test]
async fn a_multimodal_result_sends_its_media_before_the_function_response() {
    let (server, model) = serve(GENERATE, reply(json!([{"text": "ok"}]), "STOP")).await;
    let image = ContentBlock::image_base64("image/png", "AAAA");
    let pdf = ContentBlock::from_base64("application/pdf", "UERG");
    let result =
        ToolMessage::new("c1", "t", "").with_blocks(vec![ContentBlock::text("see"), image, pdf]);
    let call =
        ToolCall { extras: Default::default(), id: "c1".into(), name: "t".into(), args: json!({}) };
    let request = ChatRequest::new(vec![
        Message::human("h"),
        Message::Ai(AiMessage {
            content: vec![ContentBlock::ToolCall(call)],
            ..AiMessage::default()
        }),
        result.into(),
    ]);
    model.generate(&request).await.unwrap();
    let body = sent(&server).await;
    assert_eq!(
        body["contents"][2],
        json!({"role": "user", "parts": [
            {"inlineData": {"mimeType": "image/png", "data": "AAAA"}},
            {"inlineData": {"mimeType": "application/pdf", "data": "UERG"}},
            {"functionResponse": {"name": "t", "id": "c1",
                                  "response": {"output": [{"type": "text", "text": "see"}]}}}
        ]})
    );
}

fn media_blocks(base: &str) -> Vec<ContentBlock> {
    vec![
        ContentBlock::image_url(format!("{base}/a.png")),
        // A Chat Completions block: `data:` URLs are only read there.
        ContentBlock::try_from(json!({"type": "image_url",
                                      "image_url": {"url": "data:image/png;base64,AAAA"}}))
        .unwrap(),
        ContentBlock::Image(DataContent {
            base64: Some("iVBORw0KGgoAAAA".into()),
            ..Default::default()
        }),
        ContentBlock::Image(DataContent::from_file_id(
            "https://generativelanguage.googleapis.com/v1beta/files/f1",
        )),
        ContentBlock::Audio(DataContent::from_base64("audio/wav", "UklG")),
        ContentBlock::Audio(DataContent::from_url("gs://b/a.mp3")),
        ContentBlock::Video(DataContent::from_url("https://www.youtube.com/watch?v=x")),
        ContentBlock::File(DataContent::from_base64("application/pdf", "JVBE")),
        ContentBlock::File(DataContent::from_file_id("files/abc")),
        ContentBlock::File(DataContent::from_url(format!("{base}/doc.pdf"))),
    ]
}

#[tokio::test]
async fn data_blocks_go_as_inline_and_file_data_in_user_messages_and_tool_results() {
    let (server, model) = serve(GENERATE, reply(json!([{"text": "ok"}]), "STOP")).await;
    // LangChain downloads URLs Gemini does not fetch itself and inlines them.
    for (at, bytes) in [("/a.png", &b"PNG"[..]), ("/doc.pdf", &b"%PDF-"[..])] {
        Mock::given(method("GET"))
            .and(path(at))
            .respond_with(ResponseTemplate::new(200).set_body_bytes(bytes))
            .mount(&server)
            .await;
    }
    let call =
        ToolCall { extras: Default::default(), id: "c1".into(), name: "t".into(), args: json!({}) };
    let result = ToolMessage::new("c1", "t", "").with_blocks(media_blocks(&server.uri()));
    let request = ChatRequest::new(vec![
        Message::human_blocks(media_blocks(&server.uri())),
        Message::Ai(AiMessage {
            content: vec![ContentBlock::ToolCall(call)],
            ..AiMessage::default()
        }),
        result.into(),
    ]);
    model.generate(&request).await.unwrap();
    let body = sent(&server).await;
    let expected = json!([
        {"inlineData": {"mimeType": "image/png", "data": "UE5H"}},
        {"inlineData": {"mimeType": "image/png", "data": "AAAA"}},
        {"inlineData": {"mimeType": "image/png", "data": "iVBORw0KGgoAAAA"}},
        {"fileData": {"fileUri": "https://generativelanguage.googleapis.com/v1beta/files/f1"}},
        {"inlineData": {"mimeType": "audio/wav", "data": "UklG"}},
        {"fileData": {"fileUri": "gs://b/a.mp3"}},
        {"fileData": {"fileUri": "https://www.youtube.com/watch?v=x"}},
        {"inlineData": {"mimeType": "application/pdf", "data": "JVBE"}},
        {"fileData": {"mimeType": "application/octet-stream", "fileUri": "files/abc"}},
        {"inlineData": {"mimeType": "application/pdf", "data": "JVBERi0="}},
    ]);
    assert_eq!(body["contents"][0]["parts"], expected);
    let mut tool = expected.as_array().unwrap().clone();
    tool.push(json!({"functionResponse": {"name": "t", "id": "c1", "response": {"output": []}}}));
    assert_eq!(body["contents"][2]["parts"], Value::Array(tool));
    assert!(model.supports_media("application/pdf") && model.supports_media("video/mp4"));
}

#[tokio::test]
async fn data_blocks_without_a_usable_source_fail_before_sending() {
    let (server, model) = serve(GENERATE, reply(json!([{"text": "ok"}]), "STOP")).await;
    for block in
        [ContentBlock::File(DataContent::default()), PlainTextContent::new("only text").into()]
    {
        let request = ChatRequest::new(vec![Message::human_blocks(vec![block])]);
        let error = model.generate(&request).await.unwrap_err().to_string();
        assert!(error.contains("must contain 'url', 'base64'"), "{error}");
    }
    assert!(server.received_requests().await.unwrap().is_empty());
}

#[tokio::test]
async fn only_chat_completions_image_blocks_take_data_urls() {
    let (server, model) = serve(GENERATE, reply(json!([{"text": "ok"}]), "STOP")).await;
    Mock::given(method("GET"))
        .and(path("/b.gif"))
        .respond_with(ResponseTemplate::new(200).set_body_bytes(&b"GIF89a"[..]))
        .mount(&server)
        .await;
    // A v1 block's URL is fetched (`requests.get`), which a `data:` URL is not.
    let v1 = ContentBlock::image_url("data:image/png;base64,AAAA");
    let request = ChatRequest::new(vec![Message::human_blocks(vec![v1])]);
    let error = model.generate(&request).await.unwrap_err().to_string();
    assert!(error.contains("No connection adapters were found for 'data:image/png"), "{error}");
    assert!(server.received_requests().await.unwrap().is_empty());
    let block = |url: String| {
        ContentBlock::try_from(json!({"type": "image_url", "image_url": {"url": url}})).unwrap()
    };
    let blocks = vec![
        block(format!("{}/b.gif", server.uri())),
        // `extras["signature"]` is the part's thought signature.
        ContentBlock::try_from(json!({"type": "image_url", "image_url": {"url": "gs://b/c.png"},
                                      "extras": {"signature": "c2ln"}}))
        .unwrap(),
        ContentBlock::try_from(
            json!({"type": "image_url", "image_url": "data:image/jpeg;base64,/9j/"}),
        )
        .unwrap(),
    ];
    model.generate(&ChatRequest::new(vec![Message::human_blocks(blocks)])).await.unwrap();
    let body = sent(&server).await;
    assert_eq!(
        body["contents"][0]["parts"],
        json!([
            {"inlineData": {"mimeType": "image/gif", "data": "R0lGODlh"}},
            {"fileData": {"mimeType": "image/png", "fileUri": "gs://b/c.png"},
             "thoughtSignature": "c2ln"},
            {"inlineData": {"mimeType": "image/jpeg", "data": "/9j/"}},
        ])
    );
    let bad = block("not a url".into());
    let error = model
        .generate(&ChatRequest::new(vec![Message::human_blocks(vec![bad])]))
        .await
        .unwrap_err()
        .to_string();
    assert!(error.contains("Instead got 'not a url'."), "{error}");
}

#[tokio::test]
async fn replies_carry_safety_ratings_thoughts_and_totals() {
    let body = ResponseTemplate::new(200).set_body_json(json!({
        "candidates": [{
            "content": {"role": "model", "parts": [
                {"text": "Let me think.", "thought": true}, {"text": "Yes."}]},
            "finishReason": "STOP",
            "safetyRatings": [{"category": "HARM_CATEGORY_HARASSMENT", "probability": "NEGLIGIBLE"}]
        }],
        "usageMetadata": {"promptTokenCount": 4, "candidatesTokenCount": 2,
                          "thoughtsTokenCount": 3, "totalTokenCount": 9},
        "modelVersion": "gemini-x"
    }));
    let (_server, model) = serve(GENERATE, body).await;
    let reply = model.generate(&ChatRequest::new(vec![Message::human("h")])).await.unwrap();
    assert_eq!(reply.content[0], ContentBlock::reasoning("Let me think."));
    assert_eq!(reply.text(), "Yes.");
    assert_eq!(
        reply.response_metadata["safety_ratings"],
        json!([{"category": "HARM_CATEGORY_HARASSMENT", "probability": "NEGLIGIBLE"}])
    );
    assert_eq!(reply.response_metadata["finish_reason"], "STOP");
    let usage = reply.usage.unwrap();
    assert_eq!((usage.input_tokens, usage.output_tokens, usage.total_tokens), (4, 5, 9));
    assert_eq!(usage.output_token_details.reasoning, Some(3));
    assert_eq!(usage.input_token_details.cache_read, Some(0));
}

fn with_levels(model: ChatGoogleGenerativeAi, levels: Value) -> ChatGoogleGenerativeAi {
    let profile = json!({"reasoning_effort_levels": levels});
    model.with_profile(language_models::ModelProfile::from_value(profile).unwrap())
}

#[tokio::test]
async fn xhigh_falls_back_to_high_unless_the_profile_lists_it() {
    let (server, model) = serve(GENERATE, reply(json!([{"text": "ok"}]), "STOP")).await;
    let request = ChatRequest::new(vec![Message::human("h")]);
    let config = |body: Value| body["generationConfig"]["thinkingConfig"].clone();

    let xhigh = model.clone().with_reasoning_effort(ThinkingLevel::XHigh);
    xhigh.generate(&request).await.unwrap();
    assert_eq!(config(sent(&server).await), json!({"thinkingLevel": "HIGH"}));

    let listed = with_levels(xhigh, json!(["low", "high", "xhigh"]));
    listed.generate(&request).await.unwrap();
    assert_eq!(config(sent(&server).await), json!({"thinkingLevel": "XHIGH"}));

    // The level wins over a budget; thoughts are asked for as set.
    let both = model
        .clone()
        .with_thinking_budget(512)
        .with_reasoning_effort(ThinkingLevel::Low)
        .with_include_thoughts(true);
    both.generate(&request).await.unwrap();
    assert_eq!(
        config(sent(&server).await),
        json!({"thinkingLevel": "LOW", "includeThoughts": true})
    );

    model.clone().with_thinking_budget(0).generate(&request).await.unwrap();
    assert_eq!(config(sent(&server).await), json!({"thinkingBudget": 0}));

    model.generate(&request).await.unwrap();
    // Only LangChain's `n=1` default is left.
    assert_eq!(sent(&server).await["generationConfig"], json!({"candidateCount": 1}));
}

#[tokio::test]
async fn gemini_2_5_flash_drops_a_zero_budget() {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/models/gemini-2.5-flash:generateContent"))
        .respond_with(reply(json!([{"text": "ok"}]), "STOP"))
        .mount(&server)
        .await;
    let config = HttpConfig::new(server.uri());
    let model = ChatGoogleGenerativeAi::with_config("gemini-2.5-flash", &KEY.into(), config)
        .unwrap()
        .with_thinking_budget(0);
    model.generate(&ChatRequest::new(vec![Message::human("h")])).await.unwrap();
    // Only LangChain's `n=1` default is left.
    assert_eq!(sent(&server).await["generationConfig"], json!({"candidateCount": 1}));
}

#[test]
fn tool_choice_support_reads_the_profile() {
    let model =
        ChatGoogleGenerativeAi::with_config("m", &KEY.into(), HttpConfig::new("http://localhost"))
            .unwrap();
    // Unknown model: assumed supported.
    assert!(model.supports_tool_choice());
    let profile = |value: Value| language_models::ModelProfile::from_value(value).unwrap();
    assert!(
        !model.clone().with_profile(profile(json!({"tool_choice": false}))).supports_tool_choice()
    );
    assert!(model.with_profile(profile(json!({"max_input_tokens": 1}))).supports_tool_choice());
}

async fn serve_model(
    model: &str,
    response: ResponseTemplate,
) -> (MockServer, ChatGoogleGenerativeAi) {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path(format!("/models/{model}:generateContent")))
        .respond_with(response)
        .mount(&server)
        .await;
    let config = HttpConfig::new(server.uri());
    (server, ChatGoogleGenerativeAi::with_config(model, &KEY.into(), config).unwrap())
}

#[tokio::test]
async fn a_zero_budget_is_dropped_for_the_normalized_gemini_2_5_flash() {
    let (server, model) =
        serve_model("EU.gemini-2.5-flash", reply(json!([{"text": "ok"}]), "STOP")).await;
    model
        .with_thinking_budget(0)
        .generate(&ChatRequest::new(vec![Message::human("h")]))
        .await
        .unwrap();
    // Only LangChain's `n=1` default is left.
    assert_eq!(sent(&server).await["generationConfig"], json!({"candidateCount": 1}));
}

#[tokio::test]
async fn fixed_sampling_models_drop_sampling_and_refuse_prefills() {
    for name in ["gemini-3.6-flash-001", "eu.gemini-4-neon", "gemini-2.5-pro"] {
        let (server, model) = serve_model(name, reply(json!([{"text": "ok"}]), "STOP")).await;
        let request = ChatRequest::new(vec![Message::human("h")]).with_temperature(0.3);
        model.generate(&request).await.unwrap();
        assert_eq!(sent(&server).await["generationConfig"], json!({"candidateCount": 1}), "{name}");
        let request = request.with_max_tokens(9);
        model.generate(&request).await.unwrap();
        assert_eq!(
            sent(&server).await["generationConfig"],
            json!({"maxOutputTokens": 9, "candidateCount": 1})
        );

        let prefill = ChatRequest::new(vec![Message::human("h"), Message::ai("Sure, ")]);
        let error = model.generate(&prefill).await.unwrap_err();
        assert!(
            error.to_string().contains(&format!(
                "Model '{name}' does not support model prefilling. The final request turn must \
                 be a user message or a function response."
            )),
            "{error}"
        );
        assert_eq!(server.received_requests().await.unwrap().len(), 2);
    }
    // Other models keep both.
    let (server, model) =
        serve_model("gemini-3.5-flash", reply(json!([{"text": "ok"}]), "STOP")).await;
    let prefill =
        ChatRequest::new(vec![Message::human("h"), Message::ai("Sure, ")]).with_temperature(0.3);
    model.generate(&prefill).await.unwrap();
    let body = sent(&server).await;
    assert!(body["generationConfig"]["temperature"].is_number());
    assert_eq!(body["contents"][1]["role"], "model");
}

#[tokio::test]
async fn usage_counts_tool_use_prompts_and_drops_an_untrusted_cache_count() {
    let (_server, model) = serve(
        GENERATE,
        ResponseTemplate::new(200).set_body_json(json!({
            "candidates": [{"content": {"role": "model", "parts": [{"text": "ok"}]},
                            "finishReason": "STOP"}],
            "usageMetadata": {"promptTokenCount": 10, "toolUsePromptTokenCount": 5,
                              "candidatesTokenCount": 3, "cachedContentTokenCount": 40,
                              "totalTokenCount": 18}
        })),
    )
    .await;
    let usage = model.generate(&ChatRequest::new(vec![Message::human("h")])).await.unwrap();
    let usage = usage.usage.unwrap();
    assert_eq!((usage.input_tokens, usage.output_tokens, usage.total_tokens), (15, 3, 18));
    assert_eq!(usage.input_token_details.cache_read, Some(0));
}

#[tokio::test]
async fn streamed_thoughts_and_text_form_the_blocks_of_a_complete_reply() {
    let parts = json!([
        {"text": "a", "thought": true}, {"text": "b"},
        {"text": "c", "thought": true}, {"text": "d"}
    ]);
    let (_server, model) = serve(GENERATE, reply(parts.clone(), "STOP")).await;
    let request = ChatRequest::new(vec![Message::human("h")]);
    let complete = model.generate(&request).await.unwrap();

    let events: Vec<Value> = parts
        .as_array()
        .unwrap()
        .iter()
        .enumerate()
        .map(|(i, part)| fragment(json!([part]), (i == 3).then_some("STOP")))
        .collect();
    let (_server, model) = serve(STREAM, sse(&events)).await;
    let streamed = collect_stream(model.stream(&request).await.unwrap()).await.unwrap();
    let kinds = |m: &AiMessage| -> Vec<&'static str> {
        m.content.iter().map(ContentBlock::type_name).collect()
    };
    assert_eq!(kinds(&complete), ["reasoning", "text", "reasoning", "text", "provider"]);
    assert_eq!(kinds(&streamed), kinds(&complete));
    assert_eq!(streamed.content[..4], complete.content[..4]);
}

#[tokio::test]
async fn stream_usage_is_sent_as_increments_of_the_cumulative_counts() {
    let mut first = fragment(json!([{"text": "a"}]), None);
    first["usageMetadata"] =
        json!({"promptTokenCount": 10, "candidatesTokenCount": 2, "totalTokenCount": 12});
    let mut last = fragment(json!([{"text": "b"}]), Some("STOP"));
    // Gemini 2.0 lowers the prompt count in the last fragment. LangChain
    // sends a negative input increment then; counts here are unsigned, so
    // the increment floors at zero.
    last["usageMetadata"] =
        json!({"promptTokenCount": 8, "candidatesTokenCount": 5, "totalTokenCount": 13});
    let (_server, model) = serve(STREAM, sse(&[first, last])).await;
    let request = ChatRequest::new(vec![Message::human("h")]);
    let chunks: Vec<_> = model.stream(&request).await.unwrap().collect().await;
    let usages: Vec<_> = chunks.iter().filter_map(|c| c.as_ref().unwrap().usage.clone()).collect();
    assert_eq!(usages.len(), 2);
    assert_eq!((usages[0].input_tokens, usages[0].output_tokens), (10, 2));
    assert_eq!(usages[1].output_tokens, 3);
    assert_eq!(usages[1].total_tokens, 1);
    let reply = collect_stream(model.stream(&request).await.unwrap()).await.unwrap();
    let usage = reply.usage.unwrap();
    assert_eq!((usage.output_tokens, usage.total_tokens), (5, 13));
}

#[tokio::test]
async fn streamed_audio_follows_the_other_blocks_of_its_chunk_and_precedes_its_calls() {
    let pcm = |bytes: &[u8]| {
        use base64::Engine as _;
        base64::engine::general_purpose::STANDARD.encode(bytes)
    };
    let events = [fragment(
        json!([
            {"functionCall": {"name": "t", "args": {}, "id": "c1"}},
            {"inlineData": {"mimeType": "audio/L16", "data": pcm(&[1, 2])}},
            {"text": "x"},
            {"inlineData": {"mimeType": "audio/L16", "data": pcm(&[3, 4])}},
        ]),
        Some("STOP"),
    )];
    let (_server, model) = serve(STREAM, sse(&events)).await;
    let request = ChatRequest::new(vec![Message::human("h")]);
    let streamed = collect_stream(model.stream(&request).await.unwrap()).await.unwrap();
    let kinds: Vec<&str> = streamed.content.iter().map(ContentBlock::type_name).collect();
    assert_eq!(kinds, ["text", "audio", "tool_call", "provider"]);
    // The last audio part of the chunk wins, as `additional_kwargs["audio"]`.
    let ContentBlock::Audio(audio) = &streamed.content[1] else { panic!() };
    let wav = audio.base64.as_deref().unwrap();
    use base64::Engine as _;
    let wav = base64::engine::general_purpose::STANDARD.decode(wav).unwrap();
    assert_eq!(&wav[wav.len() - 2..], &[3, 4]);
}

#[tokio::test]
async fn function_responses_are_langchain_payloads() {
    let (server, model) = serve(GENERATE, reply(json!([{"text": "ok"}]), "STOP")).await;
    let call = ToolCall::new("c1", "t", json!({}));
    let ask = |content: &str| {
        ChatRequest::new(vec![
            Message::human("h"),
            Message::Ai(AiMessage {
                content: vec![ContentBlock::ToolCall(call.clone())],
                ..AiMessage::default()
            }),
            ToolMessage::new("c1", "t", content).into(),
        ])
    };
    // `json.loads` of the content: an object as it is, anything else under
    // `output`; text with a `$ref` stays text.
    for (content, expected) in [
        (r#"{"a": 1}"#, json!({"a": 1})),
        ("2", json!({"output": 2})),
        // Sent back as `json.dumps` writes the floats.
        ("NaN", json!({"output": {"$python_float": "NaN"}})),
        (r#"{"x": -Infinity}"#, json!({"x": {"$python_float": "-Infinity"}})),
        ("[1, 2]", json!({"output": [1, 2]})),
        ("not json", json!({"output": "not json"})),
        (r##"{"$ref": "#/a"}"##, json!({"output": r##"{"$ref": "#/a"}"##})),
    ] {
        model.generate(&ask(content)).await.unwrap();
        let requests = server.received_requests().await.unwrap();
        let text = std::str::from_utf8(&requests.last().unwrap().body).unwrap();
        assert_eq!(
            text.contains("NaN") || text.contains("Infinity"),
            content.contains("NaN") || content.contains("Infinity")
        );
        let body = langchain_core::output_parsers::loads_strict(text).unwrap();
        assert_eq!(
            body["contents"][2]["parts"][0]["functionResponse"]["response"], expected,
            "{content}"
        );
    }
    // A `$ref` in a multimodal result's blocks: the blocks as `json.dumps` text.
    let mut extras = serde_json::Map::new();
    extras.insert("$ref".into(), json!("#/x"));
    let result = ToolMessage::new("c1", "t", "").with_blocks(vec![ContentBlock::Text {
        text: "s".into(),
        annotations: Vec::new(),
        id: None,
        index: None,
        extras,
    }]);
    let mut request = ask("");
    request.messages[2] = result.into();
    model.generate(&request).await.unwrap();
    let requests = server.received_requests().await.unwrap();
    let body: serde_json::Value = requests.last().unwrap().body_json().unwrap();
    assert_eq!(
        body["contents"][2]["parts"][0]["functionResponse"]["response"],
        json!({"output": r##"[{"type": "text", "text": "s", "extras": {"$ref": "#/x"}}]"##})
    );
}

#[tokio::test]
async fn a_lower_final_prompt_count_is_the_streamed_input_like_python() {
    // Gemini 2.0 reports a lower running prompt count in its last chunk;
    // Python sends a negative input increment, so the sum is that count.
    let mut first = fragment(json!([{"text": "a"}]), None);
    first["usageMetadata"] =
        json!({"promptTokenCount": 12, "candidatesTokenCount": 1, "totalTokenCount": 13});
    let mut last = fragment(json!([{"text": "b"}]), Some("STOP"));
    last["usageMetadata"] =
        json!({"promptTokenCount": 10, "candidatesTokenCount": 2, "totalTokenCount": 12});
    let server = MockServer::start().await;
    Mock::given(path(STREAM)).respond_with(sse(&[first, last])).mount(&server).await;
    let model =
        ChatGoogleGenerativeAi::with_config("m", &KEY.into(), HttpConfig::new(server.uri()))
            .unwrap();
    let request = ChatRequest::new(vec![Message::human("h")]);
    let chunks: Vec<AiMessageChunk> =
        model.stream(&request).await.unwrap().map(Result::unwrap).collect().await;
    assert_eq!(chunks[1].usage_decrease.as_ref().map(|d| d.input_tokens), Some(2));
    let reply = collect_stream(model.stream(&request).await.unwrap()).await.unwrap();
    let usage = reply.usage.unwrap();
    assert_eq!((usage.input_tokens, usage.output_tokens, usage.total_tokens), (10, 2, 13));
}

#[tokio::test]
async fn counts_tokens_with_the_count_tokens_api() {
    let (server, model) = serve(
        "/models/m:countTokens",
        ResponseTemplate::new(200).set_body_json(json!({"totalTokens": 4})),
    )
    .await;
    assert_eq!(model.get_num_tokens("Hello, world!").await.unwrap(), 4);
    assert_eq!(sent(&server).await, json!({"contents": [{"parts": [{"text": "Hello, world!"}]}]}));
    // Messages: one call per message, with its buffer string.
    let messages = [Message::system("Be brief."), Message::human("Hi"), Message::ai("Hello")];
    assert_eq!(model.get_num_tokens_from_messages(&messages, None).await.unwrap(), 12);
    let texts: Vec<Value> = server
        .received_requests()
        .await
        .unwrap()
        .iter()
        .skip(1)
        .map(|r| r.body_json::<Value>().unwrap()["contents"][0]["parts"][0]["text"].clone())
        .collect();
    assert_eq!(texts, [json!("System: Be brief."), json!("Human: Hi"), json!("AI: Hello")]);
}

#[tokio::test]
async fn a_count_without_total_tokens_is_zero() {
    let (_server, model) =
        serve("/models/m:countTokens", ResponseTemplate::new(200).set_body_json(json!({}))).await;
    assert_eq!(model.get_num_tokens("").await.unwrap(), 0);
}
