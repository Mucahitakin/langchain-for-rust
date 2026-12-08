//! Wire format and decoding against a local server.

#![allow(clippy::unwrap_used)]

use futures::StreamExt;
use langchain_core::language_models::{ToolChoice, collect_stream};
use langchain_core::messages::{DataContent, PlainTextContent};
use langchain_core::tools::ToolDefinition;
use langchain_core::utils::OutputSchema;
use langchain_core::*;
use langchain_google_genai::{
    ChatGoogleGenerativeAi, GoogleGenerativeAiEmbeddings, HttpConfig, TaskType,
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
    })
}

fn call(id: &str) -> ContentBlock {
    ContentBlock::ToolCall(ToolCall { id: id.into(), name: "t".into(), args: json!({"y": 2}) })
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
                ContentBlock::image_url("https://x.test/a.JPG?s=1"),
            ],
            name: None,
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
                    {"fileData": {"mimeType": "image/jpeg", "fileUri": "https://x.test/a.JPG?s=1"}}
                ]},
                {"role": "model", "parts": [
                    {"text": "a"},
                    {"functionCall": {"name": "t", "args": {"y": 2}}, "thoughtSignature": "s1"}
                ]},
                {"role": "user", "parts": [
                    {"functionResponse": {"name": "t", "response": {"result": "fine"}}}
                ]},
                {"role": "model", "parts": [
                    {"functionCall": {"name": "t", "args": {"y": 2}, "id": "call-1"}}
                ]},
                {"role": "user", "parts": [
                    {"functionResponse":
                        {"name": "t", "id": "call-1", "response": {"error": "boom"}}},
                    {"functionResponse": {"name": "t", "response": {"result": "also"}}},
                    {"text": "next"}
                ]}
            ],
            "systemInstruction": {"parts": [{"text": "s1"}, {"text": "s2"}]},
            "tools": [{"functionDeclarations": [
                {"name": "t", "description": "d", "parametersJsonSchema": {"type": "object"}}
            ]}]
        })
    );

    assert_eq!(reply.text(), "ok");
    assert_eq!(reply.stop_reason, Some(StopReason::ToolUse));
    assert_eq!((reply.id.as_deref(), reply.model.as_deref()), (Some("r1"), Some("m-001")));
    let usage = Usage { input_tokens: 10, output_tokens: 5, cached_input_tokens: 4 };
    assert_eq!(reply.usage, Some(usage));
    let calls: Vec<_> = reply.tool_calls().collect();
    assert_eq!(calls.len(), 1);
    assert!(calls[0].id.starts_with("lc_0_"), "{}", calls[0].id);
    assert_eq!(calls[0].args, json!({"x": 1}));
    assert!(matches!(&reply.content[2], ContentBlock::InvalidToolCall { id, .. } if id == "given"));
    let ContentBlock::Provider { provider, data } = &reply.content[3] else { panic!() };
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

    for (choice, mode) in
        [(ToolChoice::Auto, "AUTO"), (ToolChoice::None, "NONE"), (ToolChoice::Required, "ANY")]
    {
        let request = ChatRequest::new(vec![Message::human("h")]).with_tool_choice(choice);
        model.generate(&request).await.unwrap();
        let body = sent(&server).await;
        assert_eq!(body["toolConfig"], json!({"functionCallingConfig": {"mode": mode}}));
        assert!(body.get("generationConfig").is_none());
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
    let sizes: Vec<_> = server
        .received_requests()
        .await
        .unwrap()
        .iter()
        .map(|r| {
            let body: Value = r.body_json().unwrap();
            assert_eq!(body["requests"][0]["taskType"], "RETRIEVAL_DOCUMENT");
            body["requests"].as_array().unwrap().len()
        })
        .collect();
    assert_eq!(sizes, [100, 100, 50]);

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
    let call = ToolCall { id: "c1".into(), name: "t".into(), args: json!({}) };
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

fn media_blocks() -> Vec<ContentBlock> {
    vec![
        ContentBlock::image_url("https://x.test/a.png"),
        ContentBlock::image_url("data:image/png;base64,AAAA"),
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
        ContentBlock::File(DataContent::from_url("https://x.test/doc.pdf")),
    ]
}

#[tokio::test]
async fn data_blocks_go_as_inline_and_file_data_in_user_messages_and_tool_results() {
    let (server, model) = serve(GENERATE, reply(json!([{"text": "ok"}]), "STOP")).await;
    let call = ToolCall { id: "c1".into(), name: "t".into(), args: json!({}) };
    let result = ToolMessage::new("c1", "t", "").with_blocks(media_blocks());
    let request = ChatRequest::new(vec![
        Message::human_blocks(media_blocks()),
        Message::Ai(AiMessage {
            content: vec![ContentBlock::ToolCall(call)],
            ..AiMessage::default()
        }),
        result.into(),
    ]);
    model.generate(&request).await.unwrap();
    let body = sent(&server).await;
    let expected = json!([
        {"fileData": {"mimeType": "image/png", "fileUri": "https://x.test/a.png"}},
        {"inlineData": {"mimeType": "image/png", "data": "AAAA"}},
        {"inlineData": {"mimeType": "image/png", "data": "iVBORw0KGgoAAAA"}},
        {"fileData": {"fileUri": "https://generativelanguage.googleapis.com/v1beta/files/f1"}},
        {"inlineData": {"mimeType": "audio/wav", "data": "UklG"}},
        {"fileData": {"fileUri": "gs://b/a.mp3"}},
        {"fileData": {"fileUri": "https://www.youtube.com/watch?v=x"}},
        {"inlineData": {"mimeType": "application/pdf", "data": "JVBE"}},
        {"fileData": {"mimeType": "application/octet-stream", "fileUri": "files/abc"}},
        {"fileData": {"mimeType": "application/pdf", "fileUri": "https://x.test/doc.pdf"}},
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
