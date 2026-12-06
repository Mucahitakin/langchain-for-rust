//! Wire format and decoding against a local server.

#![allow(clippy::unwrap_used)]

use langchain_core::language_models::{ToolChoice, collect_stream};
use langchain_core::messages::ImageSource;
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
    let source = ImageSource::Base64 { media_type: "image/png".into(), data: "AAAA".into() };
    let mut request = ChatRequest::new(vec![
        Message::human_blocks(vec![ContentBlock::text("h"), ContentBlock::Image { source }]),
        Message::Tool(ToolMessage {
            tool_call_id: "c".into(),
            name: "t".into(),
            content: "r".into(),
            is_error: false,
            artifact: None,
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
            "stream": false
        })
    );
    request.tool_choice = Some(ToolChoice::Required);
    assert!(matches!(model(&server).generate(&request).await, Err(Error::InvalidInput(_))));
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
    for last in [json!({"error": "boom"}), json!({"message": {"content": "b"}, "done": false})] {
        let first = json!({"message": {"content": "a"}, "done": false});
        let server = serve("/api/chat", ndjson(&[first, last])).await;
        let stream = model(&server).stream(&request).await.unwrap();
        assert!(collect_stream(stream).await.is_err());
    }
}

#[tokio::test]
async fn checks_the_number_of_embeddings() {
    let body = json!({"embeddings": [[1.0, 2.0]]});
    let server = serve("/api/embed", ResponseTemplate::new(200).set_body_json(body)).await;
    let embeddings = OllamaEmbeddings::with_config("e", HttpConfig::new(server.uri())).unwrap();
    assert_eq!(embeddings.embed_query("a").await.unwrap(), [1.0, 2.0]);
    assert!(embeddings.embed_documents(&["a".into(), "b".into()]).await.is_err());
}
