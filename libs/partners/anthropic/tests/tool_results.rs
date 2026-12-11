//! Multimodal tool results and tool extras, as LangChain's `ChatAnthropic`
//! sends them.

#![allow(clippy::unwrap_used)]

use std::collections::BTreeMap;

use langchain_anthropic::{ChatAnthropic, HttpConfig};
use langchain_core::tools::ToolDefinition;
use langchain_core::*;
use serde_json::{Map, Value, json};
use wiremock::matchers::path;
use wiremock::{Mock, MockServer, ResponseTemplate};

async fn serve() -> (MockServer, ChatAnthropic) {
    let server = MockServer::start().await;
    Mock::given(path("/v1/messages"))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({
            "id": "msg", "model": "m", "role": "assistant", "type": "message",
            "content": [{"type": "text", "text": "ok"}],
            "stop_reason": "end_turn",
            "usage": {"input_tokens": 1, "output_tokens": 1}
        })))
        .mount(&server)
        .await;
    let model = ChatAnthropic::with_config("m", &"k".into(), HttpConfig::new(server.uri()));
    (server, model.unwrap())
}

async fn sent(server: &MockServer) -> Value {
    server.received_requests().await.unwrap().last().unwrap().body_json().unwrap()
}

fn tool(name: &str) -> ToolDefinition {
    ToolDefinition {
        name: name.into(),
        description: "d".into(),
        parameters: json!({"type": "object"}),
    }
}

fn call() -> Message {
    let call = ToolCall {
        extras: Default::default(),
        id: "c1".into(),
        name: "shot".into(),
        args: json!({}),
    };
    Message::Ai(AiMessage { content: vec![ContentBlock::ToolCall(call)], ..AiMessage::default() })
}

#[tokio::test]
async fn a_multimodal_result_becomes_tool_result_blocks() {
    let (server, model) = serve().await;
    let image = ContentBlock::image_base64("image/png", "AAAA");
    let pdf = ContentBlock::from_base64("application/pdf", "UERG");
    let result =
        ToolMessage::new("c1", "shot", "").with_blocks(vec![ContentBlock::text("see"), image, pdf]);
    let plain = ToolMessage::new("c2", "shot", "text only");
    let request = ChatRequest::new(vec![Message::human("h"), call(), result.into(), plain.into()]);
    model.generate(&request).await.unwrap();
    let body = sent(&server).await;
    assert_eq!(
        body["messages"][2]["content"],
        json!([
            {"type": "tool_result", "tool_use_id": "c1", "is_error": false, "content": [
                {"type": "text", "text": "see"},
                {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "AAAA"}},
                {"type": "document", "source": {"type": "base64", "media_type": "application/pdf", "data": "UERG"}}
            ]},
            {"type": "tool_result", "tool_use_id": "c2", "is_error": false, "content": "text only"}
        ])
    );
}

#[tokio::test]
async fn tool_extras_go_into_the_definition() {
    let (server, model) = serve().await;
    let cache = json!({"type": "ephemeral"});
    let server_tool = json!({"type": "web_search_20250305", "name": "web_search"});
    let extras = BTreeMap::from([
        (
            "a".to_owned(),
            Map::from_iter([
                ("cache_control".to_owned(), cache.clone()),
                ("defer_loading".to_owned(), json!(true)),
                ("input_examples".to_owned(), json!([{"q": 1}])),
                ("ignored".to_owned(), json!(1)),
            ]),
        ),
        (
            "b".to_owned(),
            Map::from_iter([("provider_tool_definition".to_owned(), server_tool.clone())]),
        ),
    ]);
    let request = ChatRequest::new(vec![Message::human("h")])
        .with_tools(vec![tool("a"), tool("b")])
        .with_tool_extras(extras);
    model.generate(&request).await.unwrap();
    let body = sent(&server).await;
    assert_eq!(
        body["tools"],
        json!([
            {"name": "a", "description": "d", "input_schema": {"type": "object"},
             "cache_control": cache, "defer_loading": true, "input_examples": [{"q": 1}]},
            server_tool
        ])
    );
}
