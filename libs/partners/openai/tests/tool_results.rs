//! Multimodal tool results and tool extras, as LangChain's `ChatOpenAI`
//! sends them.

#![allow(clippy::unwrap_used)]

use std::collections::BTreeMap;

use langchain_core::tools::ToolDefinition;
use langchain_core::*;
use langchain_openai::{ChatOpenAi, Compatibility, HttpConfig};
use serde_json::{Map, Value, json};
use wiremock::matchers::path;
use wiremock::{Mock, MockServer, ResponseTemplate};

async fn serve(compat: Compatibility) -> (MockServer, ChatOpenAi) {
    let server = MockServer::start().await;
    Mock::given(path("/chat/completions"))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({
            "id": "r1", "model": "m",
            "choices": [{"index": 0, "finish_reason": "stop",
                         "message": {"role": "assistant", "content": "ok"}}]
        })))
        .mount(&server)
        .await;
    let config = HttpConfig::new(server.uri());
    let model = ChatOpenAi::compatible("m", &"k".into(), config, compat).unwrap();
    (server, model)
}

async fn sent(server: &MockServer) -> Value {
    server.received_requests().await.unwrap()[0].body_json().unwrap()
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
async fn a_multimodal_result_is_sent_as_content_parts() {
    let (server, model) = serve(Compatibility::openai()).await;
    let image = ContentBlock::image_base64("image/png", "AAAA");
    let result =
        ToolMessage::new("c1", "shot", "").with_blocks(vec![ContentBlock::text("see"), image]);
    let request = ChatRequest::new(vec![Message::human("h"), call(), result.into()]);
    model.generate(&request).await.unwrap();
    let body = sent(&server).await;
    assert_eq!(
        body["messages"][2],
        json!({"role": "tool", "tool_call_id": "c1", "content": [
            {"type": "text", "text": "see"},
            {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}}
        ]})
    );
}

#[tokio::test]
async fn empty_list_content_is_sent_as_a_list_and_the_empty_string_as_text() {
    let (server, model) = serve(Compatibility::openai()).await;
    let request = ChatRequest::new(vec![
        Message::system_blocks(Vec::new()),
        Message::system(""),
        Message::human("h"),
        call(),
        ToolMessage::new("c1", "shot", "").with_blocks(Vec::new()).into(),
        ToolMessage::new("c1", "shot", "").into(),
    ]);
    model.generate(&request).await.unwrap();
    let body = sent(&server).await;
    assert_eq!(body["messages"][0], json!({"role": "system", "content": []}));
    assert_eq!(body["messages"][1], json!({"role": "system", "content": ""}));
    assert_eq!(body["messages"][4]["content"], json!([]));
    assert_eq!(body["messages"][5]["content"], json!(""));
}

fn extras_request() -> ChatRequest {
    let tool = ToolDefinition {
        name: "a".into(),
        description: "d".into(),
        parameters: json!({"type": "object"}),
    };
    let extras = Map::from_iter([
        ("defer_loading".to_owned(), json!(true)),
        ("async".to_owned(), json!(true)),
        ("cache_control".to_owned(), json!({"type": "ephemeral"})),
    ]);
    ChatRequest::new(vec![Message::human("h")])
        .with_tools(vec![tool])
        .with_tool_extras(BTreeMap::from([("a".to_owned(), extras)]))
}

#[tokio::test]
async fn tool_extras_go_next_to_the_function() {
    let (server, model) = serve(Compatibility::openai()).await;
    model.generate(&extras_request()).await.unwrap();
    let tool = &sent(&server).await["tools"][0];
    assert_eq!((&tool["defer_loading"], &tool["async"]), (&json!(true), &json!(true)));
    assert!(tool.get("cache_control").is_none());

    // A server whose LangChain integration sends none.
    let compat = Compatibility { provider: "x", tool_extras: &[], ..Compatibility::openai() };
    let (server, model) = serve(compat).await;
    model.generate(&extras_request()).await.unwrap();
    let tool = &sent(&server).await["tools"][0];
    assert_eq!(tool.as_object().unwrap().len(), 2, "{tool}");
}
