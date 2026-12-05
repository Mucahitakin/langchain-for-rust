//! Writer against a local server.

#![cfg(feature = "writer")]
#![allow(clippy::unwrap_used)]

mod common;

use common::*;
use langchain_community::HttpConfig;
use langchain_community::chat_models::ChatWriter;
use langchain_core::*;
use serde_json::json;

fn model(server: &wiremock::MockServer) -> ChatWriter {
    ChatWriter::with_config("palmyra-x5", &KEY.into(), HttpConfig::new(server.uri())).unwrap()
}

#[tokio::test]
async fn replies_on_the_chat_path() {
    let server = serve("/chat", Some(KEY), text_reply("Hi there")).await;
    let model = model(&server);
    assert_eq!(model.provider(), "writer");
    let body = check_reply(&model, &server, 0).await;
    assert_eq!(body["max_tokens"], 64);
}

#[tokio::test]
async fn streams_with_usage() {
    let server = serve("/chat", Some(KEY), text_stream()).await;
    let body = check_stream(&model(&server), &server, 0).await;
    assert_eq!(body["stream_options"], json!({"include_usage": true}));
}

#[tokio::test]
async fn calls_tools_and_sends_built_in_tools() {
    let server = serve("/chat", Some(KEY), tool_reply()).await;
    let model = model(&server);
    check_tool_call(&model, &server).await;
    let graph = json!({"type": "graph", "function": {"graph_ids": ["g1"], "subqueries": false}});
    let mut request = ask("What do our docs say?");
    request.provider_options.insert("writer".into(), json!({"server_tools": [graph.clone()]}));
    model.generate(&request).await.unwrap();
    let body = sent(&server, 2).await;
    assert_eq!(body["tools"], json!([graph]));
}

#[tokio::test]
async fn errors_hide_the_key() {
    let server = serve("/chat", None, unauthorized()).await;
    check_error_hides_key(&model(&server), "writer").await;
}
