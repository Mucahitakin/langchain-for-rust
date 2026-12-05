//! Baseten against a local server.

#![cfg(feature = "baseten")]
#![allow(clippy::unwrap_used)]

mod common;

use common::*;
use langchain_community::HttpConfig;
use langchain_community::chat_models::ChatBaseten;
use langchain_community::reasoning_text;
use langchain_core::*;
use serde_json::json;

fn model(server: &wiremock::MockServer) -> ChatBaseten {
    ChatBaseten::with_config("deepseek-ai/m", &KEY.into(), HttpConfig::new(server.uri())).unwrap()
}

#[tokio::test]
async fn replies_with_baseten_settings() {
    let server = serve("/chat/completions", Some(KEY), text_reply("Hi there")).await;
    let model = model(&server).with_header("x-trace", "1").unwrap();
    assert_eq!(model.provider(), "baseten");
    assert!(model.supports_native_structured_output());
    let body = check_reply(&model, &server, 0).await;
    assert_eq!(body["max_tokens"], 64);
    let request = &server.received_requests().await.unwrap()[0];
    assert_eq!(request.headers.get("x-trace").unwrap(), "1");
}

#[tokio::test]
async fn reads_reasoning() {
    let reply = completion(
        json!({"role": "assistant", "content": "ok", "reasoning_content": "Sure."}),
        "stop",
    );
    let server = serve("/chat/completions", Some(KEY), reply).await;
    let reply = model(&server).generate(&ask("Hi")).await.unwrap();
    assert_eq!(reasoning_text(&reply.content[0], "baseten"), Some("Sure."));
}

#[tokio::test]
async fn streams() {
    let server = serve("/chat/completions", Some(KEY), text_stream()).await;
    check_stream(&model(&server), &server, 0).await;
}

#[tokio::test]
async fn calls_tools() {
    let server = serve("/chat/completions", Some(KEY), tool_reply()).await;
    check_tool_call(&model(&server), &server).await;
}

#[tokio::test]
async fn errors_hide_the_key() {
    let server = serve("/chat/completions", None, unauthorized()).await;
    check_error_hides_key(&model(&server), "baseten").await;
}
