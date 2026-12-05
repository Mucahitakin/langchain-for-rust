//! DeepInfra against a local server.

#![cfg(feature = "deepinfra")]
#![allow(clippy::unwrap_used)]

mod common;

use common::*;
use langchain_community::HttpConfig;
use langchain_community::chat_models::ChatDeepInfra;
use langchain_community::embeddings::DeepInfraEmbeddings;
use langchain_community::reasoning_text;
use langchain_core::*;
use serde_json::json;

fn model(server: &wiremock::MockServer) -> ChatDeepInfra {
    ChatDeepInfra::with_config("meta-llama/m", &KEY.into(), HttpConfig::new(server.uri())).unwrap()
}

#[tokio::test]
async fn replies_with_deepinfra_settings() {
    let server = serve("/chat/completions", Some(KEY), text_reply("Hi there")).await;
    let model = model(&server);
    assert_eq!(model.provider(), "deepinfra");
    assert!(model.supports_native_structured_output());
    let body = check_reply(&model, &server, 0).await;
    assert_eq!(body["max_tokens"], 64);
}

#[tokio::test]
async fn reads_reasoning() {
    let reply = completion(
        json!({"role": "assistant", "content": "4", "reasoning_content": "2+2."}),
        "stop",
    );
    let server = serve("/chat/completions", Some(KEY), reply).await;
    let reply = model(&server).generate(&ask("2+2?")).await.unwrap();
    assert_eq!(reasoning_text(&reply.content[0], "deepinfra"), Some("2+2."));
    assert_eq!(reply.text(), "4");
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
    check_error_hides_key(&model(&server), "deepinfra").await;
}

#[tokio::test]
async fn embeds() {
    let server = serve_embeddings("/embeddings", Some(KEY)).await;
    let embeddings =
        DeepInfraEmbeddings::with_config("BAAI/bge-m3", &KEY.into(), HttpConfig::new(server.uri()))
            .unwrap();
    check_embeddings(&embeddings, &server, "BAAI/bge-m3").await;
}
