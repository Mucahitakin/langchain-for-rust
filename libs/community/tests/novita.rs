//! Novita AI against a local server.

#![cfg(feature = "novita")]
#![allow(clippy::unwrap_used)]

mod common;

use common::*;
use langchain_community::HttpConfig;
use langchain_community::chat_models::ChatNovitaAi;
use langchain_community::reasoning_text;
use langchain_core::utils::OutputSchema;
use langchain_core::*;
use serde_json::json;

fn model(server: &wiremock::MockServer) -> ChatNovitaAi {
    ChatNovitaAi::with_config("meta-llama/m", &KEY.into(), HttpConfig::new(server.uri())).unwrap()
}

#[tokio::test]
async fn replies_with_novita_settings() {
    let server = serve("/chat/completions", Some(KEY), text_reply("Hi there")).await;
    let model = model(&server);
    assert_eq!(model.provider(), "novita");
    assert!(!model.supports_native_structured_output());
    let body = check_reply(&model, &server, 0).await;
    assert_eq!(body["max_tokens"], 64);
}

#[tokio::test]
async fn reads_reasoning_and_sends_json_schema() {
    let reply = completion(
        json!({"role": "assistant", "content": "{}", "reasoning_content": "Hmm."}),
        "stop",
    );
    let server = serve("/chat/completions", Some(KEY), reply).await;
    let schema = OutputSchema { name: "out".into(), schema: json!({"type": "object"}) };
    let reply = model(&server).generate(&ask("Hi").with_output_schema(schema)).await.unwrap();
    assert_eq!(reasoning_text(&reply.content[0], "novita"), Some("Hmm."));
    assert_eq!(sent(&server, 0).await["response_format"]["type"], "json_schema");
}

#[tokio::test]
async fn streams() {
    let server = serve("/chat/completions", Some(KEY), text_stream()).await;
    let body = check_stream(&model(&server), &server, 0).await;
    assert!(body.get("stream_options").is_none());
}

#[tokio::test]
async fn calls_tools() {
    let server = serve("/chat/completions", Some(KEY), tool_reply()).await;
    check_tool_call(&model(&server), &server).await;
}

#[tokio::test]
async fn errors_hide_the_key() {
    let server = serve("/chat/completions", None, unauthorized()).await;
    check_error_hides_key(&model(&server), "novita").await;
}
