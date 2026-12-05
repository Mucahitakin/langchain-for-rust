//! Together AI against a local server.

#![cfg(feature = "together")]
#![allow(clippy::unwrap_used)]

mod common;

use common::*;
use langchain_community::HttpConfig;
use langchain_community::chat_models::ChatTogetherAi;
use langchain_community::embeddings::TogetherAiEmbeddings;
use langchain_community::reasoning_text;
use langchain_core::*;
use serde_json::json;

fn model(server: &wiremock::MockServer) -> ChatTogetherAi {
    ChatTogetherAi::with_config("meta-llama/m", &KEY.into(), HttpConfig::new(server.uri())).unwrap()
}

#[tokio::test]
async fn replies_with_together_settings() {
    let server = serve("/chat/completions", Some(KEY), text_reply("Hi there")).await;
    let model = model(&server).with_reasoning(false).unwrap();
    assert_eq!(model.provider(), "together");
    assert!(!model.supports_native_structured_output());
    let body = check_reply(&model, &server, 0).await;
    assert_eq!(body["max_tokens"], 64);
    assert_eq!(body["reasoning"], json!({"enabled": false}));
}

#[tokio::test]
async fn streams_reasoning_and_text() {
    let mut last = delta(json!({}), Some("stop"));
    last["usage"] = json!({"prompt_tokens": 3, "completion_tokens": 2, "total_tokens": 5});
    let events = [
        delta(json!({"role": "assistant", "reasoning": "Hm"}), None),
        delta(json!({"reasoning": "m."}), None),
        delta(json!({"content": "Hello world"}), None),
        last,
    ];
    let server = serve("/chat/completions", Some(KEY), sse(&events)).await;
    let stream = model(&server).stream(&ask("Hi")).await.unwrap();
    let reply = language_models::collect_stream(stream).await.unwrap();
    assert_eq!(reasoning_text(&reply.content[0], "together"), Some("Hmm."));
    assert_eq!(reply.text(), "Hello world");
    assert_eq!(reply.usage.unwrap().total(), 5);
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
    check_error_hides_key(&model(&server), "together").await;
}

#[tokio::test]
async fn embeds() {
    let server = serve_embeddings("/embeddings", Some(KEY)).await;
    let embeddings =
        TogetherAiEmbeddings::with_config("m2-bert", &KEY.into(), HttpConfig::new(server.uri()))
            .unwrap();
    check_embeddings(&embeddings, &server, "m2-bert").await;
}
