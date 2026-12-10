//! Fireworks against a local server.

#![cfg(feature = "fireworks")]
#![allow(clippy::unwrap_used)]

mod common;

use common::*;
use langchain_community::HttpConfig;
use langchain_community::chat_models::ChatFireworks;
use langchain_community::embeddings::FireworksEmbeddings;
use langchain_community::reasoning_text;
use langchain_core::utils::OutputSchema;
use langchain_core::*;
use serde_json::json;

fn model(server: &wiremock::MockServer) -> ChatFireworks {
    let config = HttpConfig::new(server.uri());
    ChatFireworks::with_config("accounts/fireworks/models/m", &KEY.into(), config).unwrap()
}

#[tokio::test]
async fn replies_with_fireworks_settings() {
    let server = serve("/chat/completions", Some(KEY), text_reply("Hi there")).await;
    let model = model(&server).with_reasoning_effort("low").unwrap();
    assert_eq!(model.provider(), "fireworks");
    assert!(model.supports_native_structured_output());
    assert!(model.supports_media("image/png"));
    let body = check_reply(&model, &server, 0).await;
    assert_eq!(body["max_tokens"], 64);
    assert!(body.get("max_completion_tokens").is_none());
    assert_eq!(body["reasoning_effort"], "low");
}

#[tokio::test]
async fn reads_reasoning_and_sends_json_schema() {
    let reply = completion(
        json!({"role": "assistant", "content": "{}", "reasoning_content": "Thinking."}),
        "stop",
    );
    let server = serve("/chat/completions", Some(KEY), reply).await;
    let schema = OutputSchema { name: "out".into(), schema: json!({"type": "object"}) };
    let reply = model(&server).generate(&ask("Hi").with_output_schema(schema)).await.unwrap();
    assert_eq!(reasoning_text(&reply.content[0], "fireworks"), Some("Thinking."));
    assert_eq!(reply.text(), "{}");
    let body = sent(&server, 0).await;
    assert_eq!(
        body["response_format"],
        json!({"type": "json_object", "schema": {"type": "object"}})
    );
}

#[tokio::test]
async fn structured_output_matches_chat_fireworks() {
    use langchain_core::language_models::StructuredOutputMethod as M;
    let server = serve("/chat/completions", Some(KEY), structured_reply()).await;
    let model: std::sync::Arc<dyn ChatModel> = std::sync::Arc::new(model(&server));
    // Function calling by default; `strict` is dropped and no
    // `parallel_tool_calls` is sent.
    let (parsed, body) = structured_call(model.clone(), &server, None, Some(true)).await.unwrap();
    assert_eq!(parsed, json!({"a": 1}));
    assert_eq!(body["tool_choice"], json!({"type": "function", "function": {"name": "A"}}));
    assert!(body.get("parallel_tool_calls").is_none());
    assert!(body["tools"][0]["function"].get("strict").is_none());
    // JSON schema: `{"type": "json_object", "schema": convert_to_json_schema(schema)}`.
    let (parsed, body) =
        structured_call(model.clone(), &server, Some(M::JsonSchema), Some(true)).await.unwrap();
    assert_eq!(parsed, json!({"a": 1}));
    assert_eq!(body["response_format"], json!({"type": "json_object", "schema": schema_a()}));
    assert!(body.get("tools").is_none());
    // JSON mode; `strict` is dropped here too.
    let (_, body) = structured_call(model, &server, Some(M::JsonMode), Some(true)).await.unwrap();
    assert_eq!(body["response_format"], json!({"type": "json_object"}));
}

#[tokio::test]
async fn streams_without_stream_options() {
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
    check_error_hides_key(&model(&server), "fireworks").await;
}

#[tokio::test]
async fn embeds() {
    let server = serve_embeddings("/embeddings", Some(KEY)).await;
    let embeddings =
        FireworksEmbeddings::with_config("nomic", &KEY.into(), HttpConfig::new(server.uri()))
            .unwrap()
            .with_dimensions(2);
    check_embeddings(&embeddings, &server, "nomic").await;
    assert_eq!(sent(&server, 0).await["dimensions"], 2);
}
