//! llama.cpp's `llama-server` against a local stand-in.

#![cfg(feature = "llamacpp")]
#![allow(clippy::unwrap_used)]

mod common;

use common::*;
use langchain_community::HttpConfig;
use langchain_community::chat_models::ChatLlamaCpp;
use langchain_community::chat_models::llamacpp::DEFAULT_BASE_URL;
use langchain_community::embeddings::LlamaCppEmbeddings;
use langchain_community::reasoning_text;
use langchain_core::*;
use serde_json::json;

/// The base URL includes `/v1`, as for `llama-server`.
fn config(server: &wiremock::MockServer) -> HttpConfig {
    HttpConfig::new(format!("{}/v1", server.uri()))
}

fn model(server: &wiremock::MockServer) -> ChatLlamaCpp {
    ChatLlamaCpp::with_config("local", None, config(server)).unwrap()
}

#[test]
fn defaults_to_the_local_server() {
    assert_eq!(DEFAULT_BASE_URL, "http://localhost:8080/v1");
    let model = ChatLlamaCpp::new("local").unwrap();
    assert_eq!(model.provider(), "llamacpp");
    assert!(model.supports_native_structured_output());
    LlamaCppEmbeddings::new("local").unwrap();
}

#[tokio::test]
async fn replies_without_a_key() {
    let server = serve("/v1/chat/completions", None, text_reply("Hi there")).await;
    let body = check_reply(&model(&server), &server, 0).await;
    assert_eq!(body["max_tokens"], 64);
}

#[tokio::test]
async fn sends_an_optional_key() {
    let server = serve("/v1/chat/completions", Some(KEY), text_reply("Hi there")).await;
    let model = ChatLlamaCpp::with_config("local", Some(&KEY.into()), config(&server)).unwrap();
    check_reply(&model, &server, 0).await;
}

#[tokio::test]
async fn streams_reasoning_and_text() {
    let events = [
        delta(json!({"role": "assistant", "reasoning_content": "Hmm."}), None),
        delta(json!({"content": "Hello world"}), None),
        delta(json!({}), Some("stop")),
    ];
    let server = serve("/v1/chat/completions", None, sse(&events)).await;
    let stream = model(&server).stream(&ask("Hi")).await.unwrap();
    let reply = language_models::collect_stream(stream).await.unwrap();
    assert_eq!(reasoning_text(&reply.content[0], "llamacpp"), Some("Hmm."));
    assert_eq!(reply.text(), "Hello world");
}

#[tokio::test]
async fn streams() {
    let server = serve("/v1/chat/completions", None, text_stream()).await;
    let body = check_stream(&model(&server), &server, 0).await;
    assert!(body.get("stream_options").is_none());
}

#[tokio::test]
async fn calls_tools() {
    let server = serve("/v1/chat/completions", None, tool_reply()).await;
    check_tool_call(&model(&server), &server).await;
}

#[tokio::test]
async fn errors_hide_the_key() {
    let server = serve("/v1/chat/completions", None, unauthorized()).await;
    let model = ChatLlamaCpp::with_config("local", Some(&KEY.into()), config(&server)).unwrap();
    check_error_hides_key(&model, "llamacpp").await;
}

#[tokio::test]
async fn embeds() {
    let server = serve_embeddings("/v1/embeddings", None).await;
    let embeddings = LlamaCppEmbeddings::with_config("local", None, config(&server)).unwrap();
    check_embeddings(&embeddings, &server, "local").await;
}

#[tokio::test]
async fn structured_output_matches_chat_llama_cpp() {
    use langchain_core::language_models::StructuredOutputMethod as M;
    let server = serve("/v1/chat/completions", None, structured_reply()).await;
    let model: std::sync::Arc<dyn ChatModel> = std::sync::Arc::new(model(&server));
    // Only function calling, with the tool named in `tool_choice`.
    let (parsed, body) = structured_call(model.clone(), &server, None, None).await.unwrap();
    assert_eq!(parsed, json!({"a": 1}));
    assert_eq!(body["tool_choice"], json!({"type": "function", "function": {"name": "A"}}));
    assert!(body.get("parallel_tool_calls").is_none());
    // `with_structured_output` takes no `method` or `strict`: any is an
    // unsupported argument, checked before sending.
    let sent_before = server.received_requests().await.unwrap().len();
    let unsupported = |error: Error| match error {
        Error::InvalidInput(message) => message,
        other => panic!("{other:?}"),
    };
    for method in [M::FunctionCalling, M::JsonMode, M::JsonSchema] {
        let error = structured_call(model.clone(), &server, Some(method), None).await.unwrap_err();
        assert_eq!(
            unsupported(error),
            format!("Received unsupported arguments {{'method': '{}'}}", method.as_str())
        );
    }
    let error = structured_call(model.clone(), &server, None, Some(true)).await.unwrap_err();
    assert_eq!(unsupported(error), "Received unsupported arguments {'strict': True}");
    let error = structured_call(model, &server, Some(M::JsonMode), Some(false)).await.unwrap_err();
    assert_eq!(
        unsupported(error),
        "Received unsupported arguments {'method': 'json_mode', 'strict': False}"
    );
    assert_eq!(server.received_requests().await.unwrap().len(), sent_before);
}
