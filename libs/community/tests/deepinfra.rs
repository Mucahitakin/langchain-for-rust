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

#[tokio::test]
async fn structured_output_is_base_chat_models() {
    use langchain_core::language_models::StructuredOutputMethod as M;
    let server = serve("/chat/completions", Some(KEY), structured_reply()).await;
    let model: std::sync::Arc<dyn ChatModel> = std::sync::Arc::new(model(&server));
    // Every method is function calling with `tool_choice="any"`.
    for method in [None, Some(M::JsonMode), Some(M::JsonSchema)] {
        let (parsed, body) = structured_call(model.clone(), &server, method, None).await.unwrap();
        assert_eq!(parsed, json!({"a": 1}));
        // `ChatDeepInfra` sends `BaseChatModel`'s `tool_choice="any"` raw.
        assert_eq!(body["tool_choice"], "any");
        assert!(body.get("response_format").is_none());
        assert!(body.get("parallel_tool_calls").is_none());
    }
}

#[tokio::test]
async fn tool_choice_strings_go_out_as_they_are() {
    use langchain_core::language_models::ToolChoice;
    let server = serve("/chat/completions", Some(KEY), text_reply("ok")).await;
    let model = model(&server);
    let tool = tools::ToolDefinition {
        name: "t".into(),
        description: "d".into(),
        parameters: json!({"type": "object"}),
    };
    for choice in [ToolChoice::Required, ToolChoice::Any] {
        let request = ChatRequest::new(vec![Message::human("h")])
            .with_tools(vec![tool.clone()])
            .with_tool_choice(choice);
        model.generate(&request).await.unwrap();
    }
    // `ChatDeepInfra.bind_tools` passes `tool_choice` on unchanged.
    assert_eq!(sent(&server, 0).await["tool_choice"], "required");
    assert_eq!(sent(&server, 1).await["tool_choice"], "any");
}
