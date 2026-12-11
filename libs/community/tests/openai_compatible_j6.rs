//! Cerebras, LiteLLM proxy and NVIDIA against a local server.

#![cfg(all(feature = "cerebras", feature = "litellm", feature = "nvidia"))]
#![allow(clippy::unwrap_used)]

mod common;

use common::*;
use langchain_community::HttpConfig;
use langchain_community::chat_models::{ChatCerebras, ChatLiteLLM, ChatNvidia};
use langchain_core::*;
use serde_json::json;

#[tokio::test]
async fn cerebras_sends_openai_requests_and_reads_reasoning() {
    let server = serve("/chat/completions", Some(KEY), text_reply("Hi there")).await;
    let model =
        ChatCerebras::with_config("gpt-oss-120b", &KEY.into(), HttpConfig::new(server.uri()))
            .unwrap()
            .with_disable_reasoning(false)
            .unwrap();
    assert_eq!(model.provider(), "cerebras");
    let body = check_reply(&model, &server, 0).await;
    assert_eq!(body["max_completion_tokens"], 64);
    assert_eq!(body["disable_reasoning"], false);

    let events = [
        delta(json!({"role": "assistant", "reasoning": "Think"}), None),
        delta(json!({"content": "Done"}), Some("stop")),
    ];
    let server = serve("/chat/completions", Some(KEY), sse(&events)).await;
    let model = ChatCerebras::with_config("m", &KEY.into(), HttpConfig::new(server.uri())).unwrap();
    let stream = model.stream(&ask("Hi")).await.unwrap();
    let reply = language_models::collect_stream(stream).await.unwrap();
    // `ChatCerebras._stream` keeps streamed reasoning in additional_kwargs.
    assert_eq!(reply.additional_kwargs["reasoning"], "Think");
    assert_eq!(reply.text(), "Done");
    let body = sent(&server, 0).await;
    assert_eq!(body["stream_options"], json!({"include_usage": true}));
}

#[tokio::test]
async fn litellm_proxy_uses_max_tokens_and_tools() {
    let server = serve("/chat/completions", Some(KEY), text_reply("Hi there")).await;
    let model =
        ChatLiteLLM::with_config("anthropic/claude", &KEY.into(), HttpConfig::new(server.uri()))
            .unwrap();
    assert_eq!(model.provider(), "litellm");
    let body = check_reply(&model, &server, 0).await;
    assert_eq!(body["max_tokens"], 64);
    assert_eq!(body["model"], "anthropic/claude");
    let server = serve("/chat/completions", Some(KEY), tool_reply()).await;
    let model = ChatLiteLLM::with_config("m", &KEY.into(), HttpConfig::new(server.uri())).unwrap();
    check_tool_call(&model, &server).await;
}

#[tokio::test]
async fn nvidia_maps_any_to_required() {
    let server = serve("/chat/completions", Some(KEY), tool_reply()).await;
    let model =
        ChatNvidia::with_config("meta/llama", &KEY.into(), HttpConfig::new(server.uri())).unwrap();
    assert_eq!(model.provider(), "nvidia");
    let mut request = ask("Hi");
    request.tools = vec![tool()];
    request.tool_choice = Some(language_models::ToolChoice::Any);
    model.generate(&request).await.unwrap();
    let body = sent(&server, 0).await;
    assert_eq!(body["tool_choice"], "required");
    check_error_hides_key(
        &ChatNvidia::with_config(
            "m",
            &KEY.into(),
            HttpConfig::new(serve("/chat/completions", Some(KEY), unauthorized()).await.uri()),
        )
        .unwrap(),
        "nvidia",
    )
    .await;
}

#[tokio::test]
async fn nvidia_defaults_max_tokens_and_keeps_reasoning_fields() {
    let reply = completion(
        json!({"role": "assistant", "content": "<think>hm</think>Hi", "reasoning": "r"}),
        "stop",
    );
    let server = serve("/chat/completions", Some(KEY), reply).await;
    let model = ChatNvidia::with_config(
        "nvidia/llama-3.3-nemotron-super-49b-v1.5",
        &KEY.into(),
        HttpConfig::new(server.uri()),
    )
    .unwrap()
    .with_thinking_mode(true)
    .unwrap();
    let message = model.generate(&ask("Hi")).await.unwrap();
    assert_eq!(message.text(), "<think>hm</think>Hi");
    assert_eq!(message.additional_kwargs["reasoning_content"], "hm");
    assert_eq!(message.additional_kwargs["reasoning"], "r");
    assert_eq!(message.additional_kwargs["_reasoning_api_fields"], json!(["reasoning"]));
    let body = sent(&server, 0).await;
    assert_eq!(body["max_tokens"], 1024);
    assert_eq!(body["messages"][0], json!({"role": "system", "content": "/think"}));
}

#[tokio::test]
async fn nvidia_nv_vlm_sends_image_url_as_a_string() {
    let reply = completion(json!({"role": "assistant", "content": "ok"}), "stop");
    let server = serve("/chat/completions", Some(KEY), reply).await;
    let model =
        ChatNvidia::with_config("google/paligemma", &KEY.into(), HttpConfig::new(server.uri()))
            .unwrap();
    let message = Message::human_blocks(vec![
        ContentBlock::text("what is it?"),
        ContentBlock::image_url("https://example.com/a.png"),
    ]);
    model.generate(&ChatRequest::new(vec![message])).await.unwrap();
    let body = sent(&server, 0).await;
    assert_eq!(
        body["messages"][0]["content"][1],
        json!({"type": "image_url", "image_url": "https://example.com/a.png"})
    );
}

#[tokio::test]
async fn databricks_and_azure_ai_send_chat_completions() {
    use langchain_community::chat_models::{AzureAiOpenAiApiChatModel, ChatDatabricks};
    let reply = completion(json!({"role": "assistant", "content": "ok"}), "stop");
    let server = serve("/serving-endpoints/chat/completions", Some(KEY), reply.clone()).await;
    let model = ChatDatabricks::new("databricks-x", &server.uri(), &KEY.into()).unwrap();
    let mut request = ask("Hi");
    request.max_tokens = Some(9);
    assert_eq!(model.generate(&request).await.unwrap().text(), "ok");
    let body = sent(&server, 0).await;
    assert_eq!(body["model"], "databricks-x");
    assert_eq!(body["max_tokens"], 9);
    assert!(body.get("stream_options").is_none(), "{body}");

    let server = serve("/chat/completions", Some(KEY), reply).await;
    let model =
        AzureAiOpenAiApiChatModel::new(Some("gpt-x"), Some(&server.uri()), &KEY.into()).unwrap();
    assert_eq!(model.generate(&ask("Hi")).await.unwrap().text(), "ok");
}
