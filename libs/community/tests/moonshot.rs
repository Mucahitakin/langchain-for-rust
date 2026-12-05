//! Moonshot against a local server.

#![cfg(feature = "moonshot")]
#![allow(clippy::unwrap_used)]

mod common;

use common::*;
use langchain_community::HttpConfig;
use langchain_community::chat_models::{ChatMoonshot, MoonshotRegion};
use langchain_community::reasoning_text;
use langchain_core::utils::OutputSchema;
use langchain_core::*;
use serde_json::{Value, json};

fn model(server: &wiremock::MockServer) -> ChatMoonshot {
    ChatMoonshot::with_config("kimi-k2", &KEY.into(), HttpConfig::new(server.uri())).unwrap()
}

#[test]
fn regions_have_their_own_hosts() {
    assert_eq!(MoonshotRegion::default(), MoonshotRegion::International);
    assert_eq!(MoonshotRegion::International.base_url(), "https://api.moonshot.ai/v1");
    assert_eq!(MoonshotRegion::China.base_url(), "https://api.moonshot.cn/v1");
    let model = ChatMoonshot::in_region("m", &KEY.into(), MoonshotRegion::China).unwrap();
    assert_eq!(model.provider(), "moonshot");
}

#[tokio::test]
async fn replies_with_moonshot_settings() {
    let server = serve("/chat/completions", Some(KEY), text_reply("Hi there")).await;
    let model = model(&server).with_thinking(false).unwrap();
    assert!(!model.supports_native_structured_output());
    assert!(model.supports_media("image/png"));
    assert!(!model.supports_media("image/*"));
    let body = check_reply(&model, &server, 0).await;
    assert_eq!(body["max_completion_tokens"], 64);
    assert_eq!(body["thinking"], json!({"type": "disabled"}));
}

#[tokio::test]
async fn sends_json_schema() {
    let server = serve("/chat/completions", Some(KEY), text_reply("{}")).await;
    let schema = OutputSchema { name: "out".into(), schema: json!({"type": "object"}) };
    model(&server).generate(&ask("Hi").with_output_schema(schema)).await.unwrap();
    assert_eq!(sent(&server, 0).await["response_format"]["type"], "json_schema");
}

#[tokio::test]
async fn streams_with_usage_option() {
    let server = serve("/chat/completions", Some(KEY), text_stream()).await;
    let body = check_stream(&model(&server), &server, 0).await;
    assert_eq!(body["stream_options"], json!({"include_usage": true}));
}

#[tokio::test]
async fn sends_reasoning_back_during_a_tool_turn() {
    let reply = completion(
        json!({"role": "assistant", "content": "", "reasoning_content": "Need weather.",
               "tool_calls": [{"id": "call_0", "type": "function",
                               "function": {"name": "weather", "arguments": "{\"city\":\"Oslo\"}"}}]}),
        "tool_calls",
    );
    let server = serve("/chat/completions", Some(KEY), reply).await;
    let model = model(&server);
    // The reasoning of the tool call goes back with it.
    let body: Value = check_tool_call(&model, &server).await;
    assert_eq!(body["messages"][1]["reasoning_content"], "Need weather.");
    let reply = model.generate(&ask("again")).await.unwrap();
    assert_eq!(reasoning_text(&reply.content[0], "moonshot"), Some("Need weather."));
}

#[tokio::test]
async fn errors_hide_the_key() {
    let server = serve("/chat/completions", None, unauthorized()).await;
    check_error_hides_key(&model(&server), "moonshot").await;
}
