//! Model profiles: LangChain's data by exact model name, overrides, and the
//! default `max_tokens` taken from them.

#![allow(clippy::unwrap_used)]

use langchain_anthropic::{ChatAnthropic, HttpConfig};
use langchain_core::language_models::ModelProfile;
use langchain_core::{ChatModel, ChatRequest, Message};
use serde_json::{Value, json};
use wiremock::matchers::path;
use wiremock::{Mock, MockServer, ResponseTemplate};

const KEY: &str = "sk-ant-profile-test";

fn model(name: &str) -> ChatAnthropic {
    ChatAnthropic::new(name, &KEY.into()).unwrap()
}

#[test]
fn known_models_have_python_data() {
    let profile = model("claude-sonnet-5-5").profile().unwrap();
    assert_eq!(profile.max_input_tokens, Some(1_000_000));
    assert_eq!(profile.max_output_tokens, Some(128_000));
    assert_eq!(profile.structured_output, Some(true));
    assert_eq!(profile.reasoning_output, Some(true));
    let levels = ["low", "medium", "high", "xhigh", "max"].map(String::from).to_vec();
    assert_eq!(profile.reasoning_effort_levels, Some(levels));
    assert!(model("claude-haiku-4-5-20251001").profile().is_some());
    assert_eq!(model("claude-fable-5").profile().unwrap().mid_conversation_tools, Some(true));
}

#[test]
fn unknown_models_have_none_and_overrides_win() {
    assert!(model("claude-unknown").profile().is_none());
    assert!(model("anthropic/claude-sonnet-5-5").profile().is_none());
    let custom = ModelProfile::from_value(json!({"max_input_tokens": 200})).unwrap();
    let model = model("claude-sonnet-5-5").with_profile(custom.clone());
    assert_eq!(model.profile(), Some(custom));
}

async fn sent_max_tokens(model: &str, request: ChatRequest) -> Value {
    let server = MockServer::start().await;
    let reply = json!({
        "id": "msg_1", "type": "message", "role": "assistant", "model": model,
        "content": [{"type": "text", "text": "hi"}],
        "stop_reason": "end_turn", "usage": {"input_tokens": 1, "output_tokens": 1}
    });
    Mock::given(path("/v1/messages"))
        .respond_with(ResponseTemplate::new(200).set_body_json(reply))
        .mount(&server)
        .await;
    let chat = ChatAnthropic::with_config(model, &KEY.into(), HttpConfig::new(server.uri()))
        .unwrap()
        // As in LangChain, an override does not change the default.
        .with_profile(ModelProfile::from_value(json!({"max_output_tokens": 7})).unwrap());
    chat.generate(&request).await.unwrap();
    let body: Value = server.received_requests().await.unwrap()[0].body_json().unwrap();
    body["max_tokens"].clone()
}

#[tokio::test]
async fn max_tokens_defaults_to_the_profile_then_4096() {
    let ask = || ChatRequest::from(vec![Message::human("hi")]);
    assert_eq!(sent_max_tokens("claude-sonnet-5-5", ask()).await, 128_000);
    assert_eq!(sent_max_tokens("claude-haiku-4-5", ask()).await, 64_000);
    assert_eq!(sent_max_tokens("claude-unknown", ask()).await, 4096);
    let capped = ChatRequest { max_tokens: Some(10), ..ask() };
    assert_eq!(sent_max_tokens("claude-sonnet-5-5", capped).await, 10);
}
