//! Model profiles: LangChain's data by exact model name, and overrides.

#![allow(clippy::unwrap_used)]

use langchain_core::ChatModel;
use langchain_core::language_models::ModelProfile;
use langchain_xai::ChatXai;

fn model(name: &str) -> ChatXai {
    ChatXai::new(name, &"profile-test-key".into()).unwrap()
}

#[test]
fn known_model_has_python_data() {
    let profile = model("grok-4.20-0309-reasoning").profile().unwrap();
    assert_eq!(profile.max_input_tokens, Some(1_000_000));
    assert_eq!(profile.max_output_tokens, Some(30_000));
    assert_eq!(profile.reasoning_output, Some(true));
}

#[test]
fn unknown_model_has_none() {
    assert!(model("grok-unknown").profile().is_none());
}

#[test]
fn with_profile_replaces_the_data() {
    let mut custom = ModelProfile::new();
    custom.max_input_tokens = Some(42);
    assert_eq!(
        model("grok-4.20-0309-reasoning").with_profile(custom.clone()).profile(),
        Some(custom.clone())
    );
    assert_eq!(model("grok-unknown").with_profile(custom.clone()).profile(), Some(custom));
}

mod stop {
    use langchain_core::{ChatModel, ChatRequest, Message};
    use langchain_xai::{ChatXai, HttpConfig};
    use serde_json::{Value, json};
    use wiremock::matchers::path;
    use wiremock::{Mock, MockServer, ResponseTemplate};

    /// The body sent for a request with `stop`.
    async fn sent(model: &str) -> Value {
        let server = MockServer::start().await;
        let reply = json!({
            "id": "c", "object": "chat.completion", "created": 0, "model": model,
            "choices": [{"index": 0, "finish_reason": "stop",
                "message": {"role": "assistant", "content": "hi"}}]
        });
        Mock::given(path("/chat/completions"))
            .respond_with(ResponseTemplate::new(200).set_body_json(reply))
            .mount(&server)
            .await;
        let chat = ChatXai::with_config(model, &"k".into(), HttpConfig::new(server.uri())).unwrap();
        let request = ChatRequest {
            stop: vec!["END".into()],
            ..ChatRequest::from(vec![Message::human("hi")])
        };
        chat.generate(&request).await.unwrap();
        server.received_requests().await.unwrap()[0].body_json().unwrap()
    }

    #[tokio::test]
    async fn is_dropped_for_reasoning_models_as_in_langchain() {
        // Profiled: `reasoning_output` decides, whatever the name says.
        assert!(sent("grok-4.20-0309-reasoning").await.get("stop").is_none());
        assert_eq!(sent("grok-4.20-0309-non-reasoning").await["stop"], json!(["END"]));
        // Not profiled: grok-3, grok-4 and grok-code-fast models reject it.
        assert!(sent("grok-4-fast-non-reasoning").await.get("stop").is_none());
        assert!(sent("grok-code-fast-1").await.get("stop").is_none());
        assert_eq!(sent("grok-2").await["stop"], json!(["END"]));
    }
}
