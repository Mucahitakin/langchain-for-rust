//! Model profiles of the OpenAI-compatible integrations: LangChain's data
//! by exact model name, overrides, and Fireworks' default `max_tokens`.

#![allow(clippy::unwrap_used)]

#[cfg(feature = "fireworks")]
mod common;

#[cfg(any(
    feature = "fireworks",
    feature = "huggingface",
    feature = "perplexity",
    all(feature = "together", feature = "deepinfra")
))]
use langchain_core::language_models::ModelProfile;

#[cfg(any(
    feature = "fireworks",
    feature = "huggingface",
    feature = "perplexity",
    all(feature = "together", feature = "deepinfra")
))]
fn custom() -> ModelProfile {
    let mut profile = ModelProfile::new();
    profile.max_input_tokens = Some(9);
    profile.max_output_tokens = Some(77);
    profile
}

#[cfg(feature = "fireworks")]
mod fireworks {
    use langchain_community::HttpConfig;
    use langchain_community::chat_models::ChatFireworks;
    use langchain_core::language_models::ModelProfile;
    use langchain_core::{ChatModel, ChatRequest, Message};
    use serde_json::{Value, json};

    use super::common::{KEY, sent, serve, text_reply};

    const MODEL: &str = "accounts/fireworks/models/deepseek-v4p1-flash";

    #[test]
    fn profiles() {
        let model = ChatFireworks::new(MODEL, &KEY.into()).unwrap();
        let profile = model.profile().unwrap();
        assert_eq!(profile.max_input_tokens, Some(1_048_576));
        assert_eq!(profile.max_output_tokens, Some(384_000));
        assert_eq!(profile.reasoning_output, Some(true));
        let unknown = ChatFireworks::new("accounts/fireworks/models/m", &KEY.into()).unwrap();
        assert!(unknown.profile().is_none());
        assert_eq!(unknown.with_profile(super::custom()).profile(), Some(super::custom()));
    }

    async fn max_tokens(model: &str, profile: Option<ModelProfile>, cap: Option<u32>) -> Value {
        let server = serve("/chat/completions", Some(KEY), text_reply("hi")).await;
        let mut chat =
            ChatFireworks::with_config(model, &KEY.into(), HttpConfig::new(server.uri())).unwrap();
        if let Some(profile) = profile {
            chat = chat.with_profile(profile);
        }
        let request =
            ChatRequest { max_tokens: cap, ..ChatRequest::from(vec![Message::human("hi")]) };
        chat.generate(&request).await.unwrap();
        sent(&server, 0).await.get("max_tokens").cloned().unwrap_or(Value::Null)
    }

    #[tokio::test]
    async fn max_tokens_defaults_to_the_profile() {
        assert_eq!(max_tokens(MODEL, None, None).await, json!(384_000));
        assert_eq!(max_tokens(MODEL, Some(super::custom()), None).await, json!(77));
        assert_eq!(max_tokens(MODEL, None, Some(5)).await, json!(5));
        assert_eq!(max_tokens("accounts/fireworks/models/m", None, None).await, Value::Null);
    }
}

#[cfg(feature = "huggingface")]
#[test]
fn huggingface() {
    use langchain_community::chat_models::ChatHuggingFace;
    use langchain_core::ChatModel;

    let model = ChatHuggingFace::new("Amazon-FMR/Ergo", &"hf_x".into()).unwrap();
    let profile = model.profile().unwrap();
    assert_eq!(profile.max_input_tokens, Some(1_048_576));
    assert_eq!(profile.max_output_tokens, Some(131_072));
    let unknown = ChatHuggingFace::new("Amazon-FMR/Ergo:novita", &"hf_x".into()).unwrap();
    assert!(unknown.profile().is_none());
    assert_eq!(unknown.with_profile(custom()).profile(), Some(custom()));
}

#[cfg(feature = "perplexity")]
#[test]
fn perplexity() {
    use langchain_community::chat_models::ChatPerplexity;
    use langchain_core::ChatModel;

    let profile = ChatPerplexity::new("sonar", &"pplx".into()).unwrap().profile().unwrap();
    assert_eq!(profile.max_input_tokens, Some(128_000));
    assert_eq!(profile.max_output_tokens, Some(4096));
    assert_eq!(profile.tool_calling, Some(false));
    let unknown = ChatPerplexity::new("sonar-unknown", &"pplx".into()).unwrap();
    assert!(unknown.profile().is_none());
    assert_eq!(unknown.with_profile(custom()).profile(), Some(custom()));
}

/// Integrations whose LangChain class is built on `ChatOpenAI` look up
/// OpenAI's data; the others have none.
#[cfg(all(feature = "together", feature = "deepinfra"))]
#[test]
fn openai_based_classes_inherit_openai_data() {
    use langchain_community::chat_models::{ChatDeepInfra, ChatTogetherAi};
    use langchain_core::ChatModel;

    let together = ChatTogetherAi::new("gpt-4.1", &"k".into()).unwrap();
    assert_eq!(together.profile().unwrap().max_input_tokens, Some(1_047_576));
    let deepinfra = ChatDeepInfra::new("gpt-4.1", &"k".into()).unwrap();
    assert!(deepinfra.profile().is_none());
    assert_eq!(deepinfra.with_profile(custom()).profile(), Some(custom()));
}
