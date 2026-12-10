//! Model profiles: LangChain's data by exact model name, and overrides.

#![allow(clippy::unwrap_used)]

use langchain_core::ChatModel;
use langchain_core::language_models::ModelProfile;
use langchain_deepseek::ChatDeepSeek;

fn model(name: &str) -> ChatDeepSeek {
    ChatDeepSeek::new(name, &"profile-test-key".into()).unwrap()
}

#[test]
fn known_model_has_python_data() {
    let profile = model("deepseek-v4-pro").profile().unwrap();
    assert_eq!(profile.max_input_tokens, Some(1_048_576));
    assert_eq!(profile.max_output_tokens, Some(393_216));
    assert_eq!(profile.image_inputs, Some(false));
    assert_eq!(profile.reasoning_output, Some(true));
}

#[test]
fn unknown_model_has_none() {
    assert!(model("deepseek-chat-unknown").profile().is_none());
}

#[test]
fn with_profile_replaces_the_data() {
    let mut custom = ModelProfile::new();
    custom.max_input_tokens = Some(42);
    assert_eq!(
        model("deepseek-v4-pro").with_profile(custom.clone()).profile(),
        Some(custom.clone())
    );
    assert_eq!(model("deepseek-chat-unknown").with_profile(custom.clone()).profile(), Some(custom));
}
