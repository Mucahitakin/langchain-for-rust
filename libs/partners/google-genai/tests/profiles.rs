//! Model profiles: LangChain's data by normalized model name, and overrides.

#![allow(clippy::unwrap_used)]

use langchain_core::ChatModel;
use langchain_core::language_models::ModelProfile;
use langchain_google_genai::ChatGoogleGenerativeAi;

fn model(name: &str) -> ChatGoogleGenerativeAi {
    ChatGoogleGenerativeAi::new(name, &"profile-test-key".into()).unwrap()
}

#[test]
fn known_model_has_python_data() {
    let profile = model("gemini-2.5-flash").profile().unwrap();
    assert_eq!(profile.max_input_tokens, Some(1_048_576));
    assert_eq!(profile.max_output_tokens, Some(65_536));
    assert_eq!(profile.structured_output, Some(true));
    assert_eq!(profile.reasoning_output, Some(true));
}

#[test]
fn names_are_normalized_like_python() {
    let expected = model("gemini-2.5-flash").profile();
    assert_eq!(model("models/gemini-2.5-flash-001").profile(), expected);
    assert_eq!(model("Gemini-2.5-Flash").profile(), expected);
    assert_eq!(model("eu.gemini-2.5-flash").profile(), expected);
    assert!(model("gemini-unknown").profile().is_none());
}

#[test]
fn mid_conversation_claims_need_the_interactions_api() {
    let profile = model("gemini-4-carbon").profile().unwrap();
    assert_eq!(profile.max_input_tokens, Some(1_048_576));
    assert_eq!(profile.mid_conversation_system_messages, None);
    assert_eq!(profile.mid_conversation_tools, None);
}

#[test]
fn with_profile_replaces_the_data() {
    let mut custom = ModelProfile::new();
    custom.mid_conversation_tools = Some(true);
    let model = model("gemini-2.5-flash").with_profile(custom.clone());
    assert_eq!(model.profile(), Some(custom));
}
