//! Model profiles: LangChain's data by exact model name, and overrides.

#![allow(clippy::unwrap_used)]

use langchain_core::ChatModel;
use langchain_core::language_models::ModelProfile;
use langchain_groq::ChatGroq;

fn model(name: &str) -> ChatGroq {
    ChatGroq::new(name, &"profile-test-key".into()).unwrap()
}

#[test]
fn known_model_has_python_data() {
    let profile = model("allam-2-7b").profile().unwrap();
    assert_eq!(profile.max_input_tokens, Some(4096));
    assert_eq!(profile.max_output_tokens, Some(4096));
    assert_eq!(profile.tool_calling, Some(false));
}

#[test]
fn unknown_model_has_none() {
    assert!(model("groq/allam-2-7b").profile().is_none());
}

#[test]
fn with_profile_replaces_the_data() {
    let mut custom = ModelProfile::new();
    custom.max_input_tokens = Some(42);
    assert_eq!(model("allam-2-7b").with_profile(custom.clone()).profile(), Some(custom.clone()));
    assert_eq!(model("groq/allam-2-7b").with_profile(custom.clone()).profile(), Some(custom));
}
