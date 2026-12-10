//! Model profiles: LangChain's data by exact model name, and overrides.

#![allow(clippy::unwrap_used)]

use langchain_core::ChatModel;
use langchain_core::language_models::ModelProfile;
use langchain_openrouter::ChatOpenRouter;

fn model(name: &str) -> ChatOpenRouter {
    ChatOpenRouter::new(name, &"profile-test-key".into()).unwrap()
}

#[test]
fn known_model_has_python_data() {
    let profile = model("aion-labs/aion-2.0").profile().unwrap();
    assert_eq!(profile.max_input_tokens, Some(131_072));
    assert_eq!(profile.max_output_tokens, Some(32_768));
    assert_eq!(profile.structured_output, Some(false));
    assert_eq!(profile.reasoning_output, Some(true));
}

#[test]
fn unknown_model_has_none() {
    assert!(model("aion-2.0").profile().is_none());
}

#[test]
fn with_profile_replaces_the_data() {
    let mut custom = ModelProfile::new();
    custom.max_input_tokens = Some(42);
    assert_eq!(
        model("aion-labs/aion-2.0").with_profile(custom.clone()).profile(),
        Some(custom.clone())
    );
    assert_eq!(model("aion-2.0").with_profile(custom.clone()).profile(), Some(custom));
}
