//! Model profiles: LangChain's data by model name, and overrides.

#![allow(clippy::unwrap_used)]

use langchain_core::ChatModel;
use langchain_core::language_models::ModelProfile;
use langchain_google_vertexai::{ChatVertexAi, GoogleCredentials};

fn model(name: &str) -> ChatVertexAi {
    let credentials = GoogleCredentials::from_access_token("profile-test-token".into());
    ChatVertexAi::new(name, "my-proj", "us-central1", &credentials).unwrap()
}

#[test]
fn known_models_have_python_data() {
    let profile = model("gemini-3-flash-preview").profile().unwrap();
    assert_eq!(profile.max_input_tokens, Some(1_048_576));
    assert_eq!(profile.max_output_tokens, Some(65_536));
    assert_eq!(profile.structured_output, Some(true));
    let claude = model("claude-fable-5@default").profile().unwrap();
    assert_eq!(claude.max_input_tokens, Some(1_000_000));
    assert_eq!(claude.max_output_tokens, Some(128_000));
}

#[test]
fn version_suffixes_are_cut_and_unknown_models_have_none() {
    let expected = model("gemini-3-flash-preview").profile();
    assert_eq!(model("models/gemini-3-flash-preview-001").profile(), expected);
    assert!(model("gemini-unknown").profile().is_none());
}

#[test]
fn with_profile_replaces_the_data() {
    let mut custom = ModelProfile::new();
    custom.max_output_tokens = Some(3);
    assert_eq!(
        model("gemini-3-flash-preview").with_profile(custom.clone()).profile(),
        Some(custom)
    );
}
