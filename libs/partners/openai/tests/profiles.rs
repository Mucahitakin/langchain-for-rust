//! Model profiles: LangChain's data by exact model name, and overrides.

#![allow(clippy::unwrap_used)]

use langchain_core::ChatModel;
use langchain_core::language_models::{CacheMechanism, ModelProfile, ProfileCache};
use langchain_openai::{AzureApi, AzureChatOpenAi, AzureCredential, ChatOpenAi, openai_profile};

const KEY: &str = "sk-profile-test";

fn model(name: &str) -> ChatOpenAi {
    ChatOpenAi::new(name, &KEY.into()).unwrap()
}

#[test]
fn known_models_have_python_data() {
    let profile = model("gpt-4.1").profile().unwrap();
    assert_eq!(profile.name.as_deref(), Some("GPT-4.1"));
    assert_eq!(profile.max_input_tokens, Some(1_047_576));
    assert_eq!(profile.max_output_tokens, Some(32_768));
    assert_eq!(profile.structured_output, Some(true));
    assert_eq!(profile.tool_calling, Some(true));
    assert_eq!(profile.image_inputs, Some(true));
    assert_eq!(profile.mid_conversation_system_messages, Some(true));
    let Some(ProfileCache::Policy(cache)) = profile.cache else { panic!("no cache policy") };
    let Some(CacheMechanism::Details(implicit)) = cache.implicit else { panic!("no details") };
    assert_eq!(implicit.min_tokens, Some(1024));
    assert_eq!(implicit.ttl, Some(vec!["24h".to_owned()]));

    let embedding = model("text-embedding-ada-002").profile().unwrap();
    assert_eq!(embedding.max_input_tokens, Some(8192));
    assert_eq!(embedding.tool_calling, Some(false));
}

#[test]
fn chat_completions_turn_mid_conversation_tools_off() {
    // The data says true; only the Responses API can add tools mid-way.
    assert_eq!(openai_profile("gpt-4.1").unwrap().mid_conversation_tools, Some(true));
    assert_eq!(model("gpt-4.1").profile().unwrap().mid_conversation_tools, Some(false));
}

#[test]
fn lookup_is_exact() {
    assert!(model("not-a-model").profile().is_none());
    assert!(model("GPT-4.1").profile().is_none());
    assert!(model("gpt-4.1-2099-01-01").profile().is_none());
    assert!(model("openai/gpt-4.1").profile().is_none());
}

#[test]
fn with_profile_replaces_the_data() {
    let mut custom = ModelProfile::new();
    custom.max_input_tokens = Some(1000);
    let model = model("gpt-4.1").with_profile(custom.clone());
    assert_eq!(model.profile(), Some(custom.clone()));
    let unknown = self::model("my-finetune").with_profile(custom.clone());
    assert_eq!(unknown.profile(), Some(custom));
}

#[test]
fn azure_uses_the_deployment_name_without_mid_conversation_tools() {
    let credential = AzureCredential::ApiKey(KEY.into());
    let azure =
        AzureChatOpenAi::new("https://r.openai.azure.com", "gpt-4.1", AzureApi::V1, &credential)
            .unwrap();
    let profile = azure.profile().unwrap();
    assert_eq!(profile.max_input_tokens, Some(1_047_576));
    assert_eq!(profile.mid_conversation_tools, None);
    assert_eq!(profile.mid_conversation_system_messages, Some(true));

    let custom = ModelProfile::from_value(serde_json::json!({"max_input_tokens": 5})).unwrap();
    let mine =
        AzureChatOpenAi::new("https://r.openai.azure.com", "prod", AzureApi::V1, &credential)
            .unwrap();
    assert!(mine.profile().is_none());
    assert_eq!(mine.with_profile(custom.clone()).profile(), Some(custom));
}
