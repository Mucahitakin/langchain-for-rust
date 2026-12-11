//! Building and inspecting chat models, Python's `deepagents/_models.py`.

use std::sync::Arc;

use langchain::chat_models::InitChatModel;
use langchain::{ChatModel, Result};
use serde_json::Value;

use super::provider::apply_provider_profile;

/// Providers named differently by LangChain specs and LangSmith, Python's
/// `_PROVIDER_ALIASES`.
const PROVIDER_ALIASES: [(&str, &str); 2] = [("azure_openai", "azure"), ("mistralai", "mistral")];

/// Python's `_BEDROCK_PROVIDERS`.
const BEDROCK_PROVIDERS: [&str; 5] =
    ["amazon_bedrock", "anthropic_bedrock", "aws", "bedrock", "bedrock_converse"];

/// Python's `_BEDROCK_REGIONAL_PREFIXES`.
const BEDROCK_REGIONAL_PREFIXES: [&str; 9] =
    ["apac.", "amer.", "au.", "eu.", "global.", "jp.", "sa.", "us.", "us-gov."];

/// Builds the model a `provider:model` string names, Python's
/// `resolve_model`: [`init_chat_model`](langchain::chat_models::init_chat_model)
/// with the arguments of the matching [`ProviderProfile`](super::ProviderProfile)
/// (see [`apply_provider_profile`]), after running its `pre_init`.
///
/// The built-in `openai` profile asks for the Responses API
/// (`use_responses_api=True`), which this crate's OpenAI model does not have
/// yet; that argument is left out, so OpenAI models use Chat Completions.
pub fn resolve_model(spec: &str) -> Result<Arc<dyn ChatModel>> {
    let kwargs = apply_provider_profile(spec, None, true)?;
    let mut builder = InitChatModel::new(spec);
    for (name, value) in kwargs {
        if name == "use_responses_api" && value == Value::Bool(true) {
            continue;
        }
        builder = builder.kwarg(name, value);
    }
    builder.build()
}

/// The model's identifier, Python's `get_model_identifier`; `None` when it
/// is empty.
pub fn get_model_identifier(model: &dyn ChatModel) -> Option<String> {
    Some(model.model_name()).filter(|name| !name.is_empty()).map(str::to_owned)
}

/// The model's provider, Python's `get_model_provider` (its `ls_provider`);
/// `None` when it is empty.
pub fn get_model_provider(model: &dyn ChatModel) -> Option<String> {
    Some(model.provider()).filter(|provider| !provider.is_empty()).map(str::to_owned)
}

/// Whether a model spec targets AWS Bedrock, Python's `is_bedrock_model`
/// of a string: a Bedrock Nova identifier, or a Bedrock provider prefix.
pub fn is_bedrock_spec(spec: &str) -> bool {
    if is_bedrock_nova_model_id(spec) {
        return true;
    }
    spec.split_once(':').is_some_and(|(provider, _)| {
        BEDROCK_PROVIDERS.contains(&normalize_provider(provider).as_str())
    })
}

/// Whether a model targets AWS Bedrock, Python's `is_bedrock_model` of a
/// model: by its provider. Python also recognizes the classes of
/// `langchain-aws`, which have no counterpart here.
pub fn is_bedrock_model(model: &dyn ChatModel) -> bool {
    get_model_provider(model)
        .is_some_and(|provider| BEDROCK_PROVIDERS.contains(&normalize_provider(&provider).as_str()))
}

/// Python's `_is_bedrock_nova_model_id`.
fn is_bedrock_nova_model_id(model: &str) -> bool {
    let identifier = BEDROCK_REGIONAL_PREFIXES
        .iter()
        .find_map(|prefix| model.strip_prefix(prefix))
        .unwrap_or(model);
    identifier.starts_with("amazon.nova-")
}

/// Whether a model already is what a spec names, Python's
/// `model_matches_spec`. A bare spec matches the identifier; a
/// `provider:model` spec matches the identifier and, when the model reports
/// one, its provider, compared after normalizing case, `-` and `_`, and
/// known aliases.
pub fn model_matches_spec(model: &dyn ChatModel, spec: &str) -> bool {
    let Some(current) = get_model_identifier(model) else {
        return false;
    };
    if spec == current {
        return true;
    }
    let Some((provider, name)) = spec.split_once(':') else {
        return false;
    };
    if name != current {
        return false;
    }
    match get_model_provider(model) {
        None => true,
        Some(current_provider) => {
            normalize_provider(provider) == normalize_provider(&current_provider)
        }
    }
}

/// Python's `_normalize_provider`.
fn normalize_provider(provider: &str) -> String {
    let normalized = provider.to_lowercase().replace('-', "_");
    PROVIDER_ALIASES
        .iter()
        .find(|(alias, _)| *alias == normalized)
        .map_or(normalized, |(_, canonical)| (*canonical).to_owned())
}
