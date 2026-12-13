//! DeepInfra chat models.
//!
//! DeepInfra serves OpenAI's Chat Completions API at
//! `https://api.deepinfra.com/v1/openai`, with the token from
//! `DEEPINFRA_API_TOKEN`. Differences from OpenAI:
//!
//! - The output cap is `max_tokens`.
//! - Reasoning models return their reasoning in `reasoning_content`; it
//!   becomes a reasoning block (see [`reasoning_text`](crate::reasoning_text))
//!   and is not sent back.
//! - `json_schema` response formats constrain generation, so
//!   [`ChatModel::supports_native_structured_output`] is `true`.
//! - `stream_options` is not sent; usage is read from whichever chunk carries it.
//! - Images are accepted by vision models only.
//!
//! [`ChatModel::supports_native_structured_output`]: langchain_core::ChatModel::supports_native_structured_output

use langchain_core::{ChatRequest, Result, SecretString};
use langchain_openai::llm_string::{Binding, Choice};
use langchain_openai::{ChatOpenAi, Compatibility, HttpConfig};
use serde_json::{Map, Value};

use crate::compat::{delegate_chat_model, no_profile, openai_chat_model};

pub(crate) const API_KEY_VARIABLE: &str = "DEEPINFRA_API_TOKEN";
pub(crate) const BASE_URL: &str = "https://api.deepinfra.com/v1/openai";

pub(crate) const COMPAT: Compatibility = Compatibility {
    provider: "deepinfra",
    // `_convert_message_to_dict` writes `json.dumps(tool_call["args"])`.
    tool_call_arguments: langchain_openai::ToolCallArguments::Dumps,
    legacy_max_tokens: true,
    stream_usage_option: false,
    reasoning_field: Some("reasoning_content"),
    message_names: false,
    // Its LangChain integration sends no tool extras.
    tool_extras: &[],
    // Images only, as before; its LangChain integration sends them as
    // `image_url` parts.
    media_types: langchain_openai::IMAGE_MEDIA_TYPES,
    // `ChatDeepInfra` is a `BaseChatModel` without its own
    // `with_structured_output`.
    structured_output: langchain_core::language_models::StructuredOutputStyle::LANGCHAIN_CORE,
    // `ChatDeepInfra.bind_tools` passes `tool_choice` on as it is, so
    // `"any"` (`BaseChatModel`'s structured output) and `"required"` go out
    // raw.
    any_choice: "any",
    // Its LangChain integration sends no refusal content parts.
    refusal_parts: false,
    ..Compatibility::openai()
};

openai_chat_model! {
    /// A DeepInfra chat model, for example `meta-llama/Meta-Llama-3.1-70B-Instruct`.
    ChatDeepInfra
}

delegate_chat_model!(ChatDeepInfra);

/// `ChatDeepInfra`'s `_identifying_params`.
const FIELDS: &[&str] = &["model", "temperature", "top_p", "top_k", "n"];

impl ChatDeepInfra {
    /// `ChatDeepInfra`'s `llm_string`.
    fn python_string(&self, call: &ChatRequest, settings: &ChatRequest) -> Option<String> {
        let binding =
            Binding { choice: Choice::Unchanged, any_is_required: false, ..Binding::KEYWORDS };
        let arguments = self.0.constructor_arguments(settings)?.rename("model_name", "model");
        // The default is an `int`, which a given value never is.
        let temperature = arguments.get("temperature").is_none().then(|| Value::from(1));
        let arguments = arguments.or("n", 1).declare(FIELDS);
        let mut params: Map<String, Value> =
            FIELDS.iter().map(|name| ((*name).to_owned(), arguments.value(name))).collect();
        if let Some(temperature) = temperature {
            params.insert("temperature".into(), temperature);
        }
        binding.params(params, "deepinfra-chat", call, COMPAT.provider)
    }

    /// Creates a model with default settings.
    pub fn new(model: impl Into<String>, api_token: &SecretString) -> Result<Self> {
        Self::with_config(model, api_token, HttpConfig::new(BASE_URL))
    }

    /// Creates a model with the token from `DEEPINFRA_API_TOKEN`.
    pub fn from_env(model: impl Into<String>) -> Result<Self> {
        Self::new(model, &SecretString::from_env(API_KEY_VARIABLE)?)
    }

    /// Creates a model with a custom endpoint or limits.
    pub fn with_config(
        model: impl Into<String>,
        api_token: &SecretString,
        config: HttpConfig,
    ) -> Result<Self> {
        ChatOpenAi::compatible(model, api_token, config, COMPAT)
            .map(|model| Self(model.with_profile_lookup(no_profile)))
    }

    /// Sets `reasoning_effort`, such as `low` or `high`, for models that have it.
    pub fn with_reasoning_effort(self, effort: &str) -> Result<Self> {
        self.with_body_field("reasoning_effort", effort.into())
    }
}
