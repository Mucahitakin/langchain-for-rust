//! Novita AI chat models.
//!
//! Novita serves OpenAI's Chat Completions API at
//! `https://api.novita.ai/openai`, with the key from `NOVITA_API_KEY`.
//! Differences from OpenAI:
//!
//! - The output cap is `max_tokens`.
//! - Reasoning models return their reasoning in `reasoning_content`; it
//!   becomes a reasoning block (see [`reasoning_text`](crate::reasoning_text))
//!   and is not sent back.
//! - Tool calling and `json_schema` response formats depend on the model, so
//!   [`ChatModel::supports_native_structured_output`] is `false`.
//! - `stream_options` is not sent; usage is read from whichever chunk carries it.
//! - Images are accepted by vision models only.
//!
//! [`ChatModel::supports_native_structured_output`]: langchain_core::ChatModel::supports_native_structured_output

use langchain_core::{Result, SecretString};
use langchain_openai::{ChatOpenAi, Compatibility, HttpConfig};

use crate::compat::{delegate_chat_model, openai_chat_model};

const API_KEY_VARIABLE: &str = "NOVITA_API_KEY";
const BASE_URL: &str = "https://api.novita.ai/openai";

const COMPAT: Compatibility = Compatibility {
    provider: "novita",
    // No Python integration exists; LangChain.js `ChatNovitaAI` writes
    // `JSON.stringify(args)`.
    tool_call_arguments: langchain_openai::ToolCallArguments::Compact,
    legacy_max_tokens: true,
    stream_usage_option: false,
    native_structured_output: false,
    reasoning_field: Some("reasoning_content"),
    // Its LangChain integration sends no tool extras.
    tool_extras: &[],
    // Images only, as before; its LangChain integration sends them as
    // `image_url` parts.
    media_types: langchain_openai::IMAGE_MEDIA_TYPES,
    // Integrations built on `BaseChatOpenAI` do structured output its way.
    structured_output: langchain_core::language_models::StructuredOutputStyle::BASE_OPENAI,
    ..Compatibility::openai()
};

openai_chat_model! {
    /// A Novita AI chat model, for example `meta-llama/llama-3.1-8b-instruct`.
    ChatNovitaAi
}

delegate_chat_model!(ChatNovitaAi);

impl ChatNovitaAi {
    /// None: LangChain Python has no Novita class.
    fn python_string(
        &self,
        _call: &langchain_core::ChatRequest,
        _settings: &langchain_core::ChatRequest,
    ) -> Option<String> {
        None
    }

    /// Creates a model with default settings.
    pub fn new(model: impl Into<String>, api_key: &SecretString) -> Result<Self> {
        Self::with_config(model, api_key, HttpConfig::new(BASE_URL))
    }

    /// Creates a model with the key from `NOVITA_API_KEY`.
    pub fn from_env(model: impl Into<String>) -> Result<Self> {
        Self::new(model, &SecretString::from_env(API_KEY_VARIABLE)?)
    }

    /// Creates a model with a custom endpoint or limits.
    pub fn with_config(
        model: impl Into<String>,
        api_key: &SecretString,
        config: HttpConfig,
    ) -> Result<Self> {
        ChatOpenAi::compatible(model, api_key, config, COMPAT).map(Self)
    }
}
