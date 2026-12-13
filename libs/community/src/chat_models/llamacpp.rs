//! Chat models served by llama.cpp's `llama-server`.
//!
//! `llama-server` speaks OpenAI's Chat Completions API, by default at
//! `http://localhost:8080/v1`. It needs no key unless it was started with
//! `--api-key`; pass that key with [`ChatLlamaCpp::with_config`]. The model
//! name is sent, but a server with one loaded model answers with that model
//! whatever the name. Differences from OpenAI:
//!
//! - The output cap is `max_tokens`.
//! - Reasoning models return their reasoning in `reasoning_content` (with the
//!   default `--reasoning-format`); it becomes a reasoning block (see
//!   [`reasoning_text`](crate::reasoning_text)) and is not sent back.
//! - Tool calling needs a server started with `--jinja`.
//! - `json_schema` response formats become a grammar, so
//!   [`ChatModel::supports_native_structured_output`] is `true`.
//! - `stream_options` is not sent; usage is read from whichever chunk carries it.
//! - Images need a multimodal model loaded with `--mmproj`.
//!
//! [`ChatModel::supports_native_structured_output`]: langchain_core::ChatModel::supports_native_structured_output

use langchain_core::{Result, SecretString};
use langchain_openai::{ChatOpenAi, Compatibility, HttpConfig};

use crate::compat::{delegate_chat_model, no_profile, openai_chat_model};

/// Where `llama-server` listens by default.
pub const DEFAULT_BASE_URL: &str = "http://localhost:8080/v1";

pub(crate) const COMPAT: Compatibility = Compatibility {
    provider: "llamacpp",
    // `_lc_tool_call_to_openai_tool_call` writes `json.dumps(tool_call["args"])`.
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
    // `ChatLlamaCpp` is a `BaseChatModel` whose `with_structured_output`
    // only calls the schema's tool, named in `tool_choice`; it takes no
    // `method` or `strict`.
    structured_output: langchain_core::language_models::StructuredOutputStyle {
        tool_choice: langchain_core::language_models::StructuredToolChoice::Named,
        json_mode: None,
        json_schema: None,
        method_unsupported: true,
        strict_unsupported: true,
        ..langchain_core::language_models::StructuredOutputStyle::LANGCHAIN_CORE
    },
    // Its LangChain integration sends no refusal content parts.
    refusal_parts: false,
    ..Compatibility::openai()
};

/// The key to send: the given one, or an empty one that a server without
/// `--api-key` ignores.
pub(crate) fn key_or_empty(api_key: Option<&SecretString>) -> SecretString {
    api_key.map_or_else(|| SecretString::new(""), |key| SecretString::new(key.expose()))
}

openai_chat_model! {
    /// A chat model served by `llama-server`.
    ChatLlamaCpp
}

delegate_chat_model!(ChatLlamaCpp);

impl ChatLlamaCpp {
    /// None: LangChain's `ChatLlamaCpp` loads a model file in its own
    /// process and has no server to name.
    fn python_string(
        &self,
        _call: &langchain_core::ChatRequest,
        _settings: &langchain_core::ChatRequest,
    ) -> Option<String> {
        None
    }

    /// Creates a model for a server at [`DEFAULT_BASE_URL`] without a key.
    pub fn new(model: impl Into<String>) -> Result<Self> {
        Self::with_config(model, None, HttpConfig::new(DEFAULT_BASE_URL))
    }

    /// Creates a model for a server at another address, or one that needs a
    /// key. The base URL includes `/v1`.
    pub fn with_config(
        model: impl Into<String>,
        api_key: Option<&SecretString>,
        config: HttpConfig,
    ) -> Result<Self> {
        ChatOpenAi::compatible(model, &key_or_empty(api_key), config, COMPAT)
            .map(|model| Self(model.with_profile_lookup(no_profile)))
    }
}
