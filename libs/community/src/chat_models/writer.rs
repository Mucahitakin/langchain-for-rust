//! Writer Palmyra chat models.
//!
//! Writer serves a Chat Completions dialect at `https://api.writer.com/v1/chat`
//! (not `/chat/completions`), with the key from `WRITER_API_KEY`. Differences
//! from OpenAI:
//!
//! - The output cap is `max_tokens`.
//! - Function tools and `tool_choice` work as at OpenAI. Writer's built-in
//!   tools (`graph` for Knowledge Graph questions, `llm` for delegating to
//!   another Palmyra model) go in the provider options under
//!   `"writer"`, as `{"server_tools": [{"type": "graph", "function": {...}}]}`
//!   (see [`langchain_openai::SERVER_TOOLS`]); only one built-in tool may be
//!   sent per request. Their results (`graph_data`, `llm_data`) are not read.
//! - `json_schema` response formats work on Palmyra X4 and later only, so
//!   [`ChatModel::supports_native_structured_output`] is `false`.
//! - Images (Palmyra X5 and later) are sent as `image_url` parts.
//!
//! [`ChatModel::supports_native_structured_output`]: langchain_core::ChatModel::supports_native_structured_output

use langchain_core::{ChatRequest, Result, SecretString};
use langchain_openai::llm_string::Binding;
use langchain_openai::{ChatOpenAi, Compatibility, HttpConfig};
use serde_json::{Map, Value};

use crate::compat::{delegate_chat_model, no_profile, openai_chat_model};

/// Name of the provider, in errors and in the blocks of its replies.
pub const PROVIDER: &str = "writer";
const API_KEY_VARIABLE: &str = "WRITER_API_KEY";
const BASE_URL: &str = "https://api.writer.com/v1";
const PATH: &str = "/chat";

const COMPAT: Compatibility = Compatibility {
    provider: PROVIDER,
    // `_convert_message_to_dict` writes `str(tool["args"])`.
    tool_call_arguments: langchain_openai::ToolCallArguments::PythonStr,
    legacy_max_tokens: true,
    native_structured_output: false,
    message_names: false,
    // Its LangChain integration sends no tool extras.
    tool_extras: &[],
    // Images only, as before; its LangChain integration sends them as
    // `image_url` parts.
    media_types: langchain_openai::IMAGE_MEDIA_TYPES,
    // `ChatWriter` is a `BaseChatModel` with its own
    // `with_structured_output`: the schema's tool named in `tool_choice`,
    // or (for `json_schema` and `json_mode`) a strict `response_format`;
    // `strict` is an unsupported argument, and there are no refusal checks.
    structured_output: langchain_core::language_models::StructuredOutputStyle {
        parallel_tool_calls: None,
        json_mode: Some(langchain_core::language_models::StructuredOutputMethod::JsonSchema),
        strict_tools: false,
        strict_schema: false,
        forced_strict: Some(true),
        strict_rejected_with_json_mode: false,
        openai_refusals: false,
        strict_unsupported: true,
        ..langchain_core::language_models::StructuredOutputStyle::BASE_OPENAI
    },
    // Its LangChain integration sends no refusal content parts.
    refusal_parts: false,
    ..Compatibility::openai()
};

openai_chat_model! {
    /// A Writer chat model, for example `palmyra-x5`.
    ChatWriter
}

delegate_chat_model!(ChatWriter);

/// `ChatWriter`'s fields that can be set here; others are `model_kwargs`.
const FIELDS: &[&str] = &[
    "model_name",
    "temperature",
    "n",
    "max_tokens",
    "stop",
    "logprobs",
    "max_retries",
    "request_timeout",
    "default_headers",
];

impl ChatWriter {
    /// `ChatWriter`'s `llm_string`.
    fn python_string(&self, call: &ChatRequest, settings: &ChatRequest) -> Option<String> {
        let arguments =
            self.0.constructor_arguments(settings)?.or("temperature", 0.7).declare(FIELDS);
        let mut params: Map<String, Value> = ["model_name", "temperature"]
            .into_iter()
            .map(|name| (name.to_owned(), arguments.value(name)))
            .collect();
        params.extend(arguments.model_kwargs());
        Binding::KEYWORDS.params(params, "writer-chat", call, PROVIDER)
    }

    /// Creates a model with default settings.
    pub fn new(model: impl Into<String>, api_key: &SecretString) -> Result<Self> {
        Self::with_config(model, api_key, HttpConfig::new(BASE_URL))
    }

    /// Creates a model with the key from `WRITER_API_KEY`.
    pub fn from_env(model: impl Into<String>) -> Result<Self> {
        Self::new(model, &SecretString::from_env(API_KEY_VARIABLE)?)
    }

    /// Creates a model with a custom endpoint or limits. `config.base_url`
    /// is the API root (`https://api.writer.com/v1`); `/chat` is added to it.
    pub fn with_config(
        model: impl Into<String>,
        api_key: &SecretString,
        config: HttpConfig,
    ) -> Result<Self> {
        ChatOpenAi::compatible(model, api_key, config, COMPAT)?
            .with_path(PATH)
            .map(|model| Self(model.with_profile_lookup(no_profile)))
    }
}
