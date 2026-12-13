//! Baseten Model APIs chat models.
//!
//! Baseten's Model APIs serve OpenAI's Chat Completions API at
//! `https://inference.baseten.co/v1`, with the key from `BASETEN_API_KEY`.
//! For a dedicated deployment, pass its OpenAI-compatible URL to
//! [`ChatBaseten::with_config`]. Differences from OpenAI:
//!
//! - The output cap is `max_tokens`.
//! - Reasoning models return their reasoning in `reasoning_content`; it
//!   becomes a reasoning block (see [`reasoning_text`](crate::reasoning_text))
//!   and is not sent back.
//! - `json_schema` response formats are supported by the Model APIs' language
//!   models, so [`ChatModel::supports_native_structured_output`] is `true`.
//! - `stream_options` is not sent; usage is read from whichever chunk carries it.
//! - Images are accepted by vision models only.
//!
//! [`ChatModel::supports_native_structured_output`]: langchain_core::ChatModel::supports_native_structured_output

use langchain_core::{Result, SecretString};
use langchain_openai::{ChatOpenAi, Compatibility, HttpConfig};

use crate::compat::{base_chat_openai_string, delegate_chat_model, openai_chat_model};

const API_KEY_VARIABLE: &str = "BASETEN_API_KEY";
const BASE_URL: &str = "https://inference.baseten.co/v1";

const COMPAT: Compatibility = Compatibility {
    provider: "baseten",
    // A `BaseChatOpenAI`: its `stream_chunk_timeout`.
    stream_chunk_timeout: true,
    legacy_max_tokens: true,
    stream_usage_option: false,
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
    /// A Baseten chat model, for example `deepseek-ai/DeepSeek-V3.1`.
    ChatBaseten
}

delegate_chat_model!(ChatBaseten);

impl ChatBaseten {
    /// `ChatBaseten`'s `llm_string`.
    fn python_string(
        &self,
        call: &langchain_core::ChatRequest,
        settings: &langchain_core::ChatRequest,
    ) -> Option<String> {
        base_chat_openai_string(&self.0, "baseten-chat", call, settings)
    }

    /// Creates a model with default settings.
    pub fn new(model: impl Into<String>, api_key: &SecretString) -> Result<Self> {
        // `ChatBaseten` leaves `timeout=None` out of the client's arguments,
        // so the OpenAI SDK's 600 s (5 s to connect) applies.
        Self::with_config(model, api_key, super::openai_sdk_default_timeouts(BASE_URL))
    }

    /// Creates a model with the key from `BASETEN_API_KEY`.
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
