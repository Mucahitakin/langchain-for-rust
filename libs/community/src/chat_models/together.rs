//! Together AI chat models.
//!
//! Together serves OpenAI's Chat Completions API at
//! `https://api.together.xyz/v1`, with the key from `TOGETHER_API_KEY`.
//! Differences from OpenAI:
//!
//! - The output cap is `max_tokens`.
//! - Reasoning models such as GPT-OSS return their reasoning in `reasoning`;
//!   it becomes a reasoning block (see [`reasoning_text`](crate::reasoning_text))
//!   and is not sent back. Some models use `reasoning_content` instead, which
//!   is not read, and DeepSeek-R1 puts it in `<think>` tags in the text.
//! - `json_schema` response formats are accepted, but Together does not
//!   promise to enforce them, so
//!   [`ChatModel::supports_native_structured_output`] is `false`.
//! - Usage arrives in the last stream chunk without `stream_options`.
//! - Images are accepted by vision models only.
//!
//! [`ChatModel::supports_native_structured_output`]: langchain_core::ChatModel::supports_native_structured_output

use langchain_core::{Result, SecretString};
use langchain_openai::{ChatOpenAi, Compatibility, HttpConfig};
use serde_json::json;

use crate::compat::{base_chat_openai_string, delegate_chat_model, openai_chat_model};

pub(crate) const API_KEY_VARIABLE: &str = "TOGETHER_API_KEY";
pub(crate) const BASE_URL: &str = "https://api.together.xyz/v1";

pub(crate) const COMPAT: Compatibility = Compatibility {
    provider: "together",
    // A `BaseChatOpenAI`: its `stream_chunk_timeout`.
    stream_chunk_timeout: true,
    legacy_max_tokens: true,
    stream_usage_option: false,
    native_structured_output: false,
    reasoning_field: Some("reasoning"),
    // Images only, as before; its LangChain integration sends them as
    // `image_url` parts.
    media_types: langchain_openai::IMAGE_MEDIA_TYPES,
    // Integrations built on `BaseChatOpenAI` do structured output its way.
    structured_output: langchain_core::language_models::StructuredOutputStyle::BASE_OPENAI,
    ..Compatibility::openai()
};

openai_chat_model! {
    /// A Together AI chat model, for example
    /// `meta-llama/Llama-3.3-70B-Instruct-Turbo`.
    ChatTogetherAi
}

delegate_chat_model!(ChatTogetherAi);

impl ChatTogetherAi {
    /// `ChatTogether`'s `llm_string`.
    fn python_string(
        &self,
        call: &langchain_core::ChatRequest,
        settings: &langchain_core::ChatRequest,
    ) -> Option<String> {
        base_chat_openai_string(&self.0, "together-chat", call, settings)
    }

    /// Creates a model with default settings.
    pub fn new(model: impl Into<String>, api_key: &SecretString) -> Result<Self> {
        Self::with_config(model, api_key, langchain_openai::sdk_http_config(BASE_URL))
    }

    /// Creates a model with the key from `TOGETHER_API_KEY`.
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

    /// Turns reasoning on or off (`reasoning: {"enabled": ...}`) on models
    /// that have both modes.
    pub fn with_reasoning(self, enabled: bool) -> Result<Self> {
        self.with_body_field("reasoning", json!({"enabled": enabled}))
    }

    /// Sets `reasoning_effort`, such as `low` or `high`, for models that have it.
    pub fn with_reasoning_effort(self, effort: &str) -> Result<Self> {
        self.with_body_field("reasoning_effort", effort.into())
    }
}
