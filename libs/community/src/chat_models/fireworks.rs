//! Fireworks AI chat models.
//!
//! Fireworks serves OpenAI's Chat Completions API at
//! `https://api.fireworks.ai/inference/v1`, with the key from
//! `FIREWORKS_API_KEY`. Differences from OpenAI:
//!
//! - The output cap is `max_tokens`.
//! - Reasoning models (such as DeepSeek or Qwen3 thinking models) return
//!   their reasoning in `reasoning_content`; it becomes a reasoning block
//!   (see [`reasoning_text`](crate::reasoning_text)) and is not sent back.
//! - `json_schema` response formats are enforced during generation, so
//!   [`ChatModel::supports_native_structured_output`] is `true`. Fireworks
//!   turns reasoning off while a schema is enforced.
//! - Usage arrives in the last stream chunk without `stream_options`.
//! - Images are accepted by vision models only.
//!
//! [`ChatModel::supports_native_structured_output`]: langchain_core::ChatModel::supports_native_structured_output

use langchain_core::{Result, SecretString};
use langchain_openai::{ChatOpenAi, Compatibility, HttpConfig};

use crate::compat::{delegate_chat_model, openai_chat_model};

pub(crate) const API_KEY_VARIABLE: &str = "FIREWORKS_API_KEY";
pub(crate) const BASE_URL: &str = "https://api.fireworks.ai/inference/v1";

pub(crate) const COMPAT: Compatibility = Compatibility {
    provider: "fireworks",
    legacy_max_tokens: true,
    stream_usage_option: false,
    reasoning_field: Some("reasoning_content"),
    message_names: false,
    // Its LangChain integration sends no tool extras.
    tool_extras: &[],
    // Images only, as before; its LangChain integration sends them as
    // `image_url` parts.
    media_types: langchain_openai::IMAGE_MEDIA_TYPES,
    ..Compatibility::openai()
};

openai_chat_model! {
    /// A Fireworks chat model, for example
    /// `accounts/fireworks/models/llama-v3p1-70b-instruct`.
    ChatFireworks
}

delegate_chat_model!(ChatFireworks);

impl ChatFireworks {
    /// Creates a model with default settings.
    pub fn new(model: impl Into<String>, api_key: &SecretString) -> Result<Self> {
        Self::with_config(model, api_key, HttpConfig::new(BASE_URL))
    }

    /// Creates a model with the key from `FIREWORKS_API_KEY`.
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

    /// Sets `reasoning_effort`, such as `low` or `high`, for reasoning models.
    pub fn with_reasoning_effort(self, effort: &str) -> Result<Self> {
        self.with_body_field("reasoning_effort", effort.into())
    }
}
