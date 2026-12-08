//! Hugging Face chat models, through Inference Providers.
//!
//! The Inference Providers router serves OpenAI's Chat Completions API at
//! `https://router.huggingface.co/v1`, with a user access token from
//! `HF_TOKEN` (or `HUGGINGFACEHUB_API_TOKEN`, or `HUGGINGFACEHUB_API_KEY` as
//! in LangChain.js). The token needs the "Make calls to Inference Providers"
//! permission. Differences from OpenAI:
//!
//! - Model names are Hub repository ids, such as
//!   `meta-llama/Llama-3.1-8B-Instruct`. A suffix picks the provider that
//!   serves it (`:fireworks-ai`, `:together`) or a policy (`:fastest`,
//!   `:cheapest`); without one, the router chooses.
//! - The output cap is `max_tokens`. Usage arrives without `stream_options`
//!   from most providers, so it is not requested.
//! - Tool calling, `json_schema` response formats and images depend on the
//!   model and the provider behind it, so
//!   [`ChatModel::supports_native_structured_output`] is `false`.
//! - Reasoning that a provider returns in `reasoning_content` becomes a
//!   reasoning block (see [`reasoning_text`](crate::reasoning_text)).
//! - A dedicated Inference Endpoint that runs TGI or vLLM speaks the same
//!   API; point [`ChatHuggingFace::with_config`] at its `/v1` URL.
//!
//! [`ChatModel::supports_native_structured_output`]: langchain_core::ChatModel::supports_native_structured_output

use langchain_core::{Error, Result, SecretString};
use langchain_openai::{ChatOpenAi, Compatibility, HttpConfig};

use crate::compat::{delegate_chat_model, openai_chat_model};

/// Name of the provider, in errors and in the blocks of its replies.
pub const PROVIDER: &str = "huggingface";
const BASE_URL: &str = "https://router.huggingface.co/v1";
/// Token variables, in the order they are tried.
pub(crate) const TOKEN_VARIABLES: [&str; 3] =
    ["HF_TOKEN", "HUGGINGFACEHUB_API_TOKEN", "HUGGINGFACEHUB_API_KEY"];

const COMPAT: Compatibility = Compatibility {
    provider: PROVIDER,
    legacy_max_tokens: true,
    stream_usage_option: false,
    native_structured_output: false,
    reasoning_field: Some("reasoning_content"),
    message_names: false,
    // Its LangChain integration sends no tool extras.
    tool_extras: &[],
    // Images only, as before; its LangChain integration sends them as
    // `image_url` parts.
    media_types: langchain_openai::IMAGE_MEDIA_TYPES,
    ..Compatibility::openai()
};

/// The first token found in [`TOKEN_VARIABLES`].
pub(crate) fn token_from_env() -> Result<SecretString> {
    TOKEN_VARIABLES.iter().find_map(|name| SecretString::from_env(name).ok()).ok_or_else(|| {
        Error::Config(format!("environment variable {} is not set", TOKEN_VARIABLES.join(" or ")))
    })
}

openai_chat_model! {
    /// A chat model on Hugging Face Inference Providers, for example
    /// `meta-llama/Llama-3.1-8B-Instruct` or `openai/gpt-oss-120b:cerebras`.
    ChatHuggingFace
}

delegate_chat_model!(ChatHuggingFace);

impl ChatHuggingFace {
    /// Creates a model with default settings.
    pub fn new(model: impl Into<String>, token: &SecretString) -> Result<Self> {
        Self::with_config(model, token, HttpConfig::new(BASE_URL))
    }

    /// Creates a model with the token from `HF_TOKEN`,
    /// `HUGGINGFACEHUB_API_TOKEN` or `HUGGINGFACEHUB_API_KEY`.
    pub fn from_env(model: impl Into<String>) -> Result<Self> {
        Self::new(model, &token_from_env()?)
    }

    /// Creates a model with a custom endpoint or limits, such as a dedicated
    /// Inference Endpoint's `https://….endpoints.huggingface.cloud/v1`.
    pub fn with_config(
        model: impl Into<String>,
        token: &SecretString,
        config: HttpConfig,
    ) -> Result<Self> {
        ChatOpenAi::compatible(model, token, config, COMPAT).map(Self)
    }

    /// Sets `reasoning_effort`, such as `low` or `high`, for models that have it.
    pub fn with_reasoning_effort(self, effort: &str) -> Result<Self> {
        self.with_body_field("reasoning_effort", effort.into())
    }
}
