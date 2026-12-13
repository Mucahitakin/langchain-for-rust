//! Moonshot AI (Kimi) chat models.
//!
//! Moonshot serves OpenAI's Chat Completions API in two regions with separate
//! accounts: `https://api.moonshot.ai/v1` (international, the default) and
//! `https://api.moonshot.cn/v1` (China); see [`MoonshotRegion`]. The key
//! comes from `MOONSHOT_API_KEY`. Differences from OpenAI:
//!
//! - Thinking models (such as `kimi-k2-thinking`) return their reasoning in
//!   `reasoning_content`. It becomes a reasoning block (see
//!   [`reasoning_text`](crate::reasoning_text)) and is sent back in later
//!   assistant messages, as Moonshot asks for during tool calling.
//! - `json_schema` response formats are accepted, but enforcement is not
//!   documented, so [`ChatModel::supports_native_structured_output`] is
//!   `false`.
//! - Images must be inline (base64); image URLs are not fetched, so
//!   `supports_media("image/*")` is `false`. Only vision models take images.
//!
//! [`ChatModel::supports_native_structured_output`]: langchain_core::ChatModel::supports_native_structured_output

use langchain_core::{Result, SecretString};
use langchain_openai::{ChatOpenAi, Compatibility, HttpConfig};
use serde_json::json;

use crate::compat::{delegate_chat_model, openai_chat_model};

const API_KEY_VARIABLE: &str = "MOONSHOT_API_KEY";

const COMPAT: Compatibility = Compatibility {
    provider: "moonshot",
    // `langchain_community`'s `convert_message_to_dict` sends
    // `additional_kwargs["tool_calls"]` as the server sent them.
    raw_tool_calls: true,
    native_structured_output: false,
    reasoning_field: Some("reasoning_content"),
    echo_reasoning: true,
    // Images only, as before; its LangChain integration sends them as
    // `image_url` parts.
    media_types: langchain_openai::IMAGE_MEDIA_TYPES,
    // Integrations built on `BaseChatOpenAI` do structured output its way.
    structured_output: langchain_core::language_models::StructuredOutputStyle::BASE_OPENAI,
    ..Compatibility::openai()
};

/// Where a Moonshot account lives. Keys of one region do not work in the other.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum MoonshotRegion {
    /// `https://api.moonshot.ai/v1`.
    #[default]
    International,
    /// `https://api.moonshot.cn/v1`.
    China,
}

impl MoonshotRegion {
    /// Base URL of the region's API.
    pub fn base_url(self) -> &'static str {
        match self {
            Self::International => "https://api.moonshot.ai/v1",
            Self::China => "https://api.moonshot.cn/v1",
        }
    }
}

openai_chat_model! {
    /// A Moonshot chat model, for example `kimi-k2-0905-preview` or
    /// `moonshot-v1-8k`.
    ChatMoonshot
}

delegate_chat_model!(ChatMoonshot, media = inline_images);

/// Common image types, inline only.
fn inline_images(media_type: &str) -> bool {
    matches!(media_type, "image/png" | "image/jpeg" | "image/gif" | "image/webp")
}

impl ChatMoonshot {
    /// None: which names `MoonshotChat` serializes its key and address under
    /// depends on how they were given.
    fn python_string(
        &self,
        _call: &langchain_core::ChatRequest,
        _settings: &langchain_core::ChatRequest,
    ) -> Option<String> {
        None
    }

    /// Creates a model for the international API.
    pub fn new(model: impl Into<String>, api_key: &SecretString) -> Result<Self> {
        Self::in_region(model, api_key, MoonshotRegion::International)
    }

    /// Creates a model for the API of `region`.
    pub fn in_region(
        model: impl Into<String>,
        api_key: &SecretString,
        region: MoonshotRegion,
    ) -> Result<Self> {
        Self::with_config(model, api_key, HttpConfig::new(region.base_url()))
    }

    /// Creates a model for the international API with the key from
    /// `MOONSHOT_API_KEY`.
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

    /// Turns thinking on or off (`thinking: {"type": "enabled"}`), for
    /// models that have both modes.
    pub fn with_thinking(self, enabled: bool) -> Result<Self> {
        let kind = if enabled { "enabled" } else { "disabled" };
        self.with_body_field("thinking", json!({"type": kind}))
    }
}
