//! OpenAI chat models and embeddings.
//!
//! Servers that implement the same Chat Completions API work too; point
//! [`HttpConfig::base_url`] at them, and describe any differences with a
//! [`Compatibility`].
//!
//! Azure OpenAI is in [`AzureChatOpenAi`] and [`AzureOpenAiEmbeddings`].
//!
//! # Provider options
//!
//! [`ChatRequest::provider_options`](langchain_core::ChatRequest::provider_options)
//! under the provider's name (`"openai"`, or [`Compatibility::provider`]) may
//! hold an object with these fields:
//!
//! - [`DEFER_LOADING`] (`"defer_loading"`): names of tools sent with
//!   `defer_loading: true`, so the model only sees them after finding them with
//!   tool search. Every name must be a tool of the request.
//! - [`SERVER_TOOLS`] (`"server_tools"`): hosted tool objects, such as
//!   `{"type": "tool_search"}`, sent after the function tools exactly as given.
//!
//! A field of the wrong type fails the request before it is sent. Whether the
//! server accepts the fields depends on the model.

mod azure;
mod chat_models;
mod compat;
mod embeddings;
mod moderation;

pub use azure::{
    AZURE_PROVIDER, AzureApi, AzureChatOpenAi, AzureCredential, AzureOpenAiEmbeddings,
};
pub use chat_models::ChatOpenAi;
pub use compat::{
    Compatibility, REASONING, RESPONSE_FIELDS, reasoning_block, reasoning_text, response_fields,
};
pub use embeddings::OpenAiEmbeddings;
pub use langchain_http::HttpConfig;
pub use moderation::{ModerationClient, ModerationResult};

/// Provider option with the names of tools to defer.
pub const DEFER_LOADING: &str = "defer_loading";
/// Provider option with hosted tools to add.
pub const SERVER_TOOLS: &str = "server_tools";

use langchain_core::{Result, SecretString};
use langchain_http::HttpClient;

const API_KEY_VARIABLE: &str = "OPENAI_API_KEY";
const BASE_URL: &str = "https://api.openai.com/v1";

fn client(
    provider: &'static str,
    api_key: &SecretString,
    config: HttpConfig,
) -> Result<HttpClient> {
    HttpClient::new(provider, config)?.with_secret("authorization", "Bearer ", api_key)
}
