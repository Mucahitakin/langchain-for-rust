//! Anthropic Claude chat models.
//!
//! # Provider options
//!
//! [`ChatRequest::provider_options`](langchain_core::ChatRequest::provider_options)
//! under the key `"anthropic"` may hold an object with these fields:
//!
//! - [`CACHE_CONTROL`] (`"cache_control"`): an object such as
//!   `{"type": "ephemeral", "ttl": "1h"}`. It is sent as the request's automatic
//!   cache breakpoint (replacing the one of
//!   [`ChatAnthropic::with_prompt_caching`]) and also set on the system prompt
//!   and on the last tool definition that is not deferred.
//! - [`DEFER_LOADING`] (`"defer_loading"`): names of tools sent with
//!   `defer_loading: true`, so the model only sees them after finding them with
//!   a tool search server tool. Every name must be a tool of the request.
//! - [`SERVER_TOOLS`] (`"server_tools"`): server tool objects, such as
//!   `{"type": "tool_search_tool_bm25_20251119", "name": "tool_search_tool_bm25"}`,
//!   sent after the client tools exactly as given.
//!
//! A field of the wrong type fails the request before it is sent.

mod chat_models;

pub use chat_models::{ChatAnthropic, Effort};
pub use langchain_http::HttpConfig;

/// Provider name, also the key of this crate's entry in the provider options.
pub const PROVIDER: &str = "anthropic";
/// Provider option with the cache breakpoint settings.
pub const CACHE_CONTROL: &str = "cache_control";
/// Provider option with the names of tools to defer.
pub const DEFER_LOADING: &str = "defer_loading";
/// Provider option with server tools to add.
pub const SERVER_TOOLS: &str = "server_tools";
/// Stop reason of a turn the server paused, for example during a long server
/// tool call. Send the reply back unchanged to let the model go on.
pub const PAUSE_TURN: &str = "pause_turn";

const API_KEY_VARIABLE: &str = "ANTHROPIC_API_KEY";
const BASE_URL: &str = "https://api.anthropic.com";
