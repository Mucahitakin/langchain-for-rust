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
//!
//! # Tool extras
//!
//! As LangChain's `convert_to_anthropic_tool` does with `BaseTool.extras`, the
//! keys `allowed_callers`, `cache_control`, `defer_loading`,
//! `eager_input_streaming`, and `input_examples` of a tool's
//! [`ChatRequest::tool_extras`](langchain_core::ChatRequest::tool_extras) are
//! sent at the top level of its definition, winning over the provider options
//! above, and `provider_tool_definition` replaces the definition altogether
//! (for example with a server tool).
//!
//! # Multimodal content
//!
//! Data blocks of user and assistant messages, and of
//! [`ToolMessage`](langchain_core::ToolMessage)s with content blocks (which
//! become a `tool_result` whose content is a list of blocks), are sent as
//! LangChain's `ChatAnthropic` sends them:
//!
//! - an image as an `image` block whose source is `{"type": "url"}`,
//!   `{"type": "base64"}` (also from a `data:` URL) or
//!   `{"type": "file", "file_id": …}`;
//! - a file as a `document` with a `url`, `base64` (`application/pdf` when no
//!   MIME type is given) or `file` source;
//! - a plain-text block as a `document` with a `text` source;
//! - `cache_control`, `citations`, `title` and `context` from the block's
//!   extras (and the title and context of a plain-text block) are copied to
//!   the Anthropic block.
//!
//! Audio, video, an image without a source and an image `data:` URL that is
//! not base64 fail the request with
//! [`Error::InvalidInput`](langchain_core::Error::InvalidInput), as in
//! LangChain. Files given by id need the Files API beta; see
//! [`ChatAnthropic::with_beta`].

mod chat_models;
mod profiles;

pub use chat_models::{ChatAnthropic, Effort, Thinking, ThinkingDisplay};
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
