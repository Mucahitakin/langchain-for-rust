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
//! - [`CONTEXT_MANAGEMENT`], [`MCP_SERVERS`], [`CONTAINER`],
//!   [`USER_PROFILE_ID`] and [`OUTPUT_CONFIG`]: LangChain's call-time
//!   `context_management`, `mcp_servers`, `container`, `user_profile_id` and
//!   `output_config`, which win over the model's (see
//!   [`ChatAnthropic::with_mcp_servers`] and the like).
//!
//! Beta features a request needs are added to the `anthropic-beta` header as
//! LangChain adds them: those of server tool types (such as
//! `web_fetch_20250910`), `input_examples`, `mcp_servers`,
//! `output_config.task_budget` and `user_profile_id`.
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
mod vertex;

pub use chat_models::{ChatAnthropic, Effort, Thinking, ThinkingDisplay, VERTEX_ANTHROPIC_VERSION};
pub use langchain_http::HttpConfig;
pub use langchain_http::TokenSource;
pub use vertex::{
    ChatAnthropicVertex, DEFAULT_VERTEX_LOCATION, VertexRetry, endpoint as vertex_endpoint,
};

/// Provider name, also the key of this crate's entry in the provider options.
pub const PROVIDER: &str = "anthropic";
/// Provider option with the cache breakpoint settings.
pub const CACHE_CONTROL: &str = "cache_control";
/// Provider option with the names of tools to defer.
pub const DEFER_LOADING: &str = "defer_loading";
/// Provider option with server tools to add.
pub const SERVER_TOOLS: &str = "server_tools";
/// Provider option with the context management settings for one call,
/// LangChain's `context_management`.
pub const CONTEXT_MANAGEMENT: &str = "context_management";
/// Provider option with the MCP servers for one call, LangChain's `mcp_servers`.
pub const MCP_SERVERS: &str = "mcp_servers";
/// Provider option with the code execution container (an id or an object) for
/// one call, LangChain's `container`.
pub const CONTAINER: &str = "container";
/// Provider option with the user profile id for one call, LangChain's
/// `user_profile_id`.
pub const USER_PROFILE_ID: &str = "user_profile_id";
/// Provider option with `output_config` fields for one call, such as
/// `task_budget`; LangChain's call-time `output_config`.
pub const OUTPUT_CONFIG: &str = "output_config";
/// Stop reason of a turn the server paused, for example during a long server
/// tool call. Send the reply back unchanged to let the model go on.
pub const PAUSE_TURN: &str = "pause_turn";

const API_KEY_VARIABLE: &str = "ANTHROPIC_API_KEY";
const BASE_URL: &str = "https://api.anthropic.com";
