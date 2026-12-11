//! Tools of [Model Context Protocol](https://modelcontextprotocol.io) servers
//! as agent tools, like Python's `langchain-mcp-adapters`.
//!
//! The protocol is handled by the official Rust SDK, [`rmcp`]. This crate adds
//! the transports with safe defaults and the limits needed for servers that
//! cannot be trusted:
//!
//! - **stdio**: the server is started without a shell and without the
//!   environment of this process (only a short whitelist plus what the caller
//!   passes), its standard error is kept up to a limit, and it is stopped
//!   together with the programs it started when the session ends or startup
//!   times out.
//! - **Streamable HTTP** and **SSE** (the older HTTP with Server-Sent
//!   Events transport): TLS except on loopback, no redirects, credential
//!   headers that never appear in logs or errors, and bounded responses. A
//!   hook may change the HTTP client ([`HttpClientFactory`]) and supply
//!   credentials ([`McpAuth`]), like Python's `httpx_client_factory` and
//!   `auth`.
//! - **WebSocket** (feature `websocket`): `wss` except on loopback and
//!   bounded messages.
//!
//! Each connection carries [`SessionOptions`], Python's `session_kwargs`:
//! callbacks for a server's sampling (`sampling/createMessage`) and
//! `roots/list` requests, a request deadline and the client's name.
//!
//! Everything from a server is bounded: the number of tools and pages, the
//! size of descriptions, schemas, messages and results, and the time of every
//! request. As in Python, images and other binary content of tool results
//! become content blocks of the answer, and URLs sent by a server are never
//! fetched by this crate.
//!
//! As in Python, tools answer with content and an artifact: the server's
//! `structuredContent` is kept as the artifact `{"structured_content": ...}`
//! of the [`ToolMessage`](langchain_core::ToolMessage), and a result marked as
//! an error answers the call as an error. Interceptors
//! ([`ToolCallInterceptor`]) run around every call.
//!
//! [`McpTool`] implements the core [`Tool`](langchain_core::tools::Tool)
//! trait; an agent takes it with `AgentBuilder::tool`.
//!
//! As in Python, [`MultiServerMcpClient`] opens a new session for every tool
//! call and request; [`MultiServerMcpClient::session`] with
//! [`load_mcp_tools`] keeps one session for many calls. [`Callbacks`] receive
//! the log messages and progress a server sends and answer its requests for
//! user input (elicitation).
//!
//! With the `server` feature, core tools can be offered by an MCP server
//! (`to_fastmcp` and `McpToolServer`), like Python's `to_fastmcp`.

mod cache;
mod callbacks;
mod client;
mod config;
mod convert;
mod fastmcp;
mod http;
mod interceptor;
pub mod oauth;
mod resource;
#[cfg(feature = "server")]
mod server;
mod session;
mod sse;
mod stdio;
mod tool;
mod transport;
#[cfg(feature = "websocket")]
mod websocket;

pub use cache::{MAX_TTL_MS, ResponseCacheConfig};
pub use callbacks::{
    CallbackContext, Callbacks, ElicitationCallback, ListRootsCallback, LoggingMessageCallback,
    LoggingMessageNotificationParams, ProgressCallback, SamplingCallback,
};
pub use client::MultiServerMcpClient;
pub use config::{
    AuthChallenge, ConnectMode, Connection, HttpClientFactory, HttpConnection, McpAuth, McpLimits,
    SessionOptions, SseConnection, StdioConnection, WebsocketConnection,
};
pub use convert::{convert_call_tool_result, convert_content_block};
pub use fastmcp::{AUTO_PAGINATION_MAX_PAGES, ClientGroup, McpClient, ToolRoute};
pub use interceptor::{
    McpToolCallHandler, McpToolCallRequest, McpToolCallResult, ToolCallInterceptor,
};
pub use resource::{McpBlob, McpBlobData};
pub use rmcp;
#[cfg(feature = "server")]
pub use server::{McpToolServer, to_fastmcp};
pub use session::{CacheMode, McpSession, PROTOCOL_VERSION};
pub use tool::{
    McpTool, McpToolOptions, PREFIX_SEPARATOR, load_mcp_tools, load_mcp_tools_from_connection,
    load_mcp_tools_with,
};
