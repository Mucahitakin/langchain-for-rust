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
//! - **Streamable HTTP**: TLS except on loopback, no redirects, credential
//!   headers that never appear in logs or errors, and bounded responses.
//!
//! Everything from a server is bounded: the number of tools and pages, the
//! size of descriptions, schemas, messages and results, and the time of every
//! request. Binary content is described rather than passed on, and URLs sent
//! by a server are never fetched.
//!
//! [`McpTool`] implements the core [`Tool`](langchain_core::tools::Tool)
//! trait; an agent takes it with `AgentBuilder::tool`.

mod client;
mod config;
mod convert;
mod http;
mod session;
mod stdio;
mod tool;

pub use client::MultiServerMcpClient;
pub use config::{Connection, HttpConnection, McpLimits, StdioConnection};
pub use rmcp;
pub use session::{McpSession, PROTOCOL_VERSION};
pub use tool::{McpTool, PREFIX_SEPARATOR, load_mcp_tools};
