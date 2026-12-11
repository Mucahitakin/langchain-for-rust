//! MCP servers as tools for agents, Python's `langchain.mcp` (in beta there)
//! together with everything of `langchain-mcp-adapters`
//! ([`langchain_mcp_adapters`]), which this module re-exports.
//!
//! [`McpAdapter`] connects to a target (an `http(s)` URL, a local script, a
//! connection, an MCP configuration, a pre-built [`McpClient`] or a
//! [`ClientGroup`]), lists its tools and converts them with
//! [`as_langchain_tool`] into tools for `create_agent`. A server that needs
//! input in the middle of a call (an `InputRequiredResult` of protocol
//! `2026-07-28`) is answered with a LangGraph interrupt, so a human answers
//! and the run resumes; see [`elicitation`].

mod adapter;
pub mod elicitation;
mod tools;

pub use adapter::{McpAdapter, McpAdapterClient, McpAdapterTarget};
pub use langchain_mcp_adapters::*;
pub use tools::{McpAdapterTool, McpToolArtifact, as_langchain_tool};

/// What Python warns of, once, when `langchain.mcp` is imported.
pub const BETA_WARNING: &str =
    "`langchain.mcp` is in beta. It is actively being worked on, so the API may change.";

static BETA_WARNED: std::sync::Once = std::sync::Once::new();

/// Python warns with a `LangChainBetaWarning` when the namespace is first
/// imported; here the first use of its entry points ([`McpAdapter::new`],
/// [`as_langchain_tool`]) logs [`BETA_WARNING`] once, at the `warn` level
/// with the target `langchain::mcp`, where a subscriber's filter can
/// silence it as `warnings.filterwarnings` does.
pub(crate) fn warn_beta() {
    BETA_WARNED.call_once(|| tracing::warn!(target: "langchain::mcp", "{BETA_WARNING}"));
}
