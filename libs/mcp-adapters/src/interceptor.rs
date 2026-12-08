//! Code that runs around every tool call, like the `tool_interceptors` of
//! Python's `langchain-mcp-adapters`.

use std::collections::BTreeMap;
use std::sync::Arc;

use async_trait::async_trait;
use langchain_core::Result;
use langchain_core::tools::{ToolCommand, ToolRuntime};
use rmcp::model::CallToolResult;
use serde_json::Value;

use crate::tool::CallTarget;

/// A tool call about to be sent to a server, Python's `MCPToolCallRequest`.
///
/// An interceptor may change `name`, `args` and `headers` before passing the
/// request on; `server_name` and `runtime` are context.
#[derive(Clone)]
pub struct McpToolCallRequest {
    /// Name of the tool on the server.
    pub name: String,
    /// Arguments of the call.
    pub args: Value,
    /// Name of the server, as given to the session.
    pub server_name: String,
    /// HTTP headers for this call, `None` at first. When an interceptor sets
    /// them, a tool that opens a session per call (those of
    /// [`MultiServerMcpClient`](crate::MultiServerMcpClient)) connects to a
    /// Streamable HTTP server with these headers on top of the connection's,
    /// replacing those of the same name; they are treated as secrets (never
    /// shown in errors or `Debug` output). As in Python, they are ignored for
    /// stdio servers and for tools loaded from an open session.
    pub headers: Option<BTreeMap<String, String>>,
    /// The run that calls the tool; empty outside a graph or agent.
    pub runtime: ToolRuntime,
}

impl std::fmt::Debug for McpToolCallRequest {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let headers: Option<Vec<&String>> = self.headers.as_ref().map(|h| h.keys().collect());
        f.debug_struct("McpToolCallRequest")
            .field("name", &self.name)
            .field("args", &self.args)
            .field("server_name", &self.server_name)
            .field("headers", &headers)
            .field("runtime", &self.runtime)
            .finish()
    }
}

/// What a tool call produced, Python's `MCPToolCallResult`.
#[derive(Debug, Clone)]
pub enum McpToolCallResult {
    /// The result the server sent, converted like any other.
    Mcp(CallToolResult),
    /// The answer of the call as it is, Python's `ToolMessage` or `Command`
    /// returned by an interceptor; it is not converted.
    Command(ToolCommand),
}

impl From<CallToolResult> for McpToolCallResult {
    fn from(result: CallToolResult) -> Self {
        Self::Mcp(result)
    }
}

impl From<ToolCommand> for McpToolCallResult {
    fn from(command: ToolCommand) -> Self {
        Self::Command(command)
    }
}

/// Runs around every call of an MCP tool, Python's `ToolCallInterceptor`.
///
/// Interceptors nest like an onion: the first one in the list is the
/// outermost. Each gets the request and the [`McpToolCallHandler`] that runs
/// the rest of the chain and finally the call; it may change the request,
/// call the handler several times (retries), not at all (a cached or refused
/// answer), or change the result.
///
/// ```
/// use async_trait::async_trait;
/// use langchain_mcp_adapters::{
///     McpToolCallHandler, McpToolCallRequest, McpToolCallResult, ToolCallInterceptor,
/// };
///
/// struct AddUser;
///
/// #[async_trait]
/// impl ToolCallInterceptor for AddUser {
///     async fn intercept(
///         &self,
///         mut request: McpToolCallRequest,
///         handler: McpToolCallHandler<'_>,
///     ) -> langchain_core::Result<McpToolCallResult> {
///         request.args["user"] = "ada".into();
///         handler.call(request).await
///     }
/// }
/// ```
#[async_trait]
pub trait ToolCallInterceptor: Send + Sync {
    /// Handles one call.
    async fn intercept(
        &self,
        request: McpToolCallRequest,
        handler: McpToolCallHandler<'_>,
    ) -> Result<McpToolCallResult>;
}

/// The rest of the interceptor chain, ending with the call to the server.
#[derive(Clone, Copy)]
pub struct McpToolCallHandler<'a> {
    target: &'a CallTarget,
    rest: &'a [Arc<dyn ToolCallInterceptor>],
}

impl std::fmt::Debug for McpToolCallHandler<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("McpToolCallHandler")
            .field("server_name", &self.target.server_name())
            .field("interceptors_left", &self.rest.len())
            .finish()
    }
}

impl<'a> McpToolCallHandler<'a> {
    pub(crate) fn new(target: &'a CallTarget, chain: &'a [Arc<dyn ToolCallInterceptor>]) -> Self {
        Self { target, rest: chain }
    }

    /// Runs the next interceptor, or calls the tool on the server when none
    /// is left.
    pub async fn call(self, request: McpToolCallRequest) -> Result<McpToolCallResult> {
        match self.rest.split_first() {
            Some((next, rest)) => {
                next.intercept(request, McpToolCallHandler { target: self.target, rest }).await
            }
            None => self.target.execute(request).await.map(Into::into),
        }
    }
}
