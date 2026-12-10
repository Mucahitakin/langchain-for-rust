//! Core tools offered by an MCP server, like Python's `to_fastmcp`.

use std::collections::BTreeSet;
use std::sync::Arc;

use futures::FutureExt;
use langchain_core::tools::{Tool, ToolRuntime, visible_error};
use langchain_core::{Error, Result};
use rmcp::handler::server::router::tool::{ToolRoute, ToolRouter};
use rmcp::handler::server::tool::ToolCallContext;
use rmcp::model::{
    CallToolRequestParams, CallToolResponse, CallToolResult, ContentBlock, ErrorData,
    Implementation, ListToolsResult, PaginatedRequestParams, ServerCapabilities, ServerConfig,
};
use rmcp::service::RequestContext;
use rmcp::transport::streamable_http_server::session::local::LocalSessionManager;
use rmcp::transport::streamable_http_server::{StreamableHttpServerConfig, StreamableHttpService};
use rmcp::{RoleServer, ServerHandler, ServiceExt};
use serde_json::{Map, Value};

/// Turns a core tool into a tool of an MCP server, Python's `to_fastmcp`:
/// a route to add to any `rmcp` [`ToolRouter`], or to an [`McpToolServer`].
///
/// The MCP tool has the tool's name, description and argument schema. A
/// call runs the tool with the arguments it got (an empty object when there
/// are none) and answers with its text, or its blocks for a multimodal
/// answer (text and base64 images as MCP text and images, other blocks as
/// their JSON); as with FastMCP, the artifact is not
/// sent, and a failed call is a result marked as an error with the text
/// `Error executing tool <name>: <error>`, where errors other than
/// [`Error::Tool`] and [`Error::InvalidInput`] are not described
/// ([`visible_error`]).
///
/// Refused, as in Python where tools with injected arguments raise
/// `NotImplementedError`:
/// - tools that must be approved before each call
///   ([`Tool::requires_approval`]), since an MCP client could call them
///   without approval;
/// - a tool that answers with changes to the state of the graph that runs
///   it: it needs the run's runtime, which an MCP call does not have. Core
///   tools do not declare this, so it is detected when the tool answers, and
///   that call answers with an error.
///
/// As in Python, where `to_fastmcp` builds the FastMCP tool from the
/// name, description and argument schema alone, the tool's metadata
/// ([`Tool::metadata`]), tags and extras are not sent: the MCP tool has no
/// title, annotations or `_meta`.
pub fn to_fastmcp<S: Send + Sync + 'static>(tool: Arc<dyn Tool>) -> Result<ToolRoute<S>> {
    let definition = tool.definition().clone();
    definition.validate()?;
    if tool.requires_approval() {
        return Err(Error::InvalidInput(format!(
            "tool `{}` must be approved before each call and cannot be offered over MCP",
            definition.name
        )));
    }
    let Value::Object(schema) = definition.parameters else {
        return Err(Error::InvalidInput(format!(
            "parameters of tool `{}` must be an object schema",
            definition.name
        )));
    };
    let attr = rmcp::model::Tool::new(definition.name, definition.description, Arc::new(schema));
    Ok(ToolRoute::new_dyn(attr, move |context: ToolCallContext<'_, S>| {
        let tool = Arc::clone(&tool);
        let name = context.name().to_owned();
        let arguments = context.arguments.clone();
        async move { Ok(CallToolResponse::from(run(tool.as_ref(), &name, arguments).await)) }
            .boxed()
    }))
}

/// Runs a tool for an MCP call.
async fn run(tool: &dyn Tool, name: &str, arguments: Option<Map<String, Value>>) -> CallToolResult {
    let arguments = Value::Object(arguments.unwrap_or_default());
    let failed = |text: String| {
        CallToolResult::error(vec![ContentBlock::text(format!(
            "Error executing tool {name}: {text}"
        ))])
    };
    match tool.call_with_runtime(arguments, ToolRuntime::default()).await {
        Ok(command) if !command.update.is_empty() || !command.goto.is_empty() => failed(
            "LangChain tools that change the state of their run are not supported".to_owned(),
        ),
        Ok(command) if command.is_error => failed(command.content),
        Ok(command) if command.content_blocks.is_empty() => {
            CallToolResult::success(vec![ContentBlock::text(command.content)])
        }
        Ok(command) => {
            CallToolResult::success(command.content_blocks.iter().map(mcp_block).collect())
        }
        Err(error) => failed(visible_error(error)),
    }
}

/// A block of a multimodal answer as MCP content: text and base64 images
/// as they are, anything else as its JSON, like FastMCP's conversion of a
/// list result.
fn mcp_block(block: &langchain_core::ContentBlock) -> ContentBlock {
    match block {
        langchain_core::ContentBlock::Text { text, .. } => ContentBlock::text(text.clone()),
        langchain_core::ContentBlock::Image(langchain_core::messages::DataContent {
            base64: Some(data),
            mime_type: Some(mime_type),
            ..
        }) => ContentBlock::image(data.clone(), mime_type.clone()),
        other => ContentBlock::text(serde_json::to_string(other).unwrap_or_default()),
    }
}

/// An MCP server that offers core tools, like a FastMCP server made with
/// `FastMCP(tools=[to_fastmcp(tool), ...])` in Python.
///
/// It implements `rmcp`'s [`ServerHandler`], so it can be served over any
/// `rmcp` transport; [`serve_stdio`](Self::serve_stdio) and
/// [`streamable_http_service`](Self::streamable_http_service) cover the
/// usual two.
///
/// ```no_run
/// # async fn run(tools: Vec<std::sync::Arc<dyn langchain_core::tools::Tool>>) -> langchain_core::Result<()> {
/// use langchain_mcp_adapters::McpToolServer;
///
/// McpToolServer::new("math", tools)?.serve_stdio().await
/// # }
/// ```
#[derive(Clone)]
pub struct McpToolServer {
    inner: Arc<Inner>,
}

struct Inner {
    router: ToolRouter<McpToolServer>,
    /// Tools in the order they were given, as FastMCP lists them.
    tools: Vec<rmcp::model::Tool>,
    info: ServerConfig,
}

impl std::fmt::Debug for McpToolServer {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let names: Vec<&str> = self.inner.tools.iter().map(|t| t.name.as_ref()).collect();
        f.debug_struct("McpToolServer")
            .field("name", &self.inner.info.server_info.name)
            .field("tools", &names)
            .finish()
    }
}

impl McpToolServer {
    /// A server called `name` that offers `tools`; see [`to_fastmcp`] for
    /// how they are converted. Two tools of the same name are an error.
    pub fn new(
        name: impl Into<String>,
        tools: impl IntoIterator<Item = Arc<dyn Tool>>,
    ) -> Result<Self> {
        let mut router = ToolRouter::new();
        let mut listed = Vec::new();
        let mut seen = BTreeSet::new();
        for tool in tools {
            let route = to_fastmcp::<Self>(tool)?;
            if !seen.insert(route.attr.name.clone()) {
                return Err(Error::InvalidInput(format!(
                    "two tools are named `{}`",
                    route.attr.name
                )));
            }
            listed.push(route.attr.clone());
            router.add_route(route);
        }
        let info = ServerConfig::new(ServerCapabilities::builder().enable_tools().build())
            .with_server_info(Implementation::new(name, env!("CARGO_PKG_VERSION")));
        Ok(Self { inner: Arc::new(Inner { router, tools: listed, info }) })
    }

    /// Sets the instructions sent to clients in the handshake, FastMCP's
    /// `instructions`.
    #[must_use]
    pub fn with_instructions(self, instructions: impl Into<String>) -> Self {
        self.with_info(|info| info.with_instructions(instructions))
    }

    /// Sets the version the server reports.
    #[must_use]
    pub fn with_version(self, version: impl Into<String>) -> Self {
        self.with_info(|mut info| {
            info.server_info.version = version.into();
            info
        })
    }

    fn with_info(self, change: impl FnOnce(ServerConfig) -> ServerConfig) -> Self {
        let inner = Arc::unwrap_or_clone(self.inner);
        let info = change(inner.info);
        Self { inner: Arc::new(Inner { info, ..inner }) }
    }

    /// The MCP tools offered.
    pub fn tools(&self) -> &[rmcp::model::Tool] {
        &self.inner.tools
    }

    /// Serves one client over standard input and output until it
    /// disconnects, FastMCP's `run(transport="stdio")`.
    pub async fn serve_stdio(self) -> Result<()> {
        let running = self.serve(rmcp::transport::stdio()).await.map_err(|e| Error::Transport {
            message: format!("the MCP server could not start: {e}"),
            retryable: false,
        })?;
        running.waiting().await.map_err(|e| Error::Transport {
            message: format!("the MCP server stopped: {e}"),
            retryable: false,
        })?;
        Ok(())
    }

    /// A Streamable HTTP endpoint for this server, a `tower` service to
    /// mount in an HTTP server (for example at `/mcp` in `axum`), FastMCP's
    /// `streamable_http_app()`. It uses `rmcp`'s defaults, which accept only
    /// loopback `Host` headers; see
    /// [`streamable_http_service_with`](Self::streamable_http_service_with).
    pub fn streamable_http_service(&self) -> StreamableHttpService<Self, LocalSessionManager> {
        self.streamable_http_service_with(StreamableHttpServerConfig::default())
    }

    /// Like [`streamable_http_service`](Self::streamable_http_service), with
    /// a configuration, for example the allowed hosts of a public server.
    pub fn streamable_http_service_with(
        &self,
        config: StreamableHttpServerConfig,
    ) -> StreamableHttpService<Self, LocalSessionManager> {
        let server = self.clone();
        StreamableHttpService::new(
            move || Ok(server.clone()),
            Arc::new(LocalSessionManager::default()),
            config,
        )
    }
}

impl Clone for Inner {
    fn clone(&self) -> Self {
        Self { router: self.router.clone(), tools: self.tools.clone(), info: self.info.clone() }
    }
}

impl ServerHandler for McpToolServer {
    fn get_info(&self) -> ServerConfig {
        self.inner.info.clone()
    }

    async fn list_tools(
        &self,
        _request: Option<PaginatedRequestParams>,
        _context: RequestContext<RoleServer>,
    ) -> std::result::Result<ListToolsResult, ErrorData> {
        Ok(ListToolsResult::with_all_items(self.inner.tools.clone()))
    }

    async fn call_tool(
        &self,
        request: CallToolRequestParams,
        context: RequestContext<RoleServer>,
    ) -> std::result::Result<CallToolResponse, ErrorData> {
        if self.inner.router.get(&request.name).is_none() {
            let text = format!("Unknown tool: {}", request.name);
            return Ok(CallToolResult::error(vec![ContentBlock::text(text)]).into());
        }
        self.inner.router.call(ToolCallContext::new(self, request, context)).await
    }

    fn get_tool(&self, name: &str) -> Option<rmcp::model::Tool> {
        self.inner.router.get(name).cloned()
    }
}
