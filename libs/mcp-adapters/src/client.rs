//! Several servers at once.

use std::collections::BTreeMap;
use std::sync::Arc;

use futures::future::{join_all, try_join_all};
use langchain_core::tools::Tool;
use langchain_core::{Error, Message, Result};
use rmcp::model::ServerPeerInfo;

use crate::tool::{McpTool, McpToolOptions};
use crate::{Callbacks, Connection, McpBlob, McpLimits, McpSession, ToolCallInterceptor};

/// Longest server name; with the separator it must leave room in a 64-character tool name.
const MAX_SERVER_NAME: usize = 32;

/// A client for several MCP servers, like `MultiServerMCPClient` in Python.
///
/// As in Python, the client keeps no connection open: listing tools, every
/// call of a tool from [`tools`](Self::tools), and every prompt, resource or
/// server-info request opens a new session and closes it when done (a stdio
/// server is started and stopped each time). To reuse one session, open it
/// with [`session`](Self::session) and load its tools with
/// [`load_mcp_tools`](crate::load_mcp_tools).
///
/// ```no_run
/// # async fn run() -> langchain_core::Result<()> {
/// use langchain_mcp_adapters::{HttpConnection, MultiServerMcpClient, StdioConnection};
///
/// let client = MultiServerMcpClient::new([
///     ("math", StdioConnection::new("python", ["math_server.py"]).into()),
///     ("weather", HttpConnection::new("https://example.com/mcp").into()),
/// ])?
/// .with_tool_name_prefix(true); // `math_add`, `weather_get_forecast`
/// let tools = client.tools().await?;
/// # Ok(()) }
/// ```
pub struct MultiServerMcpClient {
    servers: BTreeMap<String, Connection>,
    limits: McpLimits,
    prefix: bool,
    interceptors: Vec<Arc<dyn ToolCallInterceptor>>,
    handle_tool_errors: bool,
    callbacks: Callbacks,
}

impl std::fmt::Debug for MultiServerMcpClient {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("MultiServerMcpClient")
            .field("servers", &self.servers)
            .field("limits", &self.limits)
            .field("prefix", &self.prefix)
            .field("interceptors", &self.interceptors.len())
            .field("handle_tool_errors", &self.handle_tool_errors)
            .field("callbacks", &self.callbacks)
            .finish()
    }
}

impl MultiServerMcpClient {
    /// Creates a client for the named servers. Names have 1 to 32 ASCII
    /// letters, digits, `_` or `-`. Nothing is contacted yet.
    pub fn new(
        connections: impl IntoIterator<Item = (impl Into<String>, Connection)>,
    ) -> Result<Self> {
        let mut servers = BTreeMap::new();
        for (name, connection) in connections {
            let name = name.into();
            let valid = (1..=MAX_SERVER_NAME).contains(&name.len())
                && name.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-');
            if !valid {
                return Err(Error::InvalidInput(format!("invalid MCP server name `{name}`")));
            }
            if servers.insert(name.clone(), connection).is_some() {
                return Err(Error::InvalidInput(format!("MCP server `{name}` is listed twice")));
            }
        }
        Ok(Self {
            servers,
            limits: McpLimits::default(),
            prefix: false,
            interceptors: Vec::new(),
            handle_tool_errors: true,
            callbacks: Callbacks::default(),
        })
    }

    /// Sets the callbacks for log messages, progress and requests for user
    /// input of every server, Python's `callbacks`; see [`Callbacks`].
    #[must_use]
    pub fn with_callbacks(mut self, callbacks: Callbacks) -> Self {
        self.callbacks = callbacks;
        self
    }

    /// Sets the limits for every server.
    #[must_use]
    pub fn with_limits(mut self, limits: McpLimits) -> Self {
        self.limits = limits;
        self
    }

    /// Names tools `server_tool`, as Python's `tool_name_prefix` (off by
    /// default), so that tools of different servers have different names.
    /// Without it, as in Python, tools of the same name from different
    /// servers are all returned.
    #[must_use]
    pub fn with_tool_name_prefix(mut self, prefix: bool) -> Self {
        self.prefix = prefix;
        self
    }

    /// Runs these interceptors around every tool call, the first outermost,
    /// Python's `tool_interceptors`; see [`ToolCallInterceptor`].
    #[must_use]
    pub fn with_tool_interceptors(
        mut self,
        interceptors: impl IntoIterator<Item = Arc<dyn ToolCallInterceptor>>,
    ) -> Self {
        self.interceptors = interceptors.into_iter().collect();
        self
    }

    /// Whether a result a server marks as an error answers the call as an
    /// error the model can react to (the default) or fails the call with
    /// [`Error::Tool`], Python's `handle_tool_errors`.
    #[must_use]
    pub fn with_handle_tool_errors(mut self, handle: bool) -> Self {
        self.handle_tool_errors = handle;
        self
    }

    /// Names of the servers.
    pub fn server_names(&self) -> impl Iterator<Item = &str> {
        self.servers.keys().map(String::as_str)
    }

    /// Opens a new session to a server, Python's `client.session(name)`.
    /// Its log messages and requests for user input reach the callbacks with
    /// the server's name as context. It is closed by
    /// [`McpSession::close`] or when dropped.
    pub async fn session(&self, name: &str) -> Result<McpSession> {
        let connection = self.connection(name)?;
        McpSession::connect_with_callbacks(
            name,
            connection,
            self.limits,
            self.callbacks.clone(),
            None,
        )
        .await
    }

    fn connection(&self, name: &str) -> Result<&Connection> {
        self.servers.get(name).ok_or_else(|| {
            let known: Vec<&str> = self.server_names().collect();
            Error::InvalidInput(format!(
                "Couldn't find a server with name '{name}', expected one of '{known:?}'"
            ))
        })
    }

    /// Runs `f` on a new session to a server and closes it.
    async fn with_session<T>(
        &self,
        name: &str,
        f: impl AsyncFnOnce(&McpSession) -> Result<T>,
    ) -> Result<T> {
        let session = self.session(name).await?;
        let result = f(&session).await;
        session.close().await;
        result
    }

    fn tool_options(&self, name: &str) -> McpToolOptions {
        McpToolOptions {
            prefix: self.prefix.then(|| name.to_owned()),
            interceptors: self.interceptors.clone(),
            handle_tool_errors: self.handle_tool_errors,
            callbacks: self.callbacks.clone(),
        }
    }

    /// The tools of one server, Python's `get_tools(server_name=...)`. Each
    /// call of a tool opens a new session and closes it after the call.
    pub async fn server_tools(&self, name: &str) -> Result<Vec<McpTool>> {
        let connection = self.connection(name)?;
        crate::load_mcp_tools_from_connection(
            name,
            connection,
            self.limits,
            &self.tool_options(name),
        )
        .await
    }

    /// The tools of every server, listed in parallel, Python's
    /// `get_tools()`; see [`server_tools`](Self::server_tools). Fails if any
    /// server fails. As in Python, every tool is returned, in the order of
    /// the server names, even when two servers offer a tool of the same name
    /// (a warning is logged); [`with_tool_name_prefix`](Self::with_tool_name_prefix)
    /// avoids such collisions.
    pub async fn tools(&self) -> Result<Vec<McpTool>> {
        let lists = try_join_all(self.servers.keys().map(|name| self.server_tools(name))).await?;
        let mut owners: BTreeMap<String, String> = BTreeMap::new();
        let mut tools = Vec::new();
        for tool in lists.into_iter().flatten() {
            let name = tool.definition().name.clone();
            let server = tool.server_name().to_owned();
            if let Some(other) = owners.insert(name.clone(), server.clone())
                && other != server
            {
                tracing::warn!(
                    tool = %name,
                    first = %other,
                    second = %server,
                    "two MCP servers offer a tool of the same name"
                );
            }
            tools.push(tool);
        }
        Ok(tools)
    }

    /// A prompt of a server as messages, Python's `get_prompt`.
    pub async fn get_prompt(
        &self,
        server: &str,
        name: &str,
        arguments: BTreeMap<String, String>,
    ) -> Result<Vec<Message>> {
        self.with_session(server, async |session| session.load_prompt(name, arguments).await).await
    }

    /// Resources as blobs, Python's `get_resources`: of one server or, with
    /// `None`, of every server; the given URIs or every listed resource.
    pub async fn get_resources(
        &self,
        server: Option<&str>,
        uris: Option<&[String]>,
    ) -> Result<Vec<McpBlob>> {
        let names: Vec<&str> = match server {
            Some(name) => vec![name],
            None => self.server_names().collect(),
        };
        let lists = try_join_all(names.into_iter().map(|name| {
            self.with_session(name, async |session| session.load_resources(uris).await)
        }))
        .await?;
        Ok(lists.into_iter().flatten().collect())
    }

    /// What servers said about themselves in the handshake, Python's
    /// `get_server_info`: of one server or, with `None`, of every server.
    /// Every server is asked, each over a new session; if any fails, the
    /// error names each one that did.
    pub async fn get_server_info(
        &self,
        server: Option<&str>,
    ) -> Result<BTreeMap<String, Arc<ServerPeerInfo>>> {
        let names: Vec<&str> = match server {
            Some(name) => {
                self.connection(name)?;
                vec![name]
            }
            None => self.server_names().collect(),
        };
        let results = join_all(names.iter().map(|name| {
            self.with_session(name, async |session| {
                session.server_info().ok_or_else(|| Error::Transport {
                    message: "the server sent no information about itself".into(),
                    retryable: false,
                })
            })
        }))
        .await;
        let mut info = BTreeMap::new();
        let mut failed = Vec::new();
        for (name, result) in names.iter().zip(results) {
            match result {
                Ok(value) => {
                    info.insert((*name).to_owned(), value);
                }
                Err(error) => failed.push(format!("'{name}': {error}")),
            }
        }
        if !failed.is_empty() {
            return Err(Error::Transport {
                message: format!(
                    "Failed to retrieve server info from {} of {} MCP server(s) - {}",
                    failed.len(),
                    names.len(),
                    failed.join(", ")
                ),
                retryable: false,
            });
        }
        Ok(info)
    }
}
