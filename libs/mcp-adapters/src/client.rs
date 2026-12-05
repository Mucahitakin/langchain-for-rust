//! Several servers at once.

use std::collections::BTreeMap;

use futures::future::try_join_all;
use langchain_core::tools::Tool;
use langchain_core::{Error, Result};

use crate::tool::McpTool;
use crate::{Connection, McpLimits, McpSession};

/// Longest server name; with the separator it must leave room in a 64-character tool name.
const MAX_SERVER_NAME: usize = 32;

/// A client for several MCP servers, like `MultiServerMCPClient` in Python.
///
/// Servers are contacted on first use and the connections stay open until
/// [`close`](Self::close) or until the client and every tool and session taken
/// from it are dropped.
///
/// ```no_run
/// # async fn run() -> langchain_core::Result<()> {
/// use langchain_mcp_adapters::{HttpConnection, MultiServerMcpClient, StdioConnection};
///
/// let client = MultiServerMcpClient::new([
///     ("math", StdioConnection::new("python", ["math_server.py"]).into()),
///     ("weather", HttpConnection::new("https://example.com/mcp").into()),
/// ])?
/// .with_tool_name_prefix(true);
/// let tools = client.tools().await?;
/// # Ok(()) }
/// ```
pub struct MultiServerMcpClient {
    servers: BTreeMap<String, Server>,
    limits: McpLimits,
    prefix: bool,
}

struct Server {
    connection: Connection,
    session: tokio::sync::Mutex<Option<McpSession>>,
}

impl std::fmt::Debug for MultiServerMcpClient {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let connections: BTreeMap<_, _> =
            self.servers.iter().map(|(name, server)| (name, &server.connection)).collect();
        f.debug_struct("MultiServerMcpClient")
            .field("servers", &connections)
            .field("limits", &self.limits)
            .field("prefix", &self.prefix)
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
            let server = Server { connection, session: tokio::sync::Mutex::new(None) };
            if servers.insert(name.clone(), server).is_some() {
                return Err(Error::InvalidInput(format!("MCP server `{name}` is listed twice")));
            }
        }
        Ok(Self { servers, limits: McpLimits::default(), prefix: false })
    }

    /// Sets the limits for every server.
    #[must_use]
    pub fn with_limits(mut self, limits: McpLimits) -> Self {
        self.limits = limits;
        self
    }

    /// Names tools `server__tool`, so that servers may offer tools of the same
    /// name. Without it, such a collision is an error.
    #[must_use]
    pub fn with_tool_name_prefix(mut self, prefix: bool) -> Self {
        self.prefix = prefix;
        self
    }

    /// Names of the servers.
    pub fn server_names(&self) -> impl Iterator<Item = &str> {
        self.servers.keys().map(String::as_str)
    }

    /// The open session of a server, connecting first if needed.
    pub async fn session(&self, name: &str) -> Result<McpSession> {
        let server = self
            .servers
            .get(name)
            .ok_or_else(|| Error::InvalidInput(format!("unknown MCP server `{name}`")))?;
        let mut session = server.session.lock().await;
        if let Some(session) = session.as_ref() {
            return Ok(session.clone());
        }
        let connected = McpSession::connect(name, &server.connection, self.limits).await?;
        *session = Some(connected.clone());
        Ok(connected)
    }

    /// The tools of one server.
    pub async fn server_tools(&self, name: &str) -> Result<Vec<McpTool>> {
        let session = self.session(name).await?;
        let prefix = self.prefix.then_some(name);
        session.tools(prefix).await
    }

    /// The tools of every server, connecting to them in parallel. Fails if any
    /// server fails, or if two servers offer a tool of the same name without
    /// [`with_tool_name_prefix`](Self::with_tool_name_prefix).
    pub async fn tools(&self) -> Result<Vec<McpTool>> {
        let lists = try_join_all(self.servers.keys().map(|name| self.server_tools(name))).await?;
        let mut owners: BTreeMap<String, String> = BTreeMap::new();
        let mut tools = Vec::new();
        for tool in lists.into_iter().flatten() {
            let name = tool.definition().name.clone();
            let server = tool.session().name().to_owned();
            if let Some(other) = owners.insert(name.clone(), server.clone()) {
                return Err(Error::InvalidInput(format!(
                    "MCP servers `{other}` and `{server}` both offer a tool named `{name}`; \
                     enable with_tool_name_prefix to keep both"
                )));
            }
            tools.push(tool);
        }
        Ok(tools)
    }

    /// Closes every open session. A later request connects again.
    pub async fn close(&self) {
        let sessions = self.servers.values().map(|server| async {
            let session = server.session.lock().await.take();
            if let Some(session) = session {
                session.close().await;
            }
        });
        futures::future::join_all(sessions).await;
    }
}
