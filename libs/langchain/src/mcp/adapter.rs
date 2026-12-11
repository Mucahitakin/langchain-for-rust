//! Python's `langchain.mcp.adapter`.

use std::path::{Path, PathBuf};
use std::time::Duration;

use langchain_core::{Error, Result};
use langchain_mcp_adapters::{
    CacheMode, ClientGroup, Connection, HttpConnection, McpClient, SseConnection, StdioConnection,
};

use super::tools::{McpAdapterTool, as_langchain_tool};

/// Request limit for a client the adapter builds, Python's
/// `_DEFAULT_TIMEOUT_SECONDS`.
const DEFAULT_TIMEOUT: Duration = Duration::from_secs(300);

/// Name of a client the adapter builds, used in errors.
const CLIENT_NAME: &str = "mcp";

/// Anything [`McpAdapter`] accepts as its target, Python's
/// `MCPAdapterTarget`.
#[derive(Debug, Clone)]
pub enum McpAdapterTarget {
    /// A pre-built client, Python's `fastmcp.Client`.
    Client(McpClient),
    /// A group of clients, Python's `ClientGroup`.
    Group(ClientGroup),
    /// An explicit transport, Python's `ClientTransport`.
    Connection(Box<Connection>),
    /// A local script started over stdio: `.py` with `python`, `.js` with
    /// `node`, Python's `Path` target.
    Path(PathBuf),
    /// An `http` or `https` URL, Python's `str` / `AnyUrl` target; a path
    /// ending in `/sse` is reached with the SSE transport.
    Url(String),
    /// Several named servers, Python's `MCPConfig` / `dict` target: one
    /// server is reached directly, several through a [`ClientGroup`] that
    /// publishes their tools as `{server}_{tool}`.
    Config(Vec<(String, Connection)>),
}

impl From<McpClient> for McpAdapterTarget {
    fn from(client: McpClient) -> Self {
        Self::Client(client)
    }
}

impl From<ClientGroup> for McpAdapterTarget {
    fn from(group: ClientGroup) -> Self {
        Self::Group(group)
    }
}

impl From<Connection> for McpAdapterTarget {
    fn from(connection: Connection) -> Self {
        Self::Connection(Box::new(connection))
    }
}

impl From<HttpConnection> for McpAdapterTarget {
    fn from(connection: HttpConnection) -> Self {
        Self::Connection(Box::new(connection.into()))
    }
}

impl From<SseConnection> for McpAdapterTarget {
    fn from(connection: SseConnection) -> Self {
        Self::Connection(Box::new(connection.into()))
    }
}

impl From<StdioConnection> for McpAdapterTarget {
    fn from(connection: StdioConnection) -> Self {
        Self::Connection(Box::new(connection.into()))
    }
}

impl From<PathBuf> for McpAdapterTarget {
    fn from(path: PathBuf) -> Self {
        Self::Path(path)
    }
}

impl From<&Path> for McpAdapterTarget {
    fn from(path: &Path) -> Self {
        Self::Path(path.to_path_buf())
    }
}

impl From<&str> for McpAdapterTarget {
    fn from(url: &str) -> Self {
        Self::Url(url.to_owned())
    }
}

impl From<String> for McpAdapterTarget {
    fn from(url: String) -> Self {
        Self::Url(url)
    }
}

/// The client or group of an [`McpAdapter`], Python's `adapter.client`.
#[derive(Debug, Clone)]
pub enum McpAdapterClient {
    /// One client.
    Client(McpClient),
    /// A group.
    Group(ClientGroup),
}

impl McpAdapterClient {
    /// Connects, `__aenter__`.
    pub async fn enter(&self) -> Result<()> {
        match self {
            Self::Client(client) => client.enter().await,
            Self::Group(group) => group.enter().await,
        }
    }

    /// Releases the connection, `__aexit__`.
    pub async fn exit(&self) {
        match self {
            Self::Client(client) => client.exit().await,
            Self::Group(group) => group.exit().await,
        }
    }

    async fn list_tools(&self, cache_mode: CacheMode) -> Result<Vec<rmcp_tool::Tool>> {
        match self {
            Self::Client(client) => client.list_tools(cache_mode).await,
            Self::Group(group) => group.list_tools(cache_mode).await,
        }
    }
}

mod rmcp_tool {
    pub(super) use langchain_mcp_adapters::rmcp::model::Tool;
}

const URL_HINT: &str = "To run a local MCP server over stdio, ask for it explicitly with \
    `Path('server.py')`, a `fastmcp` transport, or an `MCPConfig` — a bare string is read as a \
    URL so that it cannot silently become a subprocess.";

/// Rejects a string target that is not an `http`/`https` URL, Python's
/// `_validate_url_target`.
fn validate_url_target(target: &str) -> Result<url::Url> {
    let url = url::Url::parse(target).map_err(|_| {
        Error::InvalidInput(format!("MCP target '{target}' is not a valid URL. {URL_HINT}"))
    })?;
    if !matches!(url.scheme(), "http" | "https") {
        return Err(Error::InvalidInput(format!(
            "MCP target '{target}' has scheme '{}', but a string target must be an http or https \
             URL. {URL_HINT}",
            url.scheme()
        )));
    }
    Ok(url)
}

/// The transport FastMCP infers for a URL, its
/// `infer_transport_type_from_url`: SSE when the path matches
/// `/sse(/|\?|&|$)`, streamable HTTP otherwise.
fn url_connection(target: &str, url: &url::Url) -> Connection {
    let path = url.path();
    let is_sse = path
        .match_indices("/sse")
        .any(|(index, _)| matches!(path[index + 4..].chars().next(), None | Some('/' | '?' | '&')));
    if is_sse { SseConnection::new(target).into() } else { HttpConnection::new(target).into() }
}

/// The stdio transport FastMCP infers for a script.
fn path_connection(path: &Path) -> Result<Connection> {
    let command = match path.extension().and_then(|e| e.to_str()) {
        Some("py") => "python",
        Some("js") => "node",
        _ => {
            return Err(Error::InvalidInput(format!(
                "Could not infer a valid transport from: {}",
                path.display()
            )));
        }
    };
    Ok(StdioConnection::new(command, [path.as_os_str().to_owned()]).into())
}

/// A client the adapter builds: a 300-second request limit, armed to answer
/// elicitation with an interrupt.
fn built(connection: Connection) -> McpClient {
    McpClient::new(CLIENT_NAME, connection).with_timeout(DEFAULT_TIMEOUT).arm_for_interrupts()
}

/// A caller's client: kept when it has its own elicitation handler,
/// otherwise a fresh copy armed for interrupts, Python's `armed`.
fn armed(client: McpClient) -> McpClient {
    if client.has_elicitation_handler() { client } else { client.arm_for_interrupts() }
}

/// Adapts an MCP target into tools for agents, Python's
/// `langchain.mcp.MCPAdapter`.
///
/// A server that needs input mid-call is answered with a LangGraph
/// interrupt: every client the adapter builds declares the elicitation
/// capability and, on a modern (`2026-07-28`) server, each tool call drives
/// the interrupt loop (see [`elicitation`](super::elicitation)). A pre-built
/// client with its own elicitation handler keeps it; one without is copied
/// and armed, so the caller's client is never changed.
///
/// A client the adapter builds gives up on each request after 300 seconds;
/// a pre-built client keeps its own limit.
///
/// A string target must be an `http` or `https` URL: a local server is
/// reached through a path, a connection or a configuration, which say so
/// explicitly.
///
/// ```no_run
/// # async fn run() -> langchain_core::Result<()> {
/// use langchain::mcp::{CacheMode, McpAdapter};
///
/// let adapter = McpAdapter::new("https://example.com/mcp")?;
/// let tools = adapter.list_tools(CacheMode::Use).await?;
/// # Ok(()) }
/// ```
#[derive(Debug, Clone)]
pub struct McpAdapter {
    client: McpAdapterClient,
}

impl McpAdapter {
    /// An adapter around `target`; nothing is contacted yet.
    ///
    /// # Errors
    ///
    /// [`Error::InvalidInput`] for a string that is not an `http`/`https`
    /// URL, a path whose transport cannot be inferred, or an empty
    /// configuration.
    pub fn new(target: impl Into<McpAdapterTarget>) -> Result<Self> {
        super::warn_beta();
        let client = match target.into() {
            McpAdapterTarget::Group(group) => {
                let members = group
                    .clients()
                    .iter()
                    .map(|(name, client)| (name.clone(), armed(client.clone())));
                McpAdapterClient::Group(ClientGroup::new(members)?)
            }
            McpAdapterTarget::Client(client) => McpAdapterClient::Client(armed(client)),
            McpAdapterTarget::Connection(connection) => {
                McpAdapterClient::Client(built(*connection))
            }
            McpAdapterTarget::Path(path) => {
                McpAdapterClient::Client(built(path_connection(&path)?))
            }
            McpAdapterTarget::Url(target) => {
                let url = validate_url_target(&target)?;
                McpAdapterClient::Client(built(url_connection(&target, &url)))
            }
            McpAdapterTarget::Config(mut servers) => match servers.len() {
                0 => {
                    return Err(Error::InvalidInput(
                        "MCPConfig must contain at least one server".into(),
                    ));
                }
                1 => {
                    let (_, connection) = servers.remove(0);
                    McpAdapterClient::Client(built(connection))
                }
                _ => {
                    let members = servers.into_iter().map(|(name, connection)| {
                        let client = McpClient::new(name.clone(), connection)
                            .with_timeout(DEFAULT_TIMEOUT)
                            .arm_for_interrupts();
                        (name, client)
                    });
                    McpAdapterClient::Group(ClientGroup::new(members)?)
                }
            },
        };
        Ok(Self { client })
    }

    /// The underlying client or group, for other MCP operations.
    pub fn client(&self) -> &McpAdapterClient {
        &self.client
    }

    /// Connects the client or group until [`exit`](Self::exit),
    /// `async with adapter:`.
    pub async fn enter(&self) -> Result<()> {
        self.client.enter().await
    }

    /// Releases this hold on the client or group.
    pub async fn exit(&self) {
        self.client.exit().await;
    }

    /// Discovers the server's tools and adapts them, Python's
    /// `list_tools(cache_mode="use")`.
    ///
    /// `cache_mode` says how discovery reads the client-side response cache
    /// (SEP-2549); the cache itself is configured on the client
    /// ([`McpClient::with_cache`]). [`CacheMode::Use`] is Python's default,
    /// unlike a bare [`ClientGroup::list_tools`], which callers usually give
    /// [`CacheMode::Refresh`].
    ///
    /// Each tool holds the adapter's client, so it stays callable after
    /// the adapter's context ends.
    pub async fn list_tools(&self, cache_mode: CacheMode) -> Result<Vec<McpAdapterTool>> {
        self.client.enter().await?;
        let result = async {
            let remote = self.client.list_tools(cache_mode).await?;
            let mut tools = Vec::with_capacity(remote.len());
            for tool in remote {
                tools.push(as_langchain_tool(tool, &self.client).await?);
            }
            Ok(tools)
        }
        .await;
        self.client.exit().await;
        result
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn string_targets_must_be_http_urls() {
        assert!(McpAdapter::new("https://example.com/mcp").is_ok());
        let error = McpAdapter::new("server.py").err().map(|e| e.to_string()).unwrap_or_default();
        assert!(error.contains("MCP target 'server.py' is not a valid URL."), "{error}");
        let error =
            McpAdapter::new("C:\\server.py").err().map(|e| e.to_string()).unwrap_or_default();
        assert!(error.contains("has scheme 'c'"), "{error}");
        let error =
            McpAdapter::new("file:///srv/x.py").err().map(|e| e.to_string()).unwrap_or_default();
        assert!(error.contains("has scheme 'file'"), "{error}");
    }

    #[test]
    fn infers_transports() {
        let sse = McpAdapter::new("https://example.com/sse").ok().map(|a| a.client);
        let Some(McpAdapterClient::Client(client)) = sse else { panic!("expected a client") };
        assert!(matches!(client.connection(), Connection::Sse(_)));
        assert!(client.is_armed_for_interrupts());
        let kind = |target: &str| {
            let url = url::Url::parse(target).unwrap_or_else(|_| panic!("{target}"));
            matches!(url_connection(target, &url), Connection::Sse(_))
        };
        // FastMCP matches `/sse(/|\?|&|$)` anywhere in the path.
        assert!(kind("https://example.com/sse/"));
        assert!(kind("https://example.com/sse/messages"));
        assert!(kind("https://example.com/api/sse&x/mcp"));
        assert!(kind("https://example.com/sse?session=1"));
        assert!(!kind("https://example.com/ssex"));
        assert!(!kind("https://example.com/mcp?transport=/sse"));
        assert_eq!(client.limits().call_timeout, DEFAULT_TIMEOUT);

        let script = McpAdapter::new(PathBuf::from("server.py")).ok().map(|a| a.client);
        let Some(McpAdapterClient::Client(client)) = script else { panic!("expected a client") };
        assert!(matches!(client.connection(), Connection::Stdio(s) if s.command == "python"));
        assert!(McpAdapter::new(PathBuf::from("server.rb")).is_err());
        assert!(McpAdapter::new(McpAdapterTarget::Config(Vec::new())).is_err());
    }
}
