//! How to reach a server, and the limits applied to everything it sends.

use std::collections::BTreeMap;
use std::ffi::OsString;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Duration;

use async_trait::async_trait;
use langchain_core::{Result, SecretString};
use rmcp::model::{Implementation, ProtocolVersion, SamplingCapability};

use crate::callbacks::{
    ElicitationCallback, ListRootsCallback, LoggingMessageCallback, SamplingCallback,
};

/// How to reach one MCP server.
#[derive(Debug, Clone)]
pub enum Connection {
    /// A local program that speaks JSON-RPC over its standard input and output.
    Stdio(StdioConnection),
    /// A server reached with the Streamable HTTP transport.
    StreamableHttp(HttpConnection),
    /// A server reached with the older HTTP with Server-Sent Events
    /// transport (protocol revision 2024-11-05), Python's `SSEConnection`.
    Sse(SseConnection),
    /// A server reached over a WebSocket, Python's `WebsocketConnection`.
    /// Connecting needs the `websocket` feature, as Python needs the
    /// `websockets` package.
    Websocket(WebsocketConnection),
}

impl Connection {
    /// The options of the client session, Python's `session_kwargs`.
    pub fn session_kwargs(&self) -> &SessionOptions {
        match self {
            Self::Stdio(c) => &c.session_kwargs,
            Self::StreamableHttp(c) => &c.session_kwargs,
            Self::Sse(c) => &c.session_kwargs,
            Self::Websocket(c) => &c.session_kwargs,
        }
    }

    /// The options of the client session, to change them.
    pub fn session_kwargs_mut(&mut self) -> &mut SessionOptions {
        match self {
            Self::Stdio(c) => &mut c.session_kwargs,
            Self::StreamableHttp(c) => &mut c.session_kwargs,
            Self::Sse(c) => &mut c.session_kwargs,
            Self::Websocket(c) => &mut c.session_kwargs,
        }
    }
}

impl From<SseConnection> for Connection {
    fn from(connection: SseConnection) -> Self {
        Self::Sse(connection)
    }
}

impl From<WebsocketConnection> for Connection {
    fn from(connection: WebsocketConnection) -> Self {
        Self::Websocket(connection)
    }
}

impl From<StdioConnection> for Connection {
    fn from(connection: StdioConnection) -> Self {
        Self::Stdio(connection)
    }
}

impl From<HttpConnection> for Connection {
    fn from(connection: HttpConnection) -> Self {
        Self::StreamableHttp(connection)
    }
}

/// A server started as a child process.
///
/// The child does not inherit the environment: it receives only a few variables
/// needed to find and start programs (see [`StdioConnection::DEFAULT_ENV`]), the
/// ones named with [`inherit_env`](Self::inherit_env), and the values set with
/// [`env`](Self::env). It is stopped together with every program it started when
/// the session is closed or dropped, or when it does not start in time.
///
/// As in Python, `${NAME}` in the values of [`env`](Self::env) is replaced
/// by the variable `NAME` of this process when the server is started (only
/// the braced form; unknown names are left as they are).
#[derive(Debug, Clone)]
pub struct StdioConnection {
    /// Program to run. Without a directory it is looked up in the `PATH` given
    /// to the child; on Windows the extensions in `PATHEXT` are tried as well.
    pub command: OsString,
    /// Arguments, passed unchanged without a shell.
    pub args: Vec<OsString>,
    /// Variables set for the child, on top of the inherited ones.
    pub env: BTreeMap<String, String>,
    /// Further variables copied from this process, when set.
    pub inherit_env: Vec<String>,
    /// Working directory; the current one when `None`.
    pub cwd: Option<PathBuf>,
    /// Options of the client session, Python's `session_kwargs`.
    pub session_kwargs: SessionOptions,
}

impl StdioConnection {
    /// Variables copied from this process, the same set the official SDKs use:
    /// enough to find and start programs, but no credentials.
    pub const DEFAULT_ENV: &'static [&'static str] = if cfg!(windows) {
        &[
            "APPDATA",
            "HOMEDRIVE",
            "HOMEPATH",
            "LOCALAPPDATA",
            "PATH",
            "PATHEXT",
            "PROCESSOR_ARCHITECTURE",
            "SYSTEMDRIVE",
            "SYSTEMROOT",
            "TEMP",
            "TMP",
            "USERNAME",
            "USERPROFILE",
            "PROGRAMFILES",
            "ComSpec",
        ]
    } else {
        &["HOME", "LOGNAME", "PATH", "SHELL", "TERM", "USER", "LANG", "TMPDIR"]
    };

    /// Runs `command` with `args`.
    pub fn new(
        command: impl Into<OsString>,
        args: impl IntoIterator<Item = impl Into<OsString>>,
    ) -> Self {
        Self {
            command: command.into(),
            args: args.into_iter().map(Into::into).collect(),
            env: BTreeMap::new(),
            inherit_env: Vec::new(),
            cwd: None,
            session_kwargs: SessionOptions::default(),
        }
    }

    /// Sets the options of the client session, Python's `session_kwargs`.
    #[must_use]
    pub fn session_kwargs(mut self, options: SessionOptions) -> Self {
        self.session_kwargs = options;
        self
    }

    /// Sets a variable for the child.
    #[must_use]
    pub fn env(mut self, name: impl Into<String>, value: impl Into<String>) -> Self {
        self.env.insert(name.into(), value.into());
        self
    }

    /// Copies a variable from this process, if it is set.
    #[must_use]
    pub fn inherit_env(mut self, name: impl Into<String>) -> Self {
        self.inherit_env.push(name.into());
        self
    }

    /// Sets the working directory.
    #[must_use]
    pub fn cwd(mut self, dir: impl Into<PathBuf>) -> Self {
        self.cwd = Some(dir.into());
        self
    }
}

/// A server reached with the Streamable HTTP transport.
///
/// TLS is required except for loopback addresses, redirects are not followed,
/// and header values added with [`secret_header`](Self::secret_header) never
/// appear in `Debug` output or error messages.
#[derive(Debug, Clone)]
pub struct HttpConnection {
    /// Endpoint, for example `https://example.com/mcp`.
    pub url: String,
    /// Headers sent with every request.
    pub headers: BTreeMap<String, String>,
    /// Credential headers sent with every request, such as `Authorization`.
    pub secret_headers: BTreeMap<String, SecretString>,
    /// Deadline for connecting.
    pub connect_timeout: Duration,
    /// Allows unencrypted HTTP to other machines. Credentials and tool
    /// arguments are then readable on the network.
    pub allow_insecure_http: bool,
    /// Credentials asked for when a session is opened, Python's `auth`.
    pub auth: Option<Arc<dyn McpAuth>>,
    /// Changes the HTTP client, Python's `httpx_client_factory`.
    pub http_client_factory: Option<HttpClientFactory>,
    /// Options of the client session, Python's `session_kwargs`.
    pub session_kwargs: SessionOptions,
}

impl HttpConnection {
    /// Connects to `url`.
    pub fn new(url: impl Into<String>) -> Self {
        Self {
            url: url.into(),
            headers: BTreeMap::new(),
            secret_headers: BTreeMap::new(),
            connect_timeout: Duration::from_secs(10),
            allow_insecure_http: false,
            auth: None,
            http_client_factory: None,
            session_kwargs: SessionOptions::default(),
        }
    }

    /// Sets the source of credentials, Python's `auth`; see [`McpAuth`].
    #[must_use]
    pub fn auth(mut self, auth: Arc<dyn McpAuth>) -> Self {
        self.auth = Some(auth);
        self
    }

    /// Sets the hook that changes the HTTP client, Python's
    /// `httpx_client_factory`; see [`HttpClientFactory`].
    #[must_use]
    pub fn http_client_factory(mut self, factory: HttpClientFactory) -> Self {
        self.http_client_factory = Some(factory);
        self
    }

    /// Sets the options of the client session, Python's `session_kwargs`.
    #[must_use]
    pub fn session_kwargs(mut self, options: SessionOptions) -> Self {
        self.session_kwargs = options;
        self
    }

    /// Adds a header.
    #[must_use]
    pub fn header(mut self, name: impl Into<String>, value: impl Into<String>) -> Self {
        self.headers.insert(name.into(), value.into());
        self
    }

    /// Adds a credential header, for example `("Authorization", "Bearer …")`.
    #[must_use]
    pub fn secret_header(mut self, name: impl Into<String>, value: SecretString) -> Self {
        self.secret_headers.insert(name.into(), value);
        self
    }

    /// Adds `Authorization: Bearer <token>`.
    #[must_use]
    pub fn bearer_token(self, token: &SecretString) -> Self {
        let value = SecretString::new(format!("Bearer {}", token.expose().trim()));
        self.secret_header("Authorization", value)
    }
}

/// A server reached with the HTTP with Server-Sent Events transport of
/// protocol revision 2024-11-05, Python's `SSEConnection`.
///
/// The client opens an event stream at [`url`](Self::url) (a `GET`); the
/// server's first event names the endpoint to which messages are posted,
/// which must have the same scheme, host and port. The same rules as for
/// [`HttpConnection`] apply: TLS except for loopback addresses, no
/// redirects, and secret headers that never appear in `Debug` output or
/// error messages.
#[derive(Debug, Clone)]
pub struct SseConnection {
    /// URL of the event stream, for example `https://example.com/sse`.
    pub url: String,
    /// Headers sent with every request.
    pub headers: BTreeMap<String, String>,
    /// Credential headers sent with every request, such as `Authorization`.
    pub secret_headers: BTreeMap<String, SecretString>,
    /// Deadline for connecting and for each posted message, Python's
    /// `timeout` (5 seconds).
    pub timeout: Duration,
    /// Longest wait for data on the event stream before the connection is
    /// given up, Python's `sse_read_timeout` (5 minutes).
    pub sse_read_timeout: Duration,
    /// Allows unencrypted HTTP to other machines. Credentials and tool
    /// arguments are then readable on the network.
    pub allow_insecure_http: bool,
    /// Credentials asked for when a session is opened, Python's `auth`.
    pub auth: Option<Arc<dyn McpAuth>>,
    /// Changes the HTTP client, Python's `httpx_client_factory`.
    pub http_client_factory: Option<HttpClientFactory>,
    /// Options of the client session, Python's `session_kwargs`.
    pub session_kwargs: SessionOptions,
}

impl SseConnection {
    /// Python's `DEFAULT_HTTP_TIMEOUT`.
    pub const DEFAULT_TIMEOUT: Duration = Duration::from_secs(5);
    /// Python's `DEFAULT_SSE_READ_TIMEOUT`.
    pub const DEFAULT_SSE_READ_TIMEOUT: Duration = Duration::from_secs(300);

    /// Connects to the event stream at `url`.
    pub fn new(url: impl Into<String>) -> Self {
        Self {
            url: url.into(),
            headers: BTreeMap::new(),
            secret_headers: BTreeMap::new(),
            timeout: Self::DEFAULT_TIMEOUT,
            sse_read_timeout: Self::DEFAULT_SSE_READ_TIMEOUT,
            allow_insecure_http: false,
            auth: None,
            http_client_factory: None,
            session_kwargs: SessionOptions::default(),
        }
    }

    /// Adds a header.
    #[must_use]
    pub fn header(mut self, name: impl Into<String>, value: impl Into<String>) -> Self {
        self.headers.insert(name.into(), value.into());
        self
    }

    /// Adds a credential header, for example `("Authorization", "Bearer …")`.
    #[must_use]
    pub fn secret_header(mut self, name: impl Into<String>, value: SecretString) -> Self {
        self.secret_headers.insert(name.into(), value);
        self
    }

    /// Adds `Authorization: Bearer <token>`.
    #[must_use]
    pub fn bearer_token(self, token: &SecretString) -> Self {
        let value = SecretString::new(format!("Bearer {}", token.expose().trim()));
        self.secret_header("Authorization", value)
    }

    /// Sets the source of credentials, Python's `auth`; see [`McpAuth`].
    #[must_use]
    pub fn auth(mut self, auth: Arc<dyn McpAuth>) -> Self {
        self.auth = Some(auth);
        self
    }

    /// Sets the hook that changes the HTTP client, Python's
    /// `httpx_client_factory`; see [`HttpClientFactory`].
    #[must_use]
    pub fn http_client_factory(mut self, factory: HttpClientFactory) -> Self {
        self.http_client_factory = Some(factory);
        self
    }

    /// Sets the options of the client session, Python's `session_kwargs`.
    #[must_use]
    pub fn session_kwargs(mut self, options: SessionOptions) -> Self {
        self.session_kwargs = options;
        self
    }
}

/// A server reached over a WebSocket, Python's `WebsocketConnection`.
///
/// The client asks for the `mcp` subprotocol and exchanges one JSON-RPC
/// message per text frame. `wss` is required except for loopback
/// addresses; redirects are not followed. Connecting needs the `websocket`
/// feature.
#[derive(Debug, Clone)]
pub struct WebsocketConnection {
    /// URL, for example `wss://example.com/ws`.
    pub url: String,
    /// Deadline for connecting and the handshake.
    pub connect_timeout: Duration,
    /// Allows unencrypted `ws` to other machines. Tool arguments are then
    /// readable on the network.
    pub allow_insecure: bool,
    /// Options of the client session, Python's `session_kwargs`.
    pub session_kwargs: SessionOptions,
}

impl WebsocketConnection {
    /// Connects to `url`.
    pub fn new(url: impl Into<String>) -> Self {
        Self {
            url: url.into(),
            connect_timeout: Duration::from_secs(10),
            allow_insecure: false,
            session_kwargs: SessionOptions::default(),
        }
    }

    /// Sets the options of the client session, Python's `session_kwargs`.
    #[must_use]
    pub fn session_kwargs(mut self, options: SessionOptions) -> Self {
        self.session_kwargs = options;
        self
    }
}

/// Supplies credentials for HTTP connections, in the role of Python's
/// `auth` (an `httpx.Auth`).
///
/// It is asked for every session that is opened (with
/// [`MultiServerMcpClient`](crate::MultiServerMcpClient), for every tool
/// call) and, over Streamable HTTP, before every request, as an
/// `httpx.Auth` flow runs for every request, so it can hand out fresh
/// tokens. Its headers replace configured headers of the same name and are
/// treated as secrets.
#[async_trait]
pub trait McpAuth: Send + Sync {
    /// The credential headers for a new session, for example
    /// `("Authorization", "Bearer …")`.
    async fn headers(&self) -> Result<BTreeMap<String, SecretString>>;

    /// The credential headers for one request that carries this
    /// `MCP-Protocol-Version` header (`None` before one is negotiated), the
    /// part of an `httpx.Auth` flow that runs before a request is sent. The
    /// default is [`headers`](Self::headers).
    async fn request_headers(
        &self,
        protocol_version: Option<&str>,
    ) -> Result<BTreeMap<String, SecretString>> {
        let _ = protocol_version;
        self.headers().await
    }

    /// Called when the server refused a request with these credentials
    /// (HTTP 401, or 403), the step of an `httpx.Auth` flow that reacts to
    /// the response: when a session is opened and, over Streamable HTTP, for
    /// any later request. Return `true` once new credentials are ready: the
    /// request (or the opening of the session) is then made once more with
    /// fresh headers. The default gives up.
    async fn on_unauthorized(&self, challenge: &AuthChallenge) -> Result<bool> {
        let _ = challenge;
        Ok(false)
    }
}

/// Why a server refused a request, for [`McpAuth::on_unauthorized`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AuthChallenge {
    /// The URL of the server.
    pub server_url: String,
    /// The HTTP status: 401, or 403 for `insufficient_scope`.
    pub status: u16,
    /// The `WWW-Authenticate` header of the answer.
    pub www_authenticate: String,
}

impl std::fmt::Debug for dyn McpAuth {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("McpAuth(..)")
    }
}

/// Changes the `reqwest` client of an HTTP connection, in the role of
/// Python's `httpx_client_factory`: it receives the builder with the
/// connection's settings and may add proxies, root certificates, client
/// certificates or timeouts.
///
/// Redirects stay disabled whatever it sets, so that credentials never
/// reach another host.
#[derive(Clone)]
pub struct HttpClientFactory(
    Arc<dyn Fn(reqwest::ClientBuilder) -> reqwest::ClientBuilder + Send + Sync>,
);

impl HttpClientFactory {
    /// A factory that changes the builder with `f`.
    pub fn new(
        f: impl Fn(reqwest::ClientBuilder) -> reqwest::ClientBuilder + Send + Sync + 'static,
    ) -> Self {
        Self(Arc::new(f))
    }

    pub(crate) fn apply(&self, builder: reqwest::ClientBuilder) -> reqwest::ClientBuilder {
        (self.0)(builder)
    }
}

impl std::fmt::Debug for HttpClientFactory {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("HttpClientFactory(..)")
    }
}

/// Options of the client session of a connection, Python's
/// `session_kwargs` (the keyword arguments of `ClientSession`).
///
/// A capability is declared to the server only when its callback is set,
/// as in Python: `sampling` with [`sampling_callback`](Self::sampling_callback),
/// `roots` (with `listChanged`) with
/// [`list_roots_callback`](Self::list_roots_callback), and `elicitation`
/// with an elicitation callback. Without them such requests are refused
/// with "Sampling not supported" or "List roots not supported".
///
/// The callbacks of the client ([`Callbacks`](crate::Callbacks)) take
/// precedence over the logging and elicitation callbacks set here, as in
/// Python's `create_session`.
#[derive(Clone, Default)]
pub struct SessionOptions {
    /// Deadline of each request, Python's `read_timeout_seconds`; replaces
    /// [`McpLimits::call_timeout`] for this session.
    pub read_timeout: Option<Duration>,
    /// Answers the server's `sampling/createMessage` requests.
    pub sampling_callback: Option<Arc<dyn SamplingCallback>>,
    /// The `sampling` capability declared with a sampling callback,
    /// Python's `sampling_capabilities`; empty when `None`.
    pub sampling_capabilities: Option<SamplingCapability>,
    /// Answers the server's `roots/list` requests.
    pub list_roots_callback: Option<Arc<dyn ListRootsCallback>>,
    /// Receives log messages, unless the client has its own callback.
    pub logging_callback: Option<Arc<dyn LoggingMessageCallback>>,
    /// Answers requests for user input, unless the client has its own
    /// callback.
    pub elicitation_callback: Option<Arc<dyn ElicitationCallback>>,
    /// What the client says about itself in the handshake, Python's
    /// `client_info`.
    pub client_info: Option<Implementation>,
    /// How the session starts, FastMCP's `mode`: the legacy `initialize`
    /// handshake (the default here, as with the MCP SDK's `ClientSession`),
    /// a `server/discover` probe that falls back to it, or a pinned modern
    /// protocol version.
    pub mode: ConnectMode,
}

/// How a session establishes its lifecycle, FastMCP's `ConnectMode`
/// (`"legacy"`, `"auto"` or a modern protocol version such as
/// `"2026-07-28"`).
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub enum ConnectMode {
    /// The `initialize` / `notifications/initialized` handshake, FastMCP's
    /// `"legacy"`.
    #[default]
    Legacy,
    /// Probes `server/discover` at the newest modern protocol version
    /// ([`ProtocolVersion::LATEST`], `2026-07-28`) and falls back to the
    /// `initialize` handshake for a server that is not a modern peer,
    /// FastMCP's default `"auto"`.
    Auto,
    /// Adopts this modern protocol version through `server/discover`,
    /// FastMCP's `mode="2026-07-28"`.
    Version(ProtocolVersion),
}

impl ConnectMode {
    /// Parses FastMCP's spelling: `"legacy"`, `"auto"` or a protocol version.
    ///
    /// # Errors
    ///
    /// [`Error::InvalidInput`](langchain_core::Error::InvalidInput) for an
    /// unknown protocol version.
    pub fn parse(mode: &str) -> Result<Self> {
        match mode {
            "legacy" => Ok(Self::Legacy),
            "auto" => Ok(Self::Auto),
            version => ProtocolVersion::KNOWN_VERSIONS
                .iter()
                .find(|known| known.as_str() == version)
                .map(|known| Self::Version(known.clone()))
                .ok_or_else(|| {
                    langchain_core::Error::InvalidInput(format!(
                        "unknown MCP connect mode `{version}`: expected \"legacy\", \"auto\" or a protocol version"
                    ))
                }),
        }
    }

    pub(crate) fn lifecycle(&self) -> rmcp::ClientLifecycleMode {
        match self {
            Self::Legacy => rmcp::ClientLifecycleMode::Initialize,
            Self::Auto => rmcp::ClientLifecycleMode::Auto {
                preferred_versions: vec![ProtocolVersion::LATEST],
                legacy_version: Some(ProtocolVersion::LATEST_WITH_INITIALIZE),
            },
            Self::Version(version) => {
                rmcp::ClientLifecycleMode::Discover { preferred_versions: vec![version.clone()] }
            }
        }
    }
}

impl SessionOptions {
    /// No options.
    pub fn new() -> Self {
        Self::default()
    }

    /// Sets the deadline of each request.
    #[must_use]
    pub fn read_timeout(mut self, timeout: Duration) -> Self {
        self.read_timeout = Some(timeout);
        self
    }

    /// Sets the callback for sampling requests.
    #[must_use]
    pub fn sampling_callback(mut self, callback: Arc<dyn SamplingCallback>) -> Self {
        self.sampling_callback = Some(callback);
        self
    }

    /// Sets the callback for `roots/list` requests.
    #[must_use]
    pub fn list_roots_callback(mut self, callback: Arc<dyn ListRootsCallback>) -> Self {
        self.list_roots_callback = Some(callback);
        self
    }

    /// Sets the callback for log messages.
    #[must_use]
    pub fn logging_callback(mut self, callback: Arc<dyn LoggingMessageCallback>) -> Self {
        self.logging_callback = Some(callback);
        self
    }

    /// Sets the callback for requests for user input.
    #[must_use]
    pub fn elicitation_callback(mut self, callback: Arc<dyn ElicitationCallback>) -> Self {
        self.elicitation_callback = Some(callback);
        self
    }

    /// Sets what the client says about itself.
    #[must_use]
    pub fn client_info(mut self, info: Implementation) -> Self {
        self.client_info = Some(info);
        self
    }

    /// Sets how the session starts; see [`ConnectMode`].
    #[must_use]
    pub fn mode(mut self, mode: ConnectMode) -> Self {
        self.mode = mode;
        self
    }
}

impl std::fmt::Debug for SessionOptions {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SessionOptions")
            .field("read_timeout", &self.read_timeout)
            .field("sampling_callback", &self.sampling_callback.is_some())
            .field("sampling_capabilities", &self.sampling_capabilities)
            .field("list_roots_callback", &self.list_roots_callback.is_some())
            .field("logging_callback", &self.logging_callback.is_some())
            .field("elicitation_callback", &self.elicitation_callback.is_some())
            .field("client_info", &self.client_info)
            .field("mode", &self.mode)
            .finish()
    }
}

/// Bounds on what a server may send and how long it may take. Everything a
/// server sends is untrusted.
#[derive(Debug, Clone, Copy)]
pub struct McpLimits {
    /// Longest time to start a server and complete the handshake.
    pub startup_timeout: Duration,
    /// Longest time for one request, such as a tool call.
    pub call_timeout: Duration,
    /// Most tools taken from one server; no bound by default, as in Python.
    pub max_tools: usize,
    /// Most pages read for one listing; 1000 by default, the `MAX_ITERATIONS`
    /// of `langchain-mcp-adapters`.
    pub max_pages: usize,
    /// Longest tool description kept, in bytes; longer ones are shortened.
    pub max_description_bytes: usize,
    /// Largest accepted input schema of a tool, in bytes of JSON.
    pub max_schema_bytes: usize,
    /// Longest tool result passed on, in bytes; longer ones are shortened.
    pub max_result_bytes: usize,
    /// Largest single message accepted from a server, in bytes.
    pub max_message_bytes: usize,
    /// Most bytes kept of the standard error of a stdio server (the newest ones).
    pub max_stderr_bytes: usize,
}

impl Default for McpLimits {
    fn default() -> Self {
        Self {
            startup_timeout: Duration::from_secs(30),
            call_timeout: Duration::from_secs(60),
            max_tools: usize::MAX,
            max_pages: 1000,
            max_description_bytes: 8 * 1024,
            max_schema_bytes: 64 * 1024,
            max_result_bytes: 100_000,
            max_message_bytes: 8 * 1024 * 1024,
            max_stderr_bytes: 64 * 1024,
        }
    }
}
