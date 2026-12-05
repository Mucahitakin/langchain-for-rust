//! How to reach a server, and the limits applied to everything it sends.

use std::collections::BTreeMap;
use std::ffi::OsString;
use std::path::PathBuf;
use std::time::Duration;

use langchain_core::SecretString;

/// How to reach one MCP server.
#[derive(Debug, Clone)]
pub enum Connection {
    /// A local program that speaks JSON-RPC over its standard input and output.
    Stdio(StdioConnection),
    /// A server reached with the Streamable HTTP transport.
    StreamableHttp(HttpConnection),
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
        }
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
}

/// Bounds on what a server may send and how long it may take. Everything a
/// server sends is untrusted.
#[derive(Debug, Clone, Copy)]
pub struct McpLimits {
    /// Longest time to start a server and complete the handshake.
    pub startup_timeout: Duration,
    /// Longest time for one request, such as a tool call.
    pub call_timeout: Duration,
    /// Most tools taken from one server.
    pub max_tools: usize,
    /// Most pages read for one listing.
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
            max_tools: 512,
            max_pages: 64,
            max_description_bytes: 8 * 1024,
            max_schema_bytes: 64 * 1024,
            max_result_bytes: 100_000,
            max_message_bytes: 8 * 1024 * 1024,
            max_stderr_bytes: 64 * 1024,
        }
    }
}
