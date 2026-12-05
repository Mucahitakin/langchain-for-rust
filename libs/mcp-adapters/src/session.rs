//! An open connection to one server.

use std::collections::BTreeMap;
use std::sync::{Arc, Mutex, PoisonError};

use langchain_core::{Error, Result, SecretString};
use rmcp::model::{
    ClientCapabilities, ClientConfig, GetPromptRequestParams, GetPromptResult, Implementation,
    PaginatedRequestParams, Prompt, ProtocolVersion, ReadResourceRequestParams, Resource,
};
use rmcp::service::{Peer, RunningService};
use rmcp::{RoleClient, ServiceExt};
use serde_json::{Map, Value};

use crate::config::{Connection, McpLimits};
use crate::convert::{redact, resource_text, result_text, service_error, truncate};
use crate::stdio::{self, ServerProcess, StderrTail};
use crate::{http, tool};

/// The protocol revision offered in the `initialize` handshake.
pub const PROTOCOL_VERSION: ProtocolVersion = ProtocolVersion::LATEST_WITH_INITIALIZE;

const STDERR_IN_ERRORS: usize = 2000;

/// An open connection to one MCP server. Cloning is cheap and shares the
/// connection.
///
/// Every request is bounded by [`McpLimits::call_timeout`]. The connection is
/// closed by [`close`](Self::close) or when the last clone is dropped; a stdio
/// server is then stopped together with the programs it started.
#[derive(Clone)]
pub struct McpSession {
    inner: Arc<Inner>,
}

struct Inner {
    name: String,
    peer: Peer<RoleClient>,
    // Declared before `service`: a server that ends when its input closes
    // could otherwise leave the programs it started behind.
    process: Mutex<Option<ServerProcess>>,
    service: tokio::sync::Mutex<Option<RunningService<RoleClient, ClientConfig>>>,
    stderr: Option<StderrTail>,
    secrets: Vec<SecretString>,
    limits: McpLimits,
}

impl std::fmt::Debug for McpSession {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("McpSession").field("name", &self.inner.name).finish_non_exhaustive()
    }
}

impl McpSession {
    /// Starts or contacts the server and completes the handshake within
    /// [`McpLimits::startup_timeout`]. `name` identifies the server in errors
    /// and tool name prefixes.
    pub async fn connect(
        name: impl Into<String>,
        connection: &Connection,
        limits: McpLimits,
    ) -> Result<Self> {
        let name = name.into();
        let info = ClientConfig::new(
            ClientCapabilities::default(),
            Implementation::new("langchain-rust", env!("CARGO_PKG_VERSION")),
        )
        .with_protocol_version(PROTOCOL_VERSION);
        let (service, process, stderr, secrets) = match connection {
            Connection::Stdio(stdio) => {
                let (process, transport, tail) =
                    stdio::spawn(stdio, limits.max_message_bytes, limits.max_stderr_bytes)?;
                let started = tokio::time::timeout(limits.startup_timeout, info.serve(transport));
                match started.await {
                    Ok(Ok(service)) => (service, Some(process), Some(tail), Vec::new()),
                    failed => {
                        process.kill();
                        let reason = match failed {
                            Ok(Err(e)) => redact(&e.to_string(), &[]),
                            _ => format!("no answer within {:?}", limits.startup_timeout),
                        };
                        return Err(startup_error(&name, &reason, Some(&tail)));
                    }
                }
            }
            Connection::StreamableHttp(connection) => {
                let secrets = http::secrets(connection);
                let transport = http::transport(connection, &limits)?;
                let started = tokio::time::timeout(limits.startup_timeout, info.serve(transport));
                match started.await {
                    Ok(Ok(service)) => (service, None, None, secrets),
                    Ok(Err(e)) => {
                        return Err(startup_error(&name, &redact(&e.to_string(), &secrets), None));
                    }
                    Err(_) => {
                        let reason = format!("no answer within {:?}", limits.startup_timeout);
                        return Err(startup_error(&name, &reason, None));
                    }
                }
            }
        };
        let session = Self {
            inner: Arc::new(Inner {
                name,
                peer: service.peer().clone(),
                process: Mutex::new(process),
                service: tokio::sync::Mutex::new(Some(service)),
                stderr,
                secrets,
                limits,
            }),
        };
        let version = session.inner.peer.peer_info().map(|info| info.protocol_version.clone());
        if !version.is_some_and(|v| ProtocolVersion::KNOWN_VERSIONS.contains(&v)) {
            session.close().await;
            return Err(startup_error(
                &session.inner.name,
                "the server uses an unsupported protocol version",
                None,
            ));
        }
        Ok(session)
    }

    /// Name of the server.
    pub fn name(&self) -> &str {
        &self.inner.name
    }

    /// The limits of this session.
    pub fn limits(&self) -> &McpLimits {
        &self.inner.limits
    }

    /// The newest output of a stdio server on its standard error, up to
    /// [`McpLimits::max_stderr_bytes`]. `None` for other transports.
    pub fn stderr(&self) -> Option<String> {
        self.inner.stderr.as_ref().map(StderrTail::text)
    }

    /// The underlying `rmcp` peer, for requests this crate does not cover.
    /// Its requests are not bounded by the limits of this session.
    pub fn peer(&self) -> &Peer<RoleClient> {
        &self.inner.peer
    }

    /// Lists the tools, reading at most [`McpLimits::max_pages`] pages and
    /// accepting at most [`McpLimits::max_tools`] tools.
    pub async fn list_tools(&self) -> Result<Vec<rmcp::model::Tool>> {
        let limits = self.inner.limits;
        let mut tools = Vec::new();
        let mut cursor = None;
        for _ in 0..limits.max_pages {
            let params = PaginatedRequestParams::default().with_cursor(cursor);
            let page = self.bounded(self.inner.peer.list_tools(Some(params))).await?;
            tools.extend(page.tools);
            if tools.len() > limits.max_tools {
                return Err(Error::LimitExceeded(format!(
                    "MCP server `{}` offers more than {} tools",
                    self.inner.name, limits.max_tools
                )));
            }
            match page.next_cursor {
                Some(next) => cursor = Some(next),
                None => return Ok(tools),
            }
        }
        Err(Error::LimitExceeded(format!(
            "MCP server `{}` sent more than {} pages of tools",
            self.inner.name, limits.max_pages
        )))
    }

    /// The tools of this server as agent tools; see [`load_mcp_tools`](crate::load_mcp_tools).
    pub async fn tools(&self, prefix: Option<&str>) -> Result<Vec<tool::McpTool>> {
        tool::load(self, prefix).await
    }

    /// Calls a tool by its name on the server and returns its text. A result the
    /// server marks as an error becomes [`Error::Tool`].
    pub async fn call_tool(&self, name: &str, arguments: Value) -> Result<String> {
        let arguments = match arguments {
            Value::Object(map) => Some(map),
            Value::Null => None,
            _ => return Err(Error::InvalidInput("tool arguments must be an object".into())),
        };
        let mut params = rmcp::model::CallToolRequestParams::new(name.to_owned());
        params.arguments = arguments;
        let result = self.bounded(self.inner.peer.call_tool(params)).await?;
        result_text(result, self.inner.limits.max_result_bytes)
    }

    /// Lists the resources, reading at most [`McpLimits::max_pages`] pages.
    pub async fn list_resources(&self) -> Result<Vec<Resource>> {
        let mut resources = Vec::new();
        let mut cursor = None;
        for _ in 0..self.inner.limits.max_pages {
            let params = PaginatedRequestParams::default().with_cursor(cursor);
            let page = self.bounded(self.inner.peer.list_resources(Some(params))).await?;
            resources.extend(page.resources);
            match page.next_cursor {
                Some(next) => cursor = Some(next),
                None => return Ok(resources),
            }
        }
        Err(Error::LimitExceeded(format!(
            "MCP server `{}` sent too many pages of resources",
            self.inner.name
        )))
    }

    /// Reads a resource as text; binary parts are described, not included.
    pub async fn read_resource(&self, uri: &str) -> Result<String> {
        let params = ReadResourceRequestParams::new(uri);
        let result = self.bounded(self.inner.peer.read_resource(params)).await?;
        let parts: Vec<String> = result.contents.iter().map(resource_text).collect();
        Ok(truncate(parts.join("\n"), self.inner.limits.max_result_bytes))
    }

    /// Lists the prompts, reading at most [`McpLimits::max_pages`] pages.
    pub async fn list_prompts(&self) -> Result<Vec<Prompt>> {
        let mut prompts = Vec::new();
        let mut cursor = None;
        for _ in 0..self.inner.limits.max_pages {
            let params = PaginatedRequestParams::default().with_cursor(cursor);
            let page = self.bounded(self.inner.peer.list_prompts(Some(params))).await?;
            prompts.extend(page.prompts);
            match page.next_cursor {
                Some(next) => cursor = Some(next),
                None => return Ok(prompts),
            }
        }
        Err(Error::LimitExceeded(format!(
            "MCP server `{}` sent too many pages of prompts",
            self.inner.name
        )))
    }

    /// Fetches a prompt with its arguments filled in.
    pub async fn get_prompt(
        &self,
        name: &str,
        arguments: BTreeMap<String, String>,
    ) -> Result<GetPromptResult> {
        let arguments: Map<String, Value> =
            arguments.into_iter().map(|(k, v)| (k, Value::String(v))).collect();
        let params = GetPromptRequestParams::new(name).with_arguments(arguments);
        self.bounded(self.inner.peer.get_prompt(params)).await
    }

    /// Ends the connection and stops a stdio server. Later requests fail.
    pub async fn close(&self) {
        // The server first: one that ends when its input closes could otherwise
        // leave the programs it started behind.
        let process = self.inner.process.lock().unwrap_or_else(PoisonError::into_inner).take();
        if let Some(process) = process {
            process.kill();
        }
        if let Some(service) = self.inner.service.lock().await.take() {
            let _ = tokio::time::timeout(self.inner.limits.call_timeout, service.cancel()).await;
        }
    }

    async fn bounded<T>(
        &self,
        request: impl Future<Output = std::result::Result<T, rmcp::ServiceError>>,
    ) -> Result<T> {
        let timeout = self.inner.limits.call_timeout;
        match tokio::time::timeout(timeout, request).await {
            Ok(result) => result.map_err(|e| service_error(e, &self.inner.secrets)),
            // Dropping the request tells the server to cancel it.
            Err(_) => Err(Error::Tool(format!("the MCP server did not answer within {timeout:?}"))),
        }
    }
}

fn startup_error(name: &str, reason: &str, stderr: Option<&StderrTail>) -> Error {
    let mut message = format!("MCP server `{name}` could not be started: {reason}");
    if let Some(text) = stderr.map(StderrTail::text).filter(|t| !t.trim().is_empty()) {
        let start = text.len().saturating_sub(STDERR_IN_ERRORS);
        let start = text.ceil_char_boundary(start);
        message.push_str("\nstandard error: ");
        message.push_str(text[start..].trim());
    }
    Error::Transport { message, retryable: false }
}
