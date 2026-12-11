//! An open connection to one server.

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, PoisonError};

use langchain_core::{Error, Message, Result, SecretString};
use rmcp::model::{
    CallToolRequest, CallToolRequestParams, CallToolResponse, CallToolResult,
    CancelledNotificationParam, ClientCapabilities, ClientConfig, ClientRequest, ContentBlock,
    DiscoverResult, GetPromptRequestParams, GetPromptResult, Implementation, InputResponses,
    ListToolsRequest, ListToolsResult, PaginatedRequestParams, ProgressToken, Prompt,
    PromptMessage, ProtocolVersion, ReadResourceRequestParams, RequestId, RequestMetaObject,
    Resource, Role, ServerCapabilities, ServerPeerInfo, ServerResult,
};
use rmcp::service::{ClientInitializeError, Peer, PeerRequestOptions, RunningService};
use rmcp::{ClientCacheConfig, ClientServiceExt, RoleClient};
use serde_json::{Map, Value};

use crate::cache::ResponseCache;
use crate::callbacks::{
    CallbackContext, Callbacks, Handler, ProgressCallback, SharedRoutes, add_route, finish_route,
};
use crate::config::{AuthChallenge, ConnectMode, Connection, McpAuth, McpLimits};
use crate::convert::{redact, resource_text, service_error, truncate};
use crate::resource::McpBlob;
use crate::stdio::{self, ServerProcess, StderrTail};
use crate::{http, sse, tool};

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
    service: tokio::sync::RwLock<Option<RunningService<RoleClient, Handler>>>,
    routes: SharedRoutes,
    stderr: Option<StderrTail>,
    secrets: Vec<SecretString>,
    limits: McpLimits,
    client_config: ClientConfig,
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
        Self::connect_with_callbacks(name, connection, limits, Callbacks::default(), None).await
    }

    /// Like [`connect`](Self::connect), with callbacks for what the server
    /// sends besides answers: its log messages and requests for user input
    /// reach them with the context of this server and `tool_name`, as in
    /// Python's `create_session` with callbacks; the progress callback is
    /// used by the tools loaded from this session. Elicitation is declared
    /// to the server only when its callback is set.
    ///
    /// The connection's [`SessionOptions`](crate::SessionOptions)
    /// (Python's `session_kwargs`) add sampling, roots, a request deadline
    /// and the client's name; the callbacks given here take precedence over
    /// the logging and elicitation callbacks set there.
    pub async fn connect_with_callbacks(
        name: impl Into<String>,
        connection: &Connection,
        limits: McpLimits,
        callbacks: Callbacks,
        tool_name: Option<&str>,
    ) -> Result<Self> {
        Self::open(name.into(), connection, limits, callbacks, tool_name, None).await
    }

    /// Opens a session whose list-changed notifications evict entries of
    /// `cache`, the response cache of a FastMCP client.
    pub(crate) async fn open(
        name: String,
        connection: &Connection,
        limits: McpLimits,
        callbacks: Callbacks,
        tool_name: Option<&str>,
        cache: Option<Arc<ResponseCache>>,
    ) -> Result<Self> {
        let options = connection.session_kwargs();
        let mut limits = limits;
        if let Some(timeout) = options.read_timeout {
            limits.call_timeout = timeout;
        }
        let config = ClientConfig::new(
            ClientCapabilities::default(),
            Implementation::new("langchain-rust", env!("CARGO_PKG_VERSION")),
        )
        .with_protocol_version(PROTOCOL_VERSION);
        let mut context = CallbackContext::new(name.clone());
        context.tool_name = tool_name.map(str::to_owned);
        // FastMCP treats `"auto"` as `"legacy"` on a transport that cannot
        // serve the modern era (`legacy_only`), the SSE transport.
        let mode = match (&options.mode, connection) {
            (ConnectMode::Auto, Connection::Sse(_)) => ConnectMode::Legacy,
            (mode, _) => mode.clone(),
        };
        let handler = || {
            let mut handler =
                Handler::new(config.clone(), callbacks.clone(), options, context.clone());
            handler.cache.clone_from(&cache);
            handler
        };
        let info = handler();
        // Over Streamable HTTP, a refusal of a later request is answered by
        // the credential provider once the session is open.
        let armed = Arc::new(AtomicBool::new(false));
        let client_config = info.info.clone();
        let mut routes = std::sync::Arc::clone(&info.routes);
        let (service, process, stderr, secrets) = match connection {
            Connection::Stdio(stdio) => {
                let (process, transport, tail) =
                    stdio::spawn(stdio, limits.max_message_bytes, limits.max_stderr_bytes)?;
                let started =
                    tokio::time::timeout(limits.startup_timeout, start(info, transport, &mode));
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
            remote => {
                let mut info = Some(info);
                let mut retried = false;
                loop {
                    let attempt = match info.take() {
                        Some(info) => info,
                        None => {
                            let info = handler();
                            routes = std::sync::Arc::clone(&info.routes);
                            info
                        }
                    };
                    let started = open_remote(&name, attempt, remote, &limits, &mode, &armed);
                    match tokio::time::timeout(limits.startup_timeout, started).await {
                        Ok(Ok(Opened::Service(service, secrets))) => {
                            armed.store(true, Ordering::Release);
                            break (service, None, None, secrets);
                        }
                        Ok(Ok(Opened::Unauthorized(challenge, error))) => {
                            // The authorization flow may wait for a person, so
                            // it is not bounded by the startup deadline.
                            let auth = remote_auth(remote);
                            let renewed = match auth {
                                Some(auth) if !retried => auth.on_unauthorized(&challenge).await?,
                                _ => false,
                            };
                            if !renewed {
                                return Err(error);
                            }
                            retried = true;
                        }
                        Ok(Err(e)) => return Err(e),
                        Err(_) => {
                            let reason = format!("no answer within {:?}", limits.startup_timeout);
                            return Err(startup_error(&name, &reason, None));
                        }
                    }
                }
            }
        };
        // The response cache of a FastMCP client replaces `rmcp`'s own; the
        // MCP SDK's `ClientSession` caches nothing by default.
        service.peer().set_response_cache_config(ClientCacheConfig::disabled()).await;
        let session = Self {
            inner: Arc::new(Inner {
                name,
                peer: service.peer().clone(),
                process: Mutex::new(process),
                service: tokio::sync::RwLock::new(Some(service)),
                routes,
                stderr,
                secrets,
                limits,
                client_config,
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

    /// Lists the tools as `langchain-mcp-adapters`' `_list_all_tools` does:
    /// page after page until a page without a cursor (an empty cursor ends
    /// too), failing after [`McpLimits::max_pages`] pages (Python's 1000
    /// iterations) or beyond [`McpLimits::max_tools`] tools (no bound by
    /// default).
    pub async fn list_tools(&self) -> Result<Vec<rmcp::model::Tool>> {
        let limits = self.inner.limits;
        let mut tools = Vec::new();
        let mut cursor = None;
        for _ in 0..limits.max_pages {
            let page = self.list_tools_page(cursor).await?;
            tools.extend(page.tools);
            if tools.len() > limits.max_tools {
                return Err(Error::LimitExceeded(format!(
                    "MCP server `{}` offers more than {} tools",
                    self.inner.name, limits.max_tools
                )));
            }
            match page.next_cursor.filter(|next| !next.is_empty()) {
                Some(next) => cursor = Some(next),
                None => return Ok(tools),
            }
        }
        Err(Error::LimitExceeded(format!(
            "Reached max of {} iterations while listing tools.",
            limits.max_pages
        )))
    }

    /// Sends one `tools/list` for the page at `cursor`, bypassing every
    /// cache.
    pub async fn list_tools_page(&self, cursor: Option<String>) -> Result<ListToolsResult> {
        let params = PaginatedRequestParams::default().with_cursor(cursor);
        let request = ClientRequest::ListToolsRequest(ListToolsRequest {
            method: Default::default(),
            params: Some(params),
            extensions: Default::default(),
        });
        self.bounded(async {
            match self.inner.peer.send_request(request).await? {
                ServerResult::ListToolsResult(page) => Ok(page),
                _ => Err(rmcp::ServiceError::UnexpectedResponse),
            }
        })
        .await
    }

    /// The tools of this server as agent tools; see [`load_mcp_tools`](crate::load_mcp_tools).
    pub async fn tools(&self, prefix: Option<&str>) -> Result<Vec<tool::McpTool>> {
        crate::load_mcp_tools(self, prefix).await
    }

    /// What the server said about itself in the handshake: protocol
    /// version, capabilities, implementation and instructions, Python's
    /// `InitializeResult` from `get_server_info`.
    pub fn server_info(&self) -> Option<Arc<ServerPeerInfo>> {
        self.inner.peer.peer_info()
    }

    /// The protocol version negotiated with the server, FastMCP's
    /// `Client.protocol_version`.
    pub fn protocol_version(&self) -> Option<ProtocolVersion> {
        self.inner.peer.peer_info().map(|info| info.protocol_version.clone())
    }

    /// Whether the session speaks a modern protocol version (`2026-07-28`
    /// or newer, started with `server/discover`), the era in which a server
    /// may answer a tool call with an `InputRequiredResult`; Python's
    /// `is_version_at_least(version, LATEST_MODERN_VERSION)`.
    pub fn is_modern(&self) -> bool {
        self.protocol_version().is_some_and(|version| !version.has_initialize())
    }

    /// Asks the server for its versions and capabilities with
    /// `server/discover`.
    pub async fn discover(&self) -> Result<DiscoverResult> {
        let version = self.protocol_version().unwrap_or(ProtocolVersion::LATEST);
        let config = &self.inner.client_config;
        let meta = RequestMetaObject::with_client_context(
            version,
            config.client_info.clone(),
            config.capabilities.clone(),
        );
        self.bounded(self.inner.peer.discover(meta)).await
    }

    /// Sends one `tools/call` and returns what the server answered: the
    /// result, or an `InputRequiredResult` asking for input first, like the
    /// MCP SDK's `ClientSession.call_tool(..., allow_input_required=True)`.
    /// `input_responses` and `request_state` answer a previous
    /// `InputRequiredResult`; the state is echoed verbatim.
    ///
    /// The error is `rmcp`'s, so that a caller can tell a JSON-RPC error by
    /// its code; a request without an answer within
    /// [`McpLimits::call_timeout`] is [`rmcp::ServiceError::Timeout`].
    pub async fn call_tool_once(
        &self,
        name: &str,
        arguments: Option<Map<String, Value>>,
        input_responses: Option<InputResponses>,
        request_state: Option<String>,
    ) -> std::result::Result<CallToolResponse, rmcp::ServiceError> {
        let mut params = CallToolRequestParams::new(name.to_owned());
        params.arguments = arguments;
        params.input_responses = input_responses;
        params.request_state = request_state;
        let timeout = self.inner.limits.call_timeout;
        match tokio::time::timeout(timeout, self.inner.peer.call_tool_once(params)).await {
            Ok(result) => result,
            Err(_) => Err(rmcp::ServiceError::Timeout { timeout }),
        }
    }

    /// Calls a tool and answers every `InputRequiredResult` of a modern
    /// server through the session's callbacks (elicitation, sampling,
    /// roots) until the result, as FastMCP's `call_tool` drives the MCP
    /// SDK's input-required loop. The error is `rmcp`'s, as for
    /// [`call_tool_once`](Self::call_tool_once).
    pub async fn call_tool_driven(
        &self,
        name: &str,
        arguments: Option<Map<String, Value>>,
    ) -> std::result::Result<CallToolResult, rmcp::ServiceError> {
        let mut params = CallToolRequestParams::new(name.to_owned());
        params.arguments = arguments;
        let timeout = self.inner.limits.call_timeout;
        let service = self.inner.service.read().await;
        let Some(service) = service.as_ref() else {
            return Err(rmcp::ServiceError::TransportClosed);
        };
        match tokio::time::timeout(timeout, service.call_tool(params)).await {
            Ok(result) => result,
            Err(_) => Err(rmcp::ServiceError::Timeout { timeout }),
        }
    }

    /// Removes credentials of this session from `text`.
    pub fn redact(&self, text: &str) -> String {
        redact(text, &self.inner.secrets)
    }

    /// Calls a tool by its name on the server and returns its result as the
    /// server sent it, like `ClientSession.call_tool` in Python. A result the
    /// server marks as an error is not an `Err`; see
    /// [`convert_call_tool_result`](crate::convert_call_tool_result) for what
    /// a tool makes of it.
    pub async fn call_tool(&self, name: &str, arguments: Value) -> Result<CallToolResult> {
        self.call_tool_with_progress(name, arguments, None).await
    }

    /// Like [`call_tool`](Self::call_tool), and asks the server for progress,
    /// which then reaches `progress` with its context, like Python's
    /// `ClientSession.call_tool(..., progress_callback=...)`.
    pub async fn call_tool_with_progress(
        &self,
        name: &str,
        arguments: Value,
        progress: Option<(Arc<dyn ProgressCallback>, CallbackContext)>,
    ) -> Result<CallToolResult> {
        let arguments = match arguments {
            Value::Object(map) => Some(map),
            Value::Null => None,
            _ => return Err(Error::InvalidInput("tool arguments must be an object".into())),
        };
        let mut params = rmcp::model::CallToolRequestParams::new(name.to_owned());
        params.arguments = arguments;
        let Some((callback, context)) = progress else {
            return self.bounded(self.inner.peer.call_tool(params)).await;
        };
        // `rmcp` gives every request a progress token of its own; the
        // progress of this call is routed by that token.
        let call = async {
            let request = ClientRequest::CallToolRequest(CallToolRequest::new(params));
            let handle =
                self.inner.peer.send_request_with_option(request, PeerRequestOptions::no_options());
            let handle = handle.await?;
            let token = handle.progress_token.clone();
            add_route(&self.inner.routes, token.clone(), callback, context);
            let mut guard = CallGuard {
                peer: &self.inner.peer,
                routes: &self.inner.routes,
                id: Some(handle.id.clone()),
                token: Some(token),
            };
            let response = handle.await_response().await;
            guard.id = None;
            match response? {
                ServerResult::CallToolResult(result) => Ok(result),
                // A result without content.
                ServerResult::EmptyResult(_) => Ok(CallToolResult::default()),
                _ => Err(rmcp::ServiceError::UnexpectedResponse),
            }
        };
        self.bounded(call).await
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

    /// Reads resources as blobs, Python's `load_mcp_resources`: the given
    /// URIs, or every listed resource when `uris` is `None` (templates of
    /// dynamic resources are not listed, so they are left out).
    pub async fn load_resources(&self, uris: Option<&[String]>) -> Result<Vec<McpBlob>> {
        let uris = match uris {
            Some(uris) => uris.to_vec(),
            None => self.list_resources().await?.into_iter().map(|r| r.uri).collect(),
        };
        let mut blobs = Vec::new();
        for uri in uris {
            blobs.extend(self.get_resource(&uri).await?);
        }
        Ok(blobs)
    }

    /// Reads one resource as blobs, Python's `get_mcp_resource`: one blob for
    /// each part, text as it is and binary data decoded.
    pub async fn get_resource(&self, uri: &str) -> Result<Vec<McpBlob>> {
        let params = ReadResourceRequestParams::new(uri);
        let result = self.bounded(self.inner.peer.read_resource(params)).await?;
        result.contents.into_iter().map(|contents| McpBlob::from_contents(uri, contents)).collect()
    }

    /// Fetches a prompt as messages, Python's `load_mcp_prompt`. Only text
    /// is supported, from the user or the assistant.
    pub async fn load_prompt(
        &self,
        name: &str,
        arguments: BTreeMap<String, String>,
    ) -> Result<Vec<Message>> {
        let prompt = self.get_prompt(name, arguments).await?;
        prompt.messages.iter().map(prompt_message).collect()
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

    /// Tells the server that the roots changed, Python's
    /// `ClientSession.send_roots_list_changed`; it then asks for them again
    /// with `roots/list`, answered by the
    /// [`ListRootsCallback`](crate::ListRootsCallback) of the connection's
    /// [`SessionOptions`](crate::SessionOptions).
    pub async fn send_roots_list_changed(&self) -> Result<()> {
        self.bounded(self.inner.peer.notify_roots_list_changed()).await
    }

    /// Ends the connection and stops a stdio server. Later requests fail.
    pub async fn close(&self) {
        // The server first: one that ends when its input closes could otherwise
        // leave the programs it started behind.
        let process = self.inner.process.lock().unwrap_or_else(PoisonError::into_inner).take();
        if let Some(process) = process {
            process.kill();
        }
        if let Some(service) = self.inner.service.write().await.take() {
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

/// Ends the progress route of a call and, if the call was abandoned (its
/// future dropped, as on a timeout), tells the server to cancel it, as
/// `rmcp` does for its own requests.
struct CallGuard<'a> {
    peer: &'a Peer<RoleClient>,
    routes: &'a SharedRoutes,
    id: Option<RequestId>,
    token: Option<ProgressToken>,
}

impl Drop for CallGuard<'_> {
    fn drop(&mut self) {
        if let Some(token) = self.token.take() {
            finish_route(self.routes, token);
        }
        let Some(id) = self.id.take() else { return };
        let Ok(runtime) = tokio::runtime::Handle::try_current() else { return };
        let peer = self.peer.clone();
        runtime.spawn(async move {
            let params = CancelledNotificationParam::new(
                Some(id),
                Some("request abandoned by the caller".to_owned()),
            );
            let _ = peer.notify_cancelled(params).await;
        });
    }
}

/// What an attempt to open a remote session gave.
enum Opened {
    /// The session and the secrets to keep out of error text.
    Service(RunningService<RoleClient, Handler>, Vec<SecretString>),
    /// The server refused the credentials; the error to report if they
    /// cannot be renewed.
    Unauthorized(AuthChallenge, Error),
}

fn remote_auth(connection: &Connection) -> Option<&Arc<dyn McpAuth>> {
    match connection {
        Connection::StreamableHttp(http) => http.auth.as_ref(),
        Connection::Sse(sse) => sse.auth.as_ref(),
        _ => None,
    }
}

fn remote_url(connection: &Connection) -> &str {
    match connection {
        Connection::StreamableHttp(http) => &http.url,
        Connection::Sse(sse) => &sse.url,
        Connection::Websocket(ws) => &ws.url,
        Connection::Stdio(_) => "",
    }
}

/// The HTTP status and `WWW-Authenticate` of a refused handshake.
fn auth_failure(error: &ClientInitializeError) -> Option<(u16, String)> {
    use rmcp::transport::streamable_http_client::{AuthRequiredError, InsufficientScopeError};
    let inner = match error {
        ClientInitializeError::TransportError { error, .. } => error.error.as_ref(),
        ClientInitializeError::LegacyFallbackFailed { fallback, .. } => {
            return auth_failure(fallback);
        }
        _ => return None,
    };
    let mut source: Option<&(dyn std::error::Error + 'static)> = Some(inner);
    while let Some(current) = source {
        if let Some(required) = current.downcast_ref::<AuthRequiredError>() {
            return Some((401, required.www_authenticate_header.clone()));
        }
        if let Some(scope) = current.downcast_ref::<InsufficientScopeError>() {
            return Some((403, scope.www_authenticate_header.clone()));
        }
        source = current.source();
    }
    None
}

/// Starts the session on `transport` as `mode` says. A pinned modern
/// version sends nothing: as FastMCP's `session.adopt(_synthesize_discover(mode))`,
/// the session adopts that version with empty server capabilities.
#[allow(clippy::result_large_err)]
async fn start<T, E, A>(
    handler: Handler,
    transport: T,
    mode: &ConnectMode,
) -> std::result::Result<RunningService<RoleClient, Handler>, ClientInitializeError>
where
    T: rmcp::transport::IntoTransport<RoleClient, E, A>,
    E: std::error::Error + Send + Sync + 'static,
{
    match mode {
        ConnectMode::Version(version) => {
            let info = ServerPeerInfo::new(version.clone(), ServerCapabilities::default());
            Ok(rmcp::service::serve_directly(handler, transport, Some(info)))
        }
        mode => handler.serve_with_lifecycle(transport, mode.lifecycle()).await,
    }
}
/// Connects to a server over the network and completes the handshake.
async fn open_remote(
    name: &str,
    info: Handler,
    connection: &Connection,
    limits: &McpLimits,
    mode: &ConnectMode,
    armed: &Arc<AtomicBool>,
) -> Result<Opened> {
    let auth_of = async |auth: Option<&Arc<dyn McpAuth>>| match auth {
        Some(auth) => auth.headers().await,
        None => Ok(BTreeMap::new()),
    };

    let (started, secrets) = match connection {
        Connection::Stdio(_) => {
            return Err(Error::Config("a stdio server is not reached over the network".into()));
        }
        Connection::StreamableHttp(connection) => {
            let auth = auth_of(connection.auth.as_ref()).await?;
            let secrets = http::secrets(connection.secret_headers.values().chain(auth.values()));
            let transport = http::transport(connection, &auth, limits, Arc::clone(armed))?;
            (start(info, transport, mode).await, secrets)
        }
        Connection::Sse(connection) => {
            let auth = auth_of(connection.auth.as_ref()).await?;
            let secrets = http::secrets(connection.secret_headers.values().chain(auth.values()));
            let transport = match sse::connect(connection, &auth, limits).await {
                Ok(transport) => transport,
                Err(e @ Error::Config(_)) => return Err(e),
                Err(e) => return Err(startup_error(name, &redact(&e.to_string(), &secrets), None)),
            };
            (start(info, transport, mode).await, secrets)
        }
        #[cfg(feature = "websocket")]
        Connection::Websocket(connection) => {
            let transport = match crate::websocket::connect(connection, limits).await {
                Ok(transport) => transport,
                Err(e @ Error::Config(_)) => return Err(e),
                Err(e) => return Err(startup_error(name, &redact(&e.to_string(), &[]), None)),
            };
            (start(info, transport, mode).await, Vec::new())
        }
        #[cfg(not(feature = "websocket"))]
        Connection::Websocket(_) => {
            return Err(Error::Config(
                "WebSocket connections need the `websocket` feature of langchain-mcp-adapters"
                    .into(),
            ));
        }
    };
    match started {
        Ok(service) => Ok(Opened::Service(service, secrets)),
        Err(e) => {
            let error = startup_error(name, &redact(&e.to_string(), &secrets), None);
            match auth_failure(&e) {
                Some((status, www_authenticate)) => {
                    let challenge = AuthChallenge {
                        server_url: remote_url(connection).to_owned(),
                        status,
                        www_authenticate,
                    };
                    Ok(Opened::Unauthorized(challenge, error))
                }
                None => Err(error),
            }
        }
    }
}

/// How a listing reads the client-side response cache (SEP-2549), the MCP
/// SDK's `CacheMode`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum CacheMode {
    /// Serves a cached listing while it is within the server's TTL hint,
    /// `"use"`.
    #[default]
    Use,
    /// Asks the server and repopulates the cache, `"refresh"`.
    Refresh,
    /// Skips the cache entirely, `"bypass"`.
    Bypass,
}

impl CacheMode {
    /// The wire spelling: `use`, `refresh` or `bypass`.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Use => "use",
            Self::Refresh => "refresh",
            Self::Bypass => "bypass",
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

/// Python's `convert_mcp_prompt_message_to_langchain_message`.
fn prompt_message(message: &PromptMessage) -> Result<Message> {
    let ContentBlock::Text(text) = &message.content else {
        let kind = match &message.content {
            ContentBlock::Image(_) => "image",
            ContentBlock::Audio(_) => "audio",
            ContentBlock::Resource(_) => "resource",
            ContentBlock::ResourceLink(_) => "resource_link",
            _ => "unknown",
        };
        return Err(Error::InvalidInput(format!(
            "Unsupported prompt message content type: {kind}"
        )));
    };
    match message.role {
        Role::User => Ok(Message::human(text.text.clone())),
        Role::Assistant => Ok(Message::ai(text.text.clone())),
        #[allow(unreachable_patterns)]
        _ => Err(Error::InvalidInput("Unsupported prompt message role".into())),
    }
}
