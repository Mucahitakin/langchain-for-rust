//! FastMCP's client and client group: one reentrant connection to a server
//! ([`McpClient`], `fastmcp.Client`) and several such clients whose tools
//! are published under one namespace ([`ClientGroup`],
//! `fastmcp.client.group.ClientGroup`). Python's `langchain.mcp` builds on
//! them.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::sync::Arc;
use std::time::Duration;

use async_trait::async_trait;
use futures::future::join_all;
use langchain_core::{Error, Result};
use rmcp::model::{
    CallToolResult, ElicitRequestParams, ElicitResult, ListToolsResult, ServerPeerInfo,
};
use rmcp::service::RequestContext;
use rmcp::{ErrorData, RoleClient};
use serde_json::Value;
use tokio::sync::Mutex;

use crate::cache::{ResponseCache, ResponseCacheConfig};
use crate::callbacks::{CallbackContext, Callbacks, ElicitationCallback};
use crate::config::{ConnectMode, Connection, McpLimits};
use crate::session::{CacheMode, McpSession};

/// How many pages [`McpClient::list_tools`] reads at most, FastMCP's
/// `AUTO_PAGINATION_MAX_PAGES`.
pub const AUTO_PAGINATION_MAX_PAGES: usize = 250;

/// A reentrant connection to one MCP server, FastMCP's `Client`.
///
/// [`enter`](Self::enter) connects on its first call and counts the later
/// ones; [`exit`](Self::exit) closes the session when the count reaches
/// zero, as `async with client:` nests in Python. Requests made while no
/// context is held open a session for themselves and close it after.
/// Clones share the connection, like two references to one Python object;
/// [`new_client`](Self::new_client) makes an independent copy.
///
/// As in FastMCP, the session starts in [`ConnectMode::Auto`] (a
/// `server/discover` probe that falls back to `initialize`) and the
/// client-side response cache is disabled unless
/// [`with_cache`](Self::with_cache) configures one.
#[derive(Clone)]
pub struct McpClient {
    config: Arc<ClientConfig>,
    state: Arc<Mutex<ClientState>>,
}

#[derive(Clone)]
struct ClientConfig {
    name: String,
    connection: Connection,
    mode: ConnectMode,
    limits: McpLimits,
    cache: Option<ResponseCacheConfig>,
    elicitation: Option<Arc<dyn ElicitationCallback>>,
    armed: bool,
}

struct ClientState {
    session: Option<McpSession>,
    depth: usize,
    /// Counts the sessions opened, so that a hold names its session.
    generation: u64,
    /// The sessions each task entered and has not exited yet, newest last,
    /// FastMCP's `_context_session_tasks`. Code that is not a task (the
    /// future a runtime blocks on) holds under `None`.
    holds: HashMap<Option<tokio::task::Id>, Vec<u64>>,
    /// The response cache of this client, FastMCP's `_response_cache`.
    cache: Option<Arc<ResponseCache>>,
}

/// One entry of a client: the task that entered and the session it holds.
#[derive(Debug, Clone, Copy)]
struct Hold {
    task: Option<tokio::task::Id>,
    session: u64,
}

impl std::fmt::Debug for McpClient {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("McpClient")
            .field("name", &self.config.name)
            .field("connection", &self.config.connection)
            .field("limits", &self.config.limits)
            .field("cache", &self.config.cache)
            .field("elicitation_handler", &self.config.elicitation.is_some())
            .finish_non_exhaustive()
    }
}

/// The handler [`McpClient::arm_for_interrupts`] installs: it only declares
/// the elicitation capability, since a modern server's questions are
/// answered from the tool call, Python's `_declare_elicitation_capability`.
struct DeclareElicitation;

#[async_trait]
impl ElicitationCallback for DeclareElicitation {
    async fn on_elicitation(
        &self,
        _request_context: RequestContext<RoleClient>,
        _params: ElicitRequestParams,
        _context: &CallbackContext,
    ) -> std::result::Result<ElicitResult, ErrorData> {
        Err(ErrorData::internal_error(
            "This MCP server asked for input over the legacy server-initiated elicitation path, \
             which interrupt-based elicitation cannot answer. It needs a server that returns its \
             requests as an `InputRequiredResult`, or a pre-built client with your own \
             `elicitation_handler`.",
            None,
        ))
    }
}

impl McpClient {
    /// A client for `connection`, named `name` in errors and callbacks.
    /// Nothing is contacted yet.
    pub fn new(name: impl Into<String>, connection: Connection) -> Self {
        Self::from_config(ClientConfig {
            name: name.into(),
            connection,
            mode: ConnectMode::Auto,
            limits: McpLimits::default(),
            cache: None,
            elicitation: None,
            armed: false,
        })
    }

    fn from_config(config: ClientConfig) -> Self {
        let state = ClientState {
            session: None,
            depth: 0,
            generation: 0,
            holds: HashMap::new(),
            cache: config.cache.clone().map(|cache| Arc::new(ResponseCache::new(cache))),
        };
        Self { config: Arc::new(config), state: Arc::new(Mutex::new(state)) }
    }

    fn configured(&self, change: impl FnOnce(&mut ClientConfig)) -> Self {
        let mut config = (*self.config).clone();
        change(&mut config);
        Self::from_config(config)
    }

    /// Sets how the session starts, FastMCP's `mode`.
    #[must_use]
    pub fn with_mode(self, mode: ConnectMode) -> Self {
        self.configured(|config| config.mode = mode)
    }

    /// Sets the limits, among them the deadline of each request, FastMCP's
    /// `timeout`.
    #[must_use]
    pub fn with_limits(self, limits: McpLimits) -> Self {
        self.configured(|config| config.limits = limits)
    }

    /// Sets the deadline of each request, FastMCP's `timeout`.
    #[must_use]
    pub fn with_timeout(self, timeout: Duration) -> Self {
        self.configured(|config| config.limits.call_timeout = timeout)
    }

    /// Enables the client-side response cache (SEP-2549) with this
    /// configuration, FastMCP's `cache`.
    #[must_use]
    pub fn with_cache(self, cache: ResponseCacheConfig) -> Self {
        self.configured(|config| config.cache = Some(cache))
    }

    /// Answers the server's requests for user input with `callback`,
    /// FastMCP's `elicitation_handler`.
    #[must_use]
    pub fn with_elicitation_callback(self, callback: Arc<dyn ElicitationCallback>) -> Self {
        self.configured(|config| {
            config.elicitation = Some(callback);
            config.armed = false;
        })
    }

    /// A copy with the same configuration and its own, unconnected session,
    /// FastMCP's `Client.new()`.
    #[must_use]
    pub fn new_client(&self) -> Self {
        Self::from_config((*self.config).clone())
    }

    /// A copy that declares the elicitation capability and marks itself as
    /// answering a modern server's questions with an interrupt, Python's
    /// `_arm_for_interrupts` applied to a fresh `client.new()`.
    #[must_use]
    pub fn arm_for_interrupts(&self) -> Self {
        self.configured(|config| {
            config.elicitation = Some(Arc::new(DeclareElicitation));
            config.armed = true;
        })
    }

    /// Whether [`arm_for_interrupts`](Self::arm_for_interrupts) made this
    /// client.
    pub fn is_armed_for_interrupts(&self) -> bool {
        self.config.armed
    }

    /// Whether the client answers requests for user input itself, FastMCP's
    /// `_elicitation_callback is not None`.
    pub fn has_elicitation_handler(&self) -> bool {
        self.config.elicitation.is_some()
    }

    /// Name of the server.
    pub fn name(&self) -> &str {
        &self.config.name
    }

    /// The connection.
    pub fn connection(&self) -> &Connection {
        &self.config.connection
    }

    /// The limits.
    pub fn limits(&self) -> &McpLimits {
        &self.config.limits
    }

    /// Connects on the first call and counts the later ones, `__aenter__`.
    /// The calling task holds the session until its matching
    /// [`exit`](Self::exit).
    pub async fn enter(&self) -> Result<()> {
        self.enter_held().await.map(|_| ())
    }

    /// [`enter`](Self::enter), returning the hold taken: the task and the
    /// session it holds.
    async fn enter_held(&self) -> Result<Hold> {
        let mut state = self.state.lock().await;
        if state.session.is_none() {
            let callbacks = Callbacks {
                on_elicitation: self.config.elicitation.clone(),
                ..Callbacks::default()
            };
            let mut connection = self.config.connection.clone();
            connection.session_kwargs_mut().mode = self.config.mode.clone();
            let session = McpSession::open(
                self.config.name.clone(),
                &connection,
                self.config.limits,
                callbacks,
                None,
                state.cache.clone(),
            )
            .await?;
            state.session = Some(session);
            state.depth = 0;
            state.generation += 1;
        }
        state.depth += 1;
        let hold = Hold { task: tokio::task::try_id(), session: state.generation };
        state.holds.entry(hold.task).or_default().push(hold.session);
        Ok(hold)
    }

    /// Releases a hold another task took, FastMCP's `_exit_context`: the
    /// hold leaves that task and is released as this one's.
    async fn exit_held(&self, hold: Hold) {
        let mut state = self.state.lock().await;
        if let Some(holds) = state.holds.get_mut(&hold.task) {
            if let Some(index) = holds.iter().rposition(|held| *held == hold.session) {
                holds.remove(index);
            }
            if holds.is_empty() {
                state.holds.remove(&hold.task);
            }
        }
        Self::release(&mut state, Some(hold.session)).await;
    }

    /// FastMCP's `_disconnect(held=...)`.
    async fn release(state: &mut ClientState, held: Option<u64>) {
        if held.is_some_and(|held| held != state.generation) {
            return;
        }
        state.depth = state.depth.saturating_sub(1);
        if state.depth == 0
            && let Some(session) = state.session.take()
        {
            session.close().await;
        }
    }

    /// Releases one [`enter`](Self::enter) of the calling task; the last one
    /// closes the session, `__aexit__`. An exit whose hold belongs to a
    /// session that [`close`](Self::close) ended does not release the
    /// session opened since; an exit from a task without a hold releases
    /// one anyway, as in FastMCP.
    pub async fn exit(&self) {
        let mut state = self.state.lock().await;
        let task = tokio::task::try_id();
        let held = match state.holds.get_mut(&task) {
            Some(holds) => {
                let held = holds.pop();
                if holds.is_empty() {
                    state.holds.remove(&task);
                }
                held
            }
            None => None,
        };
        Self::release(&mut state, held).await;
    }

    /// Closes the session whatever the count, FastMCP's `close()`. Holds
    /// taken before stay with the closed session.
    pub async fn close(&self) {
        let mut state = self.state.lock().await;
        state.depth = 0;
        if let Some(session) = state.session.take() {
            session.close().await;
        }
    }

    /// The open session, if connected.
    pub async fn session(&self) -> Option<McpSession> {
        self.state.lock().await.session.clone()
    }

    /// Whether a session is open.
    pub async fn is_connected(&self) -> bool {
        self.state.lock().await.session.is_some()
    }

    /// Runs `f` on the session, connecting for the call if needed.
    pub async fn with_session<T>(
        &self,
        f: impl AsyncFnOnce(&McpSession) -> Result<T>,
    ) -> Result<T> {
        self.enter().await?;
        let session = self.session().await;
        let result = match session {
            Some(session) => f(&session).await,
            None => Err(Error::Transport {
                message: format!("MCP client `{}` is not connected", self.config.name),
                retryable: false,
            }),
        };
        self.exit().await;
        result
    }

    /// The negotiated protocol version, or `None` when disconnected,
    /// FastMCP's `protocol_version`.
    pub async fn protocol_version(&self) -> Option<rmcp::model::ProtocolVersion> {
        self.session().await?.protocol_version()
    }

    /// The server's identity, or `None` when disconnected, FastMCP's
    /// `server_info`.
    pub async fn server_info(&self) -> Option<Arc<ServerPeerInfo>> {
        self.session().await?.server_info()
    }

    /// Lists the tools of the server, FastMCP's `list_tools(cache_mode=...)`
    /// with its default of [`AUTO_PAGINATION_MAX_PAGES`] pages.
    pub async fn list_tools(&self, cache_mode: CacheMode) -> Result<Vec<rmcp::model::Tool>> {
        self.list_tools_with_max_pages(cache_mode, AUTO_PAGINATION_MAX_PAGES).await
    }

    /// Lists the tools reading at most `max_pages` pages, FastMCP's
    /// `list_tools(max_pages=..., cache_mode=...)`: a repeated cursor ends
    /// the listing with a warning; more pages are an error.
    pub async fn list_tools_with_max_pages(
        &self,
        cache_mode: CacheMode,
        max_pages: usize,
    ) -> Result<Vec<rmcp::model::Tool>> {
        self.with_session(async |session| {
            let mut tools = Vec::new();
            let mut cursor: Option<String> = None;
            let mut seen = HashSet::new();
            for _ in 0..max_pages {
                let page = self.list_tools_page(session, cursor.take(), cache_mode).await?;
                tools.extend(page.tools);
                let Some(next) = page.next_cursor else { return Ok(tools) };
                if !seen.insert(next.clone()) {
                    tracing::warn!(
                        "[{}] Server returned duplicate pagination cursor {next:?} for list_tools; \
                         stopping pagination",
                        self.config.name
                    );
                    return Ok(tools);
                }
                cursor = Some(next);
            }
            Err(Error::LimitExceeded(format!(
                "[{}] Reached auto-pagination limit ({max_pages} pages) for list_tools. Use \
                 list_tools_mcp() with cursor for manual pagination, or increase max_pages.",
                self.config.name
            )))
        })
        .await
    }

    /// One page of tools, FastMCP's `list_tools_mcp`: the first page reads
    /// and writes the response cache on a modern connection as `cache_mode`
    /// says; a cursor page always skips it.
    async fn list_tools_page(
        &self,
        session: &McpSession,
        cursor: Option<String>,
        cache_mode: CacheMode,
    ) -> Result<ListToolsResult> {
        const METHOD: &str = "tools/list";
        let cache = self.state.lock().await.cache.clone();
        let version = session.protocol_version();
        let cached = match (cache, version) {
            (Some(cache), Some(version))
                if cursor.is_none()
                    && cache_mode != CacheMode::Bypass
                    && !version.has_initialize() =>
            {
                Some((cache, version))
            }
            _ => None,
        };
        let Some((cache, version)) = cached else {
            return session.list_tools_page(cursor).await;
        };
        if cache_mode == CacheMode::Use
            && let Some(hit) = cache.read(METHOD, "", &version)
            && let Ok(page) = serde_json::from_value::<ListToolsResult>(hit)
        {
            return Ok(page);
        }
        let generation = cache.generation(METHOD, "");
        let page = session.list_tools_page(None).await?;
        if let Ok(value) = serde_json::to_value(&page) {
            cache.write(
                METHOD,
                "",
                &version,
                value,
                page.ttl_ms,
                page.cache_scope,
                generation,
                cache_mode,
            );
        }
        Ok(page)
    }

    /// Calls a tool and returns its result as the server sent it, FastMCP's
    /// `call_tool(..., raise_on_error=False)`.
    pub async fn call_tool(&self, name: &str, arguments: Value) -> Result<CallToolResult> {
        self.with_session(async |session| session.call_tool(name, arguments).await).await
    }
}

/// FastMCP's `RuntimeError` for a group member that is not connected.
fn not_connected(message: String) -> Error {
    Error::Transport { message, retryable: false }
}

/// Where a published tool of a [`ClientGroup`] goes, FastMCP's `ToolRoute`.
#[derive(Debug, Clone)]
pub struct ToolRoute {
    /// The member's name in the group.
    pub server_name: String,
    /// The member that advertised the tool.
    pub client: McpClient,
    /// The tool's name on that server.
    pub upstream_name: String,
}

/// Several clients whose tools are published as `{server}_{tool}` and whose
/// calls are routed back to the client that advertised them, FastMCP's
/// `ClientGroup`. Each member keeps its own transport, session and protocol
/// version; there is no proxy server.
///
/// Entering connects every member concurrently and, if one fails, releases
/// the others. Calls to a known tool need only its own client.
#[derive(Clone)]
pub struct ClientGroup {
    clients: Arc<[(String, McpClient)]>,
    state: Arc<Mutex<GroupState>>,
    route_lock: Arc<Mutex<()>>,
}

#[derive(Default)]
struct GroupState {
    depth: usize,
    /// The members' holds while the group is entered, its exit stack.
    held: Option<Vec<(McpClient, Hold)>>,
    routes: BTreeMap<String, ToolRoute>,
    loaded: bool,
}

impl std::fmt::Debug for ClientGroup {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ClientGroup").field("clients", &self.clients).finish_non_exhaustive()
    }
}

impl ClientGroup {
    /// A group of these clients, in this order.
    ///
    /// # Errors
    ///
    /// [`Error::InvalidInput`] when there is no client, as Python's
    /// `ValueError("ClientGroup requires at least one client")`.
    pub fn new(clients: impl IntoIterator<Item = (impl Into<String>, McpClient)>) -> Result<Self> {
        let clients: Vec<(String, McpClient)> =
            clients.into_iter().map(|(name, client)| (name.into(), client)).collect();
        if clients.is_empty() {
            return Err(Error::InvalidInput("ClientGroup requires at least one client".into()));
        }
        Ok(Self {
            clients: clients.into(),
            state: Arc::new(Mutex::new(GroupState::default())),
            route_lock: Arc::new(Mutex::new(())),
        })
    }

    /// One client per server of an MCP configuration, FastMCP's
    /// `ClientGroup.from_config`.
    ///
    /// # Errors
    ///
    /// See [`new`](Self::new).
    pub fn from_config(
        servers: impl IntoIterator<Item = (impl Into<String>, Connection)>,
    ) -> Result<Self> {
        Self::new(servers.into_iter().map(|(name, connection)| {
            let name = name.into();
            let client = McpClient::new(name.clone(), connection);
            (name, client)
        }))
    }

    /// The members, by name, in order.
    pub fn clients(&self) -> &[(String, McpClient)] {
        &self.clients
    }

    /// Connects every member concurrently on the first call and counts the
    /// later ones. If a member fails, those that connected are released.
    pub async fn enter(&self) -> Result<()> {
        let mut state = self.state.lock().await;
        if state.held.is_none() {
            let results =
                join_all(self.clients.iter().map(|(_, client)| client.enter_held())).await;
            let mut holds = Vec::new();
            let mut failure = None;
            for ((_, client), result) in self.clients.iter().zip(results) {
                match result {
                    Ok(hold) => holds.push((client.clone(), hold)),
                    Err(e) => {
                        failure.get_or_insert(e);
                    }
                }
            }
            if let Some(error) = failure {
                for (client, hold) in holds.into_iter().rev() {
                    client.exit_held(hold).await;
                }
                return Err(error);
            }
            state.held = Some(holds);
        }
        state.depth += 1;
        Ok(())
    }

    /// Releases one [`enter`](Self::enter); the last one releases every
    /// member, from whichever task it runs in, and marks the catalog for
    /// rediscovery while keeping the known routes.
    pub async fn exit(&self) {
        let mut state = self.state.lock().await;
        state.depth = state.depth.saturating_sub(1);
        if state.depth > 0 {
            return;
        }
        let Some(holds) = state.held.take() else { return };
        state.loaded = false;
        // Members exit in the reverse order of their entry, as an exit stack.
        for (client, hold) in holds.into_iter().rev() {
            client.exit_held(hold).await;
        }
    }

    /// Lists every member's tools concurrently and publishes them as
    /// `{server}_{tool}`, refreshing the routes, FastMCP's
    /// `ClientGroup.list_tools` (whose default `cache_mode` is
    /// [`CacheMode::Refresh`]).
    ///
    /// # Errors
    ///
    /// A member's failure, or [`Error::InvalidInput`] when two published
    /// names collide (`Tool name collision: '...'`).
    pub async fn list_tools(&self, cache_mode: CacheMode) -> Result<Vec<rmcp::model::Tool>> {
        self.require_connected().await?;
        let lists =
            join_all(self.clients.iter().map(|(_, client)| client.list_tools(cache_mode))).await;
        let mut routes = BTreeMap::new();
        let mut tools = Vec::new();
        for ((server_name, client), listed) in self.clients.iter().zip(lists) {
            for mut tool in listed? {
                let public_name = format!("{server_name}_{}", tool.name);
                if routes.contains_key(&public_name) {
                    return Err(Error::InvalidInput(format!(
                        "Tool name collision: '{public_name}'"
                    )));
                }
                routes.insert(
                    public_name.clone(),
                    ToolRoute {
                        server_name: server_name.clone(),
                        client: client.clone(),
                        upstream_name: tool.name.to_string(),
                    },
                );
                tool.name = public_name.into();
                tools.push(tool);
            }
        }
        let mut state = self.state.lock().await;
        state.routes = routes;
        state.loaded = true;
        Ok(tools)
    }

    /// FastMCP's `_require_connected`: discovery queries every member.
    async fn require_connected(&self) -> Result<()> {
        let mut disconnected = Vec::new();
        for (name, client) in self.clients.iter() {
            if !client.is_connected().await {
                disconnected.push(format!("'{name}'"));
            }
        }
        if disconnected.is_empty() {
            return Ok(());
        }
        Err(not_connected(format!(
            "ClientGroup clients are not connected: {}",
            disconnected.join(", ")
        )))
    }

    /// The route of a published tool name. An unknown name loads the
    /// catalog once (reading the cache) when it was never loaded, FastMCP's
    /// `resolve_tool`.
    ///
    /// # Errors
    ///
    /// [`Error::InvalidInput`] for a name no member publishes.
    pub async fn resolve_tool(&self, name: &str) -> Result<ToolRoute> {
        let unknown = || {
            Error::InvalidInput(format!(
                "Unknown tool: '{name}'. If servers changed their tools, call list_tools() to \
                 refresh the catalog."
            ))
        };
        {
            let state = self.state.lock().await;
            if let Some(route) = state.routes.get(name).cloned() {
                drop(state);
                // A known route needs only its own client, FastMCP's
                // `_require_route_connected`.
                if !route.client.is_connected().await {
                    return Err(not_connected(format!(
                        "ClientGroup client for server '{}' is not connected",
                        route.server_name
                    )));
                }
                return Ok(route);
            }
            if state.loaded {
                return Err(unknown());
            }
        }
        let _guard = self.route_lock.lock().await;
        let loaded = self.state.lock().await.loaded;
        if !loaded {
            self.list_tools(CacheMode::Use).await?;
        }
        self.state.lock().await.routes.get(name).cloned().ok_or_else(unknown)
    }

    /// Calls a published tool on the member that advertised it, FastMCP's
    /// `ClientGroup.call_tool`.
    pub async fn call_tool(&self, name: &str, arguments: Value) -> Result<CallToolResult> {
        let route = self.resolve_tool(name).await?;
        route.client.call_tool(&route.upstream_name, arguments).await
    }
}
