//! Callbacks for what a server sends besides answers: log messages, progress
//! and requests for user input, like `langchain_mcp_adapters.callbacks`.

use std::collections::{HashMap, VecDeque};
use std::sync::{Arc, Mutex, PoisonError};

use async_trait::async_trait;
// Sampling and roots are deprecated by SEP-2577 of the protocol, but
// servers still use them and Python supports them.
#[allow(deprecated)]
use rmcp::model::{
    ClientConfig, CreateMessageRequestParams, CreateMessageResult, ElicitRequestParams,
    ElicitResult, ElicitationCapability, ErrorData, ListRootsResult, ProgressNotificationParam,
    ProgressToken, RootsCapabilities,
};
use rmcp::service::{NotificationContext, RequestContext};
use rmcp::{ClientHandler, RoleClient};

/// Where a callback comes from, Python's `CallbackContext`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CallbackContext {
    /// Name of the server.
    pub server_name: String,
    /// The tool being called (its name on the server), when the session or
    /// the progress belongs to one tool call.
    pub tool_name: Option<String>,
}

impl CallbackContext {
    /// The context of a server, outside a tool call.
    pub fn new(server_name: impl Into<String>) -> Self {
        Self { server_name: server_name.into(), tool_name: None }
    }

    /// The context of a call of `tool_name`.
    #[must_use]
    pub fn with_tool(mut self, tool_name: impl Into<String>) -> Self {
        self.tool_name = Some(tool_name.into());
        self
    }
}

/// The parameters of a log message from a server,
/// `notifications/message`.
#[allow(deprecated)]
pub type LoggingMessageNotificationParams = rmcp::model::LoggingMessageNotificationParam;

/// Receives the log messages of a server, Python's `LoggingMessageCallback`.
#[async_trait]
pub trait LoggingMessageCallback: Send + Sync {
    /// Called for every log message.
    async fn on_logging_message(
        &self,
        params: LoggingMessageNotificationParams,
        context: &CallbackContext,
    );
}

/// Receives the progress of tool calls, Python's `ProgressCallback`.
///
/// When it is set, every tool call asks the server for progress (it sends a
/// progress token) and the progress of that call reaches this callback with
/// the call's context.
#[async_trait]
pub trait ProgressCallback: Send + Sync {
    /// Called for every progress notification of a call.
    async fn on_progress(
        &self,
        progress: f64,
        total: Option<f64>,
        message: Option<String>,
        context: &CallbackContext,
    );
}

/// Answers a server's request for user input, Python's
/// `ElicitationCallback`.
///
/// Only when it is set does the client tell servers that it supports
/// elicitation; without it, such a request is refused with the error
/// "Elicitation not supported", as in Python.
#[async_trait]
pub trait ElicitationCallback: Send + Sync {
    /// Asks the user and returns their answer: accepted with content,
    /// declined or cancelled ([`ElicitResult`]), or an error sent back to the
    /// server, Python's `ElicitResult | ErrorData`.
    async fn on_elicitation(
        &self,
        request_context: RequestContext<RoleClient>,
        params: ElicitRequestParams,
        context: &CallbackContext,
    ) -> Result<ElicitResult, ErrorData>;
}

/// Answers a server's `sampling/createMessage` requests: the server asks
/// the client's model for a completion. Python's `sampling_callback`,
/// passed in `session_kwargs`; see [`SessionOptions`](crate::SessionOptions).
///
/// Only when it is set does the client declare the `sampling` capability;
/// without it, such a request is refused with "Sampling not supported".
#[async_trait]
#[allow(deprecated)]
pub trait SamplingCallback: Send + Sync {
    /// Runs the model on the server's messages and returns its answer, or
    /// an error sent back to the server, Python's
    /// `CreateMessageResult | ErrorData`.
    async fn create_message(
        &self,
        request_context: RequestContext<RoleClient>,
        params: CreateMessageRequestParams,
        context: &CallbackContext,
    ) -> Result<CreateMessageResult, ErrorData>;
}

/// Answers a server's `roots/list` requests with the directories and files
/// the server may work on. Python's `list_roots_callback`, passed in
/// `session_kwargs`; see [`SessionOptions`](crate::SessionOptions).
///
/// Only when it is set does the client declare the `roots` capability
/// (with `listChanged`); tell the server about changes with
/// [`McpSession::send_roots_list_changed`](crate::McpSession::send_roots_list_changed).
/// Without it, such a request is refused with "List roots not supported".
#[async_trait]
#[allow(deprecated)]
pub trait ListRootsCallback: Send + Sync {
    /// The current roots, or an error sent back to the server.
    async fn list_roots(
        &self,
        request_context: RequestContext<RoleClient>,
        context: &CallbackContext,
    ) -> Result<ListRootsResult, ErrorData>;
}

/// Callbacks of a client, Python's `Callbacks`.
#[derive(Clone, Default)]
pub struct Callbacks {
    /// Log messages of servers.
    pub on_logging_message: Option<Arc<dyn LoggingMessageCallback>>,
    /// Progress of tool calls.
    pub on_progress: Option<Arc<dyn ProgressCallback>>,
    /// Requests of servers for user input.
    pub on_elicitation: Option<Arc<dyn ElicitationCallback>>,
}

impl std::fmt::Debug for Callbacks {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Callbacks")
            .field("on_logging_message", &self.on_logging_message.is_some())
            .field("on_progress", &self.on_progress.is_some())
            .field("on_elicitation", &self.on_elicitation.is_some())
            .finish()
    }
}

impl Callbacks {
    /// No callbacks.
    pub fn new() -> Self {
        Self::default()
    }

    /// Sets the callback for log messages.
    #[must_use]
    pub fn on_logging_message(mut self, callback: Arc<dyn LoggingMessageCallback>) -> Self {
        self.on_logging_message = Some(callback);
        self
    }

    /// Sets the callback for progress.
    #[must_use]
    pub fn on_progress(mut self, callback: Arc<dyn ProgressCallback>) -> Self {
        self.on_progress = Some(callback);
        self
    }

    /// Sets the callback for requests for user input.
    #[must_use]
    pub fn on_elicitation(mut self, callback: Arc<dyn ElicitationCallback>) -> Self {
        self.on_elicitation = Some(callback);
        self
    }
}

/// How many finished calls keep their progress route. Notifications are
/// handled on their own tasks, so one sent just before a result may be
/// handled after it; it still reaches the callback of its call.
const FINISHED_ROUTES_KEPT: usize = 64;

/// How long progress with an unknown token waits for its call to be
/// registered: `rmcp` chooses the token while sending the request, so the
/// route is added just after.
const UNKNOWN_TOKEN_WAIT: std::time::Duration = std::time::Duration::from_millis(200);

/// Progress callbacks of the calls of one session, by progress token.
#[derive(Default)]
pub(crate) struct ProgressRoutes {
    used: bool,
    routes: HashMap<ProgressToken, (Arc<dyn ProgressCallback>, CallbackContext)>,
    finished: VecDeque<ProgressToken>,
}

pub(crate) type SharedRoutes = Arc<Mutex<ProgressRoutes>>;

/// Sends the progress of the call with `token` to `callback`.
pub(crate) fn add_route(
    routes: &SharedRoutes,
    token: ProgressToken,
    callback: Arc<dyn ProgressCallback>,
    context: CallbackContext,
) {
    let mut routes = routes.lock().unwrap_or_else(PoisonError::into_inner);
    routes.used = true;
    routes.routes.insert(token, (callback, context));
}

/// The route of a token; `None` when no call asked for progress.
fn route(
    routes: &SharedRoutes,
    token: &ProgressToken,
) -> Option<Option<(Arc<dyn ProgressCallback>, CallbackContext)>> {
    let routes = routes.lock().unwrap_or_else(PoisonError::into_inner);
    routes.used.then(|| routes.routes.get(token).cloned())
}

/// Marks a call as finished; the oldest finished routes are forgotten.
pub(crate) fn finish_route(routes: &SharedRoutes, token: ProgressToken) {
    let mut routes = routes.lock().unwrap_or_else(PoisonError::into_inner);
    routes.finished.push_back(token);
    while routes.finished.len() > FINISHED_ROUTES_KEPT {
        if let Some(old) = routes.finished.pop_front() {
            routes.routes.remove(&old);
        }
    }
}

/// The `rmcp` client handler: answers the handshake and passes what the
/// server sends to the callbacks.
pub(crate) struct Handler {
    pub(crate) info: ClientConfig,
    pub(crate) callbacks: Callbacks,
    pub(crate) sampling: Option<Arc<dyn SamplingCallback>>,
    pub(crate) list_roots: Option<Arc<dyn ListRootsCallback>>,
    pub(crate) context: CallbackContext,
    pub(crate) routes: SharedRoutes,
    /// The response cache of a FastMCP client, whose list entries a
    /// list-changed notification evicts.
    pub(crate) cache: Option<Arc<crate::cache::ResponseCache>>,
}

impl Handler {
    /// The handler of a new session. The client's callbacks take precedence
    /// over those of the session options, as in Python's `create_session`;
    /// a capability is declared only with its callback.
    pub(crate) fn new(
        mut info: ClientConfig,
        mut callbacks: Callbacks,
        options: &crate::SessionOptions,
        context: CallbackContext,
    ) -> Self {
        if callbacks.on_logging_message.is_none() {
            callbacks.on_logging_message.clone_from(&options.logging_callback);
        }
        if callbacks.on_elicitation.is_none() {
            callbacks.on_elicitation.clone_from(&options.elicitation_callback);
        }
        if callbacks.on_elicitation.is_some() {
            info.capabilities.elicitation = Some(ElicitationCapability::default());
        }
        if options.sampling_callback.is_some() {
            info.capabilities.sampling =
                Some(options.sampling_capabilities.clone().unwrap_or_default());
        }
        if options.list_roots_callback.is_some() {
            let mut roots = RootsCapabilities::default();
            roots.list_changed = Some(true);
            info.capabilities.roots = Some(roots);
        }
        if let Some(client_info) = &options.client_info {
            info.client_info = client_info.clone();
        }
        Self {
            info,
            callbacks,
            sampling: options.sampling_callback.clone(),
            list_roots: options.list_roots_callback.clone(),
            context,
            routes: SharedRoutes::default(),
            cache: None,
        }
    }
}

#[allow(deprecated)]
impl ClientHandler for Handler {
    async fn create_message(
        &self,
        params: CreateMessageRequestParams,
        context: RequestContext<RoleClient>,
    ) -> Result<CreateMessageResult, ErrorData> {
        match &self.sampling {
            Some(callback) => callback.create_message(context, params, &self.context).await,
            None => Err(ErrorData::invalid_request("Sampling not supported", None)),
        }
    }

    async fn list_roots(
        &self,
        context: RequestContext<RoleClient>,
    ) -> Result<ListRootsResult, ErrorData> {
        match &self.list_roots {
            Some(callback) => callback.list_roots(context, &self.context).await,
            None => Err(ErrorData::invalid_request("List roots not supported", None)),
        }
    }

    async fn create_elicitation(
        &self,
        request: ElicitRequestParams,
        context: RequestContext<RoleClient>,
    ) -> Result<ElicitResult, ErrorData> {
        match &self.callbacks.on_elicitation {
            Some(callback) => callback.on_elicitation(context, request, &self.context).await,
            None => Err(ErrorData::invalid_request("Elicitation not supported", None)),
        }
    }

    async fn on_progress(
        &self,
        params: ProgressNotificationParam,
        _context: NotificationContext<RoleClient>,
    ) {
        let deadline = tokio::time::Instant::now() + UNKNOWN_TOKEN_WAIT;
        let found = loop {
            match route(&self.routes, &params.progress_token) {
                None => return,
                Some(Some(found)) => break found,
                Some(None) if tokio::time::Instant::now() >= deadline => return,
                Some(None) => tokio::time::sleep(std::time::Duration::from_millis(5)).await,
            }
        };
        {
            let (callback, context) = found;
            callback.on_progress(params.progress, params.total, params.message, &context).await;
        }
    }

    #[allow(deprecated)]
    async fn on_logging_message(
        &self,
        params: LoggingMessageNotificationParams,
        _context: NotificationContext<RoleClient>,
    ) {
        if let Some(callback) = &self.callbacks.on_logging_message {
            callback.on_logging_message(params, &self.context).await;
        }
    }

    /// FastMCP's `_evicting_message_handler`: the cached tool list goes.
    async fn on_tool_list_changed(&self, _context: NotificationContext<RoleClient>) {
        if let Some(cache) = &self.cache {
            cache.evict_method("tools/list");
        }
    }

    fn get_info(&self) -> ClientConfig {
        self.info.clone()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Nothing;

    #[async_trait]
    impl ProgressCallback for Nothing {
        async fn on_progress(
            &self,
            _: f64,
            _: Option<f64>,
            _: Option<String>,
            _: &CallbackContext,
        ) {
        }
    }

    #[test]
    fn keeps_a_bounded_number_of_finished_routes() {
        let routes = SharedRoutes::default();
        let tokens: Vec<_> = (0..FINISHED_ROUTES_KEPT + 5)
            .map(|n| {
                let token = ProgressToken(rmcp::model::NumberOrString::Number(n as i64));
                add_route(&routes, token.clone(), Arc::new(Nothing), CallbackContext::new("s"));
                token
            })
            .collect();
        for token in &tokens {
            finish_route(&routes, token.clone());
        }
        let routes = routes.lock().unwrap_or_else(PoisonError::into_inner);
        assert_eq!(routes.routes.len(), FINISHED_ROUTES_KEPT);
        assert!(!routes.routes.contains_key(&tokens[0]));
        assert!(routes.routes.contains_key(&tokens[tokens.len() - 1]));
    }
}
