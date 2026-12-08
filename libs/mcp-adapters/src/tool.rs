//! Tools of a server as agent tools.

use std::borrow::Cow;
use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

use async_trait::async_trait;
use langchain_core::tools::{Tool, ToolCommand, ToolDefinition, ToolResponseFormat, ToolRuntime};
use langchain_core::{Error, Result, SecretString};
use serde_json::{Map, Value};

use crate::McpSession;
use crate::callbacks::{CallbackContext, Callbacks};
use crate::config::{Connection, McpLimits};
use crate::convert::{convert_call_tool_result, definition, sanitize_name};
use crate::interceptor::{
    McpToolCallHandler, McpToolCallRequest, McpToolCallResult, ToolCallInterceptor,
};

/// Separator between the server name and the tool name, as in `server_tool`
/// (Python's `tool_name_prefix`).
pub const PREFIX_SEPARATOR: &str = "_";

/// How tools of a server are loaded, the keyword arguments of Python's
/// `load_mcp_tools`.
#[derive(Clone)]
pub struct McpToolOptions {
    /// Names tools `prefix_name`, Python's `tool_name_prefix` with
    /// `server_name`.
    pub prefix: Option<String>,
    /// Run around every call, the first outermost; see [`ToolCallInterceptor`].
    pub interceptors: Vec<Arc<dyn ToolCallInterceptor>>,
    /// Whether a result the server marks as an error answers the call as an
    /// error the model can react to (the default), or fails the call with
    /// [`Error::Tool`]; Python's `handle_tool_errors`.
    pub handle_tool_errors: bool,
    /// Python's `callbacks`. Every call reports its progress to
    /// [`Callbacks::on_progress`]. A tool that opens a session per call
    /// (see [`load_mcp_tools_from_connection`]) also passes the log messages
    /// and requests for user input of that session to the other callbacks,
    /// with the tool's name in the context; for tools loaded from an open
    /// session, those go to the callbacks the session was opened with.
    pub callbacks: Callbacks,
}

impl Default for McpToolOptions {
    fn default() -> Self {
        Self {
            prefix: None,
            interceptors: Vec::new(),
            handle_tool_errors: true,
            callbacks: Callbacks::default(),
        }
    }
}

impl std::fmt::Debug for McpToolOptions {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("McpToolOptions")
            .field("prefix", &self.prefix)
            .field("interceptors", &self.interceptors.len())
            .field("handle_tool_errors", &self.handle_tool_errors)
            .field("callbacks", &self.callbacks)
            .finish()
    }
}

/// A tool of an MCP server.
///
/// Its calls go either over the session it was loaded from
/// ([`load_mcp_tools`]) or, like the tools of Python's
/// `MultiServerMCPClient.get_tools()`, over a new session opened for each
/// call and closed after it ([`load_mcp_tools_from_connection`]): a stdio
/// server is then started for the call, with the same restrictions, and
/// stopped after it. Calls are bounded by the session's limits.
///
/// Like Python's MCP tools it answers with content and an artifact
/// (`response_format="content_and_artifact"`): through
/// [`Tool::call_with_runtime`], which agents use, the answer carries the
/// server's `structuredContent` as the artifact `{"structured_content": ...}`
/// and is marked as an error when the server says so; see
/// [`convert_call_tool_result`](crate::convert_call_tool_result).
#[derive(Clone)]
pub struct McpTool {
    definition: ToolDefinition,
    metadata: Option<Map<String, Value>>,
    target: Arc<CallTarget>,
    limits: McpLimits,
    interceptors: Arc<[Arc<dyn ToolCallInterceptor>]>,
    handle_tool_errors: bool,
}

impl std::fmt::Debug for McpTool {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("McpTool")
            .field("definition", &self.definition)
            .field("metadata", &self.metadata)
            .field("remote_name", &self.target.tool_name)
            .field("server_name", &self.target.server_name)
            .field("session_per_call", &matches!(self.target.source, Source::Connection { .. }))
            .field("interceptors", &self.interceptors.len())
            .field("handle_tool_errors", &self.handle_tool_errors)
            .finish()
    }
}

impl McpTool {
    /// The tool's name on the server, which may differ from the name the
    /// model sees.
    pub fn remote_name(&self) -> &str {
        &self.target.tool_name
    }

    /// Name of the server.
    pub fn server_name(&self) -> &str {
        &self.target.server_name
    }

    /// The session calls go through, or `None` when each call opens its own.
    pub fn session(&self) -> Option<&McpSession> {
        match &self.target.source {
            Source::Session(session) => Some(session),
            Source::Connection { .. } => None,
        }
    }
}

#[async_trait]
impl Tool for McpTool {
    fn definition(&self) -> &ToolDefinition {
        &self.definition
    }

    /// The tool's annotations and `_meta`, as Python's
    /// `convert_mcp_tool_to_langchain_tool` sets `metadata`: the
    /// annotations `title`, `readOnlyHint`, `destructiveHint`,
    /// `idempotentHint` and `openWorldHint` (`null` when not given) if the
    /// tool has annotations, and `_meta` if it has one; `None` when it has
    /// neither.
    fn metadata(&self) -> Option<&Map<String, Value>> {
        self.metadata.as_ref()
    }

    fn response_format(&self) -> ToolResponseFormat {
        ToolResponseFormat::ContentAndArtifact
    }

    /// The text of the answer. A result marked as an error is
    /// [`Error::Tool`], since plain text cannot carry the mark; the artifact
    /// is dropped. Use [`call_with_runtime`](Tool::call_with_runtime) for
    /// both.
    async fn call(&self, args: Value) -> Result<String> {
        let command = self.call_with_runtime(args, ToolRuntime::default()).await?;
        if command.is_error { Err(Error::Tool(command.content)) } else { Ok(command.content) }
    }

    async fn call_with_runtime(&self, args: Value, runtime: ToolRuntime) -> Result<ToolCommand> {
        let request = McpToolCallRequest {
            name: self.target.tool_name.clone(),
            args,
            server_name: self.target.server_name.clone(),
            headers: None,
            runtime,
        };
        let handler = McpToolCallHandler::new(&self.target, &self.interceptors);
        match handler.call(request).await? {
            McpToolCallResult::Mcp(result) => convert_call_tool_result(
                result,
                self.limits.max_result_bytes,
                self.handle_tool_errors,
            ),
            McpToolCallResult::Command(command) => Ok(command),
        }
    }
}

/// Where the calls of a tool go.
pub(crate) struct CallTarget {
    source: Source,
    server_name: String,
    /// Name of the tool on the server.
    tool_name: String,
    callbacks: Callbacks,
}

enum Source {
    /// An open session.
    Session(McpSession),
    /// A new session for each call.
    Connection { connection: Box<Connection>, limits: McpLimits },
}

impl CallTarget {
    pub(crate) fn server_name(&self) -> &str {
        &self.server_name
    }

    /// The end of the interceptor chain: the call itself, like
    /// `execute_tool` in Python.
    pub(crate) async fn execute(
        &self,
        request: McpToolCallRequest,
    ) -> Result<rmcp::model::CallToolResult> {
        let progress = self.callbacks.on_progress.clone().map(|callback| {
            let context = CallbackContext::new(&self.server_name).with_tool(&self.tool_name);
            (callback, context)
        });
        match &self.source {
            Source::Session(session) => {
                session.call_tool_with_progress(&request.name, request.args, progress).await
            }
            Source::Connection { connection, limits } => {
                let connection = with_headers(connection, request.headers.as_ref());
                let session = McpSession::connect_with_callbacks(
                    &self.server_name,
                    &connection,
                    *limits,
                    self.callbacks.clone(),
                    Some(&self.tool_name),
                )
                .await?;
                let result =
                    session.call_tool_with_progress(&request.name, request.args, progress).await;
                session.close().await;
                result
            }
        }
    }
}

/// The connection with the headers an interceptor set, Python's
/// `{**existing_headers, **modified_headers}` for HTTP and SSE connections.
fn with_headers<'a>(
    connection: &'a Connection,
    headers: Option<&BTreeMap<String, String>>,
) -> Cow<'a, Connection> {
    let Some(headers) = headers else { return Cow::Borrowed(connection) };
    let merge = |plain: &mut BTreeMap<String, String>,
                 secret: &mut BTreeMap<String, SecretString>| {
        for (name, value) in headers {
            plain.retain(|k, _| !k.eq_ignore_ascii_case(name));
            secret.retain(|k, _| !k.eq_ignore_ascii_case(name));
            secret.insert(name.clone(), SecretString::new(value.as_str()));
        }
    };
    match connection {
        Connection::StreamableHttp(http) => {
            let mut http = http.clone();
            merge(&mut http.headers, &mut http.secret_headers);
            Cow::Owned(Connection::StreamableHttp(http))
        }
        Connection::Sse(sse) => {
            let mut sse = sse.clone();
            merge(&mut sse.headers, &mut sse.secret_headers);
            Cow::Owned(Connection::Sse(sse))
        }
        _ => Cow::Borrowed(connection),
    }
}

/// Loads the tools of a server.
///
/// Names are made safe for model providers (characters other than ASCII
/// letters, digits, `_` and `-` become `_`) and, with a `prefix`, become
/// `prefix_name`. As in Python, tools of the same name are all kept (a
/// warning is logged). Names longer than 64 characters and oversized
/// schemas are errors; descriptions are shortened to
/// [`McpLimits::max_description_bytes`](crate::McpLimits::max_description_bytes).
///
/// The tools call over `session`, which must stay open while they are used.
pub async fn load_mcp_tools(session: &McpSession, prefix: Option<&str>) -> Result<Vec<McpTool>> {
    let options = McpToolOptions { prefix: prefix.map(str::to_owned), ..McpToolOptions::default() };
    load(session, &options).await
}

/// Loads the tools of a server with interceptors, callbacks and error
/// handling, like Python's `load_mcp_tools(session, ...)` with its keyword
/// arguments; see [`load_mcp_tools`].
pub async fn load_mcp_tools_with(
    session: &McpSession,
    options: &McpToolOptions,
) -> Result<Vec<McpTool>> {
    load(session, options).await
}

/// Loads the tools of a server without an open session, like Python's
/// `load_mcp_tools(None, connection=..., server_name=...)`: a session is
/// opened to list them and closed, and each call of a tool opens a new
/// session and closes it after the call. See [`load_mcp_tools`] for the
/// names and bounds.
pub async fn load_mcp_tools_from_connection(
    server_name: &str,
    connection: &Connection,
    limits: McpLimits,
    options: &McpToolOptions,
) -> Result<Vec<McpTool>> {
    let session = McpSession::connect_with_callbacks(
        server_name,
        connection,
        limits,
        options.callbacks.clone(),
        None,
    )
    .await?;
    let listed = session.list_tools().await;
    session.close().await;
    let source = || Source::Connection { connection: Box::new(connection.clone()), limits };
    build(server_name, limits, listed?, options, source)
}

/// Python's `metadata` of a converted tool: the annotations (every field,
/// `null` when not given, like pydantic's `model_dump()`) and `_meta`.
fn metadata(tool: &rmcp::model::Tool) -> Option<Map<String, Value>> {
    let mut metadata = Map::new();
    if let Some(annotations) = &tool.annotations {
        let hint = |value: Option<bool>| value.map_or(Value::Null, Value::Bool);
        let title = annotations.title.clone().map_or(Value::Null, Value::String);
        metadata.insert("title".into(), title);
        metadata.insert("readOnlyHint".into(), hint(annotations.read_only_hint));
        metadata.insert("destructiveHint".into(), hint(annotations.destructive_hint));
        metadata.insert("idempotentHint".into(), hint(annotations.idempotent_hint));
        metadata.insert("openWorldHint".into(), hint(annotations.open_world_hint));
    }
    if let Some(meta) = &tool.meta {
        let meta = serde_json::to_value(meta).unwrap_or(Value::Null);
        metadata.insert("_meta".into(), meta);
    }
    (!metadata.is_empty()).then_some(metadata)
}

pub(crate) async fn load(session: &McpSession, options: &McpToolOptions) -> Result<Vec<McpTool>> {
    let listed = session.list_tools().await?;
    build(session.name(), *session.limits(), listed, options, || Source::Session(session.clone()))
}

fn build(
    server_name: &str,
    limits: McpLimits,
    listed: Vec<rmcp::model::Tool>,
    options: &McpToolOptions,
    source: impl Fn() -> Source,
) -> Result<Vec<McpTool>> {
    let interceptors: Arc<[Arc<dyn ToolCallInterceptor>]> = options.interceptors.clone().into();
    let mut seen = BTreeSet::new();
    let mut tools = Vec::new();
    for remote in listed {
        let local = sanitize_name(&remote.name);
        let name = match &options.prefix {
            Some(prefix) => format!("{prefix}{PREFIX_SEPARATOR}{local}"),
            None => local,
        };
        if !seen.insert(name.clone()) {
            tracing::warn!(server = server_name, tool = %name, "MCP server offers more than one tool of this name");
        }
        let definition = definition(name, &remote, &limits)?;
        tools.push(McpTool {
            definition,
            metadata: metadata(&remote),
            target: Arc::new(CallTarget {
                source: source(),
                server_name: server_name.to_owned(),
                tool_name: remote.name.into_owned(),
                callbacks: options.callbacks.clone(),
            }),
            limits,
            interceptors: Arc::clone(&interceptors),
            handle_tool_errors: options.handle_tool_errors,
        });
    }
    Ok(tools)
}
