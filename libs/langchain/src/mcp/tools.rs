//! Python's `langchain.mcp.tools`: MCP tools and results as LangChain
//! values. Results follow `langchain-mcp-adapters`; metadata is grouped
//! under one `mcp` namespace.

use async_trait::async_trait;
use langchain_core::tools::{Tool, ToolCommand, ToolDefinition, ToolResponseFormat, ToolRuntime};
use langchain_core::{ContentBlock, Error, Result};
use langchain_mcp_adapters::rmcp::ServiceError;
use langchain_mcp_adapters::rmcp::model::{CallToolResponse, CallToolResult, ErrorCode};
use langchain_mcp_adapters::{McpClient, McpSession, convert_content_block};
use serde_json::{Map, Value, json};

use super::adapter::McpAdapterClient;
use super::elicitation::{build_responses, elicit_requests, interrupt_payload};

/// JSON-RPC code of a connection closed under a request, the MCP SDK's
/// `CONNECTION_CLOSED`.
const CONNECTION_CLOSED: i32 = -32000;
/// JSON-RPC code of a request that timed out, `REQUEST_TIMEOUT`.
const REQUEST_TIMEOUT: i32 = -32001;
/// JSON-RPC code of a request that needs a URL elicitation,
/// `URL_ELICITATION_REQUIRED`.
const URL_ELICITATION_REQUIRED: i32 = -32042;

/// The artifact of the answer of an MCP tool, Python's `MCPToolArtifact`:
/// `{"structured_content": ...}`.
pub type McpToolArtifact = Value;

/// A tool of an MCP server adapted by [`as_langchain_tool`], Python's
/// `StructuredTool` with `response_format="content_and_artifact"`.
#[derive(Clone)]
pub struct McpAdapterTool {
    definition: ToolDefinition,
    metadata: Option<Map<String, Value>>,
    client: McpAdapterClient,
    drives_interrupts: bool,
}

impl std::fmt::Debug for McpAdapterTool {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("McpAdapterTool")
            .field("definition", &self.definition)
            .field("metadata", &self.metadata)
            .field("drives_interrupts", &self.drives_interrupts)
            .finish_non_exhaustive()
    }
}

/// A failure the model sees as an error answer, Python's `_MCPToolError`.
struct ToolFailure(Vec<ContentBlock>);

/// The outcome of a call that did not return a result.
enum Failure {
    /// Shown to the model.
    Handled(ToolFailure),
    /// Ends the run.
    Raise(Error),
}

impl From<Error> for Failure {
    fn from(error: Error) -> Self {
        Self::Raise(error)
    }
}

/// Python's `_summarize_tool_error`.
fn summarize_tool_error(blocks: &[ContentBlock]) -> String {
    let texts: Vec<&str> = blocks
        .iter()
        .filter_map(|block| match block {
            ContentBlock::Text { text, .. } => Some(text.as_str()),
            _ => None,
        })
        .collect();
    if !texts.is_empty() {
        texts.join("\n")
    } else if !blocks.is_empty() {
        format!(
            "The MCP tool reported an error with no text content ({} non-text content block(s)).",
            blocks.len()
        )
    } else {
        "The MCP tool reported an error with empty content.".to_owned()
    }
}

fn error_command(blocks: Vec<ContentBlock>) -> ToolCommand {
    let blocks = if blocks.is_empty() {
        vec![ContentBlock::text(summarize_tool_error(&blocks))]
    } else {
        blocks
    };
    let mut command = ToolCommand::blocks(blocks);
    command.is_error = true;
    command
}

/// Python's `_convert_call_tool_result`.
fn convert_call_tool_result(result: CallToolResult) -> std::result::Result<ToolCommand, Failure> {
    let blocks =
        result.content.iter().map(convert_content_block).collect::<Result<Vec<ContentBlock>>>()?;
    if result.is_error == Some(true) {
        return Err(Failure::Handled(ToolFailure(blocks)));
    }
    let mut command = ToolCommand::blocks(blocks);
    if let Some(structured) = result.structured_content {
        command.artifact = Some(json!({ "structured_content": structured }));
    }
    Ok(command)
}

fn handled(text: String) -> Failure {
    Failure::Handled(ToolFailure(vec![ContentBlock::text(text)]))
}

fn timed_out(tool_name: &str) -> Failure {
    handled(format!(
        "MCP tool '{tool_name}' timed out. It may still be running on the server, so retrying \
         may repeat its work."
    ))
}

fn unavailable(tool_name: &str, kind: &str) -> Failure {
    handled(format!(
        "MCP tool '{tool_name}' failed with {kind}. The server may be unavailable; retry or \
         continue without it."
    ))
}

/// The HTTP status of a refused request.
fn refused_status(error: &ServiceError) -> Option<u16> {
    use langchain_mcp_adapters::rmcp::transport::streamable_http_client::{
        AuthRequiredError, InsufficientScopeError,
    };
    let ServiceError::TransportSend(error) = error else { return None };
    let mut source: Option<&(dyn std::error::Error + 'static)> = Some(error.error.as_ref());
    while let Some(current) = source {
        if current.downcast_ref::<AuthRequiredError>().is_some() {
            return Some(401);
        }
        if current.downcast_ref::<InsufficientScopeError>().is_some() {
            return Some(403);
        }
        source = current.source();
    }
    None
}

/// Describes a failed call for the model, or raises it, Python's
/// `_call_failure_message`. Only the failure's kind or JSON-RPC code is
/// named, since its text can carry URLs or credentials.
fn service_failure(tool_name: &str, error: ServiceError, session: &McpSession) -> Failure {
    match &error {
        ServiceError::McpError(data) => match data.code {
            ErrorCode(URL_ELICITATION_REQUIRED) => Failure::Raise(Error::Tool(format!(
                "MCP tool '{tool_name}' requires a URL elicitation: {}",
                session.redact(&data.message)
            ))),
            ErrorCode(REQUEST_TIMEOUT) => timed_out(tool_name),
            ErrorCode(CONNECTION_CLOSED) => unavailable(tool_name, "McpError"),
            ErrorCode(code) => {
                handled(format!("MCP tool '{tool_name}' failed with JSON-RPC error {code}."))
            }
        },
        ServiceError::Timeout { .. } => timed_out(tool_name),
        ServiceError::TransportClosed => unavailable(tool_name, "ClosedResourceError"),
        ServiceError::TransportSend(_) => match refused_status(&error) {
            Some(status) => handled(format!(
                "MCP tool '{tool_name}' was refused access by the server (HTTP {status}). \
                 Retrying will not help."
            )),
            None => unavailable(tool_name, "TransportError"),
        },
        _ => Failure::Raise(Error::Tool(format!(
            "MCP tool '{tool_name}' failed: {}",
            session.redact(&error.to_string())
        ))),
    }
}

/// A failure to connect: unavailability is shown to the model,
/// configuration errors end the run.
fn connect_failure(tool_name: &str, error: Error) -> Failure {
    match error {
        Error::Transport { .. } => unavailable(tool_name, "TransportError"),
        Error::Timeout(_) => unavailable(tool_name, "TimeoutError"),
        other => Failure::Raise(other),
    }
}

/// Python's `_normalize_mcp_schema`: keeps open object arguments open.
fn normalize_mcp_schema(schema: &Map<String, Value>) -> Map<String, Value> {
    let mut normalized = schema.clone();
    let Some(Value::Object(properties)) = schema.get("properties") else { return normalized };
    let mut properties = properties.clone();
    for value in properties.values_mut() {
        let Value::Object(property) = value else { continue };
        let is_object = match property.get("type") {
            Some(Value::String(kind)) => kind == "object",
            Some(Value::Array(kinds)) => kinds.iter().any(|k| k == "object"),
            _ => false,
        };
        // Python truthiness of `value.get("properties")`.
        let has_properties = property.get("properties").is_some_and(|p| match p {
            Value::Object(map) => !map.is_empty(),
            Value::Array(items) => !items.is_empty(),
            Value::String(text) => !text.is_empty(),
            Value::Number(n) => n.as_f64().is_some_and(|n| n != 0.0),
            Value::Bool(b) => *b,
            Value::Null => false,
        });
        if is_object
            && !has_properties
            && !property.contains_key("additionalProperties")
            && !property.contains_key("unevaluatedProperties")
        {
            property.insert("additionalProperties".into(), Value::Bool(true));
        }
    }
    normalized.insert("properties".into(), Value::Object(properties));
    normalized
}

fn snake_case(key: &str) -> String {
    let mut out = String::with_capacity(key.len() + 4);
    for c in key.chars() {
        if c.is_ascii_uppercase() {
            out.push('_');
            out.push(c.to_ascii_lowercase());
        } else {
            out.push(c);
        }
    }
    out
}

/// A pydantic `model_dump(exclude_none=True)` of a model serialized with
/// camelCase aliases: snake_case keys and no `None`, nested models (the
/// server's `icons`) included.
fn python_dump(value: Value) -> Value {
    match value {
        Value::Object(fields) => Value::Object(
            fields
                .into_iter()
                .filter(|(_, v)| !v.is_null())
                .map(|(k, v)| (snake_case(&k), python_dump(v)))
                .collect(),
        ),
        Value::Array(items) => Value::Array(items.into_iter().map(python_dump).collect()),
        other => other,
    }
}

/// Python's `_tool_metadata`.
async fn tool_metadata(
    tool: &langchain_mcp_adapters::rmcp::model::Tool,
    client: &McpClient,
) -> Option<Map<String, Value>> {
    let mut tool_meta = Map::new();
    if let Some(annotations) = &tool.annotations {
        let mut dumped = Map::new();
        if let Some(title) = &annotations.title {
            dumped.insert("title".into(), Value::String(title.clone()));
        }
        let hints = [
            ("read_only_hint", annotations.read_only_hint),
            ("destructive_hint", annotations.destructive_hint),
            ("idempotent_hint", annotations.idempotent_hint),
            ("open_world_hint", annotations.open_world_hint),
        ];
        for (key, hint) in hints {
            if let Some(hint) = hint {
                dumped.insert(key.into(), Value::Bool(hint));
            }
        }
        tool_meta.insert("annotations".into(), Value::Object(dumped));
    }
    if let Some(meta) = &tool.meta {
        tool_meta.insert("_meta".into(), serde_json::to_value(meta).unwrap_or(Value::Null));
    }
    let mut mcp = Map::new();
    if !tool_meta.is_empty() {
        mcp.insert("tool".into(), Value::Object(tool_meta));
    }
    let identity = client.server_info().await.and_then(|info| info.server_info.clone());
    if let Some(identity) = identity
        && let Ok(Value::Object(fields)) = serde_json::to_value(identity)
    {
        mcp.insert("server".into(), python_dump(Value::Object(fields)));
    }
    (!mcp.is_empty()).then(|| Map::from_iter([("mcp".to_owned(), Value::Object(mcp))]))
}

/// Converts one MCP tool into a tool for agents, Python's
/// `as_langchain_tool`. The tool calls the MCP tool through `client` on
/// every invocation, connecting it for the call if needed.
///
/// On a client armed by [`McpAdapter`](super::McpAdapter) and connected to
/// a modern server, a call that needs input raises a LangGraph interrupt;
/// see [`elicitation`](super::elicitation). A client with its own handler
/// answers through it.
///
/// A result the server marks as an error, a timeout, a lost connection, a
/// refused credential or a JSON-RPC error answer the call as an error the
/// model sees (naming only the timeout, the failure's kind or the error
/// code). A URL elicitation request, a configuration error and content that
/// cannot be converted end the run.
///
/// # Errors
///
/// For a group, a tool name no member publishes.
pub async fn as_langchain_tool(
    tool: langchain_mcp_adapters::rmcp::model::Tool,
    client: &McpAdapterClient,
) -> Result<McpAdapterTool> {
    super::warn_beta();
    let requesting = match client {
        McpAdapterClient::Group(group) => group.resolve_tool(&tool.name).await?.client,
        McpAdapterClient::Client(client) => client.clone(),
    };
    let modern = match requesting.session().await {
        Some(session) => session.is_modern(),
        None => false,
    };
    let drives_interrupts = requesting.is_armed_for_interrupts() && modern;
    let definition = ToolDefinition {
        name: tool.name.to_string(),
        description: tool.description.as_deref().unwrap_or_default().to_owned(),
        parameters: Value::Object(normalize_mcp_schema(&tool.input_schema)),
    };
    Ok(McpAdapterTool {
        definition,
        metadata: tool_metadata(&tool, &requesting).await,
        client: client.clone(),
        drives_interrupts,
    })
}

impl McpAdapterTool {
    /// Whether calls answer input requests with interrupts.
    pub fn drives_interrupts(&self) -> bool {
        self.drives_interrupts
    }

    async fn route(&self) -> Result<(McpClient, String)> {
        let name = &self.definition.name;
        match &self.client {
            McpAdapterClient::Client(client) => Ok((client.clone(), name.clone())),
            McpAdapterClient::Group(group) => {
                let route = group.resolve_tool(name).await?;
                Ok((route.client, route.upstream_name))
            }
        }
    }

    async fn invoke(
        &self,
        arguments: Option<Map<String, Value>>,
        runtime: &ToolRuntime,
    ) -> std::result::Result<CallToolResult, Failure> {
        let tool_name = &self.definition.name;
        if let Err(error) = self.client.enter().await {
            return Err(connect_failure(tool_name, error));
        }
        let result = async {
            let (member, upstream) = self.route().await?;
            let Some(session) = member.session().await else {
                return Err(unavailable(tool_name, "ClosedResourceError"));
            };
            if self.drives_interrupts {
                self.call_with_interrupts(&session, &upstream, arguments, runtime).await
            } else {
                session
                    .call_tool_driven(&upstream, arguments)
                    .await
                    .map_err(|e| service_failure(tool_name, e, &session))
            }
        }
        .await;
        self.client.exit().await;
        result
    }

    /// Python's `_call_tool_with_interrupts`.
    async fn call_with_interrupts(
        &self,
        session: &McpSession,
        upstream: &str,
        arguments: Option<Map<String, Value>>,
        runtime: &ToolRuntime,
    ) -> std::result::Result<CallToolResult, Failure> {
        let tool_name = &self.definition.name;
        let failure = |e| service_failure(tool_name, e, session);
        let mut response = session
            .call_tool_once(upstream, arguments.clone(), None, None)
            .await
            .map_err(failure)?;
        loop {
            let round = match response {
                CallToolResponse::Complete(result) => return Ok(result),
                CallToolResponse::InputRequired(round) => round,
                _ => return Err(failure(ServiceError::UnexpectedResponse)),
            };
            let requests = round.input_requests.unwrap_or_default();
            if requests.is_empty() {
                return Err(Error::InvalidInput(format!(
                    "The MCP tool '{tool_name}' returned a continuation round with no input \
                     requests. Interrupt-based elicitation only answers elicitation requests, \
                     not long-running work that resumes over several round trips."
                ))
                .into());
            }
            let requests = elicit_requests(&requests, tool_name)?;
            let context = runtime.host::<langgraph::Context>().ok_or_else(|| {
                Error::InvalidInput(
                    "interrupt() needs a graph run: an MCP tool asked for input outside one".into(),
                )
            })?;
            let resume: Value = context.interrupt(interrupt_payload(tool_name, &requests))?;
            let responses = build_responses(&requests, &resume, tool_name)?;
            response = session
                .call_tool_once(upstream, arguments.clone(), Some(responses), round.request_state)
                .await
                .map_err(failure)?;
        }
    }
}

#[async_trait]
impl Tool for McpAdapterTool {
    fn definition(&self) -> &ToolDefinition {
        &self.definition
    }

    /// `{"mcp": {"tool": {"annotations": ..., "_meta": ...}, "server": ...}}`,
    /// or `None` when there is nothing to keep.
    fn metadata(&self) -> Option<&Map<String, Value>> {
        self.metadata.as_ref()
    }

    fn response_format(&self) -> ToolResponseFormat {
        ToolResponseFormat::ContentAndArtifact
    }

    async fn call(&self, args: Value) -> Result<String> {
        let command = self.call_with_runtime(args, ToolRuntime::default()).await?;
        if command.is_error { Err(Error::Tool(command.content)) } else { Ok(command.content) }
    }

    async fn call_with_runtime(&self, args: Value, runtime: ToolRuntime) -> Result<ToolCommand> {
        let arguments = match args {
            Value::Object(map) => Some(map),
            Value::Null => None,
            _ => return Err(Error::InvalidInput("tool arguments must be an object".into())),
        };
        let converted = match self.invoke(arguments, &runtime).await {
            Ok(result) => convert_call_tool_result(result),
            Err(failure) => Err(failure),
        };
        match converted {
            Ok(command) => Ok(command),
            Err(Failure::Handled(ToolFailure(blocks))) => Ok(error_command(blocks)),
            Err(Failure::Raise(error)) => Err(error),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn keeps_open_objects_open() {
        let schema = json!({"type": "object", "properties": {
            "open": {"type": "object"},
            "union": {"type": ["object", "null"]},
            "closed": {"type": "object", "additionalProperties": false},
            "shaped": {"type": "object", "properties": {"a": {}}},
            "text": {"type": "string"},
            "empty_list": {"type": "object", "properties": []},
        }});
        let Value::Object(schema) = schema else { return };
        let normalized = normalize_mcp_schema(&schema);
        let properties = &normalized["properties"];
        assert_eq!(properties["open"]["additionalProperties"], true);
        assert_eq!(properties["union"]["additionalProperties"], true);
        assert_eq!(properties["closed"]["additionalProperties"], false);
        assert!(properties["shaped"].get("additionalProperties").is_none());
        assert!(properties["text"].get("additionalProperties").is_none());
        assert_eq!(properties["empty_list"]["additionalProperties"], true);
    }

    #[test]
    fn dumps_server_identity_like_pydantic() {
        let dumped = python_dump(json!({
            "name": "s", "websiteUrl": "https://s", "title": null,
            "icons": [{"src": "https://s/i.png", "mimeType": "image/png", "sizes": null}],
        }));
        assert_eq!(
            dumped,
            json!({
                "name": "s", "website_url": "https://s",
                "icons": [{"src": "https://s/i.png", "mime_type": "image/png"}],
            })
        );
    }

    #[test]
    fn summarizes_errors_like_python() {
        assert_eq!(summarize_tool_error(&[]), "The MCP tool reported an error with empty content.");
        let image = ContentBlock::text("a");
        assert_eq!(summarize_tool_error(&[image]), "a");
        let command = error_command(Vec::new());
        assert!(command.is_error);
        assert_eq!(command.content, "The MCP tool reported an error with empty content.");
    }
}
