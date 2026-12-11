//! A client of the [Agent Protocol](https://github.com/langchain-ai/agent-protocol),
//! which LangGraph Platform (LangSmith Deployment) and self-hosted Agent
//! Servers speak, made the way Python's `langgraph_sdk` calls it; and an
//! in-process deployment of agents that speaks it too.
//!
//! Python's `get_client(url=None)` reaches the Agent Server the code runs in,
//! through ASGI transport. There is no such server in Rust: the deployment
//! that takes its place is the one given to [`set_deployment`], for example a
//! [`LocalDeployment`] of agents in this process.

use std::collections::{BTreeMap, HashMap, VecDeque};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError, RwLock};
use std::time::Duration;

use async_trait::async_trait;
use langchain::agents::{Agent, AgentOutcome, Finish};
use langchain::{AiMessage, ContentBlock, Message, ToolCall, ToolMessage, Usage};
use langgraph::{Answers, Input, RunConfig};
use serde_json::{Map, Value, json};

/// A failed request, Python's `langgraph_sdk` errors: an HTTP status of 400
/// or more, with the message the server gave, or a failure to reach it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ApiError {
    /// The HTTP status, if the server answered.
    pub status: Option<u16>,
    /// What went wrong, as Python's `str(error)` shows it.
    pub message: String,
}

impl ApiError {
    fn new(status: Option<u16>, message: impl Into<String>) -> Self {
        Self { status, message: message.into() }
    }
}

impl std::fmt::Display for ApiError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.message)
    }
}

impl std::error::Error for ApiError {}

/// What a request gives back: Python's `Thread`, `Run`, or a list of them.
pub type ApiResult<T = Value> = std::result::Result<T, ApiError>;

/// The arguments of `runs.create`, Python's `RunsClient.create`, with its
/// defaults.
#[derive(Debug, Clone, PartialEq)]
pub struct RunCreate {
    /// The graph name or assistant to run.
    pub assistant_id: String,
    /// The input, such as `{"messages": [...]}`.
    pub input: Option<Value>,
    /// A command, such as `{"resume": ...}`.
    pub command: Option<Value>,
    /// What the run streams, `"values"` by default.
    pub stream_mode: Value,
    /// Whether the run streams subgraphs.
    pub stream_subgraphs: bool,
    /// Whether a late join can see earlier events.
    pub stream_resumable: bool,
    /// The run's config.
    pub config: Option<Value>,
    /// The run's context.
    pub context: Option<Value>,
    /// The run's metadata.
    pub metadata: Option<Value>,
    /// Called when the run finishes.
    pub webhook: Option<String>,
    /// What happens when the thread is busy: `reject`, `interrupt`,
    /// `rollback` or `enqueue`.
    pub multitask_strategy: Option<String>,
    /// Headers of this request only.
    pub headers: BTreeMap<String, String>,
}

impl RunCreate {
    /// A run of `assistant_id` with Python's defaults.
    pub fn new(assistant_id: impl Into<String>) -> Self {
        Self {
            assistant_id: assistant_id.into(),
            input: None,
            command: None,
            stream_mode: Value::String("values".into()),
            stream_subgraphs: false,
            stream_resumable: false,
            config: None,
            context: None,
            metadata: None,
            webhook: None,
            multitask_strategy: None,
            headers: BTreeMap::new(),
        }
    }

    /// The request body, as the SDK sends it: unset fields left out.
    pub fn payload(&self) -> Value {
        let mut payload = Map::new();
        let mut put = |key: &str, value: Option<Value>| {
            if let Some(value) = value.filter(|value| !value.is_null()) {
                payload.insert(key.to_owned(), value);
            }
        };
        put("input", self.input.clone());
        put("command", self.command.clone().map(drop_nulls));
        put("stream_mode", Some(self.stream_mode.clone()));
        put("stream_subgraphs", Some(Value::Bool(self.stream_subgraphs)));
        put("stream_resumable", Some(Value::Bool(self.stream_resumable)));
        put("config", self.config.clone());
        put("context", self.context.clone());
        put("metadata", self.metadata.clone());
        put("assistant_id", Some(Value::String(self.assistant_id.clone())));
        put("webhook", self.webhook.clone().map(Value::String));
        put("multitask_strategy", self.multitask_strategy.clone().map(Value::String));
        Value::Object(payload)
    }
}

fn drop_nulls(value: Value) -> Value {
    match value {
        Value::Object(map) => {
            Value::Object(map.into_iter().filter(|(_, v)| !v.is_null()).collect())
        }
        other => other,
    }
}

/// The arguments of `threads.search`, Python's `ThreadsClient.search`.
#[derive(Debug, Clone, PartialEq)]
pub struct ThreadSearch {
    /// Only these threads.
    pub ids: Vec<String>,
    /// How many, 10 by default.
    pub limit: usize,
    /// How many to skip.
    pub offset: usize,
    /// Only these fields of each thread.
    pub select: Vec<String>,
    /// Values to read out of each thread, by alias, such as
    /// `{"last_message": "values.messages[-1]"}`, returned as `extracted`.
    pub extract: Map<String, Value>,
}

impl ThreadSearch {
    /// The request body, as the SDK sends it.
    pub fn payload(&self) -> Value {
        let mut payload = Map::new();
        payload.insert("limit".into(), self.limit.into());
        payload.insert("offset".into(), self.offset.into());
        if !self.ids.is_empty() {
            payload.insert("ids".into(), json!(self.ids));
        }
        if !self.select.is_empty() {
            payload.insert("select".into(), json!(self.select));
        }
        if !self.extract.is_empty() {
            payload.insert("extract".into(), Value::Object(self.extract.clone()));
        }
        Value::Object(payload)
    }
}

/// The calls of the Agent Protocol that async subagents make, Python's
/// `LangGraphClient.threads` and `.runs`.
#[async_trait]
pub trait AgentProtocol: Send + Sync {
    /// `threads.create(metadata=...)`: a new thread.
    async fn create_thread(&self, metadata: Map<String, Value>) -> ApiResult;
    /// `threads.get(thread_id)`: a thread with its values.
    async fn get_thread(&self, thread_id: &str) -> ApiResult;
    /// `threads.search(...)`: a list of threads.
    async fn search_threads(&self, search: &ThreadSearch) -> ApiResult;
    /// `runs.create(thread_id, ...)`: a run on a thread, started or queued.
    async fn create_run(&self, thread_id: &str, run: &RunCreate) -> ApiResult;
    /// `runs.get(thread_id, run_id)`.
    async fn get_run(&self, thread_id: &str, run_id: &str) -> ApiResult;
    /// `runs.list(thread_id, limit=...)`: the newest runs first.
    async fn list_runs(&self, thread_id: &str, limit: usize) -> ApiResult;
    /// `runs.cancel(thread_id, run_id)`, without waiting and with the action
    /// `interrupt`.
    async fn cancel_run(&self, thread_id: &str, run_id: &str) -> ApiResult<()>;
}

static DEPLOYMENT: RwLock<Option<Arc<dyn AgentProtocol>>> = RwLock::new(None);

/// Makes `deployment` the one this process runs in, which Python reaches with
/// `get_client(url=None)`: async subagents without a `url` run there, and a
/// deep agent that one of them started wakes its parent through it. `None`
/// forgets it.
pub fn set_deployment(deployment: Option<Arc<dyn AgentProtocol>>) {
    *DEPLOYMENT.write().unwrap_or_else(PoisonError::into_inner) = deployment;
}

/// The deployment given to [`set_deployment`].
pub(crate) fn deployment() -> ApiResult<Arc<dyn AgentProtocol>> {
    DEPLOYMENT.read().unwrap_or_else(PoisonError::into_inner).clone().ok_or_else(|| {
        ApiError::new(
            None,
            "there is no Agent Server in this process: give the subagent a `url`, or register \
             a deployment with `set_deployment`",
        )
    })
}

/// Python's `RESERVED_HEADERS`.
const RESERVED_HEADERS: [&str; 1] = ["x-api-key"];

/// Python's `_get_api_key()`: `LANGGRAPH_API_KEY`, `LANGSMITH_API_KEY` or
/// `LANGCHAIN_API_KEY`, without surrounding spaces and quotes.
fn api_key() -> Option<String> {
    ["LANGGRAPH", "LANGSMITH", "LANGCHAIN"].iter().find_map(|prefix| {
        let value = std::env::var(format!("{prefix}_API_KEY")).ok()?;
        let value = value.trim().trim_matches('"').trim_matches('\'').to_owned();
        Some(value).filter(|value| !value.is_empty())
    })
}

/// An Agent Protocol server reached over HTTP, Python's `get_client(url=...)`.
#[derive(Debug, Clone)]
pub struct LangGraphClient {
    base: String,
    http: reqwest::Client,
}

/// Connects to the server at `url` with these extra headers, as Python's
/// `get_client(url=url, headers=headers)`: requests carry a `User-Agent`,
/// the headers, and an `x-api-key` from `LANGGRAPH_API_KEY`,
/// `LANGSMITH_API_KEY` or `LANGCHAIN_API_KEY`; they time out after 5 seconds
/// of connecting and 300 of reading or writing, and failed connections are
/// tried 5 more times. `x-api-key` cannot be one of the headers.
pub fn get_client(url: &str, headers: &BTreeMap<String, String>) -> ApiResult<LangGraphClient> {
    for reserved in RESERVED_HEADERS {
        if headers.contains_key(reserved) {
            return Err(ApiError::new(None, format!("Cannot set reserved header '{reserved}'")));
        }
    }
    let mut all = reqwest::header::HeaderMap::new();
    let mut add = |name: &str, value: &str| -> ApiResult<()> {
        let name = reqwest::header::HeaderName::from_bytes(name.as_bytes())
            .map_err(|e| ApiError::new(None, format!("invalid header name {name:?}: {e}")))?;
        let value = reqwest::header::HeaderValue::from_str(value)
            .map_err(|e| ApiError::new(None, format!("invalid value of header {name}: {e}")))?;
        all.insert(name, value);
        Ok(())
    };
    add("user-agent", concat!("langgraph-sdk-rs/", env!("CARGO_PKG_VERSION")))?;
    for (name, value) in headers {
        add(name, value)?;
    }
    if let Some(key) = api_key() {
        add("x-api-key", &key)?;
    }
    let http = reqwest::Client::builder()
        .default_headers(all)
        .connect_timeout(Duration::from_secs(5))
        .read_timeout(Duration::from_secs(300))
        .build()
        .map_err(|e| ApiError::new(None, e.to_string()))?;
    Ok(LangGraphClient { base: url.trim_end_matches('/').to_owned(), http })
}

/// Python's `_quote_path_param`: `quote(value, safe="")`, with segments made
/// only of dots encoded too.
fn quote(value: &str) -> String {
    let mut quoted = String::with_capacity(value.len());
    for byte in value.bytes() {
        if byte.is_ascii_alphanumeric() || matches!(byte, b'_' | b'.' | b'-' | b'~') {
            quoted.push(char::from(byte));
        } else {
            quoted.push_str(&format!("%{byte:02X}"));
        }
    }
    if !quoted.is_empty() && quoted.bytes().all(|b| b == b'.') {
        return "%2E".repeat(quoted.len());
    }
    quoted
}

/// Python's `_extract_error_message`.
fn error_message(body: &Value, fallback: String) -> String {
    let text = |object: &Map<String, Value>, keys: &[&str]| {
        keys.iter()
            .find_map(|key| object.get(*key).and_then(Value::as_str).filter(|t| !t.is_empty()))
            .map(str::to_owned)
    };
    let Value::Object(object) = body else { return fallback };
    if let Some(found) = text(object, &["message", "detail", "error"]) {
        return found;
    }
    if let Some(Value::Object(inner)) = object.get("error")
        && let Some(found) = text(inner, &["message", "detail"])
    {
        return found;
    }
    fallback
}

impl LangGraphClient {
    async fn request(
        &self,
        method: reqwest::Method,
        path: &str,
        query: &[(&str, String)],
        body: Option<&Value>,
        headers: &BTreeMap<String, String>,
    ) -> ApiResult {
        let mut url = format!("{}{path}", self.base);
        if !query.is_empty() {
            let pairs: Vec<String> =
                query.iter().map(|(key, value)| format!("{key}={}", quote(value))).collect();
            url = format!("{url}?{}", pairs.join("&"));
        }
        let body = body
            .map(serde_json::to_vec)
            .transpose()
            .map_err(|e| ApiError::new(None, e.to_string()))?;
        // httpx's `AsyncHTTPTransport(retries=5)`: only failed connections are
        // tried again, after 0, 0.5, 1, 2 and 4 seconds.
        let mut attempt = 0;
        let response = loop {
            let mut request = self.http.request(method.clone(), &url);
            if let Some(body) = &body {
                request = request.header("content-type", "application/json").body(body.clone());
            }
            for (name, value) in headers {
                request = request.header(name.as_str(), value.as_str());
            }
            match request.send().await {
                Ok(response) => break response,
                Err(error) if error.is_connect() && attempt < 5 => {
                    if attempt > 0 {
                        let delay = 0.5 * f64::from(1_u32 << (attempt - 1));
                        tokio::time::sleep(Duration::from_secs_f64(delay)).await;
                    }
                    attempt += 1;
                }
                Err(error) => return Err(ApiError::new(None, error.to_string())),
            }
        };
        let status = response.status();
        let bytes = response.bytes().await.map_err(|e| ApiError::new(None, e.to_string()))?;
        let decoded =
            if bytes.is_empty() {
                None
            } else {
                Some(serde_json::from_slice(&bytes).unwrap_or_else(|_| {
                    Value::String(String::from_utf8_lossy(&bytes).into_owned())
                }))
            };
        if status.as_u16() >= 400 {
            let reason = status.canonical_reason().unwrap_or("HTTP Error");
            let fallback = format!("{} {reason}", status.as_u16());
            let message = error_message(decoded.as_ref().unwrap_or(&Value::Null), fallback);
            return Err(ApiError::new(Some(status.as_u16()), message));
        }
        match decoded {
            Some(Value::String(text)) => Err(ApiError::new(
                Some(status.as_u16()),
                format!("the server did not answer with JSON: {text}"),
            )),
            other => Ok(other.unwrap_or(Value::Null)),
        }
    }
}

#[async_trait]
impl AgentProtocol for LangGraphClient {
    async fn create_thread(&self, metadata: Map<String, Value>) -> ApiResult {
        let mut payload = Map::new();
        if !metadata.is_empty() {
            payload.insert("metadata".into(), Value::Object(metadata));
        }
        let payload = Value::Object(payload);
        self.request(reqwest::Method::POST, "/threads", &[], Some(&payload), &BTreeMap::new()).await
    }

    async fn get_thread(&self, thread_id: &str) -> ApiResult {
        let path = format!("/threads/{}", quote(thread_id));
        self.request(reqwest::Method::GET, &path, &[], None, &BTreeMap::new()).await
    }

    async fn search_threads(&self, search: &ThreadSearch) -> ApiResult {
        let payload = search.payload();
        let none = BTreeMap::new();
        self.request(reqwest::Method::POST, "/threads/search", &[], Some(&payload), &none).await
    }

    async fn create_run(&self, thread_id: &str, run: &RunCreate) -> ApiResult {
        let path = format!("/threads/{}/runs", quote(thread_id));
        let payload = run.payload();
        self.request(reqwest::Method::POST, &path, &[], Some(&payload), &run.headers).await
    }

    async fn get_run(&self, thread_id: &str, run_id: &str) -> ApiResult {
        let path = format!("/threads/{}/runs/{}", quote(thread_id), quote(run_id));
        self.request(reqwest::Method::GET, &path, &[], None, &BTreeMap::new()).await
    }

    async fn list_runs(&self, thread_id: &str, limit: usize) -> ApiResult {
        let path = format!("/threads/{}/runs", quote(thread_id));
        let query = [("limit", limit.to_string()), ("offset", "0".to_owned())];
        self.request(reqwest::Method::GET, &path, &query, None, &BTreeMap::new()).await
    }

    async fn cancel_run(&self, thread_id: &str, run_id: &str) -> ApiResult<()> {
        let path = format!("/threads/{}/runs/{}/cancel", quote(thread_id), quote(run_id));
        let query = [("wait", "0".to_owned()), ("action", "interrupt".to_owned())];
        self.request(reqwest::Method::POST, &path, &query, None, &BTreeMap::new()).await?;
        Ok(())
    }
}

/// The time as the Agent Server and the task records show it,
/// `YYYY-MM-DDTHH:MM:SSZ` in UTC.
pub(crate) fn utc_now() -> String {
    let seconds = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |elapsed| elapsed.as_secs());
    let days = i64::try_from(seconds / 86_400).unwrap_or(0);
    let rest = seconds % 86_400;
    // Howard Hinnant's `civil_from_days`.
    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z - era * 146_097;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let day = doy - (153 * mp + 2) / 5 + 1;
    let month = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = yoe + era * 400 + i64::from(month <= 2);
    format!(
        "{year:04}-{month:02}-{day:02}T{:02}:{:02}:{:02}Z",
        rest / 3600,
        rest % 3600 / 60,
        rest % 60
    )
}

/// A message as Python's `BaseMessage.model_dump()` gives it, without its
/// `artifact`; the server and Python clients read this.
pub fn message_to_python(message: &Message) -> Value {
    let content = |blocks: &[ContentBlock]| -> Value {
        let values: Vec<Value> =
            blocks.iter().filter_map(|block| serde_json::to_value(block).ok()).collect();
        match values.as_slice() {
            [] => Value::String(String::new()),
            [only] if is_plain_text(only) => only["text"].clone(),
            _ => Value::Array(values),
        }
    };
    let base = |content: Value,
                kwargs: &Map<String, Value>,
                metadata: &Map<String, Value>,
                kind: &str,
                name: Option<&str>,
                id: Option<&str>| {
        json!({
            "content": content,
            "additional_kwargs": kwargs,
            "response_metadata": metadata,
            "type": kind,
            "name": name,
            "id": id,
        })
    };
    match message {
        Message::System {
            content: text,
            content_blocks,
            list_content,
            name,
            id,
            additional_kwargs,
            response_metadata,
        } => {
            let content = if content_blocks.is_empty() && !list_content {
                Value::String(text.clone())
            } else {
                self::content_blocks(content_blocks)
            };
            base(
                content,
                additional_kwargs,
                response_metadata,
                "system",
                name.as_deref(),
                id.as_deref(),
            )
        }
        Message::Human { content: blocks, name, id, additional_kwargs, response_metadata } => base(
            content(blocks),
            additional_kwargs,
            response_metadata,
            "human",
            name.as_deref(),
            id.as_deref(),
        ),
        Message::Ai(reply) => {
            let (calls, rest): (Vec<&ContentBlock>, Vec<&ContentBlock>) =
                reply.content.iter().partition(|block| {
                    matches!(
                        block,
                        ContentBlock::ToolCall(_) | ContentBlock::InvalidToolCall { .. }
                    )
                });
            let rest: Vec<ContentBlock> = rest.into_iter().cloned().collect();
            let mut value = base(
                content(&rest),
                &reply.additional_kwargs,
                &reply.response_metadata,
                "ai",
                reply.name.as_deref(),
                reply.id.as_deref(),
            );
            let mut tool_calls = Vec::new();
            let mut invalid = Vec::new();
            for block in calls {
                match block {
                    ContentBlock::ToolCall(call) => tool_calls.push(json!({
                        "name": call.name, "args": call.args, "id": call.id, "type": "tool_call",
                    })),
                    ContentBlock::InvalidToolCall { id, name, args, error, .. } => {
                        invalid.push(json!({
                            "name": name, "args": args, "id": id, "error": error,
                            "type": "invalid_tool_call",
                        }))
                    }
                    _ => {}
                }
            }
            value["tool_calls"] = Value::Array(tool_calls);
            value["invalid_tool_calls"] = Value::Array(invalid);
            value["usage_metadata"] = reply.usage.as_ref().map_or(Value::Null, usage_to_python);
            value
        }
        Message::Tool(result) => {
            let content = if !result.is_multimodal() {
                Value::String(result.content.clone())
            } else {
                content_blocks(&result.content_blocks)
            };
            let mut value = base(
                content,
                &result.additional_kwargs,
                &result.response_metadata,
                "tool",
                Some(&result.name),
                result.id.as_deref(),
            );
            value["tool_call_id"] = Value::String(result.tool_call_id.clone());
            value["status"] =
                Value::String(if result.is_error { "error" } else { "success" }.into());
            value
        }
        Message::Remove(remove) => json!({"type": "remove", "id": remove.id, "content": ""}),
    }
}

fn content_blocks(blocks: &[ContentBlock]) -> Value {
    Value::Array(blocks.iter().filter_map(|block| serde_json::to_value(block).ok()).collect())
}

fn is_plain_text(block: &Value) -> bool {
    block.as_object().is_some_and(|object| {
        object.len() == 2
            && object.get("type") == Some(&json!("text"))
            && object["text"].is_string()
    })
}

fn usage_to_python(usage: &Usage) -> Value {
    json!({
        "input_tokens": usage.input_tokens,
        "output_tokens": usage.output_tokens,
        "total_tokens": usage.total_tokens,
    })
}

/// Content as a list of blocks: a string is one text block, and strings in a
/// list are text blocks too.
fn blocks_from_python(content: Option<&Value>) -> Vec<ContentBlock> {
    match content {
        None | Some(Value::Null) => Vec::new(),
        Some(Value::String(text)) if text.is_empty() => Vec::new(),
        Some(Value::String(text)) => vec![ContentBlock::text(text.clone())],
        Some(Value::Array(items)) => items
            .iter()
            .filter_map(|item| match item {
                Value::String(text) => Some(ContentBlock::text(text.clone())),
                other => serde_json::from_value(other.clone()).ok(),
            })
            .collect(),
        Some(other) => vec![ContentBlock::text(other.to_string())],
    }
}

/// A message from the JSON of another process, Python's `convert_to_messages`
/// for a dict: `{"role": "user", "content": ...}`, a `model_dump()` with
/// `type`, or this crate's own JSON. `None` for anything else.
pub fn message_from_python(value: &Value) -> Option<Message> {
    let object = value.as_object()?;
    let kind = object.get("type").or_else(|| object.get("role"))?.as_str()?;
    let map = |key: &str| object.get(key).and_then(Value::as_object).cloned().unwrap_or_default();
    let text = |key: &str| object.get(key).and_then(Value::as_str).map(str::to_owned);
    // This crate's JSON keeps the role and content blocks as they are.
    if object.contains_key("role")
        && matches!(kind, "human" | "ai" | "system" | "tool" | "remove")
        && let Ok(message) = serde_json::from_value::<Message>(value.clone())
    {
        return Some(message);
    }
    let content = blocks_from_python(object.get("content"));
    // A list stays one (`[]` included); a string is plain text.
    let list = object.get("content").is_some_and(Value::is_array);
    let message = match kind {
        "human" | "user" => Message::Human {
            content,
            name: text("name"),
            id: text("id"),
            additional_kwargs: map("additional_kwargs"),
            response_metadata: map("response_metadata"),
        },
        "ai" | "assistant" => {
            let mut content = content;
            for call in object.get("tool_calls").and_then(Value::as_array).into_iter().flatten() {
                let id = call.get("id").and_then(Value::as_str).unwrap_or_default().to_owned();
                if content.iter().any(|b| matches!(b, ContentBlock::ToolCall(c) if c.id == id)) {
                    continue;
                }
                let name = call.get("name").and_then(Value::as_str).unwrap_or_default().to_owned();
                let args = call.get("args").cloned().unwrap_or_else(|| json!({}));
                content.push(ContentBlock::ToolCall(ToolCall {
                    extras: Default::default(),
                    id,
                    name,
                    args,
                }));
            }
            Message::Ai(AiMessage {
                content,
                id: text("id"),
                name: text("name"),
                additional_kwargs: map("additional_kwargs"),
                response_metadata: map("response_metadata"),
                ..AiMessage::default()
            })
        }
        "system" | "developer" => {
            let plain = content.iter().all(|b| matches!(b, ContentBlock::Text { .. }));
            let joined = content.iter().filter_map(ContentBlock::as_text).collect::<String>();
            Message::System {
                content: joined,
                content_blocks: if plain && !list { Vec::new() } else { content },
                list_content: list,
                name: text("name"),
                id: text("id"),
                additional_kwargs: map("additional_kwargs"),
                response_metadata: map("response_metadata"),
            }
        }
        "tool" => {
            let plain = content.iter().all(|b| matches!(b, ContentBlock::Text { .. }));
            let joined = content.iter().filter_map(ContentBlock::as_text).collect::<String>();
            Message::Tool(ToolMessage {
                tool_call_id: text("tool_call_id").unwrap_or_default(),
                name: text("name").unwrap_or_default(),
                content: joined,
                content_blocks: if plain && !list { Vec::new() } else { content },
                list_content: list,
                is_error: text("status").as_deref() == Some("error"),
                artifact: None,
                id: text("id"),
                additional_kwargs: map("additional_kwargs"),
                response_metadata: map("response_metadata"),
            })
        }
        "remove" => Message::remove(text("id")?),
        _ => return None,
    };
    Some(message)
}

fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(PoisonError::into_inner)
}

struct LocalThread {
    metadata: Map<String, Value>,
    status: String,
    values: Value,
    interrupts: Value,
    /// Its runs, oldest first.
    runs: Vec<String>,
    /// The run working now.
    active: Option<String>,
    /// Runs waiting for the active one, in order.
    queue: VecDeque<String>,
    created_at: String,
    updated_at: String,
}

struct LocalRun {
    thread_id: String,
    assistant_id: String,
    status: String,
    run: RunCreate,
    error: Option<String>,
    handle: Option<tokio::task::JoinHandle<()>>,
    created_at: String,
    updated_at: String,
}

#[derive(Default)]
struct LocalState {
    threads: HashMap<String, LocalThread>,
    runs: HashMap<String, LocalRun>,
}

struct LocalInner {
    graphs: BTreeMap<String, Agent>,
    state: Mutex<LocalState>,
}

impl Drop for LocalInner {
    /// Runs do not outlive the deployment.
    fn drop(&mut self) {
        for run in lock(&self.state).runs.values_mut() {
            if let Some(handle) = run.handle.take() {
                handle.abort();
            }
        }
    }
}

/// Agents of this process served through the Agent Protocol, in place of the
/// Agent Server that Python's async subagents without a `url` reach: each
/// agent, which needs a checkpointer, is a graph named by its `graph_id`.
/// Threads, runs and their statuses work as on the Agent Server: a run is
/// `pending`, `running`, `success`, `error` or `interrupted` (cancelled); a
/// thread is `idle`, `busy`, `interrupted` (waiting for answers) or `error`;
/// a thread's metadata is in the metadata of each of its runs, with
/// `run_id`, `thread_id`, `assistant_id` and `graph_id`. Make it the
/// process's deployment with [`set_deployment`].
#[derive(Clone)]
pub struct LocalDeployment(Arc<LocalInner>);

impl LocalDeployment {
    /// Serves these agents by graph id.
    pub fn new(graphs: impl IntoIterator<Item = (String, Agent)>) -> langchain::Result<Self> {
        let mut all = BTreeMap::new();
        for (graph_id, agent) in graphs {
            if !agent.graph().is_persistent() {
                return Err(langchain::Error::Config(format!(
                    "graph `{graph_id}` needs a checkpointer"
                )));
            }
            if all.insert(graph_id.clone(), agent).is_some() {
                return Err(langchain::Error::Config(format!("two graphs are named `{graph_id}`")));
            }
        }
        Ok(Self(Arc::new(LocalInner { graphs: all, state: Mutex::default() })))
    }
}

fn not_found(what: &str, id: &str) -> ApiError {
    ApiError::new(Some(404), format!("{what} {id} not found"))
}

fn new_id() -> String {
    let hex = format!("{:032x}", fastrand::u128(..));
    format!("{}-{}-{}-{}-{}", &hex[..8], &hex[8..12], &hex[12..16], &hex[16..20], &hex[20..])
}

fn thread_json(thread_id: &str, thread: &LocalThread) -> Value {
    json!({
        "thread_id": thread_id,
        "created_at": thread.created_at,
        "updated_at": thread.updated_at,
        "metadata": thread.metadata,
        "status": thread.status,
        "values": thread.values,
        "interrupts": thread.interrupts,
    })
}

fn run_json(run_id: &str, run: &LocalRun) -> Value {
    json!({
        "run_id": run_id,
        "thread_id": run.thread_id,
        "assistant_id": run.assistant_id,
        "created_at": run.created_at,
        "updated_at": run.updated_at,
        "status": run.status,
        "metadata": run.run.metadata.clone().unwrap_or_else(|| json!({})),
        "multitask_strategy": run.run.multitask_strategy,
        "error": run.error,
    })
}

/// Reads `values.messages[-1]` and paths like it out of a thread.
fn extract(value: &Value, path: &str) -> Value {
    let mut current = value;
    for segment in path.split('.') {
        let (key, indexes) = match segment.find('[') {
            Some(at) => (&segment[..at], &segment[at..]),
            None => (segment, ""),
        };
        if !key.is_empty() {
            match current.get(key) {
                Some(next) => current = next,
                None => return Value::Null,
            }
        }
        for index in indexes.split('[').filter(|part| !part.is_empty()) {
            let Ok(index) = index.trim_end_matches(']').parse::<i64>() else { return Value::Null };
            let Some(items) = current.as_array() else { return Value::Null };
            let len = i64::try_from(items.len()).unwrap_or(i64::MAX);
            let at = if index < 0 { len + index } else { index };
            match usize::try_from(at).ok().and_then(|at| items.get(at)) {
                Some(next) => current = next,
                None => return Value::Null,
            }
        }
    }
    current.clone()
}

impl LocalInner {
    /// Starts a run that may start: marks it and its thread and spawns it.
    fn start(self: &Arc<Self>, state: &mut LocalState, run_id: &str) {
        let Some(run) = state.runs.get_mut(run_id) else { return };
        let Some(agent) = self.graphs.get(&run.assistant_id).cloned() else { return };
        run.status = "running".into();
        run.updated_at = utc_now();
        let thread_id = run.thread_id.clone();
        let create = run.run.clone();
        let Some(thread) = state.threads.get_mut(&thread_id) else { return };
        thread.status = "busy".into();
        thread.active = Some(run_id.to_owned());
        thread.updated_at = utc_now();
        let mut config = match RunConfig::thread(thread_id.clone()) {
            Ok(config) => config,
            Err(_) => return,
        };
        for (key, value) in &thread.metadata {
            config = config.with_metadata(key.clone(), value.clone());
        }
        if let Some(Value::Object(metadata)) = &create.metadata {
            for (key, value) in metadata {
                config = config.with_metadata(key.clone(), value.clone());
            }
        }
        config = config
            .with_run_id(run_id.to_owned())
            .with_metadata("run_id", run_id.to_owned())
            .with_metadata("thread_id", thread_id.clone())
            .with_metadata("assistant_id", create.assistant_id.clone())
            .with_metadata("graph_id", create.assistant_id.clone());
        if let Some(context) = create.context.clone() {
            config = config.with_context(context);
        }
        let input = run_input(&create, &thread.interrupts);
        let inner = Arc::clone(self);
        let run_id = run_id.to_owned();
        let task_run_id = run_id.clone();
        let handle = tokio::spawn(async move {
            let result = agent.resume(input, &config).await;
            inner.finish(&task_run_id, result);
        });
        if let Some(run) = state.runs.get_mut(&run_id) {
            run.handle = Some(handle);
        }
    }

    /// Records how a run ended and starts the next one of its thread.
    fn finish(self: &Arc<Self>, run_id: &str, result: langchain::Result<AgentOutcome>) {
        let mut state = lock(&self.state);
        let Some(run) = state.runs.get_mut(run_id) else { return };
        if run.status != "running" {
            return;
        }
        run.handle = None;
        run.updated_at = utc_now();
        let thread_id = run.thread_id.clone();
        let (thread_status, values, interrupts) = match result {
            Ok(outcome) => {
                run.status = "success".into();
                let messages: Vec<Value> =
                    outcome.messages().iter().map(message_to_python).collect();
                let mut values =
                    outcome.state.data.clone().into_iter().collect::<Map<String, Value>>();
                values.insert("messages".into(), Value::Array(messages));
                if outcome.finish == Finish::Interrupted {
                    let open: Map<String, Value> = outcome
                        .interrupts
                        .iter()
                        .map(|i| (i.id.clone(), json!([{"id": i.id, "value": i.value}])))
                        .collect();
                    ("interrupted", Some(Value::Object(values)), Value::Object(open))
                } else {
                    ("idle", Some(Value::Object(values)), json!({}))
                }
            }
            Err(error) => {
                run.status = "error".into();
                run.error = Some(error.to_string());
                ("error", None, json!({}))
            }
        };
        if let Some(thread) = state.threads.get_mut(&thread_id) {
            thread.status = thread_status.into();
            if let Some(values) = values {
                thread.values = values;
            }
            thread.interrupts = interrupts;
            thread.active = None;
            thread.updated_at = utc_now();
        }
        self.next(&mut state, &thread_id);
    }

    /// Starts the next queued run of a thread, if there is one.
    fn next(self: &Arc<Self>, state: &mut LocalState, thread_id: &str) {
        let next = state.threads.get_mut(thread_id).and_then(|thread| thread.queue.pop_front());
        if let Some(next) = next {
            self.start(state, &next);
        }
    }

    /// Stops a run, which ends `interrupted`.
    fn stop(state: &mut LocalState, run_id: &str) {
        let Some(run) = state.runs.get_mut(run_id) else { return };
        if !matches!(run.status.as_str(), "pending" | "running") {
            return;
        }
        if let Some(handle) = run.handle.take() {
            handle.abort();
        }
        run.status = "interrupted".into();
        run.updated_at = utc_now();
        let thread_id = run.thread_id.clone();
        if let Some(thread) = state.threads.get_mut(&thread_id) {
            thread.queue.retain(|queued| queued != run_id);
            if thread.active.as_deref() == Some(run_id) {
                thread.active = None;
                thread.status = "idle".into();
                thread.updated_at = utc_now();
            }
        }
    }
}

/// What a run starts with: its input as a new turn, or a command's answers.
fn run_input(run: &RunCreate, open: &Value) -> Input<langchain::agents::AgentUpdate> {
    if let Some(resume) = run.command.as_ref().and_then(|command| command.get("resume")) {
        let ids: Vec<&String> = open.as_object().map(|o| o.keys().collect()).unwrap_or_default();
        let by_id = resume
            .as_object()
            .filter(|answers| !answers.is_empty() && answers.keys().all(|k| ids.contains(&k)));
        return Input::Resume(match by_id {
            Some(answers) => Answers::ById(answers.clone().into_iter().collect()),
            None => Answers::One(resume.clone()),
        });
    }
    let messages = run
        .input
        .as_ref()
        .and_then(|input| input.get("messages"))
        .and_then(Value::as_array)
        .map(|items| items.iter().filter_map(message_from_python).collect())
        .unwrap_or_default();
    Agent::input(messages)
}

#[async_trait]
impl AgentProtocol for LocalDeployment {
    async fn create_thread(&self, metadata: Map<String, Value>) -> ApiResult {
        let thread_id = new_id();
        let now = utc_now();
        let thread = LocalThread {
            metadata,
            status: "idle".into(),
            values: json!({}),
            interrupts: json!({}),
            runs: Vec::new(),
            active: None,
            queue: VecDeque::new(),
            created_at: now.clone(),
            updated_at: now,
        };
        let value = thread_json(&thread_id, &thread);
        lock(&self.0.state).threads.insert(thread_id, thread);
        Ok(value)
    }

    async fn get_thread(&self, thread_id: &str) -> ApiResult {
        let state = lock(&self.0.state);
        let thread = state.threads.get(thread_id).ok_or_else(|| not_found("Thread", thread_id))?;
        Ok(thread_json(thread_id, thread))
    }

    async fn search_threads(&self, search: &ThreadSearch) -> ApiResult {
        let state = lock(&self.0.state);
        let mut found = Vec::new();
        for thread_id in &search.ids {
            let Some(thread) = state.threads.get(thread_id) else { continue };
            let full = thread_json(thread_id, thread);
            let mut item = if search.select.is_empty() {
                full.as_object().cloned().unwrap_or_default()
            } else {
                search
                    .select
                    .iter()
                    .filter_map(|key| full.get(key).map(|value| (key.clone(), value.clone())))
                    .collect()
            };
            if !search.extract.is_empty() {
                let extracted: Map<String, Value> = search
                    .extract
                    .iter()
                    .map(|(alias, path)| {
                        (alias.clone(), extract(&full, path.as_str().unwrap_or_default()))
                    })
                    .collect();
                item.insert("extracted".into(), Value::Object(extracted));
            }
            found.push(Value::Object(item));
        }
        let found: Vec<Value> = found.into_iter().skip(search.offset).take(search.limit).collect();
        Ok(Value::Array(found))
    }

    async fn create_run(&self, thread_id: &str, run: &RunCreate) -> ApiResult {
        if !self.0.graphs.contains_key(&run.assistant_id) {
            return Err(not_found("Assistant", &run.assistant_id));
        }
        let mut state = lock(&self.0.state);
        let thread = state.threads.get(thread_id).ok_or_else(|| not_found("Thread", thread_id))?;
        let busy = thread.active.clone();
        let strategy = run.multitask_strategy.as_deref().unwrap_or("reject");
        if busy.is_some() && strategy == "reject" {
            return Err(ApiError::new(
                Some(409),
                "Thread is already running a task. Wait for it to finish or choose a different \
                 multitask strategy.",
            ));
        }
        let run_id = new_id();
        let now = utc_now();
        let record = LocalRun {
            thread_id: thread_id.to_owned(),
            assistant_id: run.assistant_id.clone(),
            status: "pending".into(),
            run: run.clone(),
            error: None,
            handle: None,
            created_at: now.clone(),
            updated_at: now,
        };
        state.runs.insert(run_id.clone(), record);
        if let Some(thread) = state.threads.get_mut(thread_id) {
            thread.runs.push(run_id.clone());
        }
        match (busy, strategy) {
            (Some(_), "enqueue") => {
                if let Some(thread) = state.threads.get_mut(thread_id) {
                    thread.queue.push_back(run_id.clone());
                }
            }
            (Some(active), _) => {
                // `interrupt` and `rollback`: the active run and those queued
                // behind it are stopped.
                let queued: Vec<String> = state
                    .threads
                    .get_mut(thread_id)
                    .map(|thread| thread.queue.drain(..).collect())
                    .unwrap_or_default();
                for queued in queued {
                    LocalInner::stop(&mut state, &queued);
                }
                LocalInner::stop(&mut state, &active);
                self.0.start(&mut state, &run_id);
            }
            (None, _) => self.0.start(&mut state, &run_id),
        }
        let record = state.runs.get(&run_id).ok_or_else(|| not_found("Run", &run_id))?;
        Ok(run_json(&run_id, record))
    }

    async fn get_run(&self, thread_id: &str, run_id: &str) -> ApiResult {
        let state = lock(&self.0.state);
        let run = state
            .runs
            .get(run_id)
            .filter(|run| run.thread_id == thread_id)
            .ok_or_else(|| not_found("Run", run_id))?;
        Ok(run_json(run_id, run))
    }

    async fn list_runs(&self, thread_id: &str, limit: usize) -> ApiResult {
        let state = lock(&self.0.state);
        let thread = state.threads.get(thread_id).ok_or_else(|| not_found("Thread", thread_id))?;
        let runs = thread
            .runs
            .iter()
            .rev()
            .take(limit)
            .filter_map(|run_id| state.runs.get(run_id).map(|run| run_json(run_id, run)))
            .collect();
        Ok(Value::Array(runs))
    }

    async fn cancel_run(&self, thread_id: &str, run_id: &str) -> ApiResult<()> {
        let mut state = lock(&self.0.state);
        if !state.runs.get(run_id).is_some_and(|run| run.thread_id == thread_id) {
            return Err(not_found("Run", run_id));
        }
        let was_active =
            state.threads.get(thread_id).is_some_and(|t| t.active.as_deref() == Some(run_id));
        LocalInner::stop(&mut state, run_id);
        if was_active {
            self.0.next(&mut state, thread_id);
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn paths_are_quoted_like_python() {
        assert_eq!(quote("a/b c"), "a%2Fb%20c");
        assert_eq!(quote(".."), "%2E%2E");
        assert_eq!(quote("agent.v1"), "agent.v1");
    }

    #[test]
    fn runs_are_created_with_the_sdk_defaults() {
        let mut run = RunCreate::new("agent");
        run.input = Some(json!({"messages": []}));
        assert_eq!(
            run.payload(),
            json!({
                "input": {"messages": []},
                "stream_mode": "values",
                "stream_subgraphs": false,
                "stream_resumable": false,
                "assistant_id": "agent",
            })
        );
    }

    #[test]
    fn messages_round_trip_through_python_json() {
        let human = Message::human("hi");
        let python = message_to_python(&human);
        assert_eq!(python["type"], "human");
        assert_eq!(python["content"], "hi");
        assert_eq!(message_from_python(&python), Some(human));
        let user = message_from_python(&json!({"role": "user", "content": "x"})).unwrap();
        assert_eq!(user.text(), "x");
        let ai = message_from_python(&json!({
            "type": "ai", "content": "",
            "tool_calls": [{"name": "t", "args": {"a": 1}, "id": "c1", "type": "tool_call"}],
        }))
        .unwrap();
        let Message::Ai(reply) = &ai else { unreachable!() };
        assert_eq!(reply.tool_calls().count(), 1);
        assert_eq!(message_to_python(&ai)["tool_calls"][0]["id"], "c1");
    }

    #[test]
    fn errors_use_the_servers_message() {
        assert_eq!(error_message(&json!({"detail": "gone"}), "404 Not Found".into()), "gone");
        assert_eq!(error_message(&json!({"error": {"message": "x"}}), "f".into()), "x");
        assert_eq!(error_message(&Value::Null, "500 Internal".into()), "500 Internal");
    }

    #[test]
    fn extracts_the_last_message() {
        let thread = json!({"values": {"messages": [1, 2, 3]}});
        assert_eq!(extract(&thread, "values.messages[-1]"), json!(3));
        assert_eq!(extract(&thread, "values.missing[-1]"), Value::Null);
    }

    #[test]
    fn time_is_utc_with_seconds() {
        let now = utc_now();
        assert_eq!(now.len(), 20);
        assert!(now.ends_with('Z') && now.as_bytes()[10] == b'T');
    }
}
