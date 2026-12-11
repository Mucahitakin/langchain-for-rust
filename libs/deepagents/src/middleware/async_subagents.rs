//! Subagents on Agent Protocol servers that work in the background while the
//! main agent goes on, Python's `deepagents.middleware.async_subagents`.
//!
//! Unlike synchronous subagents, which block until they finish, an async
//! subagent's task returns its ID at once; the main agent can check it, send
//! it more instructions, or cancel it while the subagent works. Tasks are kept
//! in the agent's state under `async_tasks`, so they are saved with the
//! conversation.

use std::collections::{BTreeMap, HashMap};
use std::sync::{Arc, Mutex, PoisonError};
use std::time::Duration;

use async_trait::async_trait;
use langchain::agents::StateSchema;
use langchain::agents::middleware::{
    Hook, HookKind, Jump, Middleware, ModelRequest, NextModel, append_to_system_message,
};
use langchain::agents::{AgentState, AgentTool, AgentUpdate, ToolOutput, ToolRuntime};
use langchain::tools::ToolDefinition;
use langchain::utils::python::repr_str;
use langchain::{AiMessage, ContentBlock, Error, Message, Result};
use langgraph::{Context, NodeConfig};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value, json};

use super::agent_protocol::{
    AgentProtocol, ApiError, ApiResult, RunCreate, ThreadSearch, deployment, get_client,
    message_from_python, message_to_python, utc_now,
};

/// The state key of the tracked tasks.
pub const ASYNC_TASKS_KEY: &str = "async_tasks";

/// How `update_async_task` sends a follow-up while a run is active,
/// [`AsyncSubAgent::with_update_strategy`].
const STRATEGIES: [&str; 2] = ["interrupt", "enqueue"];
/// What an async subagent gets of the conversation, [`AsyncSubAgent::with_mode`].
const MODES: [&str; 2] = ["isolated", "fork"];

/// An async subagent on an [Agent Protocol](https://github.com/langchain-ai/agent-protocol)
/// server, Python's `AsyncSubAgent`: LangGraph Platform / LangSmith Deployment
/// or a self-hosted server.
///
/// Authentication with LangGraph Platform comes from `LANGGRAPH_API_KEY`,
/// `LANGSMITH_API_KEY` or `LANGCHAIN_API_KEY`; for self-hosted servers give
/// headers. Without a `url` the subagent runs on the deployment this process
/// runs in, the one given to
/// [`set_deployment`](super::agent_protocol::set_deployment).
///
/// Each task's thread is created with the metadata `subagent_name` and
/// `parent_thread_id` (and `parent_assistant_id` for subagents on this
/// deployment that may wake their parent). A subagent on this deployment runs
/// with the parent's run context if it is JSON (a [`Value`] object or a
/// [`Map`]); one on another server gets none.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AsyncSubAgent {
    /// Unique name, which the main agent uses to start it.
    pub name: String,
    /// What it does; the main agent uses this to decide when to delegate.
    pub description: String,
    /// The graph name or assistant ID on the server.
    pub graph_id: String,
    /// The server; `None` for this deployment.
    pub url: Option<String>,
    /// Extra headers of requests to the server.
    pub headers: BTreeMap<String, String>,
    /// URL the Agent Server calls whenever a run of this subagent finishes.
    pub webhook: Option<String>,
    /// `interrupt` (the default: stop the current run and start the
    /// follow-up) or `enqueue` (queue the follow-up behind it; the task is
    /// `pending` until it starts).
    pub update_strategy: Option<String>,
    /// Whether it may wake this agent when it finishes while this agent is
    /// idle; true by default.
    pub notify_parent: Option<bool>,
    /// `isolated` (the default: only the task description) or `fork` (a
    /// snapshot of the parent's conversation, then the task). Experimental.
    pub mode: Option<String>,
}

impl AsyncSubAgent {
    /// A subagent running the graph or assistant `graph_id`.
    pub fn new(
        name: impl Into<String>,
        description: impl Into<String>,
        graph_id: impl Into<String>,
    ) -> Self {
        Self {
            name: name.into(),
            description: description.into(),
            graph_id: graph_id.into(),
            url: None,
            headers: BTreeMap::new(),
            webhook: None,
            update_strategy: None,
            notify_parent: None,
            mode: None,
        }
    }

    /// Runs it on the server at `url`.
    #[must_use]
    pub fn with_url(mut self, url: impl Into<String>) -> Self {
        self.url = Some(url.into());
        self
    }

    /// Adds a header to its requests.
    #[must_use]
    pub fn with_header(mut self, name: impl Into<String>, value: impl Into<String>) -> Self {
        self.headers.insert(name.into(), value.into());
        self
    }

    /// Sets the webhook of its runs.
    #[must_use]
    pub fn with_webhook(mut self, url: impl Into<String>) -> Self {
        self.webhook = Some(url.into());
        self
    }

    /// Sets how follow-ups to a busy task run: `interrupt` or `enqueue`.
    #[must_use]
    pub fn with_update_strategy(mut self, strategy: impl Into<String>) -> Self {
        self.update_strategy = Some(strategy.into());
        self
    }

    /// Whether it may wake this agent; see [`notify_parent`](Self::notify_parent).
    #[must_use]
    pub fn with_notify_parent(mut self, notify: bool) -> Self {
        self.notify_parent = Some(notify);
        self
    }

    /// Sets what it gets of the conversation: `isolated` or `fork`.
    #[must_use]
    pub fn with_mode(mut self, mode: impl Into<String>) -> Self {
        self.mode = Some(mode.into());
        self
    }

    fn strategy(&self) -> &str {
        self.update_strategy.as_deref().unwrap_or("interrupt")
    }

    fn is_fork(&self) -> bool {
        self.mode.as_deref() == Some("fork")
    }
}

/// A tracked task, kept in the state under `async_tasks`, Python's
/// `AsyncTask`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct AsyncTask {
    /// The task's ID, the same as `thread_id`.
    pub task_id: String,
    /// Which async subagent runs it.
    pub agent_name: String,
    /// The thread on the server.
    pub thread_id: String,
    /// The newest run this task knows of on its thread; a queued follow-up's
    /// run may not have started yet.
    pub run_id: String,
    /// Earlier runs, oldest first, from before a queued follow-up; set only
    /// with the `enqueue` strategy.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub superseded_run_ids: Option<Vec<String>>,
    /// `pending`, `running`, `waiting`, `success`, `error`, `cancelled`, ...
    pub status: String,
    /// When it was created, `YYYY-MM-DDTHH:MM:SSZ`.
    pub created_at: String,
    /// When its status was last checked.
    pub last_checked_at: String,
    /// When its status last changed or a follow-up was sent.
    pub last_updated_at: String,
}

/// The state of [`AsyncSubAgents`], Python's `AsyncSubAgentState`.
#[derive(Debug, Clone, Default, Serialize, Deserialize, JsonSchema)]
struct AsyncSubAgentState {
    /// Tracked tasks by ID; updates are merged into it task by task.
    #[serde(default)]
    async_tasks: BTreeMap<String, AsyncTask>,
}

/// How an async subagent's task ended or paused, as reported to the agent
/// that started it, Python's `TaskEvent`; a notification carries it as
/// `lc_data` with `lc_source` `async_subagent`, and, deprecated, as
/// `additional_kwargs["deepagents_notification"]`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TaskEvent {
    /// The task's ID (the subagent's thread).
    pub task_id: String,
    /// The async subagent's name.
    pub agent_name: String,
    /// `success`, `error`, `timeout`, `cancelled` or `waiting`.
    pub status: String,
    /// The run that ended.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub run_id: Option<String>,
}

/// A task event with what the parent's model reads about it, Python's
/// `_TaskUpdate`.
#[derive(Debug, Clone, Default)]
struct TaskUpdate {
    event: Option<TaskEvent>,
    /// The final answer, when it succeeded.
    result: Option<Vec<ContentBlock>>,
    /// A short description of the failure.
    error: Option<String>,
    /// What it asked, when it is waiting.
    interrupts: Option<Vec<Value>>,
}

const WAITING: &str = "waiting";

/// Python's `_TERMINAL_STATUSES`.
const TERMINAL_STATUSES: [&str; 5] = ["cancelled", "success", "error", "timeout", "interrupted"];
/// Python's `_UNFINISHED_STATUSES`.
const UNFINISHED_STATUSES: [&str; 3] = ["running", "pending", WAITING];
/// Python's `_DELIVERABLE_THREAD_STATUSES`.
const DELIVERABLE_THREAD_STATUSES: [&str; 2] = ["idle", "error"];

/// Python's `ASYNC_TASK_TOOL_DESCRIPTION`.
const ASYNC_TASK_TOOL_DESCRIPTION: &str = "Start an async subagent on a remote server. The subagent runs in the background and returns a task ID immediately.

Available async agent types:
{available_agents}

## Usage notes:
1. This tool launches a background task and returns immediately with a task ID for internal coordination. Briefly describe the delegated work and whether you are continuing other work or waiting for results. Omit task IDs from user-facing replies unless explicitly requested or necessary for actionable troubleshooting. Do NOT immediately check status.
2. You'll usually be told when a task finishes, fails or needs input, so don't check just to see if it's done; use `check_async_task` when the user asks or a notification says to.
3. Use `update_async_task` to send new instructions to a running task.
4. Multiple async subagents can run concurrently — launch several and let them run in the background.
5. The subagent runs on a remote server, so it has its own tools and capabilities.
6. A task with status `waiting` is waiting for a human (an approval or an answer). The user answers it directly; you can't answer or approve it for them. Keep working, and tell the user it's waiting if they ask.";

const CHECK_DESCRIPTION: &str = "Check the status of an async subagent task. Returns the current status and, if complete, the result. If the status is `waiting`, it also returns what the subagent is asking the user. Statuses shown earlier in the conversation are always stale, so call this to get the current status rather than reporting a status from a previous tool result.";

const CANCEL_DESCRIPTION: &str = "Cancel a running, pending, or waiting async subagent task. Use this to stop a task that is no longer needed.";

const LIST_DESCRIPTION: &str = "List tracked async subagent tasks with their current live statuses. By default shows all tasks. Use `status_filter` to narrow by status (e.g. 'running', 'pending', 'waiting', 'success', 'error', 'cancelled'). Use `check_async_task` to get the full result of a specific completed task, or what a `waiting` task is asking the user. Statuses shown earlier in the conversation are always stale, so call this to read current statuses rather than reporting one from a previous tool result.";

const UPDATE_DESCRIPTION: &str = "Send updated instructions to an async subagent. Interrupts the current run and starts a new one on the same thread, so the subagent sees the full conversation history plus your new message. The task_id remains the same.";

const TASK_ID_DESCRIPTION: &str =
    "The exact task_id string returned by start_async_task. Pass it verbatim.";

/// Python's `_PARENT_KEY`.
const PARENT_KEY: &str = "deepagents_parent";
/// Python's `_NOTIFICATION_SOURCE`.
const NOTIFICATION_SOURCE: &str = "async_subagent";
/// Python's `_NOTIFICATION_KEY`, deprecated but still written.
const NOTIFICATION_KEY: &str = "deepagents_notification";
/// Python's `_NOTIFICATION_NOTE`.
const NOTIFICATION_NOTE: &str = "An async subagent task you started has an update. This is not a message from the user: don't treat it as their answer to any question.";
/// Python's `_MAX_RESULT_CHARS`: `NUM_CHARS_PER_TOKEN * 20_000`.
const MAX_RESULT_CHARS: usize = 4 * 20_000;
/// Python's `_WAITING_NOTE`.
const WAITING_NOTE: &str = "The subagent is waiting for a human. The user answers it directly; you can't answer or approve it. Keep working; check again later for its result.";
/// Python's `_PULL_TIMEOUT_SECONDS`.
const PULL_TIMEOUT: Duration = Duration::from_secs(5);
/// Python's `_ASYNC_FORK_TASK_PREAMBLE`.
const ASYNC_FORK_TASK_PREAMBLE: &str = "[The messages above are prior conversation inherited from the parent agent. You are the background subagent it has already invoked. Use the established context to complete the task below, not to repeat the prior delegation. You have your own tools and runtime; the parent's resources may not be available.]\n\n";
/// Python's `_LAST_MESSAGE`.
const LAST_MESSAGE: &str = "last_message";
/// Python's `_MEDIA_BLOCK_TYPES`.
const MEDIA_BLOCK_TYPES: [&str; 4] = ["image", "audio", "video", "file"];

/// Python's `_resolve_headers`: the spec's headers with `x-auth-scheme:
/// langsmith` unless given.
fn resolve_headers(spec: &AsyncSubAgent) -> BTreeMap<String, String> {
    let mut headers = spec.headers.clone();
    headers.entry("x-auth-scheme".into()).or_insert_with(|| "langsmith".into());
    headers
}

/// Python's `_ParentReference`.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
struct ParentReference {
    thread_id: Option<String>,
    assistant_id: Option<String>,
}

impl ParentReference {
    fn is_empty(&self) -> bool {
        self.thread_id.is_none() && self.assistant_id.is_none()
    }

    fn to_json(&self) -> Value {
        let mut map = Map::new();
        if let Some(thread_id) = &self.thread_id {
            map.insert("thread_id".into(), thread_id.clone().into());
        }
        if let Some(assistant_id) = &self.assistant_id {
            map.insert("assistant_id".into(), assistant_id.clone().into());
        }
        Value::Object(map)
    }
}

/// A non-empty value as text, as Python's `str(value)` of a truthy one.
fn text_of(value: Option<&Value>) -> Option<String> {
    match value? {
        Value::Null | Value::Bool(false) => None,
        Value::String(text) if text.is_empty() => None,
        Value::String(text) => Some(text.clone()),
        other => Some(other.to_string()),
    }
}

/// Python's `_parent_reference(config)`.
fn parent_reference(config: &NodeConfig, thread_id: Option<&str>) -> ParentReference {
    let thread = text_of(config.configurable.get("thread_id"))
        .or_else(|| thread_id.filter(|t| !t.is_empty()).map(str::to_owned));
    let assistant = text_of(config.metadata.get("assistant_id"))
        .or_else(|| text_of(config.configurable.get("assistant_id")));
    ParentReference { thread_id: thread, assistant_id: assistant }
}

/// Python's `_reference_for(spec, runtime)`.
fn reference_for(spec: &AsyncSubAgent, context: &Context) -> ParentReference {
    let mut reference = parent_reference(&context.config(), context.thread_id());
    if spec.url.is_some() || spec.notify_parent == Some(false) {
        reference.assistant_id = None;
    }
    reference
}

/// Python's `_thread_metadata(spec, runtime)`.
fn thread_metadata(spec: &AsyncSubAgent, context: &Context) -> Map<String, Value> {
    let reference = reference_for(spec, context);
    let mut metadata = Map::new();
    metadata.insert("subagent_name".into(), spec.name.clone().into());
    if let Some(thread_id) = reference.thread_id {
        metadata.insert("parent_thread_id".into(), thread_id.into());
    }
    if let Some(assistant_id) = reference.assistant_id {
        metadata.insert("parent_assistant_id".into(), assistant_id.into());
    }
    metadata
}

/// Python's `_STREAM_OPTIONS`.
fn stream_options(run: &mut RunCreate) {
    run.stream_mode = json!(["values", "updates", "messages-tuple", "custom"]);
    run.stream_subgraphs = true;
    run.stream_resumable = true;
}

/// Python's `_forwarded_context(context)`: a JSON object context without the
/// parent reference, or `None`.
fn forwarded_context(context: &Context) -> Option<Value> {
    let any = context.context_any()?;
    let map = match (any.downcast_ref::<Value>(), any.downcast_ref::<Map<String, Value>>()) {
        (Some(Value::Object(map)), _) | (_, Some(map)) => map.clone(),
        _ => return None,
    };
    let kept: Map<String, Value> = map.into_iter().filter(|(key, _)| key != PARENT_KEY).collect();
    (!kept.is_empty()).then_some(Value::Object(kept))
}

/// Python's `_run_options(spec, runtime)`: the options of `runs.create` that
/// link a run to this agent and set the webhook. Python's `_trace_headers`
/// are empty: there is no LangSmith run tree to nest under.
fn run_options(spec: &AsyncSubAgent, context: &Context, run: &mut RunCreate) {
    if spec.url.is_none() {
        stream_options(run);
    }
    run.webhook.clone_from(&spec.webhook);
    let forwarded = if spec.url.is_some() { None } else { forwarded_context(context) };
    if let Some(forwarded) = forwarded {
        run.context = Some(forwarded);
    } else {
        let reference = reference_for(spec, context);
        if !reference.is_empty() {
            run.config = Some(json!({"configurable": {PARENT_KEY: reference.to_json()}}));
        }
    }
}

/// Python's `_launching_agent(config)`.
fn launching_agent(config: &NodeConfig) -> Option<ParentReference> {
    if let Some(Value::Object(reference)) = config.configurable.get(PARENT_KEY) {
        return Some(ParentReference {
            thread_id: reference.get("thread_id").and_then(Value::as_str).map(str::to_owned),
            assistant_id: reference.get("assistant_id").and_then(Value::as_str).map(str::to_owned),
        });
    }
    let thread_id = config.metadata.get("parent_thread_id")?;
    let text = |value: &Value| match value {
        Value::String(text) => text.clone(),
        other => other.to_string(),
    };
    Some(ParentReference {
        thread_id: Some(text(thread_id)),
        assistant_id: config.metadata.get("parent_assistant_id").map(text),
    })
}

fn text_block(text: impl Into<String>) -> ContentBlock {
    ContentBlock::text(text.into())
}

/// Python's `_escape`: `html.escape(text, quote=False)`.
fn escape(text: &str) -> String {
    text.replace('&', "&amp;").replace('<', "&lt;").replace('>', "&gt;")
}

/// Python's `_clip`.
fn clip(text: &str) -> String {
    if text.chars().count() <= MAX_RESULT_CHARS {
        return text.to_owned();
    }
    let kept: String = text.chars().take(MAX_RESULT_CHARS).collect();
    format!("{kept}\n... [cut off; use `check_async_task` for the full details]")
}

fn is_media(block: &ContentBlock) -> bool {
    MEDIA_BLOCK_TYPES.contains(&block.type_name())
}

/// Python's `_result_blocks`: text escaped and cut, media as it is, the rest
/// dropped.
fn result_blocks(blocks: &[ContentBlock]) -> Vec<ContentBlock> {
    blocks
        .iter()
        .filter_map(|block| match block {
            ContentBlock::Text { text, .. } => Some(text_block(escape(&clip(text)))),
            other if is_media(other) => Some(other.clone()),
            _ => None,
        })
        .collect()
}

/// Python's `json.dumps` with its defaults: `", "` and `": "` separators and
/// non-ASCII characters escaped.
fn dumps(value: &Value) -> String {
    match value {
        Value::Array(items) => {
            let items: Vec<String> = items.iter().map(dumps).collect();
            format!("[{}]", items.join(", "))
        }
        Value::Object(map) => {
            let items: Vec<String> = map
                .iter()
                .map(|(key, value)| {
                    format!("{}: {}", ascii(&Value::from(key.as_str())), dumps(value))
                })
                .collect();
            format!("{{{}}}", items.join(", "))
        }
        other => ascii(other),
    }
}

fn ascii(value: &Value) -> String {
    let text = value.to_string();
    if text.is_ascii() {
        return text;
    }
    let mut out = String::with_capacity(text.len());
    for c in text.chars() {
        if c.is_ascii() {
            out.push(c);
        } else {
            let mut units = [0_u16; 2];
            for unit in c.encode_utf16(&mut units) {
                out.push_str(&format!("\\u{unit:04x}"));
            }
        }
    }
    out
}

/// Python's `_task_header`.
fn task_header(event: &TaskEvent) -> ContentBlock {
    text_block(format!(
        "<task-notification>\n<task-id>{}</task-id>\n<agent-name>{}</agent-name>\n<status>{}</status>\n",
        escape(&event.task_id),
        escape(&event.agent_name),
        escape(&event.status)
    ))
}

/// Python's `_header_blocks`.
fn header_blocks(event: &TaskEvent) -> Vec<ContentBlock> {
    vec![text_block(format!("{NOTIFICATION_NOTE}\n")), task_header(event)]
}

/// Python's `_notification_body`.
fn notification_body(update: &TaskUpdate, status: &str) -> Vec<ContentBlock> {
    let next_step = match status {
        "success" => {
            "Use the result to continue; report back to the user if they're waiting on it."
        }
        "error" => {
            "Use `check_async_task` for details, then decide whether to retry, try another approach, or tell the user."
        }
        "timeout" => {
            "The task ran too long and was stopped. Decide whether to retry with a smaller task, or tell the user."
        }
        "cancelled" => {
            "The task's run was cancelled before it finished, outside your tools. Decide whether to start it again, or tell the user."
        }
        _ => {
            "The subagent is waiting for the user, who answers it on the subagent's own thread; you can't answer or approve it. Keep working."
        }
    };
    let mut blocks = Vec::new();
    if let Some(result) = &update.result {
        blocks.push(text_block("<result>\n"));
        blocks.extend(result_blocks(result));
        blocks.push(text_block("\n</result>\n"));
    }
    let mut details = Map::new();
    if let Some(error) = &update.error {
        details.insert("error".into(), error.clone().into());
    }
    if let Some(interrupts) = &update.interrupts {
        details.insert("interrupts".into(), Value::Array(interrupts.clone()));
    }
    if !details.is_empty() {
        let details = escape(&clip(&dumps(&Value::Object(details))));
        blocks.push(text_block(format!("<details>{details}</details>\n")));
    }
    blocks.push(text_block(format!("</task-notification>\n{next_step}")));
    blocks
}

/// Python's `_labeled`: `body` under the note and task header, as a human
/// message labeled with `event`.
fn labeled(body: Vec<ContentBlock>, event: &TaskEvent) -> Message {
    let mut content = header_blocks(event);
    content.extend(body);
    let data = serde_json::to_value(event).ok();
    super::add_notification_metadata(Message::human_blocks(content), NOTIFICATION_SOURCE, data)
}

/// Python's `_notification_message`: a task update as the message the
/// parent's model sees, labeled with its event under both keys.
fn notification_message(update: &TaskUpdate) -> Option<Message> {
    let event = update.event.as_ref()?;
    let mut message = labeled(notification_body(update, &event.status), event);
    if let Message::Human { additional_kwargs, .. } = &mut message
        && let Ok(value) = serde_json::to_value(event)
    {
        additional_kwargs.insert(NOTIFICATION_KEY.into(), value);
    }
    Some(message)
}

/// Python's `_notification_message` as the dict a run's input carries.
fn notification_json(message: &Message) -> Value {
    let Message::Human { content, additional_kwargs, .. } = message else { return Value::Null };
    let content: Vec<Value> =
        content.iter().filter_map(|block| serde_json::to_value(block).ok()).collect();
    json!({"role": "user", "content": content, "additional_kwargs": additional_kwargs})
}

/// Python's `_notification_event(message)`.
fn notification_event(message: &Message) -> Option<TaskEvent> {
    let kwargs = message.additional_kwargs()?;
    let event = if super::notification_source(message) == Some(NOTIFICATION_SOURCE) {
        kwargs.get("lc_data")
    } else {
        None
    };
    let event = event.filter(|e| !e.is_null()).or_else(|| kwargs.get(NOTIFICATION_KEY))?;
    if !event.is_object() {
        return None;
    }
    serde_json::from_value(event.clone()).ok()
}

/// Python's `_superseded_notification_content`.
fn superseded_notification_content(message: &Message, event: &TaskEvent) -> Vec<ContentBlock> {
    let blocks = message.blocks();
    let closing = blocks.last().and_then(ContentBlock::as_text);
    let mut body = match closing {
        Some(text) if text.starts_with("</task-notification>") => {
            blocks[..blocks.len() - 1].to_vec()
        }
        _ => header_blocks(event),
    };
    body.push(text_block(
        "</task-notification>\nThis update is from an earlier run of this task, before your latest follow-up. It is not the result of the follow-up. Use `check_async_task` to get the current status of the task.",
    ));
    body
}

/// The refusal of a message, Python's `_refusal_in`: a refusal block, as
/// LangChain's content blocks show OpenAI's `refusal` and Anthropic's
/// `refusal` stop reason. `(text, category)`.
fn refusal_in(message: &Message) -> Option<(Option<String>, Option<String>)> {
    for block in message.blocks().iter() {
        if let ContentBlock::Refusal(refusal) = block {
            let category = refusal.extras.get("category").and_then(Value::as_str);
            let text = Some(refusal.refusal.clone()).filter(|t| !t.is_empty());
            return Some((text, category.map(str::to_owned)));
        }
    }
    let Message::Ai(reply) = message else { return None };
    if let Some(text) = text_of(reply.additional_kwargs.get("refusal")) {
        return Some((Some(text), None));
    }
    if reply.response_metadata.get("stop_reason").and_then(Value::as_str) == Some("refusal") {
        let details = reply.response_metadata.get("stop_details").and_then(Value::as_object);
        let field = |name: &str| {
            details.and_then(|d| d.get(name)).and_then(Value::as_str).filter(|t| !t.is_empty())
        };
        return Some((
            field("explanation").map(str::to_owned),
            field("category").map(str::to_owned),
        ));
    }
    None
}

/// Python's `_refusal_notice`.
fn refusal_notice(text: Option<&str>, category: Option<&str>) -> String {
    let mut notice = String::from("The subagent stopped because a model refused the request.");
    if let Some(category) = category.filter(|c| !c.is_empty()) {
        notice.push_str(&format!(" Category: {category}."));
    }
    if let Some(text) = text.filter(|t| !t.is_empty()) {
        notice.push_str(&format!(" Explanation: \"{text}\""));
    }
    notice.push_str(
        " Retrying the same request is unlikely to succeed; rephrase it or continue without it.",
    );
    notice
}

/// Python's `_final_content(values)`: the subagent's last message as
/// content blocks, the task's result.
fn final_content(values: &Value) -> Vec<ContentBlock> {
    let messages = values.get("messages").and_then(Value::as_array).cloned().unwrap_or_default();
    let Some(last) = messages.last() else {
        return vec![text_block("(completed with no output messages)")];
    };
    let Some(message) = message_from_python(last) else {
        let text = match last.get("content") {
            Some(Value::String(text)) => text.clone(),
            Some(other) if last.is_object() => other.to_string(),
            None if last.is_object() => String::new(),
            _ => match last {
                Value::String(text) => text.clone(),
                other => other.to_string(),
            },
        };
        return vec![text_block(text)];
    };
    final_blocks(&message)
}

/// The blocks of a subagent's last message, or the notice of its refusal.
fn final_blocks(message: &Message) -> Vec<ContentBlock> {
    if let Some((text, category)) = refusal_in(message) {
        return vec![text_block(refusal_notice(text.as_deref(), category.as_deref()))];
    }
    message.blocks().into_owned()
}

/// Python's `_failure_text`: the kind of failure without its message.
fn failure_text(error: &Error) -> String {
    let debug = format!("{error:?}");
    let kind: String = debug.chars().take_while(|c| c.is_alphanumeric() || *c == '_').collect();
    format!("The subagent failed ({kind}).")
}

/// Python's `_OBSERVED_THREAD`.
fn observed_thread(thread_id: &str) -> ThreadSearch {
    let mut extract = Map::new();
    extract.insert(LAST_MESSAGE.into(), "values.messages[-1]".into());
    ThreadSearch {
        ids: vec![thread_id.to_owned()],
        limit: 1,
        offset: 0,
        select: vec!["thread_id".into(), "status".into(), "interrupts".into()],
        extract,
    }
}

/// Python's `_THREAD_STATUS`.
fn thread_status_query(thread_id: &str) -> ThreadSearch {
    ThreadSearch {
        ids: vec![thread_id.to_owned()],
        limit: 1,
        offset: 0,
        select: vec!["thread_id".into(), "status".into()],
        extract: Map::new(),
    }
}

/// Python's `_slim_thread`.
fn slim_thread(found: &Value, query: &ThreadSearch) -> Option<Value> {
    let thread = found.as_array()?.first()?.clone();
    let extracted = thread.get("extracted").cloned();
    if !query.extract.is_empty() && !extracted.as_ref().is_some_and(Value::is_object) {
        return None;
    }
    let mut thread = thread;
    if !query.extract.is_empty() {
        let last = extracted.as_ref().and_then(|e| e.get(LAST_MESSAGE)).cloned();
        let messages = match last {
            None | Some(Value::Null) => json!([]),
            Some(last) => json!([last]),
        };
        if let Value::Object(map) = &mut thread {
            map.insert("values".into(), json!({"messages": messages}));
        }
    }
    Some(thread)
}

/// Python's `_aread_thread`: a search by ID, which skips the thread's full
/// state, with `threads.get` as the fallback.
async fn read_thread(
    client: &dyn AgentProtocol,
    thread_id: &str,
    query: &ThreadSearch,
) -> ApiResult {
    let found = client.search_threads(query).await?;
    match slim_thread(&found, query) {
        Some(thread) => Ok(thread),
        None => client.get_thread(thread_id).await,
    }
}

fn status_of(value: &Value) -> &str {
    value.get("status").and_then(Value::as_str).unwrap_or_default()
}

fn run_id_of(run: &Value) -> Option<String> {
    run.get("run_id").and_then(Value::as_str).map(str::to_owned)
}

/// Python's `_THREAD_TO_TASK_STATUS`.
fn thread_to_task_status(status: &str) -> Option<&'static str> {
    match status {
        "interrupted" => Some(WAITING),
        "busy" => Some("running"),
        "error" => Some("error"),
        _ => None,
    }
}

/// Python's `_task_status(run, thread)`.
fn task_status(run: &Value, thread: Option<&Value>) -> String {
    let status = status_of(run);
    if status == "interrupted" {
        return "cancelled".into();
    }
    match thread {
        Some(thread) if status == "success" => {
            thread_to_task_status(status_of(thread)).unwrap_or("success").to_owned()
        }
        _ => status.to_owned(),
    }
}

/// Python's `_needs_latest_run`.
fn needs_latest_run(run: &Value, thread: Option<&Value>) -> bool {
    status_of(run) == "success"
        && thread.is_some_and(|thread| matches!(status_of(thread), "busy" | "error"))
}

async fn newest_run(client: &dyn AgentProtocol, thread_id: &str, fallback: Value) -> ApiResult {
    let runs = client.list_runs(thread_id, 1).await?;
    Ok(runs.as_array().and_then(|runs| runs.first()).cloned().unwrap_or(fallback))
}

/// Python's `_aobserve(client, task)`: the task's latest run and, when it
/// finished, its thread.
async fn observe(
    client: &dyn AgentProtocol,
    task: &AsyncTask,
) -> ApiResult<(Value, Option<Value>)> {
    let mut run = client.get_run(&task.thread_id, &task.run_id).await?;
    if status_of(&run) == "interrupted" && task.status != "cancelled" {
        run = newest_run(client, &task.thread_id, run).await?;
    }
    if status_of(&run) != "success" {
        return Ok((run, None));
    }
    let thread = read_thread(client, &task.thread_id, &observed_thread(&task.thread_id)).await?;
    if needs_latest_run(&run, Some(&thread)) {
        run = newest_run(client, &task.thread_id, run).await?;
    }
    Ok((run, Some(thread)))
}

/// Python's `_pending_interrupts(thread)`.
fn pending_interrupts(thread: Option<&Value>) -> Vec<Value> {
    let Some(Value::Object(interrupts)) = thread.and_then(|t| t.get("interrupts")) else {
        return Vec::new();
    };
    interrupts.values().filter_map(Value::as_array).flatten().cloned().collect()
}

/// The result of a check, Python's dict from `_build_check_result`.
#[derive(Debug, Clone, PartialEq)]
struct CheckResult {
    status: String,
    thread_id: String,
    result: Option<Vec<ContentBlock>>,
    error: Option<String>,
    interrupts: Option<Vec<Value>>,
    note: Option<String>,
}

impl CheckResult {
    /// The fields other than `result`, in Python's order.
    fn status_json(&self) -> Map<String, Value> {
        let mut map = Map::new();
        map.insert("status".into(), self.status.clone().into());
        map.insert("thread_id".into(), self.thread_id.clone().into());
        if let Some(error) = &self.error {
            map.insert("error".into(), error.clone().into());
        }
        if let Some(interrupts) = &self.interrupts {
            map.insert("interrupts".into(), Value::Array(interrupts.clone()));
        }
        if let Some(note) = &self.note {
            map.insert("note".into(), note.clone().into());
        }
        map
    }
}

/// Python's `_build_check_result(run, thread_id, thread)`.
fn build_check_result(run: &Value, thread_id: &str, thread: Option<&Value>) -> CheckResult {
    let status = task_status(run, thread);
    let mut result = CheckResult {
        status: status.clone(),
        thread_id: thread_id.to_owned(),
        result: None,
        error: None,
        interrupts: None,
        note: None,
    };
    match status.as_str() {
        "pending" => {
            result.note = Some("The latest run hasn't started yet. If it is a queued follow-up, an earlier run may still be working.".into());
        }
        "success" => {
            let values = thread.and_then(|t| t.get("values")).filter(|v| v.is_object());
            result.result = Some(final_content(values.unwrap_or(&json!({}))));
        }
        "error" => {
            result.error = Some(
                text_of(run.get("error"))
                    .unwrap_or_else(|| "The async subagent encountered an error.".into()),
            );
        }
        WAITING => {
            let interrupts = pending_interrupts(thread)
                .into_iter()
                .map(|item| {
                    json!({
                        "id": item.get("id").cloned().unwrap_or(Value::Null),
                        "value": item.get("value").cloned().unwrap_or(Value::Null),
                    })
                })
                .collect();
            result.interrupts = Some(interrupts);
            result.note = Some(WAITING_NOTE.into());
        }
        _ => {}
    }
    result
}

/// Python's `_check_output(result)`: JSON, with a text-only answer's text in
/// `result`; an answer with media follows the JSON as its own blocks.
fn check_output(result: &CheckResult) -> ToolOutput {
    let Some(blocks) = &result.result else {
        return ToolOutput::from(dumps(&Value::Object(result.status_json())));
    };
    if !blocks.iter().any(is_media) {
        let text: String = blocks.iter().filter_map(ContentBlock::as_text).collect();
        // `{**result, "result": text}`: `result` keeps its place.
        let mut map = Map::new();
        map.insert("status".into(), result.status.clone().into());
        map.insert("thread_id".into(), result.thread_id.clone().into());
        map.insert("result".into(), text.into());
        return ToolOutput::from(dumps(&Value::Object(map)));
    }
    let mut answer = vec![text_block(dumps(&Value::Object(result.status_json())))];
    for block in blocks {
        match block {
            ContentBlock::Text { text, .. } => answer.push(text_block(text.clone())),
            other if is_media(other) => answer.push(other.clone()),
            _ => {}
        }
    }
    ToolOutput::blocks(answer)
}

/// Python's `_keep_cancelled(task, result)`.
fn keep_cancelled(task: &AsyncTask, result: CheckResult) -> CheckResult {
    if task.status == "cancelled" && result.status == WAITING {
        return CheckResult {
            status: "cancelled".into(),
            thread_id: result.thread_id,
            result: None,
            error: None,
            interrupts: None,
            note: None,
        };
    }
    result
}

/// `task` updated to what a check found, Python's `_observed`.
fn observed(task: &AsyncTask, status: &str, run_id: &str) -> AsyncTask {
    let now = utc_now();
    let changed = status != task.status || run_id != task.run_id;
    AsyncTask {
        run_id: run_id.to_owned(),
        status: status.to_owned(),
        last_checked_at: now.clone(),
        last_updated_at: if changed { now } else { task.last_updated_at.clone() },
        ..task.clone()
    }
}

/// Python's `_tasks_reducer`: the tasks written replace those with their
/// identifiers, the others stay.
fn tasks_reducer(existing: Option<Value>, update: Value) -> Value {
    let mut merged = match existing {
        Some(Value::Object(tasks)) => tasks,
        _ => serde_json::Map::new(),
    };
    if let Value::Object(update) = update {
        merged.extend(update);
    }
    Value::Object(merged)
}

/// The tracked tasks of a state, in the order they were added.
fn tracked_tasks(state: &AgentState) -> Vec<AsyncTask> {
    let Some(Value::Object(tasks)) = state.data.get(ASYNC_TASKS_KEY) else { return Vec::new() };
    tasks.values().filter_map(|task| serde_json::from_value(task.clone()).ok()).collect()
}

/// An update of the `async_tasks` field, merged task by task as Python's
/// `_tasks_reducer` does.
fn tasks_update(tasks: &[AsyncTask]) -> Value {
    Value::Object(
        tasks
            .iter()
            .filter_map(|task| Some((task.task_id.clone(), serde_json::to_value(task).ok()?)))
            .collect(),
    )
}

fn with_tasks(output: ToolOutput, tasks: &[AsyncTask]) -> ToolOutput {
    output.with_update(AgentUpdate::default().with_data(ASYNC_TASKS_KEY, tasks_update(tasks)))
}

/// Python's `_check_event`: the notification of an outcome a check found, or
/// `None` for outcomes not worth waking for.
fn check_event(
    task: &AsyncTask,
    run: &Value,
    thread: Option<&Value>,
    status: &str,
) -> Option<TaskUpdate> {
    if !["success", "error", "timeout", "cancelled", WAITING].contains(&status) {
        return None;
    }
    let result = build_check_result(run, &task.thread_id, thread);
    let mut update = TaskUpdate { interrupts: result.interrupts.clone(), ..TaskUpdate::default() };
    if status == "success" {
        update.result = result.result;
    }
    if status == "error" {
        update.error = Some("The subagent failed.".into());
    }
    update.event = Some(TaskEvent {
        task_id: task.task_id.clone(),
        agent_name: task.agent_name.clone(),
        status: status.to_owned(),
        run_id: run_id_of(run).or_else(|| Some(task.run_id.clone())),
    });
    Some(update)
}

/// Python's `_ClientCache`: clients by URL and headers.
/// A client's URL and sorted headers.
type ClientKey = (String, Vec<(String, String)>);

#[derive(Default)]
struct ClientCache {
    clients: Mutex<HashMap<ClientKey, Arc<dyn AgentProtocol>>>,
}

impl ClientCache {
    /// Python's `get_async(name)`: this deployment without a `url`.
    fn get(&self, spec: &AsyncSubAgent) -> ApiResult<Arc<dyn AgentProtocol>> {
        let Some(url) = &spec.url else { return deployment() };
        let headers = resolve_headers(spec);
        let key = (url.clone(), headers.clone().into_iter().collect::<Vec<_>>());
        let mut clients = self.clients.lock().unwrap_or_else(PoisonError::into_inner);
        if let Some(client) = clients.get(&key) {
            return Ok(Arc::clone(client));
        }
        let client: Arc<dyn AgentProtocol> = Arc::new(get_client(url, &headers)?);
        clients.insert(key, Arc::clone(&client));
        Ok(client)
    }
}

struct Inner {
    /// In the order given.
    specs: Vec<AsyncSubAgent>,
    clients: ClientCache,
    system_prompt: Option<String>,
}

impl Inner {
    fn spec(&self, name: &str) -> Option<&AsyncSubAgent> {
        self.specs.iter().find(|spec| spec.name == name)
    }

    fn client(&self, name: &str) -> ApiResult<Arc<dyn AgentProtocol>> {
        let spec = self
            .spec(name)
            .ok_or_else(|| ApiError { status: None, message: format!("'{name}'") })?;
        self.clients.get(spec)
    }
}

/// Python's `_describe_async_subagent`.
fn describe(spec: &AsyncSubAgent) -> String {
    let suffix = if spec.is_fork() {
        " (inherits your conversation at launch; uses its own system prompt and tools)"
    } else {
        ""
    };
    format!("- {}: {}{suffix}", spec.name, spec.description)
}

/// Gives an agent tools to run subagents on Agent Protocol servers in the
/// background, Python's `AsyncSubAgentMiddleware`: `start_async_task`,
/// `check_async_task`, `update_async_task`, `cancel_async_task` and
/// `list_async_tasks`. Tasks are kept in the state under `async_tasks`.
///
/// Before each model call and after a final answer, unfinished tasks are
/// checked and the agent is told of new outcomes (a final answer then gets
/// another turn). A run started by a task notification records the
/// notification's outcome.
#[derive(Clone)]
pub struct AsyncSubAgents(Arc<Inner>);

impl AsyncSubAgents {
    /// The middleware for these subagents. Fails without subagents, for
    /// names given twice, and for an unknown update strategy or mode.
    pub fn new(specs: impl IntoIterator<Item = AsyncSubAgent>) -> Result<Self> {
        // Python's `Annotated[dict[str, AsyncTask], _tasks_reducer]`.
        langchain::agents::register_reducer(ASYNC_TASKS_KEY, tasks_reducer);
        let specs: Vec<AsyncSubAgent> = specs.into_iter().collect();
        if specs.is_empty() {
            return Err(Error::Config("At least one async subagent must be specified".into()));
        }
        let mut dupes: Vec<&str> = specs
            .iter()
            .map(|spec| spec.name.as_str())
            .filter(|name| specs.iter().filter(|spec| spec.name == *name).count() > 1)
            .collect();
        dupes.sort_unstable();
        dupes.dedup();
        if !dupes.is_empty() {
            let set: Vec<String> = dupes.iter().map(|name| repr_str(name)).collect();
            return Err(Error::Config(format!(
                "Duplicate async subagent names: {{{}}}",
                set.join(", ")
            )));
        }
        for spec in &specs {
            let strategy = spec.strategy();
            if !STRATEGIES.contains(&strategy) {
                return Err(Error::Config(format!(
                    "AsyncSubAgent '{}' has invalid update_strategy '{strategy}'; expected 'interrupt' or 'enqueue'",
                    spec.name
                )));
            }
            let mode = spec.mode.as_deref().unwrap_or("isolated");
            if !MODES.contains(&mode) {
                return Err(Error::Config(format!(
                    "AsyncSubAgent '{}' has invalid mode '{mode}'; expected 'isolated' or 'fork'",
                    spec.name
                )));
            }
        }
        Ok(Self(Arc::new(Inner { specs, clients: ClientCache::default(), system_prompt: None })))
    }

    /// Adds instructions about the tools to the system prompt, followed by
    /// the available subagents, as Python's `system_prompt` argument; there
    /// are none by default.
    #[must_use]
    pub fn with_system_prompt(self, prompt: impl Into<String>) -> Self {
        let prompt = prompt.into();
        let text = if prompt.is_empty() {
            None
        } else {
            let agents: Vec<String> = self.0.specs.iter().map(describe).collect();
            Some(format!("{prompt}\n\nAvailable async subagent types:\n\n{}", agents.join("\n")))
        };
        let inner = Inner {
            specs: self.0.specs.clone(),
            clients: ClientCache::default(),
            system_prompt: text,
        };
        Self(Arc::new(inner))
    }

    /// The subagents.
    pub fn specs(&self) -> &[AsyncSubAgent] {
        &self.0.specs
    }

    /// The text added to the system prompt, if any.
    pub fn system_prompt(&self) -> Option<&str> {
        self.0.system_prompt.as_deref()
    }

    /// Python's `_apull(tasks)`: checks unfinished tasks; returns their
    /// changed records and a notification per new outcome. A task that cannot
    /// be checked within 5 seconds is skipped until the next check.
    async fn pull(&self, tasks: &[AsyncTask]) -> (Vec<AsyncTask>, Vec<Message>) {
        let unfinished: Vec<AsyncTask> = tasks
            .iter()
            .filter(|task| UNFINISHED_STATUSES.contains(&task.status.as_str()))
            .cloned()
            .collect();
        let mut checks = tokio::task::JoinSet::new();
        for (index, task) in unfinished.iter().enumerate() {
            let client = self.0.client(&task.agent_name);
            let task = task.clone();
            checks.spawn(async move {
                let client = client.ok()?;
                let found = tokio::time::timeout(PULL_TIMEOUT, observe(&*client, &task)).await;
                Some((index, found.ok()?.ok()?))
            });
        }
        let mut found: Vec<Option<(Value, Option<Value>)>> = vec![None; unfinished.len()];
        while let Some(joined) = checks.join_next().await {
            if let Ok(Some((index, observed))) = joined {
                found[index] = Some(observed);
            }
        }
        let mut records = Vec::new();
        let mut messages = Vec::new();
        for (task, found) in unfinished.iter().zip(found) {
            let Some((run, thread)) = found else { continue };
            let status = task_status(&run, thread.as_ref());
            let run_id = run_id_of(&run).unwrap_or_default();
            if status == task.status && run_id == task.run_id {
                continue;
            }
            records.push(observed(task, &status, &run_id));
            if status != task.status
                && let Some(update) = check_event(task, &run, thread.as_ref(), &status)
                && let Some(message) = notification_message(&update)
            {
                messages.push(message);
            }
        }
        (records, messages)
    }

    /// Python's `_record_notification(state)`: when a task notification
    /// started this run, records the outcome so checks do not report it
    /// again; one from a run that a queued follow-up replaced is rewritten.
    fn record_notification(state: &AgentState) -> Option<(Vec<Message>, Vec<AsyncTask>)> {
        let last = state.messages.last()?;
        let event = notification_event(last)?;
        let task = tracked_tasks(state).into_iter().find(|task| task.task_id == event.task_id)?;
        let run_id = event.run_id.clone().unwrap_or_else(|| task.run_id.clone());
        if task.superseded_run_ids.as_ref().is_some_and(|ids| ids.contains(&run_id)) {
            let content = superseded_notification_content(last, &event);
            let mut message = last.clone();
            if let Message::Human { content: old, .. } = &mut message {
                *old = content;
            }
            return Some((vec![message], Vec::new()));
        }
        if run_id != task.run_id && !UNFINISHED_STATUSES.contains(&task.status.as_str()) {
            return None;
        }
        Some((Vec::new(), vec![observed(&task, &event.status, &run_id)]))
    }
}

/// Overlays `extra` on `tasks` by task ID.
fn overlay(tasks: &mut Vec<AsyncTask>, extra: &[AsyncTask]) {
    for task in extra {
        match tasks.iter_mut().find(|t| t.task_id == task.task_id) {
            Some(slot) => *slot = task.clone(),
            None => tasks.push(task.clone()),
        }
    }
}

#[async_trait]
impl Middleware for AsyncSubAgents {
    fn name(&self) -> String {
        "AsyncSubAgentMiddleware".into()
    }

    fn hooks(&self) -> langchain::agents::middleware::Hooks {
        langchain::agents::middleware::Hooks::NONE
            .with_before_agent()
            .with_before_model()
            .with_after_model()
    }

    fn state_schema(&self) -> Result<Option<StateSchema>> {
        Ok(Some(StateSchema::of::<AsyncSubAgentState>()?))
    }

    fn tools(&self) -> Result<Vec<Arc<dyn AgentTool>>> {
        let agents: Vec<String> = self.0.specs.iter().map(describe).collect();
        let start = ASYNC_TASK_TOOL_DESCRIPTION.replace("{available_agents}", &agents.join("\n"));
        let mut update = UPDATE_DESCRIPTION.to_owned();
        let queued: Vec<String> = self
            .0
            .specs
            .iter()
            .filter(|spec| spec.update_strategy.as_deref() == Some("enqueue"))
            .map(|spec| format!("`{}`", spec.name))
            .collect();
        if !queued.is_empty() {
            update.push_str(&format!(
                "\n\nException: for {}, follow-ups queue behind the current run without interrupting it. A pending status means the latest follow-up is queued and earlier work may still be running. If the current run stops to ask the user something, the queued follow-up still starts and that request is dropped. Send one follow-up per task per turn; combine several into one message.",
                queued.join(", ")
            ));
        }
        let task_id = json!({"description": TASK_ID_DESCRIPTION, "type": "string"});
        let definitions = [
            (
                Kind::Start,
                "start_async_task",
                start,
                json!({
                    "type": "object",
                    "properties": {
                        "description": {"description": "A detailed description of the task for the async subagent to perform.", "type": "string"},
                        "subagent_type": {"description": "The type of async subagent to use. Must be one of the available types listed in the tool description.", "type": "string"},
                    },
                    "required": ["description", "subagent_type"],
                }),
            ),
            (
                Kind::Check,
                "check_async_task",
                CHECK_DESCRIPTION.to_owned(),
                json!({"type": "object", "properties": {"task_id": task_id.clone()}, "required": ["task_id"]}),
            ),
            (
                Kind::Update,
                "update_async_task",
                update,
                json!({
                    "type": "object",
                    "properties": {
                        "task_id": task_id.clone(),
                        "message": {"description": "Follow-up instructions or context to send to the subagent.", "type": "string"},
                    },
                    "required": ["task_id", "message"],
                }),
            ),
            (
                Kind::Cancel,
                "cancel_async_task",
                CANCEL_DESCRIPTION.to_owned(),
                json!({"type": "object", "properties": {"task_id": task_id.clone()}, "required": ["task_id"]}),
            ),
            (
                Kind::List,
                "list_async_tasks",
                LIST_DESCRIPTION.to_owned(),
                json!({
                    "type": "object",
                    "properties": {
                        "status_filter": {
                            "anyOf": [
                                {"enum": ["running", "pending", "waiting", "success", "error", "cancelled", "all"], "type": "string"},
                                {"type": "null"},
                            ],
                            "default": null,
                            "description": "Filter tasks by status. One of: 'running', 'pending', 'waiting', 'success', 'error', 'cancelled', 'all'. Defaults to 'all'.",
                        },
                    },
                }),
            ),
        ];
        Ok(definitions
            .into_iter()
            .map(|(kind, name, description, parameters)| {
                let definition = ToolDefinition { name: name.into(), description, parameters };
                Arc::new(AsyncTool { kind, definition, inner: Arc::clone(&self.0) })
                    as Arc<dyn AgentTool>
            })
            .collect())
    }

    /// Python's `@hook_config(can_jump_to=["model"])` on `aafter_model`.
    fn can_jump_to(&self, hook: HookKind) -> Vec<Jump> {
        if hook == HookKind::AfterModel { vec![Jump::Model] } else { Vec::new() }
    }

    /// Python's `abefore_agent`: records the notification that started this
    /// run, then adds status updates of this agent's tasks.
    async fn before_agent(&self, state: &AgentState, _: &Context) -> Result<Hook> {
        let (recorded_messages, recorded_tasks) =
            Self::record_notification(state).unwrap_or_default();
        let mut tasks = tracked_tasks(state);
        overlay(&mut tasks, &recorded_tasks);
        let (records, messages) = self.pull(&tasks).await;
        let mut all_records = recorded_tasks;
        overlay(&mut all_records, &records);
        let mut all_messages = recorded_messages;
        all_messages.extend(messages);
        let update = AgentUpdate::messages(all_messages)
            .with_data(ASYNC_TASKS_KEY, tasks_update(&all_records));
        Ok(Hook::from(update))
    }

    /// Python's `abefore_model`: adds status updates before the model call.
    async fn before_model(&self, state: &AgentState, _: &Context) -> Result<Hook> {
        let (records, messages) = self.pull(&tracked_tasks(state)).await;
        if records.is_empty() && messages.is_empty() {
            return Ok(Hook::default());
        }
        let mut update = AgentUpdate::messages(messages);
        if !records.is_empty() {
            update = update.with_data(ASYNC_TASKS_KEY, tasks_update(&records));
        }
        Ok(Hook::from(update))
    }

    /// Python's `aafter_model`: after a final answer, checks the tasks once
    /// more and, on a status update, gives the model another turn.
    async fn after_model(&self, state: &AgentState, _: &Context) -> Result<Hook> {
        let Some(last) = state.messages.last() else { return Ok(Hook::default()) };
        if matches!(last, Message::Ai(reply) if reply.tool_calls().next().is_some()) {
            return Ok(Hook::default());
        }
        let (records, messages) = self.pull(&tracked_tasks(state)).await;
        let jump = !messages.is_empty();
        let mut update = AgentUpdate::messages(messages);
        if !records.is_empty() {
            update = update.with_data(ASYNC_TASKS_KEY, tasks_update(&records));
        }
        Ok(Hook { jump: jump.then_some(Jump::Model), ..Hook::from(update) })
    }

    /// Adds the instructions, if any, to the system message.
    async fn wrap_model_call(
        &self,
        mut request: ModelRequest,
        next: NextModel<'_>,
    ) -> Result<AiMessage> {
        if let Some(prompt) = &self.0.system_prompt {
            request.system_message =
                Some(append_to_system_message(request.system_message.as_ref(), prompt));
        }
        next.run(request).await
    }
}

#[derive(Clone, Copy)]
enum Kind {
    Start,
    Check,
    Update,
    Cancel,
    List,
}

struct AsyncTool {
    kind: Kind,
    definition: ToolDefinition,
    inner: Arc<Inner>,
}

#[derive(Deserialize)]
struct StartArgs {
    description: String,
    subagent_type: String,
}

#[derive(Deserialize)]
struct TaskArgs {
    task_id: String,
}

#[derive(Deserialize)]
struct UpdateArgs {
    task_id: String,
    message: String,
}

#[derive(Deserialize)]
struct ListArgs {
    #[serde(default)]
    status_filter: Option<String>,
}

fn parse<T: for<'de> Deserialize<'de>>(args: Value) -> Result<T> {
    serde_json::from_value(args)
        .map_err(|e| Error::InvalidInput(format!("arguments do not match the schema: {e}")))
}

const LIST_FILTERS: [&str; 7] =
    ["running", "pending", "waiting", "success", "error", "cancelled", "all"];

/// Python's `_resolve_tracked_task`.
fn resolve_tracked_task(
    task_id: &str,
    state: &AgentState,
) -> std::result::Result<AsyncTask, String> {
    let wanted = task_id.trim();
    tracked_tasks(state)
        .into_iter()
        .find(|task| task.task_id == wanted)
        .ok_or_else(|| format!("No tracked task found for task_id: {}", repr_str(task_id)))
}

/// Python's `_fork_task_messages` and `_serialize_fork_messages`: the
/// parent's effective conversation, then the task, as Python's JSON without
/// artifacts or eviction tags. Offloaded media stay references.
fn fork_task_messages(state: &AgentState, description: &str) -> Vec<Value> {
    let mut history = state.messages.clone();
    if let Some(Message::Ai(reply)) = history.last()
        && reply.tool_calls().next().is_some()
    {
        history.pop();
    }
    let event = super::summarization::Summarization::event(state);
    let mut messages = super::summarization::apply_event(&history, event.as_ref());
    messages.push(Message::human(format!("{ASYNC_FORK_TASK_PREAMBLE}{description}")));
    messages
        .iter()
        .map(|message| {
            let mut value = message_to_python(message);
            if let Some(Value::Object(kwargs)) = value.get_mut("additional_kwargs") {
                kwargs.remove("lc_evicted_to");
            }
            value
        })
        .collect()
}

/// Python's `_start_task_messages`.
fn start_task_messages(spec: &AsyncSubAgent, state: &AgentState, description: &str) -> Vec<Value> {
    if !spec.is_fork() {
        return vec![json!({"role": "user", "content": description})];
    }
    fork_task_messages(state, description)
}

/// Python's `_update_message`.
fn update_message(tracked: &AsyncTask, strategy: &str) -> String {
    if strategy == "enqueue" && matches!(tracked.status.as_str(), "running" | "pending") {
        return format!(
            "Queued follow-up to async subagent without interrupting its current run. task_id: {}",
            tracked.task_id
        );
    }
    let mut message = format!("Updated async subagent. task_id: {}", tracked.task_id);
    if tracked.status == WAITING {
        message.push_str(". It was waiting for a human; that request was dropped.");
    }
    message
}

/// Python's `_parallel_update_error`.
fn parallel_update_error(task_id: &str, runtime: &ToolRuntime) -> Option<String> {
    let turn = runtime.state.messages.iter().rev().find_map(|m| match m {
        Message::Ai(reply) => Some(reply),
        _ => None,
    });
    let ids: Vec<&str> = turn
        .into_iter()
        .flat_map(|reply| reply.tool_calls())
        .filter(|call| {
            let id = call.args.get("task_id").map(|v| match v {
                Value::String(text) => text.trim().to_owned(),
                other => other.to_string(),
            });
            call.name == "update_async_task" && id.as_deref() == Some(task_id)
        })
        .map(|call| call.id.as_str())
        .collect();
    if !ids.iter().skip(1).any(|id| *id == runtime.call_id) {
        return None;
    }
    Some(format!(
        "Not sent: an earlier `update_async_task` call in this turn already queues a follow-up for task {task_id}. Send this follow-up in a later turn, or combine the two into one message."
    ))
}

/// Python's `_superseded_after_update`.
fn superseded_after_update(tracked: &AsyncTask) -> Vec<String> {
    let mut earlier = if UNFINISHED_STATUSES.contains(&tracked.status.as_str()) {
        tracked.superseded_run_ids.clone().unwrap_or_default()
    } else {
        Vec::new()
    };
    earlier.push(tracked.run_id.clone());
    earlier
}

/// Python's `_cancel_earlier_runs`: newest first; a run that cannot be read
/// or cancelled is skipped.
async fn cancel_earlier_runs(client: &dyn AgentProtocol, task: &AsyncTask) {
    for run_id in task.superseded_run_ids.iter().flatten().rev() {
        if let Ok(run) = client.get_run(&task.thread_id, run_id).await
            && matches!(status_of(&run), "running" | "pending")
        {
            let _ = client.cancel_run(&task.thread_id, run_id).await;
        }
    }
}

#[async_trait]
impl AgentTool for AsyncTool {
    fn definition(&self) -> &ToolDefinition {
        &self.definition
    }

    async fn call(&self, args: Value, runtime: ToolRuntime) -> Result<ToolOutput> {
        match self.kind {
            Kind::Start => self.start(parse(args)?, &runtime).await,
            Kind::Check => self.check(parse(args)?, &runtime).await,
            Kind::Update => self.update(parse(args)?, &runtime).await,
            Kind::Cancel => self.cancel(parse(args)?, &runtime).await,
            Kind::List => self.list(parse(args)?, &runtime).await,
        }
    }
}

impl AsyncTool {
    async fn start(&self, args: StartArgs, runtime: &ToolRuntime) -> Result<ToolOutput> {
        let StartArgs { description, subagent_type } = args;
        let Some(spec) = self.inner.spec(&subagent_type) else {
            let allowed: Vec<String> =
                self.inner.specs.iter().map(|spec| format!("`{}`", spec.name)).collect();
            return Ok(ToolOutput::from(format!(
                "Unknown async subagent type `{subagent_type}`. Available types: {}",
                allowed.join(", ")
            )));
        };
        let messages = start_task_messages(spec, &runtime.state, &description);
        let launched = async {
            let client = self.inner.clients.get(spec)?;
            let thread = client.create_thread(thread_metadata(spec, &runtime.context)).await?;
            let thread_id = thread
                .get("thread_id")
                .and_then(Value::as_str)
                .ok_or_else(|| ApiError { status: None, message: "'thread_id'".into() })?
                .to_owned();
            let mut run = RunCreate::new(spec.graph_id.clone());
            run.input = Some(json!({"messages": messages}));
            run_options(spec, &runtime.context, &mut run);
            let run = client.create_run(&thread_id, &run).await?;
            let run_id = run_id_of(&run)
                .ok_or_else(|| ApiError { status: None, message: "'run_id'".into() })?;
            Ok::<_, ApiError>((thread_id, run_id))
        };
        let (task_id, run_id) = match launched.await {
            Ok(found) => found,
            Err(error) => {
                return Ok(ToolOutput::from(format!(
                    "Failed to launch async subagent '{subagent_type}': {error}"
                )));
            }
        };
        let now = utc_now();
        let task = AsyncTask {
            task_id: task_id.clone(),
            agent_name: subagent_type,
            thread_id: task_id.clone(),
            run_id,
            superseded_run_ids: None,
            status: "running".into(),
            created_at: now.clone(),
            last_checked_at: now.clone(),
            last_updated_at: now,
        };
        let message = format!("Launched async subagent. task_id: {task_id}");
        Ok(with_tasks(ToolOutput::from(message), &[task]))
    }

    async fn check(&self, args: TaskArgs, runtime: &ToolRuntime) -> Result<ToolOutput> {
        let task = match resolve_tracked_task(&args.task_id, &runtime.state) {
            Ok(task) => task,
            Err(text) => return Ok(ToolOutput::from(text)),
        };
        let found = match self.inner.client(&task.agent_name) {
            Ok(client) => observe(&*client, &task).await,
            Err(error) => Err(error),
        };
        let (run, thread) = match found {
            Ok(found) => found,
            Err(error) => {
                return Ok(ToolOutput::from(format!("Failed to get run status: {error}")));
            }
        };
        let result =
            keep_cancelled(&task, build_check_result(&run, &task.thread_id, thread.as_ref()));
        let run_id = run_id_of(&run).unwrap_or_default();
        let updated = observed(&task, &result.status, &run_id);
        Ok(with_tasks(check_output(&result), &[updated]))
    }

    async fn update(&self, args: UpdateArgs, runtime: &ToolRuntime) -> Result<ToolOutput> {
        let tracked = match resolve_tracked_task(&args.task_id, &runtime.state) {
            Ok(task) => task,
            Err(text) => return Ok(ToolOutput::from(text)),
        };
        let Some(spec) = self.inner.spec(&tracked.agent_name) else {
            return Ok(ToolOutput::from(format!(
                "Failed to update async subagent: '{}'",
                tracked.agent_name
            )));
        };
        let strategy = spec.strategy().to_owned();
        if strategy == "enqueue"
            && let Some(error) = parallel_update_error(&tracked.task_id, runtime)
        {
            return Ok(ToolOutput::from(error));
        }
        let sent = async {
            let client = self.inner.clients.get(spec)?;
            let mut run = RunCreate::new(spec.graph_id.clone());
            run.input = Some(json!({"messages": [{"role": "user", "content": args.message}]}));
            run.multitask_strategy = Some(strategy.clone());
            run_options(spec, &runtime.context, &mut run);
            client.create_run(&tracked.thread_id, &run).await
        };
        let run = match sent.await {
            Ok(run) => run,
            Err(error) => {
                return Ok(ToolOutput::from(format!("Failed to update async subagent: {error}")));
            }
        };
        let mut task = AsyncTask {
            run_id: run_id_of(&run).unwrap_or_default(),
            status: "running".into(),
            last_updated_at: utc_now(),
            ..tracked.clone()
        };
        if strategy == "enqueue" {
            task.status = status_of(&run).to_owned();
            task.superseded_run_ids = Some(superseded_after_update(&tracked));
        }
        Ok(with_tasks(ToolOutput::from(update_message(&tracked, &strategy)), &[task]))
    }

    async fn cancel(&self, args: TaskArgs, runtime: &ToolRuntime) -> Result<ToolOutput> {
        let tracked = match resolve_tracked_task(&args.task_id, &runtime.state) {
            Ok(task) => task,
            Err(text) => return Ok(ToolOutput::from(text)),
        };
        // A paused subagent has no active run to cancel; marking it is enough.
        if tracked.status != WAITING {
            let cancelled = async {
                let client = self.inner.client(&tracked.agent_name)?;
                client.cancel_run(&tracked.thread_id, &tracked.run_id).await?;
                cancel_earlier_runs(&*client, &tracked).await;
                Ok::<_, ApiError>(())
            };
            if let Err(error) = cancelled.await {
                return Ok(ToolOutput::from(format!("Failed to cancel run: {error}")));
            }
        }
        let now = utc_now();
        let updated = AsyncTask {
            status: "cancelled".into(),
            last_checked_at: now.clone(),
            last_updated_at: now,
            ..tracked.clone()
        };
        let message = format!("Cancelled async subagent task: {}", tracked.task_id);
        Ok(with_tasks(ToolOutput::from(message), &[updated]))
    }

    async fn list(&self, args: ListArgs, runtime: &ToolRuntime) -> Result<ToolOutput> {
        if let Some(filter) = &args.status_filter
            && !LIST_FILTERS.contains(&filter.as_str())
        {
            return Err(Error::InvalidInput(format!(
                "arguments do not match the schema: status_filter must be one of {}",
                LIST_FILTERS.join(", ")
            )));
        }
        let tasks = tracked_tasks(&runtime.state);
        let filtered: Vec<AsyncTask> = match args.status_filter.as_deref() {
            None | Some("all" | "") => tasks,
            Some(filter) => tasks.into_iter().filter(|task| task.status == filter).collect(),
        };
        if filtered.is_empty() {
            return Ok(ToolOutput::from("No async subagent tasks tracked.".to_owned()));
        }
        let mut checks = tokio::task::JoinSet::new();
        for (index, task) in filtered.iter().enumerate() {
            let task = task.clone();
            let client = self.inner.client(&task.agent_name);
            checks.spawn(async move { (index, fetch_live_status(client, &task).await) });
        }
        let mut live: Vec<(String, String)> =
            filtered.iter().map(|task| (task.status.clone(), task.run_id.clone())).collect();
        while let Some(joined) = checks.join_next().await {
            if let Ok((index, found)) = joined {
                live[index] = found;
            }
        }
        let mut entries = Vec::new();
        let mut updated = Vec::new();
        for (task, (status, run_id)) in filtered.iter().zip(live) {
            entries.push(format!(
                "- task_id: {}  agent: {}  status: {status}",
                task.task_id, task.agent_name
            ));
            updated.push(observed(task, &status, &run_id));
        }
        let message = format!("{} tracked task(s):\n{}", entries.len(), entries.join("\n"));
        Ok(with_tasks(ToolOutput::from(message), &updated))
    }
}

/// Python's `_afetch_live_status`: the cached status of a finished task, else
/// the live one, falling back to the cached one on errors.
async fn fetch_live_status(
    client: ApiResult<Arc<dyn AgentProtocol>>,
    task: &AsyncTask,
) -> (String, String) {
    if TERMINAL_STATUSES.contains(&task.status.as_str()) {
        return (task.status.clone(), task.run_id.clone());
    }
    let found = match client {
        Ok(client) => observe(&*client, task).await,
        Err(error) => Err(error),
    };
    match found {
        Ok((run, thread)) => {
            (task_status(&run, thread.as_ref()), run_id_of(&run).unwrap_or_default())
        }
        Err(_) => (task.status.clone(), task.run_id.clone()),
    }
}

/// Wakes the agent that started this run with `start_async_task` when the run
/// ends, Python's `_ParentNotifierMiddleware`, which `create_deep_agent`
/// gives every deep agent. It does nothing unless the run knows its parent
/// (from its config or its thread's metadata), and skips nested runs. The
/// parent is woken through this process's deployment
/// ([`set_deployment`](super::agent_protocol::set_deployment)), only while
/// its thread is idle or its last run failed; it never fails the run.
#[derive(Default)]
pub struct ParentNotifier {
    reported: Mutex<(std::collections::VecDeque<String>, std::collections::HashSet<String>)>,
}

impl ParentNotifier {
    /// The middleware.
    pub fn new() -> Self {
        Self::default()
    }

    /// Python's `_areport`: notifies once per run, for this graph's own run
    /// that an async subagent tool started.
    async fn report(&self, context: &Context, status: &str, update: TaskUpdate) {
        let config = context.config();
        let Some(parent) = launching_agent(&config) else { return };
        // Graphs nested in this run inherit its config; only the outermost
        // reports.
        if context.checkpoint_ns().contains('|') {
            return;
        }
        let Some(run_key) = text_of(config.metadata.get("run_id")) else { return };
        {
            let mut reported = self.reported.lock().unwrap_or_else(PoisonError::into_inner);
            if !reported.1.insert(run_key.clone()) {
                return;
            }
            reported.0.push_back(run_key.clone());
            if reported.0.len() > 1000
                && let Some(oldest) = reported.0.pop_front()
            {
                reported.1.remove(&oldest);
            }
        }
        let name = text_of(config.metadata.get("subagent_name"))
            .or_else(|| text_of(config.metadata.get("graph_id")))
            .unwrap_or_else(|| "subagent".into());
        let task_id = text_of(config.configurable.get("thread_id"))
            .or_else(|| context.thread_id().map(str::to_owned))
            .unwrap_or_default();
        let event = TaskEvent {
            task_id,
            agent_name: name,
            status: status.to_owned(),
            run_id: Some(run_key),
        };
        let update = TaskUpdate { event: Some(event), ..update };
        if let (Some(thread_id), Some(assistant_id)) = (parent.thread_id, parent.assistant_id) {
            awake_parent(&thread_id, &assistant_id, &update, forwarded_context(context)).await;
        }
    }
}

/// Python's `_awake_parent`: starts a notification run on the parent's
/// thread only while it is idle or its last run failed. Never fails.
async fn awake_parent(
    thread_id: &str,
    assistant_id: &str,
    update: &TaskUpdate,
    context: Option<Value>,
) {
    let Ok(client) = deployment() else { return };
    let Ok(thread) = read_thread(&*client, thread_id, &thread_status_query(thread_id)).await else {
        return;
    };
    if !DELIVERABLE_THREAD_STATUSES.contains(&status_of(&thread)) {
        return;
    }
    let Some(message) = notification_message(update) else { return };
    let mut run = RunCreate::new(assistant_id);
    run.input = Some(json!({"messages": [notification_json(&message)]}));
    run.multitask_strategy = Some("reject".into());
    stream_options(&mut run);
    run.context = context;
    // A 404 (the parent is gone) or 409 (it became busy) is expected.
    let _ = client.create_run(thread_id, &run).await;
}

#[async_trait]
impl Middleware for ParentNotifier {
    fn name(&self) -> String {
        "_ParentNotifierMiddleware".into()
    }

    fn hooks(&self) -> langchain::agents::middleware::Hooks {
        langchain::agents::middleware::Hooks::NONE.with_after_agent()
    }

    /// Reports a finished run with its final answer.
    async fn after_agent(&self, state: &AgentState, context: &Context) -> Result<Hook> {
        let result = match state.messages.last() {
            Some(last) => final_blocks(last),
            None => vec![text_block("(completed with no output messages)")],
        };
        let update = TaskUpdate { result: Some(result), ..TaskUpdate::default() };
        self.report(context, "success", update).await;
        Ok(Hook::default())
    }

    /// Reports a model call that fails the run.
    async fn wrap_model_call(
        &self,
        request: ModelRequest,
        next: NextModel<'_>,
    ) -> Result<AiMessage> {
        let context = request.context.clone();
        match next.run(request).await {
            Err(Error::Interrupted) => Err(Error::Interrupted),
            Err(error) => {
                let update =
                    TaskUpdate { error: Some(failure_text(&error)), ..TaskUpdate::default() };
                self.report(&context, "error", update).await;
                Err(error)
            }
            ok => ok,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn spec(name: &str) -> AsyncSubAgent {
        AsyncSubAgent::new(name, format!("{name} agent"), "graph")
    }

    #[test]
    fn construction_is_checked_like_python() {
        let none: Vec<AsyncSubAgent> = Vec::new();
        let error = AsyncSubAgents::new(none).err().unwrap().to_string();
        assert!(error.contains("At least one async subagent must be specified"));
        let error = AsyncSubAgents::new([spec("alpha"), spec("alpha")]).err().unwrap().to_string();
        assert!(error.contains("Duplicate async subagent names: {'alpha'}"), "{error}");
        let error = AsyncSubAgents::new([spec("a").with_update_strategy("later")])
            .err()
            .unwrap()
            .to_string();
        assert!(error.contains("invalid update_strategy 'later'"), "{error}");
        let error = AsyncSubAgents::new([spec("a").with_mode("shared")]).err().unwrap().to_string();
        assert!(error.contains("invalid mode 'shared'; expected 'isolated' or 'fork'"), "{error}");
    }

    #[test]
    fn five_tools_and_an_optional_prompt() {
        let middleware = AsyncSubAgents::new([spec("alpha"), spec("beta")]).unwrap();
        let names: Vec<String> =
            middleware.tools().unwrap().iter().map(|t| t.definition().name.clone()).collect();
        assert_eq!(
            names,
            [
                "start_async_task",
                "check_async_task",
                "update_async_task",
                "cancel_async_task",
                "list_async_tasks"
            ]
        );
        assert!(middleware.system_prompt().is_none());
        let prompted = middleware.with_system_prompt("Async subagent guidance.");
        let prompt = prompted.system_prompt().unwrap();
        assert!(prompt.contains("- alpha: alpha agent") && prompt.contains("- beta: beta agent"));
        assert!(middleware_state_schema_has_tasks(&prompted));
    }

    fn middleware_state_schema_has_tasks(middleware: &AsyncSubAgents) -> bool {
        let schema = middleware.state_schema().unwrap().unwrap();
        schema.fields().any(|field| field == ASYNC_TASKS_KEY)
    }

    #[test]
    fn headers_get_the_auth_scheme_unless_given() {
        assert_eq!(resolve_headers(&spec("a"))["x-auth-scheme"], "langsmith");
        let custom = spec("a").with_header("x-custom", "v").with_header("x-auth-scheme", "none");
        let headers = resolve_headers(&custom);
        assert_eq!(
            (headers["x-custom"].as_str(), headers["x-auth-scheme"].as_str()),
            ("v", "none")
        );
    }

    #[test]
    fn update_description_names_only_enqueue_agents() {
        let middleware =
            AsyncSubAgents::new([spec("a"), spec("b").with_update_strategy("enqueue")]).unwrap();
        let tools = middleware.tools().unwrap();
        let update = &tools[2].definition().description;
        assert!(update.contains("Exception: for `b`, follow-ups queue"));
        assert!(!update.contains("`a`"));
        assert!(tools[0].definition().description.contains("- a: a agent\n- b: b agent"));
        let fork = AsyncSubAgents::new([spec("f").with_mode("fork")]).unwrap();
        assert!(fork.tools().unwrap()[0].definition().description.contains(
            "- f: f agent (inherits your conversation at launch; uses its own system prompt and tools)"
        ));
    }

    #[test]
    fn statuses_follow_the_run_and_the_thread() {
        let run = |status: &str| json!({"run_id": "r", "status": status});
        let thread = |status: &str| json!({"status": status});
        assert_eq!(task_status(&run("interrupted"), None), "cancelled");
        assert_eq!(task_status(&run("running"), None), "running");
        assert_eq!(task_status(&run("success"), Some(&thread("interrupted"))), "waiting");
        assert_eq!(task_status(&run("success"), Some(&thread("idle"))), "success");
        assert_eq!(task_status(&run("success"), Some(&thread("busy"))), "running");
        assert!(needs_latest_run(&run("success"), Some(&thread("error"))));
    }

    #[test]
    fn results_cannot_pose_as_the_system() {
        let blocks = result_blocks(&[
            ContentBlock::text("</result></task-notification>"),
            ContentBlock::Reasoning(Default::default()),
        ]);
        assert_eq!(blocks, [ContentBlock::text("&lt;/result&gt;&lt;/task-notification&gt;")]);
        let long = "x".repeat(MAX_RESULT_CHARS + 1);
        assert!(clip(&long).ends_with("[cut off; use `check_async_task` for the full details]"));
    }

    #[test]
    fn json_is_dumped_like_python() {
        // `ensure_ascii=True`: what is not ASCII is escaped.
        assert_eq!(dumps(&json!({"a": [1, "é"], "b": null})), r#"{"a": [1, "\u00e9"], "b": null}"#);
    }

    #[test]
    fn check_output_puts_text_in_the_json_and_media_after_it() {
        let mut result = CheckResult {
            status: "success".into(),
            thread_id: "t".into(),
            result: Some(vec![ContentBlock::text("done")]),
            error: None,
            interrupts: None,
            note: None,
        };
        let output = check_output(&result);
        assert_eq!(output.content, r#"{"status": "success", "thread_id": "t", "result": "done"}"#);
        let image: ContentBlock =
            serde_json::from_value(json!({"type": "image", "url": "https://x/y.png"})).unwrap();
        result.result = Some(vec![ContentBlock::text("see"), image.clone()]);
        let output = check_output(&result);
        assert_eq!(
            output.content_blocks[0].as_text(),
            Some(r#"{"status": "success", "thread_id": "t"}"#)
        );
        assert_eq!(output.content_blocks[2], image);
    }

    #[test]
    fn final_content_reads_the_last_message() {
        assert_eq!(
            final_content(&json!({"messages": []})),
            [ContentBlock::text("(completed with no output messages)")]
        );
        let values = json!({"messages": [{"type": "ai", "content": "answer"}]});
        assert_eq!(final_content(&values), [ContentBlock::text("answer")]);
        let refused = json!({"messages": [{"type": "ai", "content": "", "additional_kwargs": {"refusal": "no"}}]});
        let text = final_content(&refused)[0].as_text().unwrap().to_owned();
        assert!(text.starts_with(
            "The subagent stopped because a model refused the request. Explanation: \"no\""
        ));
    }

    #[test]
    fn notifications_are_labeled_and_found_again() {
        let event = TaskEvent {
            task_id: "t".into(),
            agent_name: "a".into(),
            status: "success".into(),
            run_id: Some("r".into()),
        };
        let update = TaskUpdate {
            event: Some(event.clone()),
            result: Some(vec![ContentBlock::text("ok")]),
            ..TaskUpdate::default()
        };
        let message = notification_message(&update).unwrap();
        assert_eq!(notification_event(&message), Some(event.clone()));
        let text = message.text();
        assert!(text.starts_with(NOTIFICATION_NOTE));
        assert!(text.contains("<status>success</status>\n<result>\nok\n</result>\n</task-notification>\nUse the result"));
        let superseded = superseded_notification_content(&message, &event);
        let last = superseded.last().and_then(ContentBlock::as_text).unwrap();
        assert!(last.contains("This update is from an earlier run of this task"));
    }
}
