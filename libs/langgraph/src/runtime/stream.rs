//! Watching a run.

use std::collections::HashSet;
use std::fmt;
use std::str::FromStr;
use std::sync::{Arc, Mutex, PoisonError};

use langchain_core::Message;
use langchain_core::messages::{AiMessageChunk, ToolCall, ToolMessage};
use langgraph_checkpoint::Interrupt;
use langgraph_checkpoint::checkpoint::EXCLUDED_METADATA_KEYS;
use serde::Serialize;
use serde_json::{Map, Value, json};
use tokio::sync::mpsc::UnboundedSender;

use super::RunOutput;

/// Which events to produce, Python's `StreamMode`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum StreamMode {
    /// The whole state after each step, Python's `"values"`.
    Values,
    /// The update of each node, Python's `"updates"`.
    Updates,
    /// Model output as it arrives and messages nodes write, Python's
    /// `"messages"`.
    Messages,
    /// Whatever nodes emit, Python's `"custom"`.
    Custom,
    /// Each checkpoint as it is made, in the format of
    /// [`Graph::get_state`](crate::Graph::get_state), Python's
    /// `"checkpoints"`. Only graphs with a checkpointer make checkpoints.
    Checkpoints,
    /// Starts and results of tasks, Python's `"tasks"`.
    Tasks,
    /// Tool calls as they start, report progress, finish, and fail, Python's
    /// `"tools"`.
    Tools,
    /// Checkpoints and tasks with their step and time, Python's `"debug"`.
    Debug,
}

impl StreamMode {
    /// Every mode, for one stream of everything that happens. For events in
    /// the format of LangChain's `astream_events`, use
    /// [`Graph::stream_events`](crate::Graph::stream_events).
    pub const ALL: [Self; 8] = [
        Self::Values,
        Self::Updates,
        Self::Messages,
        Self::Custom,
        Self::Checkpoints,
        Self::Tasks,
        Self::Tools,
        Self::Debug,
    ];

    /// Python's name of the mode, such as `"values"`.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Values => "values",
            Self::Updates => "updates",
            Self::Messages => "messages",
            Self::Custom => "custom",
            Self::Checkpoints => "checkpoints",
            Self::Tasks => "tasks",
            Self::Tools => "tools",
            Self::Debug => "debug",
        }
    }
}

impl fmt::Display for StreamMode {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for StreamMode {
    type Err = langchain_core::Error;

    fn from_str(name: &str) -> langchain_core::Result<Self> {
        Self::ALL.into_iter().find(|mode| mode.as_str() == name).ok_or_else(|| {
            langchain_core::Error::InvalidInput(format!("unknown stream mode `{name}`"))
        })
    }
}

impl Serialize for StreamMode {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        serializer.serialize_str(self.as_str())
    }
}

/// Something that happened.
#[derive(Debug, Clone)]
pub struct Event {
    /// The graph it happened in, Python's namespace tuple: empty for the
    /// graph the run started, `["node:<task id>"]` for a graph that node
    /// runs, `["node:<task id>", "child:<task id>"]` for one that runs inside
    /// that, with a further `"1"`, `"2"`, ... for the second, third, ...
    /// graph one task runs. Tasks of the functional API belong to the graph
    /// that calls them.
    pub namespace: Vec<String>,
    /// The node, or empty for events of the graph itself.
    pub node: String,
    /// What happened.
    pub kind: EventKind,
}

/// Content of an event.
#[derive(Debug, Clone)]
pub enum EventKind {
    /// State after a step, for [`StreamMode::Values`]. When the run stops
    /// for an interrupt, the state with its questions under
    /// `"__interrupt__"`, as in Python.
    State(Value),
    /// Output of a node, for [`StreamMode::Updates`]: `null` for a node
    /// that only chose where to go next, Python's `{node: None}`. Its step
    /// may still fail or be interrupted.
    Update(Value),
    /// Output of a node reused from the cache or from the saved results of
    /// its step instead of running it, Python's updates chunk
    /// `{node: update, "__metadata__": {"cached": True}}`.
    CachedUpdate(Value),
    /// Questions of a node that paused the graph, for
    /// [`StreamMode::Updates`], Python's `{"__interrupt__": (...)}`. Empty
    /// for a pause at a configured breakpoint.
    Interrupt(Vec<Interrupt>),
    /// A message, for [`StreamMode::Messages`], Python's
    /// `(message, metadata)`.
    Message {
        /// A part of a model reply, a message a node wrote, or an event of
        /// the v3 message protocol.
        message: StreamMessage,
        /// Where it came from: `langgraph_step`, `langgraph_node`,
        /// `langgraph_triggers`, `langgraph_path`,
        /// `langgraph_checkpoint_ns`, the `ls_*` keys of the model, the
        /// run's metadata and tags.
        metadata: Map<String, Value>,
    },
    /// Emitted by the node, for [`StreamMode::Custom`].
    Custom(Value),
    /// A checkpoint was made, for [`StreamMode::Checkpoints`].
    Checkpoint(Box<CheckpointPayload>),
    /// A task starts, for [`StreamMode::Tasks`].
    TaskStart(TaskPayload),
    /// A task ended, for [`StreamMode::Tasks`].
    TaskResult(TaskResultPayload),
    /// A checkpoint or task with its step, for [`StreamMode::Debug`].
    Debug(Box<DebugPayload>),
    /// A tool call started, for [`StreamMode::Tools`].
    ToolStarted(ToolCall),
    /// A running tool call reported progress, with
    /// [`Context::tool_progress`](super::Context::tool_progress).
    ToolProgress {
        /// The call, as in [`ToolCall::id`].
        tool_call_id: String,
        /// Whatever the tool reported.
        data: Value,
    },
    /// A tool call finished, with what the model is shown.
    ToolEnded(ToolMessage),
    /// A tool call failed with an error.
    ToolFailed {
        /// The call, as in [`ToolCall::id`].
        tool_call_id: String,
        /// The text of the error.
        message: String,
    },
}

/// The message of [`EventKind::Message`].
#[derive(Debug, Clone, PartialEq)]
pub enum StreamMessage {
    /// A part of a model reply, Python's `AIMessageChunk`.
    Chunk(AiMessageChunk),
    /// A whole message a node wrote to the state.
    Message(Message),
    /// An event of the message protocol of v3 streams (`message-start`,
    /// `content-block-start`, `content-block-delta`, `content-block-finish`,
    /// `message-finish`), Python's `MessagesData`.
    Protocol(Value),
}

impl StreamMessage {
    /// The message as JSON.
    pub fn to_json(&self) -> Value {
        match self {
            Self::Chunk(chunk) => super::json(chunk),
            Self::Message(message) => super::json(message),
            Self::Protocol(event) => event.clone(),
        }
    }
}

/// A task that starts, Python's `TaskPayload`.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct TaskPayload {
    /// Identifier of the task, as [`Context::task_id`](super::Context::task_id).
    pub id: String,
    /// The node.
    pub name: String,
    /// What it gets: the state, or the argument of a
    /// [`Goto::Send`](super::Goto::Send).
    pub input: Value,
    /// Why it runs, Python's `triggers`.
    pub triggers: Vec<String>,
    /// The run's metadata without LangGraph's own keys, and its tags under
    /// `"tags"`; absent when there is none.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub metadata: Option<Map<String, Value>>,
}

/// How a task ended, Python's `TaskResultPayload`.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct TaskResultPayload {
    /// Identifier of the task.
    pub id: String,
    /// The node.
    pub name: String,
    /// Why it failed.
    pub error: Option<String>,
    /// What it wrote, by field of the state.
    pub result: Map<String, Value>,
    /// Questions it asked, Python's `asdict(Interrupt)`.
    pub interrupts: Vec<Value>,
}

/// A checkpoint as it is made, Python's `CheckpointPayload`.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct CheckpointPayload {
    /// Where it is: `{"configurable": {"thread_id", "checkpoint_ns",
    /// "checkpoint_id"}}`.
    pub config: Value,
    /// Where the checkpoint before it is, or `null`.
    pub parent_config: Value,
    /// The state.
    pub values: Value,
    /// Its metadata: source, step, parents, and the run's metadata.
    pub metadata: Value,
    /// Nodes that run next.
    pub next: Vec<String>,
    /// The tasks of the next step, Python's `CheckpointTask`s: `id`,
    /// `name`, `interrupts` and `state`, with `result` once a task finished
    /// or `error` (and no `interrupts`) if it failed.
    pub tasks: Vec<Value>,
}

/// What [`StreamMode::Debug`] reports, Python's `DebugPayload`.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct DebugPayload {
    /// The step of a checkpoint, or the step a task runs in.
    pub step: i64,
    /// When, in ISO 8601.
    pub timestamp: String,
    /// `"checkpoint"`, `"task"` or `"task_result"`.
    #[serde(rename = "type")]
    pub kind: String,
    /// The [`CheckpointPayload`], [`TaskPayload`] or [`TaskResultPayload`].
    pub payload: Value,
}

/// An interrupt as Python's streams show it, `asdict(Interrupt)`.
pub(crate) fn interrupt_json(open: &Interrupt) -> Value {
    json!({
        "value": open.value,
        "id": open.id,
        "response_schema": open.response_schema,
    })
}

/// The metadata of a [`TaskPayload`]: the run's metadata without
/// LangGraph's own keys, and its tags without `seq:step:` ones under
/// `"tags"`. Python `map_debug_tasks`.
pub(crate) fn task_metadata(
    metadata: &Map<String, Value>,
    tags: &[String],
) -> Option<Map<String, Value>> {
    let mut kept: Map<String, Value> = metadata
        .iter()
        .filter(|(key, _)| !EXCLUDED_METADATA_KEYS.contains(&key.as_str()))
        .map(|(key, value)| (key.clone(), value.clone()))
        .collect();
    if let Some(tags) = user_tags(tags) {
        kept.insert("tags".into(), tags.into());
    }
    (!kept.is_empty()).then_some(kept)
}

/// Tags without LangChain's `seq:step:` ones, or `None` if none are left.
/// Python `filter_to_user_tags`.
pub(crate) fn user_tags(tags: &[String]) -> Option<Vec<String>> {
    let kept: Vec<String> =
        tags.iter().filter(|tag| !tag.starts_with("seq:step")).cloned().collect();
    (!kept.is_empty()).then_some(kept)
}

impl Event {
    /// The mode the event belongs to.
    pub fn mode(&self) -> StreamMode {
        match &self.kind {
            EventKind::State(_) => StreamMode::Values,
            EventKind::Update(_) | EventKind::CachedUpdate(_) | EventKind::Interrupt(_) => {
                StreamMode::Updates
            }
            EventKind::Message { .. } => StreamMode::Messages,
            EventKind::Custom(_) => StreamMode::Custom,
            EventKind::Checkpoint(_) => StreamMode::Checkpoints,
            EventKind::TaskStart(_) | EventKind::TaskResult(_) => StreamMode::Tasks,
            EventKind::Debug(_) => StreamMode::Debug,
            EventKind::ToolStarted(_)
            | EventKind::ToolProgress { .. }
            | EventKind::ToolEnded(_)
            | EventKind::ToolFailed { .. } => StreamMode::Tools,
        }
    }

    /// The payload as Python's `stream` yields it: the state for `values`,
    /// `{node: update}` for `updates`, `[message, metadata]` for
    /// `messages`, and Python's payload dicts for the other modes.
    pub fn payload(&self) -> Value {
        self.payload_with(None)
    }

    /// The payload with only `output_keys` of the state, Python's
    /// `output_keys`.
    pub(crate) fn payload_with(&self, output_keys: Option<&OutputKeys>) -> Value {
        match &self.kind {
            EventKind::State(state) => select_values(state, output_keys),
            EventKind::Update(update) => {
                let mut chunk = Map::new();
                chunk.insert(self.node.clone(), select_update(update, output_keys));
                Value::Object(chunk)
            }
            EventKind::CachedUpdate(update) => {
                let mut chunk = Map::new();
                chunk.insert(self.node.clone(), select_update(update, output_keys));
                chunk.insert("__metadata__".into(), json!({ "cached": true }));
                Value::Object(chunk)
            }
            EventKind::Interrupt(open) => {
                json!({ "__interrupt__": open.iter().map(interrupt_json).collect::<Vec<_>>() })
            }
            EventKind::Message { message, metadata } => {
                json!([message.to_json(), Value::Object(metadata.clone())])
            }
            EventKind::Custom(value) => value.clone(),
            EventKind::Checkpoint(payload) => super::json(payload),
            EventKind::TaskStart(payload) => super::json(payload),
            EventKind::TaskResult(payload) => super::json(payload),
            EventKind::Debug(payload) => super::json(payload),
            EventKind::ToolStarted(call) => json!({
                "event": "tool-started",
                "tool_call_id": call.id,
                "tool_name": call.name,
                "input": call.args,
            }),
            EventKind::ToolProgress { tool_call_id, data } => json!({
                "event": "tool-output-delta",
                "tool_call_id": tool_call_id,
                "delta": data,
            }),
            EventKind::ToolEnded(message) => json!({
                "event": "tool-finished",
                "tool_call_id": message.tool_call_id,
                // Python's `ToolMessage`, a message with its role.
                "output": super::json(&langchain_core::Message::Tool(message.clone())),
            }),
            EventKind::ToolFailed { tool_call_id, message } => json!({
                "event": "tool-error",
                "tool_call_id": tool_call_id,
                "message": message,
            }),
        }
    }

    /// The event as Python's `stream(version="v2")` yields it.
    pub fn to_part(&self) -> StreamPart {
        self.part_with(None)
    }

    pub(crate) fn part_with(&self, output_keys: Option<&OutputKeys>) -> StreamPart {
        let mode = self.mode();
        let mut data = self.payload_with(output_keys);
        let interrupts = match (mode, &mut data) {
            // `values` parts carry their questions apart.
            (StreamMode::Values, Value::Object(state)) => match state.remove("__interrupt__") {
                Some(Value::Array(open)) => Some(open),
                _ => Some(Vec::new()),
            },
            (StreamMode::Values, _) => Some(Vec::new()),
            _ => None,
        };
        StreamPart { mode, ns: self.namespace.clone(), data, interrupts }
    }
}

/// Which fields of the state a stream shows, Python's `output_keys`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum OutputKeys {
    /// One field: `values` show its value alone, `updates` what a node
    /// wrote to it.
    One(String),
    /// Some fields: `values` and `updates` show only these.
    Many(Vec<String>),
}

fn select_values(state: &Value, keys: Option<&OutputKeys>) -> Value {
    match (keys, state) {
        (None, _) => state.clone(),
        (Some(OutputKeys::One(key)), Value::Object(state)) => {
            // Python: only the questions when the output is one channel.
            match state.get("__interrupt__") {
                Some(open) => json!({ "__interrupt__": open }),
                None => state.get(key).cloned().unwrap_or(Value::Null),
            }
        }
        (Some(OutputKeys::Many(keys)), Value::Object(state)) => Value::Object(
            state
                .iter()
                .filter(|(key, _)| key.as_str() == "__interrupt__" || keys.contains(key))
                .map(|(key, value)| (key.clone(), value.clone()))
                .collect(),
        ),
        (Some(_), other) => other.clone(),
    }
}

/// Python `map_output_updates`: the fields of an update that are output
/// keys, or `None` if it wrote none of them.
fn select_update(update: &Value, keys: Option<&OutputKeys>) -> Value {
    match (keys, update) {
        (Some(OutputKeys::One(key)), Value::Object(update)) => {
            update.get(key).cloned().unwrap_or(Value::Null)
        }
        (keys, Value::Object(update)) => {
            let kept: Map<String, Value> = update
                .iter()
                .filter(|(key, _)| match keys {
                    Some(OutputKeys::Many(keys)) => keys.contains(key),
                    _ => true,
                })
                .map(|(key, value)| (key.clone(), value.clone()))
                .collect();
            if kept.is_empty() { Value::Null } else { Value::Object(kept) }
        }
        (_, other) => other.clone(),
    }
}

/// An event as Python's `stream(version="v2")` yields it, `StreamPart`:
/// `{"type": mode, "ns": namespace, "data": payload}`, with
/// `"interrupts"` for `values`.
#[derive(Debug, Clone, PartialEq)]
pub struct StreamPart {
    /// Python's `type`.
    pub mode: StreamMode,
    /// Python's `ns`.
    pub ns: Vec<String>,
    /// Python's `data`.
    pub data: Value,
    /// Questions of a `values` part, `asdict(Interrupt)`; `None` for other
    /// modes.
    pub interrupts: Option<Vec<Value>>,
}

impl StreamPart {
    /// The part as Python's dict.
    pub fn to_json(&self) -> Value {
        let mut part = Map::new();
        part.insert("type".into(), self.mode.as_str().into());
        part.insert("ns".into(), self.ns.clone().into());
        part.insert("data".into(), self.data.clone());
        if let Some(interrupts) = &self.interrupts {
            part.insert("interrupts".into(), interrupts.clone().into());
        }
        Value::Object(part)
    }
}

/// Item of a streamed run.
// Events are the common item; boxing them would cost an allocation each.
#[allow(clippy::large_enum_variant)]
#[derive(Debug, Clone)]
pub enum StreamItem<S> {
    /// Something happened.
    Event(Event),
    /// The run ended. Always the last item unless the run failed.
    Output(RunOutput<S>),
}

/// Where events go, if anyone listens.
#[derive(Clone)]
pub(crate) struct Sink {
    pub sender: UnboundedSender<Event>,
    pub modes: Arc<[StreamMode]>,
    /// Python's `CONFIG_KEY_STREAM_MESSAGES_V2`: model output goes out as
    /// events of the message protocol, for v3 streams.
    pub messages_v2: bool,
    /// Set for the graph inside a task of the functional API, which in
    /// Python is a task of the calling graph: it makes no checkpoints of
    /// its own, and its interrupts are reported by the caller.
    pub functional_task: bool,
    /// Ids of messages already streamed or given to a node, Python's
    /// `StreamMessagesHandler.seen`.
    pub seen: Arc<Mutex<HashSet<String>>>,
}

impl Sink {
    pub fn new(sender: UnboundedSender<Event>, modes: Vec<StreamMode>) -> Self {
        Self {
            sender,
            modes: modes.into(),
            messages_v2: false,
            functional_task: false,
            seen: Arc::default(),
        }
    }

    pub fn send(&self, namespace: &[String], node: &str, kind: EventKind) {
        // The receiver only disappears together with the run.
        let _ = self.sender.send(Event { namespace: namespace.to_vec(), node: node.into(), kind });
    }

    pub fn wants(&self, mode: StreamMode) -> bool {
        self.modes.contains(&mode)
    }

    /// Records a message id as seen; whether it was new.
    pub fn see(&self, id: &str) -> bool {
        self.seen.lock().unwrap_or_else(PoisonError::into_inner).insert(id.to_owned())
    }
}

pub(crate) fn to_json(value: &impl Serialize) -> langchain_core::Result<Value> {
    langchain_core::utils::python::to_value(value)
        .map_err(|e| langchain_core::Error::InvalidInput(format!("value is not JSON: {e}")))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn event(kind: EventKind) -> Event {
        Event { namespace: vec!["a:1".into()], node: "n".into(), kind }
    }

    #[test]
    fn updates_are_keyed_by_node() {
        let update = event(EventKind::Update(json!({"x": 1})));
        assert_eq!(update.payload(), json!({"n": {"x": 1}}));
        let none = event(EventKind::Update(json!({})));
        assert_eq!(none.payload(), json!({"n": null}));
        let cached = event(EventKind::CachedUpdate(json!({"x": 1})));
        assert_eq!(cached.payload(), json!({"n": {"x": 1}, "__metadata__": {"cached": true}}));
    }

    #[test]
    fn values_parts_carry_interrupts_apart() {
        let state = event(EventKind::State(json!({"x": 1, "__interrupt__": [{"value": 1}]})));
        let part = state.to_part();
        assert_eq!(
            part.to_json(),
            json!({"type": "values", "ns": ["a:1"], "data": {"x": 1},
                   "interrupts": [{"value": 1}]})
        );
        let plain = event(EventKind::State(json!({"x": 1}))).to_part();
        assert_eq!(plain.interrupts, Some(Vec::new()));
        let custom = event(EventKind::Custom(json!(3))).to_part();
        assert_eq!(custom.to_json(), json!({"type": "custom", "ns": ["a:1"], "data": 3}));
    }

    #[test]
    fn output_keys_select_fields() {
        let state = event(EventKind::State(json!({"x": 1, "y": 2})));
        let one = OutputKeys::One("x".into());
        assert_eq!(state.payload_with(Some(&one)), json!(1));
        let many = OutputKeys::Many(vec!["y".into()]);
        assert_eq!(state.payload_with(Some(&many)), json!({"y": 2}));
        let update = event(EventKind::Update(json!({"x": 1})));
        assert_eq!(update.payload_with(Some(&many)), json!({"n": null}));
        assert_eq!(update.payload_with(Some(&one)), json!({"n": 1}));
    }

    #[test]
    fn task_metadata_drops_framework_keys() {
        let mut metadata = Map::new();
        metadata.insert("thread_id".into(), "t".into());
        metadata.insert("langgraph_step".into(), 1.into());
        metadata.insert("lc_agent_name".into(), "a".into());
        let tags = vec!["seq:step:1".to_owned(), "user".to_owned()];
        assert_eq!(
            task_metadata(&metadata, &tags).map(Value::Object),
            Some(json!({"lc_agent_name": "a", "tags": ["user"]}))
        );
        assert_eq!(task_metadata(&Map::new(), &["seq:step:2".into()]), None);
    }

    #[test]
    fn modes_have_python_names() {
        for mode in StreamMode::ALL {
            assert_eq!(mode.as_str().parse::<StreamMode>().unwrap(), mode);
        }
    }
}
