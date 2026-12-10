//! Watching a run.

use std::sync::Arc;

use langchain_core::messages::{AiMessageChunk, ToolCall, ToolMessage};
use langgraph_checkpoint::{Interrupt, Source, Task};
use serde::Serialize;
use serde_json::Value;
use tokio::sync::mpsc::UnboundedSender;

use super::RunOutput;

/// Which events to produce.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StreamMode {
    /// The whole state after each step.
    Values,
    /// The update of each node.
    Updates,
    /// Model output as it arrives.
    Messages,
    /// Whatever nodes emit.
    Custom,
    /// Starts, ends and failures of nodes.
    Tasks,
    /// Tool calls of agents as they start, report progress, and end.
    Tools,
    /// Everything about checkpoints and tasks, for finding out what a run did:
    /// [`EventKind::Checkpoint`], [`EventKind::TaskStart`], and
    /// [`EventKind::TaskResult`].
    Debug,
}

impl StreamMode {
    /// Every mode, for one stream of everything that happens. For events in
    /// the format of LangChain's `astream_events`, use
    /// [`Graph::stream_events`](crate::Graph::stream_events).
    pub const ALL: [Self; 7] = [
        Self::Values,
        Self::Updates,
        Self::Messages,
        Self::Custom,
        Self::Tasks,
        Self::Tools,
        Self::Debug,
    ];
}

/// Something that happened.
#[derive(Debug, Clone)]
pub struct Event {
    /// Empty for the top-level graph; otherwise identifies the subgraph call.
    pub namespace: String,
    /// The node, or empty for [`EventKind::State`].
    pub node: String,
    /// What happened.
    pub kind: EventKind,
}

/// Content of an event.
#[derive(Debug, Clone)]
pub enum EventKind {
    /// State after a step.
    State(Value),
    /// Output of a node. Its step may still fail or be interrupted.
    Update(Value),
    /// Output of a node reused from the cache instead of running it, Python's
    /// updates chunk `{node: update, "__metadata__": {"cached": True}}`. For
    /// [`StreamMode::Updates`]; the node has a [`Started`](Self::Started)
    /// event but no [`Ended`](Self::Ended) one, as in Python.
    CachedUpdate(Value),
    /// Part of a model reply. After a retry, parts repeat.
    Message(AiMessageChunk),
    /// Emitted by the node.
    Custom(Value),
    /// A question that paused the graph.
    Interrupt(Interrupt),
    /// The node started.
    Started,
    /// The node failed, after any retries.
    Failed(String),
    /// The node finished. Its step may still fail or be interrupted.
    Ended,
    /// A tool call started.
    ToolStarted(ToolCall),
    /// A tool call ended, with what the model is shown.
    ToolEnded(ToolMessage),
    /// A running tool call reported progress, with
    /// [`Context::tool_progress`](super::Context::tool_progress).
    ToolProgress {
        /// The call, as in [`ToolCall::id`].
        tool_call_id: String,
        /// Whatever the tool reported.
        data: Value,
    },
    /// A checkpoint was made, for [`StreamMode::Debug`].
    Checkpoint(DebugCheckpoint),
    /// A task starts, for [`StreamMode::Debug`].
    TaskStart(DebugTask),
    /// A task ended, for [`StreamMode::Debug`].
    TaskResult(DebugTaskResult),
}

/// A checkpoint, as [`StreamMode::Debug`] reports it.
///
/// With [`Durability::Exit`](super::Durability::Exit) only the last checkpoint
/// of a run is written; the others are reported but cannot be loaded.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct DebugCheckpoint {
    /// Identifier, for [`RunConfig::at_checkpoint`](super::RunConfig::at_checkpoint).
    pub checkpoint_id: String,
    /// The checkpoint before it.
    pub parent_id: Option<String>,
    /// Python's step, as in checkpoint metadata (`-1` for the first input).
    pub step: i64,
    /// What made it.
    pub source: Source,
    /// The whole state.
    pub state: Value,
    /// Tasks of the next step.
    pub next: Vec<Task>,
}

/// A task that starts, as [`StreamMode::Debug`] reports it.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct DebugTask {
    /// Identifier of the task, as [`Context::task_id`](super::Context::task_id).
    pub task_id: String,
    /// The step the task runs in, Python's `langgraph_step`.
    pub step: u64,
    /// The argument given with [`Goto::Send`](super::Goto::Send).
    pub arg: Option<Value>,
}

/// How a task ended, as [`StreamMode::Debug`] reports it.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct DebugTaskResult {
    /// Identifier of the task.
    pub task_id: String,
    /// The step the task ran in, Python's `langgraph_step`.
    pub step: u64,
    /// The command it returned: `{"update": ..., "goto": ...}`. For a failure
    /// with an error handler, the command that goes to the handler.
    pub result: Option<Value>,
    /// Why it failed.
    pub error: Option<String>,
    /// Questions it asked.
    pub interrupts: Vec<Interrupt>,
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
}

impl Sink {
    pub fn send(&self, namespace: &str, node: &str, kind: EventKind) {
        // The receiver only disappears together with the run.
        let _ = self.sender.send(Event { namespace: namespace.into(), node: node.into(), kind });
    }

    pub fn wants(&self, mode: StreamMode) -> bool {
        self.modes.contains(&mode)
    }
}

pub(crate) fn to_json(value: &impl Serialize) -> langchain_core::Result<Value> {
    serde_json::to_value(value)
        .map_err(|e| langchain_core::Error::InvalidInput(format!("value is not JSON: {e}")))
}
