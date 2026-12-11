//! What a node can do besides reading the state.

use std::any::Any;
use std::collections::{BTreeMap, HashMap, HashSet};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

use futures::StreamExt;
use langchain_core::callbacks::{EventData, EventType};
use langchain_core::language_models::{
    collect_stream, invoke_chat_model, needs_reply_id, stream_message_id, with_run_id,
};
use langchain_core::messages::{ToolCall, ToolMessage};
use langchain_core::tools::{ToolCommand, ToolLimits, ToolRuntime};
use langchain_core::utils::uuid4;
use langchain_core::{
    AiMessage, ChatModel, ChatRequest, Document, Error, Message, Result, Retriever, Tool,
};
use langgraph_checkpoint::{
    Cache, CheckpointSaver, Interrupt, Store, Task, TaskProgress, ThreadKey,
};
use serde::Serialize;
use serde::de::DeserializeOwned;
use serde_json::{Map, Value};

use super::{
    EventKind, Route, RunConfig, RunControl, Sink, Status, StreamMessage, StreamMode, Trace,
    Writer, json, to_json,
};
use crate::graph::{Graph, IdleClock, Persistence, State};

/// Settings shared by all nodes of one graph run.
#[derive(Clone)]
pub(crate) struct Scope {
    pub saver: Option<Arc<dyn CheckpointSaver>>,
    pub store: Option<Arc<dyn Store>>,
    /// Present if there is a saver.
    pub key: Option<ThreadKey>,
    pub namespace: String,
    /// The checkpoint namespace of this graph as Python shapes it
    /// (`config["configurable"]["checkpoint_ns"]`): empty for the graph a
    /// run starts, `node:task_id` of the task that runs a subgraph after
    /// that of its graph (`outer|node:task_id`), with `|1`, `|2`, ... for the
    /// second, third, ... subgraph a task runs. A task of the functional API
    /// belongs to the graph that calls it, as in Python.
    pub checkpoint_ns: Arc<str>,
    pub nested: bool,
    pub sink: Option<Sink>,
    /// Answers given to this run, for any graph in it.
    pub answers: Arc<BTreeMap<String, Value>>,
    pub step_limit: usize,
    /// `usize::MAX` unless the config limits it, as in Python.
    pub max_concurrency: usize,
    /// Where results of nodes with a cache policy are kept: the cache this
    /// graph was compiled with, or for a task that of the graph calling it.
    pub cache: Option<Arc<dyn Cache>>,
    pub context: Option<Arc<dyn Any + Send + Sync>>,
    /// Set when a node of this graph hands over to the graph around it.
    pub handoff: Arc<Mutex<Option<Handoff>>>,
    /// Present if there is a saver; shared with nested graphs.
    pub writer: Option<Arc<Writer>>,
    /// The run of this graph, if anyone receives run events.
    pub trace: Option<Trace>,
    /// The checkpoints of the graphs around this one, by namespace: Python's
    /// `checkpoint_map`, saved as the `parents` of checkpoint metadata.
    pub parents: Arc<BTreeMap<String, String>>,
    /// Metadata of the run, copied into checkpoint metadata like Python's
    /// `config["metadata"]`.
    pub metadata: Arc<Map<String, Value>>,
    /// Tags of the run.
    pub tags: Arc<[String]>,
    /// Python's `config["run_id"]`.
    pub run_id: Option<Arc<str>>,
    /// The answer of a `Command(resume=...)` that names no interrupt, given
    /// to the first question of the step without an answer of its own, in
    /// this graph or one it runs: Python's `NULL_TASK_ID` `RESUME` write
    /// read through the scratchpad (`get_null_resume(consume=True)`).
    pub null_answer: Arc<Mutex<Option<Value>>>,
    /// The progress clocks of the timed attempts that run this graph, the
    /// innermost last, refreshed by what nested nodes do (Python's
    /// `_IdleProgressCallbackHandler`, which callbacks inherit).
    pub clocks: Arc<[Arc<IdleClock>]>,
    /// Python's `RunControl` of the run, shared with nested graphs.
    pub control: Option<RunControl>,
    /// Pauses given to the run, Python's `interrupt_before` and
    /// `interrupt_after` arguments, which replace those the graph was
    /// compiled with; only for the graph the run starts.
    pub pauses: Option<Arc<Pauses>>,
    /// The graph's private channels, Python's channels of keys only the
    /// input schema of a node declares.
    pub private: Arc<[String]>,
    /// The channels of the graph's state keys, if it has any.
    pub schema: Option<Arc<crate::graph::Resolved>>,
    /// For each node of the graph, the join channels that start it besides
    /// its `branch:to:` channel: Python's triggers, which task identifiers
    /// derive from.
    pub joins: Arc<BTreeMap<String, Vec<String>>>,
    /// The metadata of each node of the graph, Python's
    /// `PregelNode.metadata`, which tasks of the node add to theirs.
    pub node_metadata: Arc<HashMap<String, Map<String, Value>>>,
    /// What is known of the calls of tasks of the functional API in the
    /// current step of this graph, by task identifier: what the checkpoint
    /// saved for them, and the results of those that finished since, so
    /// that a node that runs again gets them without running them again.
    pub calls: Arc<Mutex<BTreeMap<String, TaskProgress>>>,
    /// For the call of a task of the functional API, the `checkpoint_ns`
    /// of the task that calls it, which that of the call extends:
    /// `caller|name:task_id`. Its events stay in this graph's namespace.
    pub call_ns: Option<Arc<str>>,
}

/// Pauses given to a run: before and after which nodes.
pub(crate) type Pauses = (Option<Vec<String>>, Option<Vec<String>>);

/// Failure context given to an error handler, Python's `NodeError`: the
/// node whose task failed and its error, as text (`str()` of the
/// exception).
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, serde::Deserialize)]
pub struct NodeError {
    /// Name of the node whose execution failed.
    pub node: String,
    /// The error it failed with.
    pub error: String,
}

/// What a subgraph asks of the node that runs it.
#[derive(Debug, Clone)]
pub(crate) struct Handoff {
    pub goto: Route,
    pub update: Value,
}

impl Scope {
    /// Progress shown by a node of this graph, for the idle limits of the
    /// attempts that run it.
    pub fn progress(&self) {
        for clock in self.clocks.iter() {
            clock.progress();
        }
    }

    /// The checkpoint namespace of a task of this graph, Python's
    /// `langgraph_checkpoint_ns` (`task_checkpoint_ns`): `node:task_id`,
    /// after the namespace of this graph ([`checkpoint_ns`](Self::checkpoint_ns)).
    pub fn task_checkpoint_ns(&self, node: &str, task_id: &str) -> String {
        let outer = self.call_ns.as_deref().unwrap_or(&self.checkpoint_ns);
        match outer {
            "" => format!("{node}:{task_id}"),
            outer => format!("{outer}|{node}:{task_id}"),
        }
    }

    pub fn persistence(&self) -> Option<(&dyn CheckpointSaver, &ThreadKey)> {
        Some((self.saver.as_deref()?, self.key.as_ref()?))
    }

    /// Where writes go, if anywhere.
    pub fn writer(&self) -> Option<(&Writer, &ThreadKey)> {
        Some((self.writer.as_deref()?, self.key.as_ref()?))
    }

    /// Fails if a write in the background or a strict callback handler failed.
    pub fn check_writes(&self) -> Result<()> {
        self.writer.as_ref().map_or(Ok(()), |writer| writer.check())?;
        self.trace.as_ref().map_or(Ok(()), Trace::check)
    }

    /// Waits for writes in the background, before reading.
    pub async fn flush(&self) -> Result<()> {
        match &self.writer {
            Some(writer) => writer.flush().await,
            None => Ok(()),
        }
    }

    pub fn wants(&self, mode: StreamMode) -> bool {
        self.sink.as_ref().is_some_and(|sink| sink.wants(mode))
    }

    pub fn emit(
        &self,
        mode: StreamMode,
        node: &str,
        kind: impl FnOnce() -> Result<EventKind>,
    ) -> Result<()> {
        if let Some(sink) = self.sink.as_ref().filter(|sink| sink.wants(mode)) {
            sink.send(&self.stream_namespace(), node, kind()?);
        }
        Ok(())
    }

    /// The namespace of this graph in streams, Python's
    /// `tuple(checkpoint_ns.split("|"))`.
    pub fn stream_namespace(&self) -> Vec<String> {
        match &*self.checkpoint_ns {
            "" => Vec::new(),
            ns => ns.split('|').map(str::to_owned).collect(),
        }
    }

    /// Python's metadata of a task's run: the run's metadata, the thread,
    /// and `langgraph_step`, `langgraph_node`, `langgraph_triggers`,
    /// `langgraph_path` and `langgraph_checkpoint_ns`.
    pub fn task_metadata(
        &self,
        step: u64,
        task: &Task,
        triggers: &[String],
        path: &Value,
    ) -> Map<String, Value> {
        let mut metadata = (*self.metadata).clone();
        if let Some(key) = &self.key {
            metadata.entry("thread_id").or_insert_with(|| key.thread_id.clone().into());
        }
        metadata.insert("langgraph_step".into(), step.into());
        metadata.insert("langgraph_node".into(), task.node.clone().into());
        metadata.insert("langgraph_triggers".into(), triggers.into());
        metadata.insert("langgraph_path".into(), path.clone());
        metadata.insert(
            "langgraph_checkpoint_ns".into(),
            self.task_checkpoint_ns(&task.node, &task.id).into(),
        );
        // Python's `metadata.update(proc.metadata)`.
        if let Some(own) = self.node_metadata.get(&task.node) {
            metadata.extend(own.clone());
        }
        metadata
    }
}

/// Interrupts of one attempt at a task.
#[derive(Default)]
pub(crate) struct TaskCell {
    pub answers: Vec<Value>,
    pub asked: usize,
    pub pending: Vec<Interrupt>,
    pub children: HashSet<String>,
    /// Handed over by this node to the graph around this one.
    pub to_parent: Option<Handoff>,
    /// Handed over to this node by a graph it ran.
    pub from_child: Option<Handoff>,
    /// The tool call this task runs, between its start and its end.
    pub tool_call: Option<String>,
    /// Runs of tool calls between their start and their end, for run events.
    pub tool_runs: HashMap<String, Trace>,
    /// A graph this node ran stopped at a configured pause.
    pub paused: bool,
    /// Writes made during the node with [`Context::push_message`], in
    /// order: the state key and the message.
    pub pushed: Vec<(String, Value)>,
}

/// Handle given to each run of a node. Cloning it is cheap.
#[derive(Clone)]
pub struct Context {
    pub(crate) scope: Arc<Scope>,
    pub(crate) task: Arc<Task>,
    pub(crate) step: u64,
    /// The checkpoint the task's step started from.
    pub(crate) checkpoint_id: Arc<str>,
    pub(crate) attempt: u32,
    /// When the first attempt started, in seconds since the Unix epoch.
    pub(crate) first_attempt_time: Option<f64>,
    /// Python's `langgraph_triggers`.
    pub(crate) triggers: Arc<[String]>,
    /// Python's `langgraph_path`.
    pub(crate) path: Arc<Value>,
    pub(crate) remaining_steps: usize,
    pub(crate) cell: Arc<Mutex<TaskCell>>,
    /// The run of this node, if anyone receives run events.
    pub(crate) trace: Option<Trace>,
    /// For an error handler, the failure it handles.
    pub(crate) node_error: Option<Arc<NodeError>>,
    /// Whether the task runs in the first step of a run that continues a
    /// thread, Python's `CONFIG_KEY_RESUMING`: subgraphs it runs then
    /// continue where they stopped.
    pub(crate) resuming: bool,
    /// The progress clock of this attempt, if it has an idle limit.
    pub(crate) clock: Option<Arc<IdleClock>>,
    /// The values of the graph's private channels, for nodes that read
    /// them.
    pub(crate) private: Option<Arc<serde_json::Map<String, Value>>>,
}

impl Context {
    /// Name of this node.
    pub fn node(&self) -> &str {
        &self.task.node
    }

    /// Identifier of this task, the same when it is run again. Useful as an
    /// idempotency key for calls to other systems.
    pub fn task_id(&self) -> &str {
        &self.task.id
    }

    /// The step this task runs in, Python's `langgraph_step`: `0` applies
    /// new input, the first nodes run in step `1`.
    pub fn step(&self) -> u64 {
        self.step
    }

    /// Which attempt this is, starting at 1; higher after retries.
    pub fn attempt(&self) -> u32 {
        self.attempt
    }

    /// Steps this run may still take, counting the current one, before it
    /// fails with a step limit error. Lets a node finish up in time.
    pub fn remaining_steps(&self) -> usize {
        self.remaining_steps
    }

    /// Whether this is the last step the run may take, Python's
    /// `IsLastStep`: [`remaining_steps`](Self::remaining_steps) is 1.
    pub fn is_last_step(&self) -> bool {
        self.remaining_steps == 1
    }

    /// Identifier of the conversation, if it is saved.
    pub fn thread_id(&self) -> Option<&str> {
        self.scope.key.as_ref().map(|key| key.thread_id.as_str())
    }

    /// The checkpoint namespace of this task, Python's
    /// `langgraph_checkpoint_ns`: `node:task_id`, after the namespace of
    /// the graphs around this one.
    pub fn checkpoint_ns(&self) -> String {
        self.scope.task_checkpoint_ns(&self.task.node, &self.task.id)
    }

    /// What started this task, Python's `langgraph_triggers`: the sorted
    /// channels of a scheduled node (`branch:to:<node>` and the joins into
    /// it), or `__pregel_push` for a run sent with an argument.
    pub fn triggers(&self) -> &[String] {
        &self.triggers
    }

    /// Python's `langgraph_path`: `["__pregel_pull", node]` for a scheduled
    /// node, `["__pregel_push", index of the send, false]` for a sent run.
    pub fn path(&self) -> &Value {
        &self.path
    }

    /// Facts about this run of the node, Python's `runtime.execution_info`.
    pub fn execution_info(&self) -> super::ExecutionInfo {
        super::ExecutionInfo {
            checkpoint_id: self.checkpoint_id.to_string(),
            checkpoint_ns: self.checkpoint_ns(),
            task_id: self.task.id.clone(),
            thread_id: self.thread_id().map(str::to_owned),
            run_id: self.scope.run_id.as_deref().map(str::to_owned),
            node_attempt: self.attempt,
            node_first_attempt_time: self.first_attempt_time,
        }
    }

    /// The configuration this node runs with, Python's `RunnableConfig`
    /// inside a node (`get_config()`).
    pub fn config(&self) -> super::NodeConfig {
        let mut metadata = (*self.scope.metadata).clone();
        let mut configurable = Map::new();
        if let Some(thread_id) = self.thread_id() {
            configurable.insert("thread_id".into(), thread_id.into());
        }
        // A node called on its own (`GraphNode::invoke`, which has no
        // path) gets only the config it was given, as Python's
        // `PregelNode.invoke`.
        if !self.path.is_null() {
            let checkpoint_ns = self.checkpoint_ns();
            metadata.insert("langgraph_step".into(), self.step.into());
            metadata.insert("langgraph_node".into(), self.task.node.clone().into());
            metadata.insert("langgraph_triggers".into(), (*self.triggers).into());
            metadata.insert("langgraph_path".into(), (*self.path).clone());
            metadata.insert("langgraph_checkpoint_ns".into(), checkpoint_ns.clone().into());
            // Python's `metadata.update(proc.metadata)`.
            if let Some(own) = self.scope.node_metadata.get(&self.task.node) {
                metadata.extend(own.clone());
            }
            configurable.insert("checkpoint_ns".into(), checkpoint_ns.into());
            configurable.insert("checkpoint_id".into(), Value::Null);
        }
        super::NodeConfig {
            tags: self.scope.tags.to_vec(),
            metadata,
            run_name: self.task.node.clone(),
            recursion_limit: self.scope.step_limit,
            configurable,
        }
    }

    /// The failure an error handler handles, Python's `error: NodeError`
    /// argument; `None` for other nodes.
    pub fn node_error(&self) -> Option<&NodeError> {
        self.node_error.as_deref()
    }

    /// Signals that the node is making progress, Python's
    /// `runtime.heartbeat()`: refreshes the idle limit of this attempt
    /// ([`TimeoutPolicy::idle_timeout`](crate::TimeoutPolicy::idle_timeout))
    /// in either mode of `refresh_on`. Does nothing without an idle limit.
    pub fn heartbeat(&self) {
        match &self.clock {
            Some(clock) => clock.touch(),
            // Python's nested runtime inherits the heartbeat of the attempt
            // that runs its graph.
            None => {
                if let Some(clock) = self.scope.clocks.last() {
                    clock.touch();
                }
            }
        }
    }

    /// Progress the node shows, for idle limits that refresh on it.
    pub(crate) fn progress(&self) {
        if let Some(clock) = &self.clock {
            clock.progress();
        }
        self.scope.progress();
    }

    /// Argument given by [`Goto::Send`](super::Goto::Send).
    pub fn arg<T: DeserializeOwned>(&self) -> Result<T> {
        let arg = self.task.arg.as_ref().ok_or_else(|| {
            Error::InvalidInput(format!("node `{}` was started without an argument", self.node()))
        })?;
        T::deserialize(arg).map_err(|e| Error::InvalidInput(format!("unexpected argument: {e}")))
    }

    /// Data passed with [`RunConfig::with_context`](super::RunConfig::with_context).
    pub fn context<T: 'static>(&self) -> Option<&T> {
        self.scope.context.as_deref()?.downcast_ref()
    }

    /// Data passed with [`RunConfig::with_context`](super::RunConfig::with_context),
    /// whatever its type.
    pub fn context_any(&self) -> Option<Arc<dyn Any + Send + Sync>> {
        self.scope.context.clone()
    }

    /// The [`ToolRuntime`] of a tool call this node runs: the call's
    /// identifier, `state` as JSON, the run's context, a stream writer that
    /// sends custom events like [`emit`](Self::emit), and this context as
    /// host, so that the tool can reach the store through
    /// [`ToolRuntimeExt`](crate::prebuilt::ToolRuntimeExt).
    pub fn tool_runtime(&self, tool_call_id: &str, state: Arc<Value>) -> ToolRuntime {
        let writer = self.clone();
        ToolRuntime {
            tool_call_id: tool_call_id.to_owned(),
            state,
            run_context: self.context_any(),
            stream_writer: Some(Arc::new(move |value| {
                let _ = writer.emit(value);
            })),
            host: Some(Arc::new(self.clone())),
        }
    }

    /// Long-term memory, if configured.
    pub fn store(&self) -> Option<&Arc<dyn Store>> {
        self.scope.store.as_ref()
    }

    /// Writes a message to the `messages` stream right away, and, unless
    /// `state_key` is `None`, to that key of the state with the node's
    /// update: LangGraph's `push_message(message, state_key=...)` (Python's
    /// default key is `"messages"`).
    ///
    /// The message is streamed with the metadata of this task, and its id is
    /// noted, so the same message returned by the node is not streamed
    /// again. The state write comes before the node's own update, as
    /// Python's write is made first; for a key whose reducer is
    /// [`add_messages`](crate::add_messages) the two are merged as
    /// Python's two writes are. Nothing is written if the node fails.
    ///
    /// # Errors
    ///
    /// [`Error::Value`] for a message without an id ("Message ID is
    /// required"), as in Python.
    pub fn push_message(&self, message: Message, state_key: Option<&str>) -> Result<Message> {
        let Some(id) = message.id() else {
            return Err(Error::Value("Message ID is required".into()));
        };
        if let Some(sink) = self.scope.sink.as_ref().filter(|sink| sink.wants(StreamMode::Messages))
        {
            sink.see(id);
            let metadata =
                self.scope.task_metadata(self.step, &self.task, &self.triggers, &self.path);
            let kind =
                EventKind::Message { message: StreamMessage::Message(message.clone()), metadata };
            sink.send(&self.scope.stream_namespace(), self.node(), kind);
        }
        if let Some(key) = state_key {
            let value = to_json(&message)?;
            self.cell().pushed.push((key.to_owned(), value));
        }
        Ok(message)
    }
    /// Sends a value to whoever streams the run.
    pub fn emit(&self, value: impl Serialize) -> Result<()> {
        self.progress();
        self.scope.emit(StreamMode::Custom, self.node(), || Ok(EventKind::Custom(to_json(&value)?)))
    }

    /// Reports that a tool call started, for [`StreamMode::Tools`] and as
    /// `on_tool_start` for run events. Until it ends, it is the call that
    /// [`tool_progress`](Self::tool_progress) reports on.
    pub fn tool_started(&self, call: &ToolCall) {
        self.tool_started_with(call, &[], None);
    }

    /// Like [`tool_started`](Self::tool_started), for a tool with these
    /// [`tags`](Tool::tags) and [`metadata`](Tool::metadata), which the
    /// events of the call carry, as in LangChain's `on_tool_start`.
    pub fn tool_started_with(
        &self,
        call: &ToolCall,
        tags: &[String],
        metadata: Option<&Map<String, Value>>,
    ) {
        self.progress();
        let trace = self.trace.as_ref().map(|trace| {
            let trace = trace
                .child(&call.name, [("tool_call_id", call.id.clone().into())])
                .tagged(tags, metadata);
            trace.emit(EventType::OnToolStart, EventData::input(call.args.clone()));
            trace
        });
        {
            let mut cell = self.cell();
            cell.tool_call = Some(call.id.clone());
            if let Some(trace) = trace {
                cell.tool_runs.insert(call.id.clone(), trace);
            }
        }
        let _ = self
            .scope
            .emit(StreamMode::Tools, self.node(), || Ok(EventKind::ToolStarted(call.clone())));
    }

    /// Reports that a tool call ended, for [`StreamMode::Tools`], and as
    /// `on_tool_end`, or `on_tool_error` if the message is an error, for run
    /// events.
    pub fn tool_ended(&self, result: &ToolMessage) {
        self.progress();
        if let Some(trace) = self.end_tool_run(&result.tool_call_id) {
            let data = if result.is_error {
                EventData { output: Some(json(result)), ..EventData::error(result.content.clone()) }
            } else {
                EventData::output(json(result))
            };
            let event = if result.is_error { EventType::OnToolError } else { EventType::OnToolEnd };
            trace.emit(event, data);
        }
        let _ = self
            .scope
            .emit(StreamMode::Tools, self.node(), || Ok(EventKind::ToolEnded(result.clone())));
    }

    /// Reports that a tool call failed with an error, as `on_tool_error` for
    /// run events (with the whole error text, which is not shown to the
    /// model), and as an ended call with an error message for
    /// [`StreamMode::Tools`].
    pub fn tool_failed(&self, call: &ToolCall, error: &Error) {
        self.progress();
        let message = ToolMessage {
            is_error: true,
            ..ToolMessage::new(call.id.clone(), call.name.clone(), visible_text(error))
        };
        if let Some(trace) = self.end_tool_run(&call.id) {
            let data =
                EventData { output: Some(json(&message)), ..EventData::error(error.to_string()) };
            trace.emit(EventType::OnToolError, data);
        }
        // Python: an interrupted tool is paused, not failed; it reports its
        // start and end when it runs again.
        if matches!(error, Error::Interrupted) {
            return;
        }
        let _ = self.scope.emit(StreamMode::Tools, self.node(), || {
            Ok(EventKind::ToolFailed { tool_call_id: call.id.clone(), message: error.to_string() })
        });
    }

    fn end_tool_run(&self, call_id: &str) -> Option<Trace> {
        let mut cell = self.cell();
        if cell.tool_call.as_deref() == Some(call_id) {
            cell.tool_call = None;
        }
        cell.tool_runs.remove(call_id)
    }

    /// Runs a tool call within `limits` and reports it like
    /// [`tool_started`](Self::tool_started) and
    /// [`tool_ended`](Self::tool_ended) or [`tool_failed`](Self::tool_failed).
    /// Returns the output, shortened to the limit, or the error of the tool,
    /// a panic, or a timeout. The events carry the tool's
    /// [`tags`](Tool::tags) and [`metadata`](Tool::metadata).
    pub async fn call_tool(
        &self,
        tool: &dyn Tool,
        call: &ToolCall,
        limits: &ToolLimits,
    ) -> Result<String> {
        self.tool_started_with(call, tool.tags(), tool.metadata());
        let result =
            limits.guard(tool.call(call.args.clone())).await.map(|text| limits.truncate(text));
        match &result {
            Ok(text) => {
                self.tool_ended(&ToolMessage::new(
                    call.id.clone(),
                    call.name.clone(),
                    text.clone(),
                ));
            }
            Err(error) => self.tool_failed(call, error),
        }
        result
    }

    /// Like [`call_tool`](Self::call_tool), through
    /// [`Tool::call_with_runtime`], so that the tool can read `runtime` and
    /// return changes to the state.
    pub async fn call_tool_with_runtime(
        &self,
        tool: &dyn Tool,
        call: &ToolCall,
        limits: &ToolLimits,
        runtime: ToolRuntime,
    ) -> Result<ToolCommand> {
        self.tool_started_with(call, tool.tags(), tool.metadata());
        let result = limits
            .guard(tool.call_with_runtime(call.args.clone(), runtime))
            .await
            .map(|command| limits.truncate_command(command));
        match &result {
            Ok(command) => self.tool_ended(&command.to_message(call.id.clone(), call.name.clone())),
            Err(error) => self.tool_failed(call, error),
        }
        result
    }

    /// Calls a retriever, reported as `on_retriever_start` and
    /// `on_retriever_end` or `on_retriever_error` for run events.
    pub async fn retrieve(&self, retriever: &dyn Retriever, query: &str) -> Result<Vec<Document>> {
        self.progress();
        let Some(trace) = self.trace.as_ref().map(|trace| trace.child("retriever", [])) else {
            return retriever.retrieve(query).await;
        };
        trace.emit(
            EventType::OnRetrieverStart,
            EventData::input(serde_json::json!({ "query": query })),
        );
        let result = retriever.retrieve(query).await;
        match &result {
            Ok(documents) => {
                trace.emit(EventType::OnRetrieverEnd, EventData::output(json(documents)))
            }
            Err(error) => {
                trace.emit(EventType::OnRetrieverError, EventData::error(error.to_string()))
            }
        }
        result
    }

    /// Sends a named event to run event listeners: `stream_events` and
    /// callback handlers receive it as `on_custom_event`, with `data` in
    /// `data.chunk` and the run of this node as its run, like
    /// `dispatchCustomEvent` in LangChain. Does nothing if nobody listens.
    pub fn dispatch_custom_event(&self, name: &str, data: impl Serialize) -> Result<()> {
        self.progress();
        if let Some(trace) = &self.trace {
            trace.emit_as(EventType::OnCustomEvent, name, EventData::chunk(to_json(&data)?));
        }
        Ok(())
    }

    /// Whether anyone receives run events, for nodes that would otherwise
    /// prepare data for [`dispatch_custom_event`](Self::dispatch_custom_event)
    /// in vain.
    pub fn has_event_listeners(&self) -> bool {
        self.trace.is_some()
    }

    /// Reports progress of the tool call this task runs, as
    /// [`EventKind::ToolProgress`] for [`StreamMode::Tools`], like
    /// `on_tool_event` in LangGraph. Fails if no tool call has started in this
    /// task; use [`tool_progress_for`](Self::tool_progress_for) when a node runs
    /// several calls at once.
    pub fn tool_progress(&self, data: impl Serialize) -> Result<()> {
        let call = self.cell().tool_call.clone().ok_or_else(|| {
            Error::InvalidInput(format!("node `{}` is not running a tool call", self.node()))
        })?;
        self.tool_progress_for(&call, data)
    }

    /// Reports progress of a tool call by its identifier, for
    /// [`StreamMode::Tools`].
    pub fn tool_progress_for(&self, tool_call_id: &str, data: impl Serialize) -> Result<()> {
        self.progress();
        self.scope.emit(StreamMode::Tools, self.node(), || {
            Ok(EventKind::ToolProgress {
                tool_call_id: tool_call_id.to_owned(),
                data: to_json(&data)?,
            })
        })
    }

    /// Asks a question and waits for the answer, Python's `interrupt(value)`.
    ///
    /// The first call ends the node with [`Error::Interrupted`]; pass that error
    /// on with `?`. After the answer arrives the node runs again from its
    /// beginning and this call returns the answer. Answers are matched by the
    /// order of calls, so ask the same questions in the same order every time
    /// and not concurrently.
    ///
    /// An answer that does not fit `T` fails the node, as a Python
    /// `response_schema` that does not validate raises: an invalid answer
    /// ([`is_invalid_resume`]). It is not kept, so the question stays open
    /// and can be answered again. Any other failure of the node after it
    /// took an answer keeps the answer, as in Python: when the node runs
    /// again, this call returns it again.
    pub fn interrupt<T: DeserializeOwned>(&self, question: impl Serialize) -> Result<T> {
        self.ask(question, None, deserialize)
    }

    /// Like [`interrupt`](Self::interrupt), with Python's `response_schema`:
    /// the JSON schema of the answer, shown to clients with the question
    /// ([`Interrupt::response_schema`]). The answer is checked by reading it
    /// as `T`; ask for a [`Value`] to take it as it comes, as Python does with
    /// a schema given as a `dict`.
    pub fn interrupt_with_schema<T: DeserializeOwned>(
        &self,
        question: impl Serialize,
        response_schema: Value,
    ) -> Result<T> {
        self.ask(question, Some(response_schema), deserialize)
    }

    /// Like [`interrupt_with_schema`](Self::interrupt_with_schema), with the
    /// answer checked by `validate`, as Python validates the answer against
    /// a Pydantic `response_schema` before it saves it. An answer `validate`
    /// refuses is an invalid answer ([`is_invalid_resume`]): the node fails
    /// with [`Error::InvalidInput`] and the refusal, the answer is not kept,
    /// and the question stays open to be answered again.
    pub fn interrupt_validated<T>(
        &self,
        question: impl Serialize,
        response_schema: Option<Value>,
        validate: impl FnOnce(&Value) -> Result<T>,
    ) -> Result<T> {
        self.ask(question, response_schema, validate)
    }

    /// The saved answer to the task's next question, taken as
    /// [`interrupt`](Self::interrupt) takes it: what Python's `interrupt()`
    /// returns on a replay. `None` when the next question has no answer;
    /// then compute it and give it to [`record_answer`](Self::record_answer).
    ///
    /// For questions the process answers itself, such as a hook the client
    /// would run for Python's server: the answer is saved with the task's
    /// answers, so a node that runs again (after a later interrupt) gets
    /// it back instead of asking again.
    pub fn take_recorded_answer(&self) -> Option<Value> {
        let mut cell = self.cell();
        let index = cell.asked;
        let answer = cell.answers.get(index).cloned()?;
        cell.asked += 1;
        Some(answer)
    }

    /// Saves `answer` as the answer to the task's next question without
    /// asking it, as a client resuming Python's `interrupt()` would; see
    /// [`take_recorded_answer`](Self::take_recorded_answer).
    pub fn record_answer(&self, answer: Value) {
        let mut cell = self.cell();
        let index = cell.asked;
        cell.answers.truncate(index);
        cell.answers.push(answer);
        cell.asked += 1;
    }

    fn ask<T>(
        &self,
        question: impl Serialize,
        response_schema: Option<Value>,
        validate: impl FnOnce(&Value) -> Result<T>,
    ) -> Result<T> {
        if self.scope.saver.is_none() {
            return Err(Error::Config("interrupts need a checkpointer and a thread".into()));
        }
        let mut cell = self.cell();
        let index = cell.asked;
        if let Some(answer) = cell.answers.get(index) {
            // Taken only once it is valid, Python's `_validate_resume`
            // before the `RESUME` write.
            let answer = validate(answer).map_err(invalid_resume)?;
            cell.asked += 1;
            return Ok(answer);
        }
        // Python's `get_null_resume(consume=True)`: the answer that named no
        // interrupt goes to the first question without one, once.
        let null_answer =
            self.scope.null_answer.lock().unwrap_or_else(PoisonError::into_inner).take();
        if let Some(answer) = null_answer {
            let taken = validate(&answer).map_err(invalid_resume)?;
            cell.answers.truncate(index);
            cell.answers.push(answer);
            cell.asked += 1;
            return Ok(taken);
        }
        // Python's `_interrupt_id`: the task's namespace and how many
        // answers it has.
        let id = langgraph_checkpoint::checkpoint::interrupt_id(
            &self.checkpoint_ns(),
            cell.answers.len(),
        );
        if !cell.pending.iter().any(|open| open.id == id) {
            let value = to_json(&question)?;
            let node = self.task.node.clone();
            cell.pending.push(Interrupt { id, node, value, response_schema });
        }
        Err(Error::Interrupted)
    }

    /// Hands control to the graph that runs this one with
    /// [`invoke`](Self::invoke), like `Command.PARENT` in LangGraph: this
    /// graph stops, `update` is applied to the parent's state as if the
    /// calling node had returned it, and `goto` picks the parent's next nodes.
    /// Pass `()` for no update. Return the result with `Err(...)`:
    ///
    /// ```ignore
    /// return Err(ctx.to_parent("billing_agent", json!({"messages": [...]})));
    /// ```
    ///
    /// Updates of other nodes in the same step stay in this graph's state; the
    /// handing node runs again if the parent node does.
    pub fn to_parent(&self, goto: impl Into<Route>, update: impl Serialize) -> Error {
        if !self.scope.nested {
            return Error::InvalidInput("this graph has no parent graph".into());
        }
        let update = match to_json(&update) {
            Ok(update) => update,
            Err(error) => return error,
        };
        self.cell().to_parent = Some(Handoff { goto: goto.into(), update });
        Error::Handoff
    }

    /// Runs another graph as part of this node.
    ///
    /// It shares the checkpointer, and its interrupts pause this node too. If a
    /// node of it calls [`to_parent`](Self::to_parent), this returns
    /// [`Error::Handoff`]; pass it on with `?`. If
    /// this node runs again, the call continues where it stopped, or returns
    /// the earlier result if it had finished. `name` must be unique among the
    /// calls of this node.
    pub async fn invoke<T: State>(
        &self,
        graph: &Graph<T>,
        name: &str,
        input: T::Update,
    ) -> Result<T> {
        // Names may come from a model; keep them from imitating other calls.
        let name = name.replace('%', "%25").replace('|', "%7C");
        self.call_graph(graph, name, input, Persistence::Inherit, true, None).await
    }

    /// Like [`invoke`](Self::invoke), with a config for the call, Python's
    /// `graph.invoke(input, config)` inside a node: its metadata and tags
    /// are added to those of this run (and to what the graph was bound to
    /// with [`Graph::with_config`], which this config wins over), and its
    /// run name names the call's run. Settings that belong to the whole run,
    /// such as the thread, are not taken from it.
    pub async fn invoke_with_config<T: State>(
        &self,
        graph: &Graph<T>,
        name: &str,
        input: T::Update,
        config: &RunConfig,
    ) -> Result<T> {
        let name = name.replace('%', "%25").replace('|', "%7C");
        self.call_graph(graph, name, input, Persistence::Inherit, true, Some(config)).await
    }

    /// Runs the subgraph of a [subgraph node](crate::StateGraph::add_subgraph),
    /// with its [`Persistence`]: as Python, a subgraph with a history per
    /// thread continues where it stopped only when this run continues the
    /// thread, and otherwise takes the new input.
    pub(crate) async fn run_subgraph<T: State>(
        &self,
        graph: &Graph<T>,
        name: &str,
        input: T::Update,
    ) -> Result<T> {
        let persistence = graph.0.options.persistence;
        let resume = persistence != Persistence::PerThread || self.resuming;
        self.call_graph(graph, name.to_owned(), input, persistence, resume, None).await
    }

    async fn call_graph<T: State>(
        &self,
        graph: &Graph<T>,
        name: String,
        input: T::Update,
        persistence: Persistence,
        resume: bool,
        config: Option<&RunConfig>,
    ) -> Result<T> {
        let scope = &self.scope;
        // Python's `ensure_config` of a nested call: the run's config, then
        // what the graph is bound to, then the call's own.
        let own = match (&graph.1, config) {
            (Some(bound), Some(config)) => Some(bound.merge(config)),
            (Some(bound), None) => Some(RunConfig::clone(bound)),
            (None, Some(config)) => Some(config.clone()),
            (None, None) => None,
        };
        // Python counts the subgraphs a task runs (`subgraph_counter`) and
        // gives the second and later ones `|1`, `|2`, ... after its namespace.
        let earlier = {
            let mut cell = self.cell();
            let earlier =
                cell.children.iter().filter(|call| !crate::func::is_task_call(call)).count();
            if !cell.children.insert(name.clone()) {
                return Err(Error::InvalidInput("two graph calls share a name".into()));
            }
            earlier
        };
        let checkpoint_ns = match earlier {
            0 => self.checkpoint_ns(),
            index => format!("{}|{index}", self.checkpoint_ns()),
        };
        let namespace = crate::graph::child_namespace(&checkpoint_ns, persistence);
        let key = scope
            .key
            .as_ref()
            .filter(|_| persistence != Persistence::Disabled)
            .map(|key| ThreadKey { namespace: namespace.clone(), ..key.clone() });
        // A subgraph compiled with a checkpointer of its own saves there.
        let (saver, writer) = match graph.0.options.checkpointer.clone() {
            Some(own) if scope.key.is_some() => {
                let writer =
                    Arc::new(super::Writer::new(Arc::clone(&own), super::Durability::Sync));
                (Some(own), Some(writer))
            }
            _ => (scope.saver.clone(), scope.writer.clone()),
        };
        let handoff = Arc::new(Mutex::new(None));
        let (metadata, tags) = match &own {
            Some(own) => {
                let mut metadata = Map::clone(&scope.metadata);
                metadata.extend(own.metadata.iter().map(|(k, v)| (k.clone(), v.clone())));
                let mut tags = scope.tags.to_vec();
                tags.extend(own.tags.iter().cloned());
                (Arc::new(metadata), Arc::from(tags))
            }
            None => (Arc::clone(&scope.metadata), Arc::clone(&scope.tags)),
        };
        let run_name = own.as_ref().and_then(|own| own.run_name.clone());
        let trace = self.trace.as_ref().map(|trace| {
            let extra = own.iter().flat_map(|own| own.metadata.iter());
            trace.child(
                run_name.as_deref().unwrap_or(&name),
                extra.map(|(key, value)| (key.as_str(), value.clone())),
            )
        });
        if let Some(trace) = &trace {
            trace.emit(EventType::OnChainStart, EventData::input(json(&input)));
        }
        let mut parents = (*scope.parents).clone();
        parents.insert(scope.checkpoint_ns.to_string(), self.checkpoint_id.to_string());
        // Python gives a nested graph the progress clocks of the attempts
        // that run it, so that what it does refreshes their idle limits.
        let mut clocks: Vec<Arc<IdleClock>> = scope.clocks.to_vec();
        clocks.extend(self.clock.clone());
        let child = Scope {
            key,
            saver,
            writer,
            private: Arc::clone(&graph.0.private),
            schema: graph.0.schema.clone(),
            joins: Arc::new(crate::pregel::join_triggers(&graph.0.joins)),
            node_metadata: Arc::clone(&graph.0.node_metadata),
            namespace,
            checkpoint_ns: Arc::from(checkpoint_ns),
            parents: Arc::new(parents),
            nested: true,
            clocks: clocks.into(),
            pauses: None,
            handoff: Arc::clone(&handoff),
            store: graph.0.options.store.clone().or_else(|| scope.store.clone()),
            // A subgraph caches in its own cache only, as in Python.
            cache: graph.0.cache.clone(),
            trace: trace.clone(),
            calls: Arc::default(),
            call_ns: None,
            metadata,
            tags,
            ..Scope::clone(scope)
        };
        // Boxed because graphs can nest to any depth.
        self.progress();
        let output = Box::pin(graph.run_nested(input, Arc::new(child), resume)).await;
        self.progress();
        if let Some(trace) = &trace {
            match &output {
                Ok(output) if output.status == Status::Done => {
                    trace.emit(EventType::OnChainEnd, EventData::output(json(&output.state)));
                }
                Ok(_) => trace.emit(
                    EventType::OnChainError,
                    EventData::error(Error::Interrupted.to_string()),
                ),
                Err(error) => {
                    trace.emit(EventType::OnChainError, EventData::error(error.to_string()))
                }
            }
        }
        let output = output?;
        if let Some(handoff) = handoff.lock().unwrap_or_else(PoisonError::into_inner).take() {
            self.cell().from_child = Some(handoff);
            return Err(Error::Handoff);
        }
        match output.status {
            Status::Done => Ok(output.state),
            Status::Interrupted(open) => {
                self.cell().pending.extend(open);
                Err(Error::Interrupted)
            }
            Status::Paused => {
                self.cell().paused = true;
                Err(Error::Interrupted)
            }
        }
    }

    /// Calls a model, forwarding the reply as it arrives if someone listens:
    /// as [`EventKind::Message`] for [`StreamMode::Messages`], with Python's
    /// metadata, and as `on_chat_model_start`, `on_chat_model_stream`, and
    /// `on_chat_model_end` (or `on_chat_model_error`) for run events.
    /// Without listeners it calls [`ChatModel::generate`] and adds nothing.
    pub async fn generate(
        &self,
        model: &dyn ChatModel,
        request: &ChatRequest,
    ) -> Result<AiMessage> {
        self.generate_tagged(model, request, &[]).await
    }

    /// Like [`generate`](Self::generate), for a model call with more tags,
    /// Python's `model.with_config(tags=[...])`: a call tagged `"nostream"`
    /// is left out of [`StreamMode::Messages`], as in Python.
    pub async fn generate_tagged(
        &self,
        model: &dyn ChatModel,
        request: &ChatRequest,
        tags: &[&str],
    ) -> Result<AiMessage> {
        let mut all_tags: Vec<String> = self.scope.tags.to_vec();
        all_tags.extend(tags.iter().map(|tag| (*tag).to_owned()));
        let sink = self
            .scope
            .sink
            .as_ref()
            .filter(|sink| sink.wants(StreamMode::Messages))
            .filter(|_| !all_tags.iter().any(|tag| tag == TAG_NOSTREAM));
        if sink.is_none() && self.trace.is_none() {
            // A run of its own, as in Python: a reply without an id from the
            // provider gets `lc_run--<run id>-0`.
            return invoke_chat_model(model, request).await;
        }
        let trace = self.trace.as_ref().map(|trace| {
            let trace = trace.child(
                model.model_name(),
                [
                    ("ls_provider", model.provider().into()),
                    ("ls_model_name", model.model_name().into()),
                ],
            );
            let tools: Vec<&str> = request.tools.iter().map(|tool| tool.name.as_str()).collect();
            let input = serde_json::json!({ "messages": json(&request.messages), "tools": tools });
            trace.emit(EventType::OnChatModelStart, EventData::input(input));
            trace
        });
        // The model runs as the run its events report, as Python's callback
        // run: chunks without an id from the provider get
        // `lc_run--<run id>`, and so does the reply.
        let run_id = trace.as_ref().map_or_else(uuid4, |trace| trace.run_id().to_owned());
        let chunk_id = stream_message_id(&run_id);
        let tap = MessageStreamTap::current();
        let metadata = sink.map(|_| {
            let mut metadata = self.model_metadata(model, request, &all_tags);
            if let Some(tap) = &tap {
                metadata.extend(tap.metadata.iter().map(|(k, v)| (k.clone(), v.clone())));
            }
            metadata
        });
        let namespace = self.scope.stream_namespace();
        let node = self.node().to_owned();
        let protocol = sink
            .filter(|sink| sink.messages_v2)
            .map(|_| Arc::new(Mutex::new(Some(super::bridge::ChunkEvents::new(None)))));
        let sender = sink.cloned();
        let chunks = trace.clone();
        let on_chunk = {
            let (namespace, node, metadata, protocol, run_id, tap) = (
                namespace.clone(),
                node.clone(),
                metadata.clone(),
                protocol.clone(),
                run_id.clone(),
                tap.clone(),
            );
            move |chunk: &langchain_core::messages::AiMessageChunk| {
                if let (Some(sink), Some(metadata)) = (&sender, &metadata) {
                    if let Some(tap) = &tap {
                        tap.mark();
                    }
                    match &protocol {
                        Some(bridge) => {
                            let events = bridge
                                .lock()
                                .unwrap_or_else(PoisonError::into_inner)
                                .as_mut()
                                .map(|bridge| bridge.push(chunk))
                                .unwrap_or_default();
                            send_protocol(sink, &namespace, &node, metadata, &run_id, events);
                        }
                        None => {
                            if let Some(id) = &chunk.id {
                                sink.see(id);
                            }
                            let kind = EventKind::Message {
                                message: StreamMessage::Chunk(chunk.clone()),
                                metadata: metadata.clone(),
                            };
                            sink.send(&namespace, &node, kind);
                        }
                    }
                }
                if let Some(trace) = &chunks {
                    trace.emit(EventType::OnChatModelStream, EventData::chunk(json(chunk)));
                }
            }
        };
        let reply = with_run_id(run_id.clone(), async move {
            let stream = model.stream(request).await?.map(move |chunk| {
                chunk.map(|mut chunk| {
                    if needs_reply_id(chunk.id.as_deref()) {
                        chunk.id = Some(chunk_id.clone());
                    }
                    chunk
                })
            });
            let stream = stream.inspect(move |chunk| {
                if let Ok(chunk) = chunk {
                    on_chunk(chunk);
                }
            });
            collect_stream(stream.boxed()).await
        })
        .await;
        if let (Some(sink), Some(metadata)) = (sink, &metadata) {
            match (&protocol, &reply) {
                // Python's `message-finish` of a reply that streamed; its
                // id is seen, so the node's output does not repeat it.
                (Some(bridge), Ok(reply)) => {
                    let finish = bridge
                        .lock()
                        .unwrap_or_else(PoisonError::into_inner)
                        .take()
                        .map(super::bridge::ChunkEvents::finish)
                        .unwrap_or_default();
                    let streamed = !finish.is_empty();
                    if let (true, Some(tap)) = (streamed, &tap) {
                        tap.mark();
                    }
                    send_protocol(sink, &namespace, &node, metadata, &run_id, finish);
                    if let (true, Some(id)) = (streamed, &reply.id) {
                        sink.see(id);
                    } else if !streamed {
                        let message = Message::Ai(reply.clone());
                        emit_message_tapped(
                            sink,
                            &namespace,
                            &node,
                            metadata,
                            message,
                            tap.as_ref(),
                        );
                    }
                }
                // Python's `on_llm_end`: the whole reply, unless its chunks
                // already carried its id.
                (None, Ok(reply)) => {
                    let message = Message::Ai(reply.clone());
                    emit_message_tapped(sink, &namespace, &node, metadata, message, tap.as_ref());
                }
                (_, Err(_)) => {}
            }
        }
        if let Some(trace) = &trace {
            match &reply {
                Ok(reply) => trace.emit(EventType::OnChatModelEnd, EventData::output(json(reply))),
                Err(error) => {
                    trace.emit(EventType::OnChatModelError, EventData::error(error.to_string()));
                }
            }
        }
        reply
    }

    /// Python's metadata of a model call in a node, as the `messages` stream
    /// shows it: that of the task, the task's `checkpoint_ns`, the model's
    /// `ls_*` keys, and the run's tags without `seq:step:` ones.
    fn model_metadata(
        &self,
        model: &dyn ChatModel,
        request: &ChatRequest,
        tags: &[String],
    ) -> Map<String, Value> {
        let mut metadata =
            self.scope.task_metadata(self.step, &self.task, &self.triggers, &self.path);
        metadata.entry("checkpoint_ns").or_insert_with(|| self.checkpoint_ns().into());
        metadata.insert("ls_provider".into(), model.provider().into());
        if !model.model_name().is_empty() {
            metadata.insert("ls_model_name".into(), model.model_name().into());
        }
        metadata.insert("ls_model_type".into(), "chat".into());
        if let Some(temperature) = request.temperature {
            metadata.insert("ls_temperature".into(), temperature.into());
        }
        if let Some(max_tokens) = request.max_tokens {
            metadata.insert("ls_max_tokens".into(), max_tokens.into());
        }
        if !request.stop.is_empty() {
            metadata.insert("ls_stop".into(), request.stop.clone().into());
        }
        metadata.insert("ls_integration".into(), "langchain_chat_model".into());
        if let Some(tags) = super::stream::user_tags(tags) {
            metadata.insert("tags".into(), tags.into());
        }
        metadata
    }

    pub(crate) fn cell(&self) -> MutexGuard<'_, TaskCell> {
        self.cell.lock().unwrap_or_else(PoisonError::into_inner)
    }
}

/// Python's tag that keeps a model call out of the `messages` stream.
pub(crate) const TAG_NOSTREAM: &str = "nostream";

/// Sends protocol events of a model call, with its run id in the metadata
/// as Python's `StreamMessagesHandlerV2` does.
fn send_protocol(
    sink: &Sink,
    namespace: &[String],
    node: &str,
    metadata: &Map<String, Value>,
    run_id: &str,
    events: Vec<Value>,
) {
    for event in events {
        let mut metadata = metadata.clone();
        metadata.insert("run_id".into(), run_id.into());
        let kind = EventKind::Message { message: StreamMessage::Protocol(event), metadata };
        sink.send(namespace, node, kind);
    }
}

/// A tap on the `messages` stream of the model calls made inside
/// [`MessageStreamTap::scope`]: Python's `StreamMessagesHandler` replaced
/// for one model attempt, which adds metadata to what it forwards and
/// notes that something was forwarded.
#[derive(Debug, Clone, Default)]
pub struct MessageStreamTap {
    /// Merged into the metadata of every message event.
    pub metadata: Map<String, Value>,
    streamed: Arc<std::sync::atomic::AtomicBool>,
}

tokio::task_local! {
    static MESSAGE_STREAM_TAP: MessageStreamTap;
}

impl MessageStreamTap {
    /// A tap adding `metadata`.
    pub fn new(metadata: Map<String, Value>) -> Self {
        Self { metadata, streamed: Arc::default() }
    }

    /// Runs `future` with model calls forwarded through this tap.
    pub async fn scope<F: std::future::Future>(&self, future: F) -> F::Output {
        MESSAGE_STREAM_TAP.scope(self.clone(), future).await
    }

    /// Whether a message event was forwarded (flagged before it is sent,
    /// as Python's tracker does).
    pub fn has_streamed(&self) -> bool {
        self.streamed.load(std::sync::atomic::Ordering::SeqCst)
    }

    fn mark(&self) {
        self.streamed.store(true, std::sync::atomic::Ordering::SeqCst);
    }

    fn current() -> Option<Self> {
        MESSAGE_STREAM_TAP.try_with(Clone::clone).ok()
    }
}

/// Sends a whole message unless its id was seen, Python's
/// `StreamMessagesHandler._emit(..., dedupe=True)`: one without an id gets
/// a new one.
pub(crate) fn emit_message(
    sink: &Sink,
    namespace: &[String],
    node: &str,
    metadata: &Map<String, Value>,
    message: Message,
) {
    emit_message_tapped(sink, namespace, node, metadata, message, None);
}

fn emit_message_tapped(
    sink: &Sink,
    namespace: &[String],
    node: &str,
    metadata: &Map<String, Value>,
    mut message: Message,
    tap: Option<&MessageStreamTap>,
) {
    match message.id() {
        Some(id) if !sink.see(id) => return,
        Some(_) => {}
        None => {
            let id = uuid4();
            sink.see(&id);
            message.set_id(Some(id));
        }
    }
    if let Some(tap) = tap {
        tap.mark();
    }
    let kind =
        EventKind::Message { message: StreamMessage::Message(message), metadata: metadata.clone() };
    sink.send(namespace, node, kind);
}

/// Text of an error that is safe to show to a model, as
/// [`visible_error`](langchain_core::tools::visible_error) has it.
fn visible_text(error: &Error) -> String {
    match error {
        Error::Tool(text) | Error::InvalidInput(text) => text.clone(),
        _ => "the tool failed".to_owned(),
    }
}

/// How the error of an answer that failed its check starts.
const INVALID_RESUME: &str = "unexpected answer: ";

/// Whether `error` is an answer to an interrupt that failed its check
/// ([`Context::interrupt`], [`Context::interrupt_validated`]), Python's
/// `is_invalid_resume`. Such an answer is not kept, so the question can be
/// answered again; a [`ToolNode`](crate::prebuilt::ToolNode) never turns
/// it into a message for the model.
pub fn is_invalid_resume(error: &Error) -> bool {
    matches!(error, Error::InvalidInput(text) if text.starts_with(INVALID_RESUME))
}

fn invalid_resume(error: Error) -> Error {
    match error {
        error if is_invalid_resume(&error) => error,
        Error::InvalidInput(text) => Error::InvalidInput(format!("{INVALID_RESUME}{text}")),
        other => Error::InvalidInput(format!("{INVALID_RESUME}{other}")),
    }
}

fn deserialize<T: DeserializeOwned>(answer: &Value) -> Result<T> {
    T::deserialize(answer).map_err(|e| Error::InvalidInput(e.to_string()))
}
