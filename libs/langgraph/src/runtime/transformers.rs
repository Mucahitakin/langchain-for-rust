//! LangGraph's own stream transformers, Python's
//! `langgraph.stream.transformers` and `langgraph.prebuilt.ToolCallTransformer`.

use std::collections::{HashMap, HashSet};
use std::fmt;
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

use futures::stream::BoxStream;
use langchain_core::{Error, Message, Result};
use serde::Serialize;
use serde_json::{Value, json};

use super::channel::{Pump, copy_error};
use super::chat_stream::ChatModelStream;
use super::mux::{
    MuxHandle, Projection, ProtocolEvent, StreamTransformer, StreamTransformerFactory, lock_mux,
};
use super::run_stream::SubgraphRunStream;
use super::{StreamChannel, StreamMode};

/// A transformer that keeps the data of one mode at its own namespace,
/// Python's `ValuesTransformer`, `UpdatesTransformer`, `CustomTransformer`,
/// `CheckpointsTransformer`, `DebugTransformer`, and `TasksTransformer`.
pub struct ModeTransformer {
    mode: StreamMode,
    scope: Vec<String>,
    log: StreamChannel<Value>,
}

impl fmt::Debug for ModeTransformer {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ModeTransformer").field("mode", &self.mode).finish()
    }
}

impl ModeTransformer {
    /// The transformer of `mode` for the graph at `scope`; its projection
    /// is named after the mode.
    pub fn new(mode: StreamMode, scope: &[String]) -> Self {
        Self { mode, scope: scope.to_vec(), log: StreamChannel::new() }
    }

    /// A factory of it.
    pub fn factory(mode: StreamMode) -> StreamTransformerFactory {
        Arc::new(move |scope| Box::new(Self::new(mode, scope)))
    }
}

impl StreamTransformer for ModeTransformer {
    fn required_stream_modes(&self) -> Vec<StreamMode> {
        vec![self.mode]
    }

    fn native(&self) -> bool {
        true
    }

    fn init(&mut self) -> Vec<(String, Projection)> {
        vec![(self.mode.as_str().to_owned(), Projection::channel(self.log.clone()))]
    }

    fn process(&mut self, event: &mut ProtocolEvent) -> Result<bool> {
        if event.method == self.mode.as_str() && event.namespace == self.scope {
            self.log.push(event.data.clone())?;
        }
        Ok(true)
    }
}

/// Model replies of the graph at its namespace, Python's
/// `MessagesTransformer`: one [`ChatModelStream`] per reply, from its
/// protocol events, or replayed from a whole message a node returned.
pub struct MessagesTransformer {
    scope: Vec<String>,
    log: StreamChannel<ChatModelStream>,
    by_run: HashMap<String, ChatModelStream>,
    ignored_runs: HashSet<String>,
    pump: Option<Pump>,
}

impl fmt::Debug for MessagesTransformer {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("MessagesTransformer").field("open", &self.by_run.len()).finish()
    }
}

impl MessagesTransformer {
    /// The transformer for the graph at `scope`.
    pub fn new(scope: &[String]) -> Self {
        Self {
            scope: scope.to_vec(),
            log: StreamChannel::new(),
            by_run: HashMap::new(),
            ignored_runs: HashSet::new(),
            pump: None,
        }
    }

    fn make_stream(&self, node: Option<String>, message_id: Option<String>) -> ChatModelStream {
        let stream = ChatModelStream::new(Vec::new(), node, message_id);
        if let Some(pump) = &self.pump {
            stream.set_pump(Arc::clone(pump));
        }
        stream
    }

    fn route_protocol(
        &mut self,
        event: &Value,
        run_id: String,
        node: Option<String>,
    ) -> Result<()> {
        let kind = event.get("event").and_then(Value::as_str);
        if kind == Some("message-start") {
            if event.get("role").and_then(Value::as_str) == Some("tool") {
                self.ignored_runs.insert(run_id);
                return Ok(());
            }
            let message_id = event.get("message_id").and_then(Value::as_str).map(str::to_owned);
            let stream = self.make_stream(node, message_id);
            self.by_run.insert(run_id, stream.clone());
            self.log.push(stream.clone())?;
            stream.dispatch(event);
        } else if self.ignored_runs.contains(&run_id) {
            if kind == Some("message-finish") {
                self.ignored_runs.remove(&run_id);
            }
        } else if let Some(stream) = self.by_run.get(&run_id) {
            stream.dispatch(event);
            if kind == Some("message-finish") {
                self.by_run.remove(&run_id);
            }
        }
        Ok(())
    }
}

impl StreamTransformer for MessagesTransformer {
    fn required_stream_modes(&self) -> Vec<StreamMode> {
        vec![StreamMode::Messages]
    }

    fn native(&self) -> bool {
        true
    }

    fn init(&mut self) -> Vec<(String, Projection)> {
        vec![("messages".into(), Projection::channel(self.log.clone()))]
    }

    fn bind_pump(&mut self, pump: Pump) {
        self.pump = Some(pump);
    }

    fn process(&mut self, event: &mut ProtocolEvent) -> Result<bool> {
        if event.method != "messages" || event.namespace != self.scope {
            return Ok(true);
        }
        let (payload, metadata) = match &event.data {
            Value::Array(pair) if pair.len() == 2 => (&pair[0], &pair[1]),
            _ => return Ok(true),
        };
        let node = metadata.get("langgraph_node").and_then(Value::as_str).map(str::to_owned);
        let run_id = match metadata.get("run_id") {
            Some(Value::String(id)) => id.clone(),
            Some(Value::Null) | None => String::new(),
            Some(other) => other.to_string(),
        };
        if payload.get("event").is_some() {
            let payload = payload.clone();
            self.route_protocol(&payload, run_id, node)?;
        } else if let Ok(message) = serde_json::from_value::<Message>(payload.clone())
            && !matches!(message, Message::Tool(_))
        {
            let id = message.id().map(str::to_owned);
            let stream = self.make_stream(node, id);
            for event in super::bridge::message_to_events(&message) {
                stream.dispatch(&event);
            }
            self.log.push(stream)?;
        }
        Ok(true)
    }

    fn finalize(&mut self) -> Result<()> {
        self.by_run.clear();
        self.ignored_runs.clear();
        Ok(())
    }

    fn fail(&mut self, error: &Error) {
        for stream in self.by_run.values() {
            stream.fail(error);
        }
        self.by_run.clear();
        self.ignored_runs.clear();
    }
}

/// How a nested graph ended, Python's `SubgraphStatus`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum SubgraphStatus {
    /// It runs.
    Started,
    /// It finished.
    Completed,
    /// It failed.
    Failed,
    /// It asked a question.
    Interrupted,
    /// The run was drained.
    Drained,
}

/// An event of the `lifecycle` channel, Python's `LifecyclePayload`.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct LifecyclePayload {
    /// What happened.
    pub event: SubgraphStatus,
    /// The nested graph.
    pub namespace: Vec<String>,
    /// Its name.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub graph_name: Option<String>,
    /// The task that runs it.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub trigger_call_id: Option<String>,
    /// The tool call that started it, for agents.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub cause: Option<Value>,
    /// Why it failed.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
}

fn parse_segment(segment: &str) -> (String, Option<String>) {
    match segment.split_once(':') {
        Some((name, task)) => (name.to_owned(), Some(task.to_owned())),
        None => (segment.to_owned(), None),
    }
}

fn status_of_error(error: &Error) -> (SubgraphStatus, Option<String>) {
    if matches!(error, Error::Interrupted) {
        return (SubgraphStatus::Interrupted, None);
    }
    (SubgraphStatus::Failed, Some(error.to_string()))
}

fn status_of_result(data: &Value) -> (SubgraphStatus, Option<String>) {
    if data.get("interrupts").and_then(Value::as_array).is_some_and(|i| !i.is_empty()) {
        return (SubgraphStatus::Interrupted, None);
    }
    match data.get("error") {
        Some(Value::String(error)) if !error.is_empty() => {
            (SubgraphStatus::Failed, Some(error.clone()))
        }
        Some(Value::Null) | None => (SubgraphStatus::Completed, None),
        Some(Value::String(_)) => (SubgraphStatus::Completed, None),
        Some(other) => (SubgraphStatus::Failed, Some(other.to_string())),
    }
}

/// What tracks nested graphs from `tasks` events, Python's
/// `_TasksLifecycleBase`.
#[derive(Default)]
struct Tracker {
    seen: HashSet<Vec<String>>,
    open: Vec<(Vec<String>, String)>,
    names: HashMap<Vec<String>, Option<String>>,
    pending_tool_calls: HashMap<String, String>,
    pending_cause: Option<Value>,
}

/// An end of a nested graph: its namespace, how it ended, and why it
/// failed.
type Ended = (Vec<String>, SubgraphStatus, Option<String>);

/// A start of a nested graph found by the tracker.
struct Started {
    namespace: Vec<String>,
    graph_name: Option<String>,
    trigger_call_id: Option<String>,
}

impl Tracker {
    /// Takes in a `tasks` event: starts and ends of nested graphs.
    fn observe(
        &mut self,
        namespace: &[String],
        data: &Value,
        track: impl Fn(&[String]) -> bool,
    ) -> (Option<Started>, Vec<Ended>) {
        if data.get("result").is_some() {
            return (None, self.ended(namespace, data));
        }
        let metadata = data.get("metadata").cloned().unwrap_or(Value::Null);
        let agent = metadata.get("lc_agent_name").and_then(Value::as_str).map(str::to_owned);
        self.names.entry(namespace.to_vec()).or_insert_with(|| agent.clone());
        if let Some(task_id) = data.get("id").and_then(Value::as_str) {
            let call = match data.get("input") {
                Some(Value::Object(input)) => {
                    input.get("tool_call").and_then(|c| c.get("id")).and_then(Value::as_str)
                }
                Some(Value::Array(calls)) => {
                    calls.iter().find_map(|c| c.get("id").and_then(Value::as_str))
                }
                _ => None,
            };
            if let Some(call) = call {
                self.pending_tool_calls.insert(task_id.to_owned(), call.to_owned());
            }
        }
        if !track(namespace) || self.seen.contains(namespace) {
            return (None, Vec::new());
        }
        self.seen.insert(namespace.to_vec());
        let Some(last) = namespace.last() else { return (None, Vec::new()) };
        let (name, trigger) = parse_segment(last);
        let graph_name = agent.clone().or((!name.is_empty()).then_some(name));
        self.pending_cause = match (&agent, &trigger) {
            (Some(_), Some(trigger)) => self
                .pending_tool_calls
                .get(trigger)
                .filter(|id| !id.is_empty())
                .map(|id| json!({ "type": "toolCall", "tool_call_id": id })),
            _ => None,
        };
        if let Some(trigger) = &trigger {
            self.open.push((namespace.to_vec(), trigger.clone()));
        }
        (
            Some(Started { namespace: namespace.to_vec(), graph_name, trigger_call_id: trigger }),
            Vec::new(),
        )
    }

    fn ended(
        &mut self,
        namespace: &[String],
        data: &Value,
    ) -> Vec<(Vec<String>, SubgraphStatus, Option<String>)> {
        let Some(id) = data.get("id").and_then(Value::as_str).filter(|id| !id.is_empty()) else {
            return Vec::new();
        };
        let mut ended = Vec::new();
        self.open.retain(|(child, task)| {
            let matches = child.len() == namespace.len() + 1
                && child[..namespace.len()] == *namespace
                && task == id;
            if matches {
                let (status, error) = status_of_result(data);
                ended.push((child.clone(), status, error));
            }
            !matches
        });
        ended
    }

    fn take_open(&mut self) -> Vec<Vec<String>> {
        std::mem::take(&mut self.open).into_iter().map(|(ns, _)| ns).collect()
    }
}

/// Starts and ends of every graph nested in the run, Python's
/// `LifecycleTransformer`: the `lifecycle` channel.
pub struct LifecycleTransformer {
    scope: Vec<String>,
    tracker: Tracker,
    channel: StreamChannel<LifecyclePayload>,
}

impl fmt::Debug for LifecycleTransformer {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("LifecycleTransformer").field("scope", &self.scope).finish()
    }
}

impl LifecycleTransformer {
    /// The transformer for the graph at `scope`.
    pub fn new(scope: &[String]) -> Self {
        Self {
            scope: scope.to_vec(),
            tracker: Tracker::default(),
            channel: StreamChannel::named("lifecycle"),
        }
    }

    fn terminal(
        &self,
        namespace: Vec<String>,
        event: SubgraphStatus,
        error: Option<String>,
    ) -> Result<()> {
        self.channel.push(LifecyclePayload {
            event,
            namespace,
            graph_name: None,
            trigger_call_id: None,
            cause: None,
            error,
        })
    }
}

impl StreamTransformer for LifecycleTransformer {
    fn required_stream_modes(&self) -> Vec<StreamMode> {
        vec![StreamMode::Tasks]
    }

    fn native(&self) -> bool {
        true
    }

    fn init(&mut self) -> Vec<(String, Projection)> {
        vec![("lifecycle".into(), Projection::channel(self.channel.clone()))]
    }

    fn process(&mut self, event: &mut ProtocolEvent) -> Result<bool> {
        if event.method != "tasks" {
            return Ok(true);
        }
        let scope = self.scope.clone();
        let track = |ns: &[String]| ns.len() > scope.len() && ns[..scope.len()] == *scope;
        let (started, ended) = self.tracker.observe(&event.namespace, &event.data, track);
        if let Some(Started { namespace, graph_name, trigger_call_id: Some(trigger) }) = started {
            self.channel.push(LifecyclePayload {
                event: SubgraphStatus::Started,
                namespace,
                graph_name: graph_name.filter(|name| !name.is_empty()),
                trigger_call_id: Some(trigger),
                cause: self.tracker.pending_cause.clone(),
                error: None,
            })?;
        }
        for (namespace, status, error) in ended {
            self.terminal(namespace, status, error)?;
        }
        Ok(false)
    }

    fn finalize(&mut self) -> Result<()> {
        for namespace in self.tracker.take_open() {
            self.terminal(namespace, SubgraphStatus::Completed, None)?;
        }
        Ok(())
    }

    fn fail(&mut self, error: &Error) {
        let (status, text) = status_of_error(error);
        for namespace in self.tracker.take_open() {
            let _ = self.terminal(namespace, status, text.clone());
        }
    }
}

/// The graphs nested directly in the one at its namespace, Python's
/// `SubgraphTransformer`: a [`SubgraphRunStream`] for each, with
/// projections of its own.
pub struct SubgraphTransformer {
    scope: Vec<String>,
    tracker: Tracker,
    log: StreamChannel<SubgraphRunStream>,
    handles: HashMap<Vec<String>, SubgraphRunStream>,
    mux: Option<MuxHandle>,
}

impl fmt::Debug for SubgraphTransformer {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("SubgraphTransformer").field("handles", &self.handles.len()).finish()
    }
}

impl SubgraphTransformer {
    /// The transformer for the graph at `scope`.
    pub fn new(scope: &[String]) -> Self {
        Self {
            scope: scope.to_vec(),
            tracker: Tracker::default(),
            log: StreamChannel::new(),
            handles: HashMap::new(),
            mux: None,
        }
    }

    fn terminal(
        &self,
        namespace: &[String],
        status: SubgraphStatus,
        error: Option<String>,
    ) -> Result<()> {
        let Some(handle) = self.handles.get(namespace) else { return Ok(()) };
        if !handle.mark_terminal(status, error.clone()) {
            return Ok(());
        }
        close_handle(handle, status, error)
    }
}

fn close_handle(
    handle: &SubgraphRunStream,
    status: SubgraphStatus,
    error: Option<String>,
) -> Result<()> {
    let mux = handle.mux();
    let mut mux = lock_mux(mux);
    if mux.events.is_closed() {
        return Ok(());
    }
    if status == SubgraphStatus::Failed {
        mux.fail(&Error::Config(error.unwrap_or_else(|| "Subgraph failed".into())));
        Ok(())
    } else {
        mux.close()
    }
}

impl StreamTransformer for SubgraphTransformer {
    fn required_stream_modes(&self) -> Vec<StreamMode> {
        vec![StreamMode::Tasks]
    }

    fn native(&self) -> bool {
        true
    }

    fn init(&mut self) -> Vec<(String, Projection)> {
        vec![("subgraphs".into(), Projection::channel(self.log.clone()))]
    }

    fn on_register(&mut self, mux: &MuxHandle) {
        self.mux = Some(mux.clone());
    }

    fn process(&mut self, event: &mut ProtocolEvent) -> Result<bool> {
        let mut keep = true;
        if event.method == "tasks" {
            keep = false;
            let depth = self.scope.len();
            let scope = self.scope.clone();
            let track = |ns: &[String]| ns.len() == depth + 1 && ns[..depth] == *scope;
            let (started, ended) = self.tracker.observe(&event.namespace, &event.data, track);
            if let (Some(started), Some(mux)) = (started, &self.mux) {
                let child = mux.make_child(started.namespace.clone())?;
                let handle = SubgraphRunStream::new(
                    child,
                    started.namespace.clone(),
                    started.graph_name,
                    started.trigger_call_id,
                );
                self.handles.insert(started.namespace, handle.clone());
                self.log.push(handle)?;
            }
            for (namespace, status, error) in ended {
                self.terminal(&namespace, status, error)?;
            }
        }
        let depth = self.scope.len();
        if event.namespace.len() > depth
            && let Some(handle) = self.handles.get(&event.namespace[..=depth])
            && !lock_mux(handle.mux()).events.is_closed()
        {
            handle.observe(event);
            lock_mux(handle.mux()).push(event.clone())?;
        }
        Ok(keep)
    }

    fn finalize(&mut self) -> Result<()> {
        let mut first = None;
        for namespace in self.tracker.take_open() {
            if let Err(error) = self.terminal(&namespace, SubgraphStatus::Completed, None) {
                first.get_or_insert(error);
            }
        }
        for handle in self.handles.values() {
            if handle.mark_terminal(SubgraphStatus::Completed, None)
                && let Err(error) = close_handle(handle, SubgraphStatus::Completed, None)
            {
                first.get_or_insert(error);
            }
        }
        first.map_or(Ok(()), Err)
    }

    fn fail(&mut self, error: &Error) {
        let (status, text) = status_of_error(error);
        self.tracker.take_open();
        for handle in self.handles.values() {
            handle.mark_terminal(status, text.clone());
            let mut mux = lock_mux(handle.mux());
            if !mux.events.is_closed() {
                mux.fail(error);
            }
        }
    }
}

struct ToolCallState {
    output: Option<Value>,
    error: Option<String>,
    completed: bool,
}

/// One tool call of a v3 run, Python's `ToolCallStream`.
#[derive(Clone)]
pub struct ToolCallStream {
    tool_call_id: String,
    tool_name: String,
    input: Value,
    output_deltas: StreamChannel<Value>,
    state: Arc<Mutex<ToolCallState>>,
}

impl fmt::Debug for ToolCallStream {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let state = self.lock();
        let status = match (state.completed, &state.error) {
            (true, None) => "completed",
            (true, Some(_)) => "failed",
            (false, _) => "running",
        };
        write!(
            f,
            "ToolCallStream(tool_call_id={:?}, tool_name={:?}, status={status})",
            self.tool_call_id, self.tool_name
        )
    }
}

impl ToolCallStream {
    fn lock(&self) -> MutexGuard<'_, ToolCallState> {
        self.state.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Identifier of the call.
    pub fn tool_call_id(&self) -> &str {
        &self.tool_call_id
    }

    /// The tool.
    pub fn tool_name(&self) -> &str {
        &self.tool_name
    }

    /// Its arguments.
    pub fn input(&self) -> &Value {
        &self.input
    }

    /// What the tool reports as it runs, Python's `output_deltas`.
    pub fn output_deltas(&self) -> Result<BoxStream<'static, Result<Value>>> {
        self.output_deltas.subscribe()
    }

    /// What it returned: the content of its message.
    pub fn output(&self) -> Option<Value> {
        self.lock().output.clone()
    }

    /// Why it failed.
    pub fn error(&self) -> Option<String> {
        self.lock().error.clone()
    }

    /// Whether it ended.
    pub fn completed(&self) -> bool {
        self.lock().completed
    }

    fn finish(&self, output: Option<Value>) {
        let mut state = self.lock();
        state.output = output;
        state.completed = true;
        self.output_deltas.close();
    }

    fn fail(&self, message: String) {
        let mut state = self.lock();
        state.error = Some(message);
        state.completed = true;
        self.output_deltas.close();
    }
}

/// Tool calls of the graph at its namespace, Python's prebuilt
/// `ToolCallTransformer`: the `tool_calls` projection. Not one of the
/// transformers a run has by default; pass
/// [`ToolCallTransformer::factory`].
pub struct ToolCallTransformer {
    scope: Vec<String>,
    log: StreamChannel<ToolCallStream>,
    active: HashMap<String, ToolCallStream>,
    pump: Option<Pump>,
}

impl fmt::Debug for ToolCallTransformer {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ToolCallTransformer").field("active", &self.active.len()).finish()
    }
}

impl ToolCallTransformer {
    /// The transformer for the graph at `scope`.
    pub fn new(scope: &[String]) -> Self {
        Self {
            scope: scope.to_vec(),
            log: StreamChannel::new(),
            active: HashMap::new(),
            pump: None,
        }
    }

    /// A factory of it.
    pub fn factory() -> StreamTransformerFactory {
        Arc::new(|scope| Box::new(Self::new(scope)))
    }
}

/// The content of a tool message, Python's `_normalize_tool_output`.
fn tool_output(output: &Value) -> Value {
    match output {
        Value::Object(message) if message.get("role").and_then(Value::as_str) == Some("tool") => {
            message.get("content").cloned().unwrap_or(Value::Null)
        }
        other => other.clone(),
    }
}

impl StreamTransformer for ToolCallTransformer {
    fn required_stream_modes(&self) -> Vec<StreamMode> {
        vec![StreamMode::Tools]
    }

    fn native(&self) -> bool {
        true
    }

    fn init(&mut self) -> Vec<(String, Projection)> {
        vec![("tool_calls".into(), Projection::channel(self.log.clone()))]
    }

    fn bind_pump(&mut self, pump: Pump) {
        self.pump = Some(pump);
    }

    fn process(&mut self, event: &mut ProtocolEvent) -> Result<bool> {
        if event.method != "tools" || event.namespace != self.scope {
            return Ok(true);
        }
        let data = &event.data;
        let Some(id) = data.get("tool_call_id").and_then(Value::as_str).map(str::to_owned) else {
            return Ok(true);
        };
        match data.get("event").and_then(Value::as_str) {
            Some("tool-started") => {
                let deltas = StreamChannel::new();
                if let Some(pump) = &self.pump {
                    use super::channel::AnyChannel;
                    deltas.set_pump(Arc::clone(pump));
                }
                let stream = ToolCallStream {
                    tool_call_id: id.clone(),
                    tool_name: data
                        .get("tool_name")
                        .and_then(Value::as_str)
                        .unwrap_or_default()
                        .to_owned(),
                    input: data.get("input").cloned().unwrap_or(Value::Null),
                    output_deltas: deltas,
                    state: Arc::new(Mutex::new(ToolCallState {
                        output: None,
                        error: None,
                        completed: false,
                    })),
                };
                self.active.insert(id, stream.clone());
                self.log.push(stream)?;
            }
            Some("tool-output-delta") => {
                if let Some(stream) = self.active.get(&id) {
                    stream.output_deltas.push(data.get("delta").cloned().unwrap_or(Value::Null))?;
                }
            }
            Some("tool-finished") => {
                if let Some(stream) = self.active.remove(&id) {
                    stream.finish(data.get("output").map(tool_output));
                }
            }
            Some("tool-error") => {
                if let Some(stream) = self.active.remove(&id) {
                    let message = data.get("message").and_then(Value::as_str).unwrap_or_default();
                    stream.fail(message.to_owned());
                }
            }
            _ => {}
        }
        Ok(true)
    }

    fn finalize(&mut self) -> Result<()> {
        for stream in self.active.values().filter(|stream| !stream.completed()) {
            stream.finish(None);
        }
        self.active.clear();
        Ok(())
    }

    fn fail(&mut self, error: &Error) {
        let message = copy_error(error).to_string();
        for stream in self.active.values().filter(|stream| !stream.completed()) {
            stream.fail(message.clone());
        }
        self.active.clear();
    }
}

/// The transformers every v3 run has, Python's built-in factories:
/// values, messages, lifecycle, and subgraphs.
pub(crate) fn builtin_factories() -> Vec<StreamTransformerFactory> {
    vec![
        ModeTransformer::factory(StreamMode::Values),
        Arc::new(|scope| Box::new(MessagesTransformer::new(scope))),
        Arc::new(|scope| Box::new(LifecycleTransformer::new(scope))),
        Arc::new(|scope| Box::new(SubgraphTransformer::new(scope))),
    ]
}
