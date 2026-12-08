//! What a node can do besides reading the state.

use std::any::Any;
use std::collections::{BTreeMap, HashMap, HashSet};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

use futures::StreamExt;
use langchain_core::callbacks::{EventData, EventType};
use langchain_core::language_models::collect_stream;
use langchain_core::messages::{ToolCall, ToolMessage};
use langchain_core::tools::{ToolCommand, ToolLimits, ToolRuntime};
use langchain_core::{AiMessage, ChatModel, ChatRequest, Document, Error, Result, Retriever, Tool};
use langgraph_checkpoint::{CheckpointSaver, Interrupt, Store, Task, ThreadKey};
use serde::Serialize;
use serde::de::DeserializeOwned;
use serde_json::{Map, Value};

use super::{EventKind, Route, Sink, Status, StreamMode, Trace, Writer, json, to_json};
use crate::graph::{Graph, State};

/// Settings shared by all nodes of one graph run.
#[derive(Clone)]
pub(crate) struct Scope {
    pub saver: Option<Arc<dyn CheckpointSaver>>,
    pub store: Option<Arc<dyn Store>>,
    /// Present if there is a saver.
    pub key: Option<ThreadKey>,
    pub namespace: String,
    pub nested: bool,
    pub sink: Option<Sink>,
    /// Answers given to this run, for any graph in it.
    pub answers: Arc<BTreeMap<String, Value>>,
    pub step_limit: usize,
    pub max_concurrency: usize,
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
}

/// What a subgraph asks of the node that runs it.
#[derive(Debug, Clone)]
pub(crate) struct Handoff {
    pub goto: Route,
    pub update: Value,
}

impl Scope {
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
            sink.send(&self.namespace, node, kind()?);
        }
        Ok(())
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
    pub(crate) remaining_steps: usize,
    pub(crate) cell: Arc<Mutex<TaskCell>>,
    /// The run of this node, if anyone receives run events.
    pub(crate) trace: Option<Trace>,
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

    /// Identifier of the conversation, if it is saved.
    pub fn thread_id(&self) -> Option<&str> {
        self.scope.key.as_ref().map(|key| key.thread_id.as_str())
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

    /// Sends a value to whoever streams the run.
    pub fn emit(&self, value: impl Serialize) -> Result<()> {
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
        let message = ToolMessage {
            is_error: true,
            ..ToolMessage::new(call.id.clone(), call.name.clone(), visible_text(error))
        };
        if let Some(trace) = self.end_tool_run(&call.id) {
            let data =
                EventData { output: Some(json(&message)), ..EventData::error(error.to_string()) };
            trace.emit(EventType::OnToolError, data);
        }
        let _ =
            self.scope.emit(StreamMode::Tools, self.node(), || Ok(EventKind::ToolEnded(message)));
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
        self.scope.emit(StreamMode::Tools, self.node(), || {
            Ok(EventKind::ToolProgress {
                tool_call_id: tool_call_id.to_owned(),
                data: to_json(&data)?,
            })
        })
    }

    /// Asks a question and waits for the answer.
    ///
    /// The first call ends the node with [`Error::Interrupted`]; pass that error
    /// on with `?`. After the answer arrives the node runs again from its
    /// beginning and this call returns the answer. Answers are matched by the
    /// order of calls, so ask the same questions in the same order every time
    /// and not concurrently.
    pub fn interrupt<T: DeserializeOwned>(&self, question: impl Serialize) -> Result<T> {
        self.interrupt_checked(question, Ok)
    }

    /// Like [`interrupt`](Self::interrupt), with a check of the answer. If it is
    /// refused, the question stays open and says why.
    pub fn interrupt_checked<T: DeserializeOwned, U>(
        &self,
        question: impl Serialize,
        check: impl FnOnce(T) -> Result<U>,
    ) -> Result<U> {
        if self.scope.saver.is_none() {
            return Err(Error::Config("interrupts need a checkpointer and a thread".into()));
        }
        let mut cell = self.cell();
        let index = cell.asked;
        let mut problem = None;
        if let Some(answer) = cell.answers.get(index) {
            let answer = T::deserialize(answer)
                .map_err(|e| Error::InvalidInput(format!("unexpected answer: {e}")))
                .and_then(check);
            match answer {
                Ok(answer) => {
                    cell.asked += 1;
                    return Ok(answer);
                }
                Err(error) => problem = Some(error.to_string()),
            }
            cell.answers.truncate(index);
        }
        let id = format!("{}:{index}", self.task.id);
        if !cell.pending.iter().any(|open| open.id == id) {
            let value = to_json(&question)?;
            cell.pending.push(Interrupt { id, node: self.task.node.clone(), value, problem });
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
        let scope = &self.scope;
        let namespace = format!("{}|{}:{name}", scope.namespace, self.task.id);
        if !self.cell().children.insert(name.clone()) {
            return Err(Error::InvalidInput("two graph calls share a name".into()));
        }
        let key =
            scope.key.as_ref().map(|key| ThreadKey { namespace: namespace.clone(), ..key.clone() });
        let handoff = Arc::new(Mutex::new(None));
        let trace = self.trace.as_ref().map(|trace| trace.child(&name, []));
        if let Some(trace) = &trace {
            trace.emit(EventType::OnChainStart, EventData::input(json(&input)));
        }
        let mut parents = (*scope.parents).clone();
        parents.insert(scope.namespace.clone(), self.checkpoint_id.to_string());
        let child = Scope {
            key,
            namespace,
            parents: Arc::new(parents),
            nested: true,
            handoff: Arc::clone(&handoff),
            store: graph.0.options.store.clone().or_else(|| scope.store.clone()),
            trace: trace.clone(),
            ..Scope::clone(scope)
        };
        // Boxed because graphs can nest to any depth.
        let output = Box::pin(graph.run_nested(input, Arc::new(child))).await;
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
            Status::Paused => Err(Error::Interrupted),
        }
    }

    /// Calls a model, forwarding the reply as it arrives if someone listens:
    /// as [`EventKind::Message`] for [`StreamMode::Messages`], and as
    /// `on_chat_model_start`, `on_chat_model_stream`, and `on_chat_model_end`
    /// (or `on_chat_model_error`) for run events. Without listeners it calls
    /// [`ChatModel::generate`] and adds nothing.
    pub async fn generate(
        &self,
        model: &dyn ChatModel,
        request: &ChatRequest,
    ) -> Result<AiMessage> {
        let messages = self.scope.wants(StreamMode::Messages);
        if !messages && self.trace.is_none() {
            return model.generate(request).await;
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
        let context = self.clone();
        let chunks = trace.clone();
        let reply = async move {
            let stream = model.stream(request).await?.inspect(move |chunk| {
                let Ok(chunk) = chunk else { return };
                if let (true, Some(sink)) = (messages, &context.scope.sink) {
                    let kind = EventKind::Message(chunk.clone());
                    sink.send(&context.scope.namespace, context.node(), kind);
                }
                if let Some(trace) = &chunks {
                    trace.emit(EventType::OnChatModelStream, EventData::chunk(json(chunk)));
                }
            });
            collect_stream(stream.boxed()).await
        }
        .await;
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

    pub(crate) fn cell(&self) -> MutexGuard<'_, TaskCell> {
        self.cell.lock().unwrap_or_else(PoisonError::into_inner)
    }
}

/// Text of an error that is safe to show to a model, as
/// [`visible_error`](langchain_core::tools::visible_error) has it.
fn visible_text(error: &Error) -> String {
    match error {
        Error::Tool(text) | Error::InvalidInput(text) => text.clone(),
        _ => "the tool failed".to_owned(),
    }
}
