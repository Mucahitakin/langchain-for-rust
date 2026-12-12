//! Running one node.

use std::panic::AssertUnwindSafe;
use std::sync::{Arc, Mutex, PoisonError};

use futures::FutureExt;
use langchain_core::callbacks::{EventData, EventType};
use langchain_core::{Error, Result};
use langgraph_checkpoint::checkpoint::progress::error_handler_task_id;
use langgraph_checkpoint::checkpoint::progress::{
    BRANCH_PREFIX, PULL, PUSH, START as START_TASK, progress_writes,
};
use langgraph_checkpoint::{CheckpointConfig, Interrupt, RETURN, Task, TaskProgress};
use serde::Deserialize;
use serde::de::DeserializeOwned;
use serde_json::Value;
use tracing::Instrument;

use super::start::Start;
use crate::graph::{
    END, Edge, IdleClock, Inner, Node, NodeInput, START, State, TimeoutPolicy, cache_namespace,
    guard, run_with_retry,
};
use crate::runtime::{
    Command, Context, DebugPayload, EventKind, Goto, Handoff, NodeError, Route, Scope, StreamMode,
    TaskCell, TaskPayload, TaskResultPayload, Trace, Write, interrupt_json, json, to_json,
};

pub(super) enum Outcome<S: State> {
    Finished(Command<S::Update>),
    /// Failed for good; the error handler named here ran instead, and what
    /// it returned is the result. The failed node's edges are not followed.
    /// The handler's task and its path come last.
    Recovered(Command<S::Update>, String, Box<(Task, String)>),
    /// Open questions.
    Interrupted(Vec<Interrupt>),
    /// Hands over to the graph around this one; this graph stops.
    Handoff(Handoff),
}

/// The task of an error handler: the failure it handles and its path.
struct Origin {
    error: Arc<NodeError>,
    path: Arc<Value>,
}

/// Runs a task, or reuses what it produced before.
pub(super) async fn run_task<S: State>(
    graph: &Inner<S>,
    current: &Start<S>,
    task: &Task,
    scope: &Arc<Scope>,
    remaining_steps: usize,
) -> Result<Outcome<S>> {
    run_one(graph, current, task, scope, remaining_steps, None).await
}

/// An update as streams show it: the result alone for the call of a task
/// of the functional API, Python's `RETURN` write.
fn shown<S: State>(current: &Start<S>, update: &S::Update) -> Result<Value> {
    let value = to_json(update)?;
    Ok(match (current.call_path.is_some(), value) {
        (true, Value::Object(mut fields)) => fields.remove(RETURN).unwrap_or(Value::Null),
        (_, Value::Object(mut fields)) => {
            fields.retain(|key, _| !current.is_hidden(key));
            Value::Object(fields)
        }
        (_, value) => value,
    })
}

/// How the call of a task of the functional API ended: its update, or its
/// open questions.
pub(crate) enum CallOutcome<U> {
    Finished(Option<U>),
    Interrupted(Vec<Interrupt>),
}

/// Runs the call of a task of the functional API as a task of the graph
/// that calls it, Python's `PUSH` task with a `Call`: its writes go to the
/// checkpoint of `current`, under its own identifier.
pub(crate) async fn run_call<S: State>(
    graph: &Inner<S>,
    current: &Start<S>,
    scope: &Arc<Scope>,
    remaining_steps: usize,
) -> Result<CallOutcome<S::Update>> {
    let Some(task) = current.tasks.first() else {
        return Err(Error::InvalidInput("a call needs a task".into()));
    };
    match run_one(graph, current, task, scope, remaining_steps, None).await? {
        Outcome::Finished(command) | Outcome::Recovered(command, ..) => {
            Ok(CallOutcome::Finished(command.update))
        }
        Outcome::Interrupted(open) => Ok(CallOutcome::Interrupted(open)),
        Outcome::Handoff(_) => {
            Err(Error::InvalidInput("a task cannot hand over to a parent graph".into()))
        }
    }
}

/// Runs the error handler of a task that failed for good, Python's
/// `_schedule_error_handler`: a task of its own in the same step, which
/// reads what the failed task read, with an identifier and a path derived
/// from it.
async fn run_handler<S: State>(
    graph: &Inner<S>,
    current: &Start<S>,
    failed: &Task,
    scope: &Arc<Scope>,
    remaining_steps: usize,
    handler: &str,
    error: NodeError,
) -> Result<Outcome<S>> {
    let (_, failed_path) = task_path(graph, current, failed);
    let mut path: Vec<Value> = failed_path.as_array().cloned().unwrap_or_default();
    path.truncate(3);
    path.extend([Value::from("node_error_handler"), Value::Bool(false)]);
    let id = error_handler_task_id(
        current.version(),
        &current.id,
        current.id_namespace(),
        current.step + 1,
        handler,
        &failed.id,
    );
    let task = Task { id, node: handler.to_owned(), arg: failed.arg.clone(), timeout: None };
    let path = Value::Array(path);
    let path_str = langgraph_checkpoint::checkpoint::progress::task_path_str(&path);
    let origin = Origin { error: Arc::new(error), path: Arc::new(path) };
    let outcome =
        Box::pin(run_one(graph, current, &task, scope, remaining_steps, Some(origin))).await?;
    Ok(match outcome {
        Outcome::Finished(command) => {
            Outcome::Recovered(command, handler.to_owned(), Box::new((task, path_str)))
        }
        other => other,
    })
}

async fn run_one<S: State>(
    graph: &Inner<S>,
    current: &Start<S>,
    task: &Task,
    scope: &Arc<Scope>,
    remaining_steps: usize,
    origin: Option<Origin>,
) -> Result<Outcome<S>> {
    // Where the task's writes are stored: an error handler at Python's
    // `(*failed path[:3], "node_error_handler", False)`.
    let stored_path = match &origin {
        Some(origin) => langgraph_checkpoint::checkpoint::progress::task_path_str(&origin.path),
        None => current.task_path(task),
    };
    let mut progress = current.progress.get(&task.id).cloned().unwrap_or_default();
    // What is stored, so that only changes are written.
    let mut stored = progress.clone();
    // A task that failed and went to its error handler is done; Python
    // schedules the handler again from its `ERROR` writes.
    if let (Some(source), None) = (&progress.error_source, &origin)
        && let Some(handler) = graph.handlers.get(&task.node)
    {
        let error =
            NodeError { node: source.clone(), error: progress.error.clone().unwrap_or_default() };
        return run_handler(graph, current, task, scope, remaining_steps, handler, error).await;
    }
    if let Some(result) = &progress.result {
        let command: Command<S::Update> = decode(result)?;
        if task.node != START_TASK {
            // Python reports every task of a step as it starts (`tick`), and
            // the update of one whose saved writes it reapplies as a cached
            // one (`output_writes(..., cached=True)`), without a result event.
            // Those of a failed task that went to its error handler are not
            // shown.
            let (triggers, _) = task_path(graph, current, task);
            emit_start(scope, current, task, &triggers)?;
            if let (None, Some(update)) = (&progress.error, &command.update) {
                scope.emit(StreamMode::Updates, &task.node, || {
                    Ok(EventKind::CachedUpdate(shown(current, update)?))
                })?;
            }
        }
        return Ok(Outcome::Finished(command));
    }
    // New input, applied as the update of the hidden `__start__` task.
    if task.node == START_TASK {
        let update = task.arg.clone().unwrap_or(Value::Null);
        let update = S::Update::deserialize(update)
            .map_err(|e| Error::Parse(format!("saved input does not fit this graph: {e}")))?;
        let mut command = Command::update(update);
        // Conditional edges from `START`, Python's conditional entry point,
        // run with the input task.
        if graph.edges.get(START).is_some_and(|edges| has_branches(edges)) {
            let (triggers, path) = task_path(graph, current, task);
            let context = Context {
                scope: Arc::clone(scope),
                task: Arc::new(task.clone()),
                step: u64::try_from(current.step + 1).unwrap_or(0),
                checkpoint_id: Arc::from(current.id.as_str()),
                attempt: 1,
                first_attempt_time: None,
                triggers,
                path,
                remaining_steps,
                cell: Arc::default(),
                trace: None,
                node_error: None,
                resuming: current.resuming,
                clock: None,
                private: None,
            };
            let route =
                follow_branches(graph, current, &context, START, command.update.as_ref()).await?;
            command.goto.0.extend(route.0);
        }
        if scope.saver.is_some() {
            progress.result = Some(to_json(&command)?);
            save(scope, current, task, &stored_path, &mut stored, &progress).await?;
        }
        return Ok(Outcome::Finished(command));
    }
    // The open questions before this run took answers to them. Like
    // Python's `INTERRUPT` write, which stays as it is when a resumed node
    // raises, they are what is open if the node fails.
    let asked = progress.interrupts.clone();
    // Like Python, an unfinished task runs again whenever its step runs: one
    // whose questions got no answer asks them again.
    if !progress.interrupts.is_empty() {
        accept_answers(&mut progress, task, scope);
    }
    // Like Python, answers are saved when the task ends, with what it did
    // with them: an answer that a failed node did not take is not kept.
    if progress.error.is_some() {
        progress.error = None;
        let cleared = TaskProgress { error: None, ..stored.clone() };
        save(scope, current, task, &stored_path, &mut stored, &cleared).await?;
    }

    let node = graph.node(&task.node)?;
    // Python caches only with `compile(cache=...)`.
    let cache = scope.cache.as_ref().filter(|_| node.options.cache.is_some());
    let cache_key = match (&node.options.cache, cache) {
        (Some(policy), Some(_)) => {
            let input = match &task.arg {
                Some(arg) => arg.clone(),
                None => to_json(&*current.state)?,
            };
            Some((cache_namespace(&task.node), policy.key(&input)))
        }
        _ => None,
    };
    // Like Python, which reports every task of a step as it starts (`tick`),
    // a task whose result is cached too.
    let (triggers, mut path) = task_path(graph, current, task);
    if let Some(origin) = &origin {
        path = Arc::clone(&origin.path);
    }
    let run_step = emit_start(scope, current, task, &triggers)?;
    let cached = match (cache, &cache_key) {
        (Some(cache), Some(key)) => cache.get(std::slice::from_ref(key)).await?.remove(key),
        _ => None,
    };
    if let Some(cached) = cached {
        // Like Python, a cached task does not run: no run events and no
        // result event, only its update, in one chunk with the mark
        // `{"__metadata__": {"cached": true}}`.
        let command: Command<S::Update> = decode(&cached)?;
        if let Some(update) = &command.update {
            scope.emit(StreamMode::Updates, &task.node, || {
                Ok(EventKind::CachedUpdate(shown(current, update)?))
            })?;
        }
        if scope.saver.is_some() {
            progress.result = Some(to_json(&command)?);
            save(scope, current, task, &stored_path, &mut stored, &progress).await?;
        }
        return Ok(Outcome::Finished(command));
    }

    let trace =
        scope.trace.as_ref().map(|trace| start_run(trace, task, current, scope, &triggers, &path));
    // Python's `tasks` result (`map_debug_task_results`): what the task
    // wrote to the state, its error, and its questions.
    let report = |update: Option<&S::Update>, error: Option<&str>, open: &[Interrupt]| {
        // Python's `map_task_result_writes` of the writes to output
        // channels; a state that is not an object is Python's `__root__`.
        let result = match update.map(to_json).transpose()? {
            Some(Value::Object(fields)) => fields,
            Some(Value::Null) | None => serde_json::Map::new(),
            Some(other) => std::iter::once(("__root__".to_owned(), other)).collect(),
        };
        let payload = TaskResultPayload {
            id: task.id.clone(),
            name: task.node.clone(),
            error: error.map(str::to_owned),
            result,
            interrupts: open.iter().map(interrupt_json).collect(),
        };
        emit_task_event(scope, &task.node, run_step, TaskEvent::Result(payload))
    };
    // Python's `StreamMessagesHandler.on_chain_start`: messages the node
    // gets are not streamed again when it returns them.
    let messages_metadata =
        scope.sink.as_ref().filter(|sink| sink.wants(StreamMode::Messages)).map(|sink| {
            let input = match &task.arg {
                Some(arg) => arg.clone(),
                None => json(&*current.state),
            };
            for id in message_ids(&input) {
                sink.see(&id);
            }
            let mut metadata = scope.task_metadata(run_step, task, &triggers, &path);
            metadata.insert("ls_integration".into(), "langgraph".into());
            metadata
        });
    // Answers to interrupts are not part of the key, so such results stay private.
    let reusable = progress.answers.is_empty();
    let mut attempts = 0;
    let first_attempt_time = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .ok()
        .map(|since| since.as_secs_f64());
    // The cell of the last attempt, for the answers it took.
    let mut last_cell: Option<Arc<Mutex<TaskCell>>> = None;
    // The context of the last attempt, for the node's routes.
    let mut last_context: Option<Context> = None;
    let input = task_input(current, node, task, remaining_steps);
    // Python's `Send(timeout=...)` replaces the node's limits.
    let timeout = match &task.timeout {
        Some(timeout) => Some(
            serde_json::from_value::<TimeoutPolicy>(timeout.clone())
                .map_err(|e| Error::Parse(format!("saved timeout is not readable: {e}")))?,
        ),
        None => node.options.timeout,
    };
    let node_error = origin.as_ref().map(|origin| Arc::clone(&origin.error));
    let private = (node.input == NodeInput::Typed && !scope.private.is_empty())
        .then(|| Arc::new(current.private_values(&scope.private)));
    let mut result = run_with_retry(&node.options.retry, || {
        attempts += 1;
        let cell = Arc::new(Mutex::new(TaskCell {
            answers: progress.answers.clone(),
            ..TaskCell::default()
        }));
        last_cell = Some(Arc::clone(&cell));
        let context = Context {
            scope: Arc::clone(scope),
            task: Arc::new(task.clone()),
            step: run_step,
            checkpoint_id: Arc::from(current.id.as_str()),
            attempt: attempts,
            first_attempt_time,
            triggers: Arc::clone(&triggers),
            path: Arc::clone(&path),
            remaining_steps,
            cell,
            trace: trace.clone(),
            node_error: node_error.clone(),
            resuming: current.resuming,
            clock: None,
            private: private.clone(),
        };
        last_context = Some(context.clone());
        let span = tracing::info_span!(
            "langgraph.node",
            node = %task.node,
            task_id = %task.id,
            step = run_step,
            attempt = attempts,
            namespace = %scope.namespace,
        );
        let input = input.clone().map_err(Error::InvalidInput);
        async move { attempt(node, input?, context, timeout).await }.instrument(span)
    })
    .await;
    // Python's writes made during the node (`push_message`) come before
    // its update, and its conditional edges see them.
    if let (Ok(Outcome::Finished(command)), Some(cell)) = (&mut result, &last_cell) {
        let pushed =
            std::mem::take(&mut cell.lock().unwrap_or_else(PoisonError::into_inner).pushed);
        if !pushed.is_empty()
            && let Err(error) = merge_pushed::<S>(&mut command.update, pushed)
        {
            result = Err(error);
        }
    }
    // Python runs the conditional edges of a node as part of its task, once
    // it has finished: what they choose is written with its update.
    if let (Ok(Outcome::Finished(command)), Some(context)) = (&mut result, &last_context) {
        match follow_branches(graph, current, context, &task.node, command.update.as_ref()).await {
            Ok(route) => command.goto.0.extend(route.0),
            Err(error) => result = Err(error),
        }
    }
    // Python's `RESUME` write of the task: the answers its last attempt took,
    // or, if it took none, what was saved before (a slot that is not written
    // keeps its value).
    let taken = match last_cell {
        Some(cell) => {
            let cell = cell.lock().unwrap_or_else(PoisonError::into_inner);
            match cell.asked {
                0 => stored.answers.clone(),
                asked => cell.answers.iter().take(asked).cloned().collect(),
            }
        }
        None => stored.answers.clone(),
    };
    // Serialized first: `result` must not be borrowed across the await.
    let entry = match (&result, cache_key, &node.options.cache, reusable) {
        (Ok(Outcome::Finished(command)), Some(key), Some(policy), true) => {
            Some((key, (to_json(command)?, policy.ttl)))
        }
        _ => None,
    };
    if let (Some((key, entry)), Some(cache)) = (entry, cache) {
        cache.set(std::collections::HashMap::from([(key, entry)])).await?;
    }
    if let Some(trace) = &trace {
        end_run(trace, &result, current.call_path.is_some());
    }
    // Python's error handler: interrupts, handoffs and drains are not
    // errors, and a handler is not handled.
    if let (Err(error), Some(handler), None) = (&result, graph.handlers.get(&task.node), &origin)
        && !matches!(error, Error::Interrupted | Error::Handoff | Error::Drained(_))
    {
        let error = NodeError { node: task.node.clone(), error: error.to_string() };
        progress.error = Some(error.error.clone());
        progress.error_source = Some(task.node.clone());
        progress.answers = taken;
        progress.interrupts = asked;
        report(None, progress.error.as_deref(), &[])?;
        save(scope, current, task, &stored_path, &mut stored, &progress).await?;
        return run_handler(graph, current, task, scope, remaining_steps, handler, error).await;
    }
    if let Err(error) = &result {
        tracing::warn!(node = %task.node, task_id = %task.id, %error, "node failed");
    }
    match &result {
        Ok(Outcome::Recovered(command, ..)) => report(command.update.as_ref(), None, &[])?,
        Ok(Outcome::Handoff(_)) => report(None, None, &[])?,
        Ok(Outcome::Finished(command)) => {
            // Python's `on_chain_end` of the node: messages it returns.
            if let (Some(metadata), Some(sink), Some(update)) =
                (&messages_metadata, &scope.sink, &command.update)
            {
                let namespace = scope.stream_namespace();
                for message in returned_messages(&shown(current, update)?, sink.messages_v2) {
                    crate::runtime::emit_message(sink, &namespace, &task.node, metadata, message);
                }
            }
            // Python's `output_writes`: the update, or `None` for a node
            // that wrote only where to go next; nothing for one that wrote
            // nothing.
            if let Some(update) = &command.update {
                scope.emit(StreamMode::Updates, &task.node, || {
                    Ok(EventKind::Update(shown(current, update)?))
                })?;
                report(Some(update), None, &[])?;
            } else if writes_route(graph, &task.node, command) {
                scope
                    .emit(StreamMode::Updates, &task.node, || Ok(EventKind::Update(Value::Null)))?;
                report(None, None, &[])?;
            }
            // Python saves the writes of every finished task, so that a
            // resumed step does not run it again.
            if scope.saver.is_some() {
                progress.result = Some(to_json(command)?);
                save(scope, current, task, &stored_path, &mut stored, &progress).await?;
            }
        }
        Ok(Outcome::Interrupted(open)) => {
            progress.interrupts = open.clone();
            progress.answers = taken;
            save(scope, current, task, &stored_path, &mut stored, &progress).await?;
            // Python's `output_writes` of `INTERRUPT` writes: the questions
            // as an update, and with the state as values. A task of the
            // functional API leaves them to its caller.
            if !scope.sink.as_ref().is_some_and(|sink| sink.functional_task) {
                scope.emit(StreamMode::Updates, &task.node, || {
                    Ok(EventKind::Interrupt(open.clone()))
                })?;
                scope.emit(StreamMode::Values, &task.node, || {
                    let mut state = to_json(&*current.state)?;
                    if let Value::Object(fields) = &mut state {
                        let open: Vec<Value> = open.iter().map(interrupt_json).collect();
                        fields.insert("__interrupt__".into(), open.into());
                    }
                    Ok(EventKind::State(state))
                })?;
                report(None, None, open)?;
            }
        }
        Err(error) => {
            // As in Python, the answers the node took are kept, so that it
            // gets them again when it runs again, and its questions stay open.
            progress.error = Some(error.to_string());
            progress.answers = taken;
            progress.interrupts = asked;
            save(scope, current, task, &stored_path, &mut stored, &progress).await?;
            report(None, progress.error.as_deref(), &[])?;
        }
    }
    result
}

/// Reports that a task starts, for [`StreamMode::Tasks`] and
/// [`StreamMode::Debug`], Python's `map_debug_tasks`. Returns its step:
/// tasks run in the step after the checkpoint that scheduled them, the step
/// Python reports for them.
fn emit_start<S: State>(
    scope: &Scope,
    current: &Start<S>,
    task: &Task,
    triggers: &[String],
) -> Result<u64> {
    let run_step = u64::try_from(current.step + 1).unwrap_or(0);
    if scope.wants(StreamMode::Tasks) || scope.wants(StreamMode::Debug) {
        let input = match &task.arg {
            Some(arg) => arg.clone(),
            None => to_json(&*current.state)?,
        };
        let payload = TaskPayload {
            id: task.id.clone(),
            name: task.node.clone(),
            input,
            triggers: triggers.to_vec(),
            metadata: crate::runtime::task_metadata(&scope.metadata, &scope.tags),
        };
        emit_task_event(scope, &task.node, run_step, TaskEvent::Start(payload))?;
    }
    Ok(run_step)
}

/// A payload of [`StreamMode::Tasks`].
enum TaskEvent {
    Start(TaskPayload),
    Result(TaskResultPayload),
}

/// Reports a task event for [`StreamMode::Tasks`], and wrapped with its step
/// and time for [`StreamMode::Debug`], as Python's `_emit` does.
fn emit_task_event(scope: &Scope, node: &str, step: u64, event: TaskEvent) -> Result<()> {
    if scope.wants(StreamMode::Debug) {
        let (kind, payload) = match &event {
            TaskEvent::Start(payload) => ("task", to_json(payload)?),
            TaskEvent::Result(payload) => ("task_result", to_json(payload)?),
        };
        let debug = DebugPayload {
            step: i64::try_from(step).unwrap_or(i64::MAX),
            timestamp: langgraph_checkpoint::iso_now(),
            kind: kind.to_owned(),
            payload,
        };
        scope.emit(StreamMode::Tasks, node, || {
            Ok(match event {
                TaskEvent::Start(payload) => EventKind::TaskStart(payload),
                TaskEvent::Result(payload) => EventKind::TaskResult(payload),
            })
        })?;
        return scope.emit(StreamMode::Debug, node, || Ok(EventKind::Debug(Box::new(debug))));
    }
    scope.emit(StreamMode::Tasks, node, || {
        Ok(match event {
            TaskEvent::Start(payload) => EventKind::TaskStart(payload),
            TaskEvent::Result(payload) => EventKind::TaskResult(payload),
        })
    })
}

/// Puts the writes a node made with
/// [`Context::push_message`](crate::Context::push_message) before its
/// update: for each key, the pushed messages, then what the update holds
/// for it (a list, or one value). A state with one key whose update is
/// that key's value (such as [`MessagesState`](crate::prebuilt::MessagesState))
/// takes the pushed messages for that key in front of its update.
fn merge_pushed<S: State>(
    update: &mut Option<S::Update>,
    pushed: Vec<(String, Value)>,
) -> Result<()> {
    let prepend = |merged: &mut Vec<Value>, existing: Option<Value>| match existing {
        None | Some(Value::Null) => {}
        Some(Value::Array(items)) => merged.extend(items),
        Some(other) => merged.push(other),
    };
    let decode = |value: Value| {
        langchain_core::utils::python::from_value::<S::Update>(value)
            .map_err(|e| Error::InvalidUpdate(format!("push_message wrote to the state: {e}")))
    };
    let current = update.as_ref().map(to_json).transpose()?;
    // The one key of a state whose update is not keyed.
    let single_key = match to_json(&S::default())? {
        Value::Object(fields) if fields.len() == 1 => fields.keys().next().cloned(),
        _ => None,
    };
    let unkeyed = |pushed: &[(String, Value)]| {
        single_key.as_ref().is_some_and(|key| pushed.iter().all(|(k, _)| k == key))
    };
    let keyed = match &current {
        Some(Value::Object(_)) => true,
        None | Some(Value::Null) => true,
        Some(_) => false,
    };
    if keyed {
        let mut object = match current.clone() {
            Some(Value::Object(object)) => object,
            _ => serde_json::Map::new(),
        };
        let mut keys: Vec<String> = Vec::new();
        for (key, _) in &pushed {
            if !keys.contains(key) {
                keys.push(key.clone());
            }
        }
        for key in keys {
            let mut merged: Vec<Value> =
                pushed.iter().filter(|(k, _)| *k == key).map(|(_, v)| v.clone()).collect();
            prepend(&mut merged, object.remove(&key));
            object.insert(key, Value::Array(merged));
        }
        match decode(Value::Object(object)) {
            Ok(merged) => {
                *update = Some(merged);
                return Ok(());
            }
            Err(error) if current.is_some() || !unkeyed(&pushed) => return Err(error),
            Err(_) => {}
        }
    }
    if !unkeyed(&pushed) {
        return Err(Error::InvalidUpdate(
            "push_message wrote to a key this state's update does not have".into(),
        ));
    }
    let mut merged: Vec<Value> = pushed.into_iter().map(|(_, value)| value).collect();
    prepend(&mut merged, current);
    *update = Some(decode(Value::Array(merged))?);
    Ok(())
}

/// Whether a node that returned no update still wrote something in Python:
/// where to go next (`branch:to:` channels, joins, `Send` packets).
fn writes_route<S: State>(graph: &Inner<S>, node: &str, command: &Command<S::Update>) -> bool {
    command.goto.0.iter().any(|goto| !matches!(goto, Goto::Node(to) if to == END))
        || graph.edges.get(node).is_some_and(|edges| {
            edges.iter().any(|edge| match edge {
                Edge::Direct(to) => to != END,
                Edge::Conditional { .. } => true,
            })
        })
        || graph.joins.iter().any(|join| join.from.contains(node))
}

/// Whether a JSON value is a message.
fn as_message(value: &Value) -> Option<langchain_core::Message> {
    let role = value.get("role")?.as_str()?;
    if !matches!(role, "system" | "human" | "ai" | "tool" | "remove") {
        return None;
    }
    langchain_core::utils::python::from_value(value.clone()).ok()
}

/// Messages among the top-level values of a node's input or output, and in
/// lists there, Python's `_state_values` scan.
fn top_level_messages(value: &Value) -> Vec<langchain_core::Message> {
    let mut found = Vec::new();
    let mut scan = |value: &Value| {
        if let Some(message) = as_message(value) {
            found.push(message);
        } else if let Value::Array(items) = value {
            found.extend(items.iter().filter_map(as_message));
        }
    };
    match value {
        Value::Object(_) if as_message(value).is_some() => scan(value),
        Value::Object(fields) => fields.values().for_each(&mut scan),
        Value::Array(_) => scan(value),
        _ => {}
    }
    found
}

/// Ids of the messages a node gets.
fn message_ids(input: &Value) -> Vec<String> {
    top_level_messages(input).iter().filter_map(|m| m.id().map(str::to_owned)).collect()
}

/// Messages a node returns, Python's `_find_and_emit_messages`; v3 streams
/// leave out tool messages (`StreamMessagesHandlerV2`).
fn returned_messages(update: &Value, v2: bool) -> Vec<langchain_core::Message> {
    top_level_messages(update)
        .into_iter()
        .filter(|message| !(v2 && matches!(message, langchain_core::Message::Tool(_))))
        .collect()
}

/// Python's `langgraph_triggers` and `langgraph_path` of a task
/// (`prepare_single_task`): a node run because it was scheduled is a PULL
/// task, triggered by its `branch:to:` channel and the joins into it,
/// sorted, with the path `(PULL, node)`; a run sent with an argument is a
/// PUSH task, triggered by `(PUSH,)`, with the path `(PUSH, index of the
/// send, False)`.
fn task_path<S: State>(
    graph: &Inner<S>,
    current: &Start<S>,
    task: &Task,
) -> (Arc<[String]>, Arc<Value>) {
    // A call of a task of the functional API, Python's `PUSH_TRIGGER`.
    if let Some((path, _)) = &current.call_path {
        return (Arc::from([PUSH.to_owned()]), Arc::clone(path));
    }
    if task.arg.is_some() && task.node != START_TASK {
        let index = current
            .tasks
            .iter()
            .filter(|other| other.arg.is_some() && other.node != START_TASK)
            .position(|other| other.id == task.id)
            .unwrap_or(0);
        let path = serde_json::json!([PUSH, index, false]);
        return (Arc::from([PUSH.to_owned()]), Arc::new(path));
    }
    let mut triggers = if task.node == START_TASK {
        vec![START_TASK.to_owned()]
    } else {
        let mut triggers = vec![format!("{BRANCH_PREFIX}{}", task.node)];
        triggers.extend(
            graph.joins.iter().filter(|join| join.to == task.node).map(|join| join.id.clone()),
        );
        triggers
    };
    triggers.sort();
    (Arc::from(triggers), Arc::new(serde_json::json!([PULL, task.node])))
}

/// Reports the start of a node as a run inside the run of its graph, with
/// Python's task metadata.
fn start_run<S: State>(
    trace: &Trace,
    task: &Task,
    current: &Start<S>,
    scope: &Scope,
    triggers: &[String],
    path: &Value,
) -> Trace {
    let metadata = [
        ("langgraph_step", (current.step + 1).into()),
        ("langgraph_node", task.node.clone().into()),
        ("langgraph_triggers", triggers.into()),
        ("langgraph_path", path.clone()),
        ("langgraph_checkpoint_ns", scope.task_checkpoint_ns(&task.node, &task.id).into()),
        ("langgraph_task_id", task.id.clone().into()),
    ];
    let run = trace.child(&task.node, metadata);
    let input = match &task.arg {
        Some(arg) => arg.clone(),
        None => json(&*current.state),
    };
    run.emit(EventType::OnChainStart, EventData::input(input));
    run
}

/// Reports how a node ended.
fn end_run<S: State>(trace: &Trace, result: &Result<Outcome<S>>, call: bool) {
    match result {
        Ok(Outcome::Finished(command) | Outcome::Recovered(command, ..)) => {
            let mut output = json(&command.update);
            if let (true, Value::Object(fields)) = (call, &mut output) {
                output = fields.remove(RETURN).unwrap_or(Value::Null);
            }
            trace.emit(EventType::OnChainEnd, EventData::output(output));
        }
        Ok(Outcome::Handoff(_)) => {
            trace.emit(EventType::OnChainEnd, EventData::output(Value::Null))
        }
        Ok(Outcome::Interrupted(..)) => {
            trace.emit(EventType::OnChainError, EventData::error(Error::Interrupted.to_string()));
        }
        Err(error) => trace.emit(EventType::OnChainError, EventData::error(error.to_string())),
    }
}

async fn attempt<S: State>(
    node: &Node<S>,
    state: Arc<S>,
    mut context: Context,
    timeout: Option<TimeoutPolicy>,
) -> Result<Outcome<S>> {
    let cell = Arc::clone(&context.cell);
    let name = context.task.node.clone();
    let nested = context.scope.nested;
    // Python's timed attempt: an idle limit has a progress clock.
    let clock = timeout
        .filter(|policy| policy.idle_timeout.is_some())
        .map(|policy| IdleClock::new(Some(policy.refresh_on)));
    context.clock.clone_from(&clock);
    // Built inside the guarded future so that a panic in the closure is caught too.
    let run = AssertUnwindSafe(async { (node.run)(state, context).await }).catch_unwind();
    let result = match guard(&name, timeout.as_ref(), clock.as_deref(), run).await? {
        Ok(result) => result,
        Err(_) => Err(Error::Tool(format!("node `{name}` panicked"))),
    };

    // Checked first, so a node that swallows the interrupt cannot carry on.
    // The answers it took stay in the cell for the caller.
    let cell = {
        let mut cell = cell.lock().unwrap_or_else(PoisonError::into_inner);
        TaskCell {
            pending: std::mem::take(&mut cell.pending),
            from_child: cell.from_child.take(),
            to_parent: cell.to_parent.take(),
            paused: std::mem::take(&mut cell.paused),
            ..TaskCell::default()
        }
    };
    if !cell.pending.is_empty() || cell.paused {
        return Ok(Outcome::Interrupted(cell.pending));
    }
    // A subgraph handed over: this node returns what it asked for.
    if let Some(handoff) = cell.from_child {
        let update = match handoff.update {
            Value::Null => None,
            update => Some(S::Update::deserialize(update).map_err(|e| {
                Error::InvalidInput(format!("the update of a subgraph does not fit `{name}`: {e}"))
            })?),
        };
        return Ok(Outcome::Finished(Command { update, goto: handoff.goto, ..Command::none() }));
    }
    match cell.to_parent {
        Some(handoff) => Ok(Outcome::Handoff(handoff)),
        None => match result? {
            // Python's `Command(graph=Command.PARENT)` returned by a node.
            command if command.graph.as_deref() == Some(Command::<S::Update>::PARENT) => {
                if !nested {
                    return Err(Error::InvalidUpdate("There is no parent graph".into()));
                }
                let update = match &command.update {
                    Some(update) => to_json(update)?,
                    None => Value::Null,
                };
                Ok(Outcome::Handoff(Handoff { goto: command.goto, update }))
            }
            command if command.graph.is_some() => Err(Error::InvalidUpdate(format!(
                "Unknown graph {}",
                command.graph.unwrap_or_default()
            ))),
            command => Ok(Outcome::Finished(command)),
        },
    }
}

/// Takes the answers to this task's questions. Those of subgraphs stay open
/// here until the subgraph has saved them.
fn accept_answers(progress: &mut TaskProgress, task: &Task, scope: &Scope) {
    let mut answers = Vec::new();
    let task_ns = scope.task_checkpoint_ns(&task.node, &task.id);
    let slots = progress.answers.len() + progress.interrupts.len();
    progress.interrupts.retain(|open| match scope.answers.get(&open.id) {
        Some(answer) if own(open, task, &task_ns, slots) => {
            answers.push(answer.clone());
            false
        }
        _ => true,
    });
    progress.answers.append(&mut answers);
}

/// Whether `open` is an interrupt of the task itself rather than of a
/// subgraph: one of Python's `_interrupt_id`s of its namespace, or the
/// `<task id>:<index>` of threads stored by earlier versions of this crate.
fn own(open: &Interrupt, task: &Task, task_ns: &str, slots: usize) -> bool {
    (0..=slots).any(|answered| {
        langgraph_checkpoint::checkpoint::interrupt_id(task_ns, answered) == open.id
    }) || open.id.strip_prefix(&task.id).is_some_and(|rest| rest.starts_with(':'))
}

/// Writes what changed since `stored` as pending writes of the task, like
/// Python's `put_writes`.
async fn save<S: State>(
    scope: &Scope,
    current: &Start<S>,
    task: &Task,
    task_path: &str,
    stored: &mut TaskProgress,
    progress: &TaskProgress,
) -> Result<()> {
    // Python's `put_writes` leaves out the writes to untracked channels.
    let mut writes = progress_writes(stored, progress);
    writes.retain(|(channel, _)| !current.is_untracked(channel));
    *stored = progress.clone();
    match scope.writer() {
        Some((writer, key)) if !writes.is_empty() => {
            let write = Write::Writes {
                config: CheckpointConfig::from_key(key, Some(current.id.clone())),
                task_id: task.id.clone(),
                task_path: task_path.to_owned(),
                writes,
            };
            writer.write(write).await
        }
        _ => Ok(()),
    }
}

fn decode<U: DeserializeOwned>(value: &Value) -> Result<Command<U>> {
    serde::Deserialize::deserialize(value)
        .map_err(|e| Error::Parse(format!("saved result does not fit this graph: {e}")))
}

/// Whether some of `edges` are conditional.
fn has_branches<S>(edges: &[Edge<S>]) -> bool {
    edges.iter().any(|edge| matches!(edge, Edge::Conditional { .. }))
}

/// What a node reads: for a run sent with an argument, the argument, read
/// as the state (as Python passes `Send.arg` to the node as its input); a
/// node with its own input type reads the argument itself, and error
/// handlers get the state. Otherwise the state, with managed values. An
/// argument that does not fit is the failure of the task.
fn task_input<S: State>(
    current: &Start<S>,
    node: &Node<S>,
    task: &Task,
    remaining: usize,
) -> std::result::Result<Arc<S>, String> {
    match (&task.arg, node.input) {
        (Some(arg), NodeInput::State) => send_state::<S>(arg).map(Arc::new).map_err(|e| {
            format!(
                "the argument sent to node `{}` is not its state: {e}; a node that takes \
                 another input is added with `add_node_with_input`",
                task.node
            )
        }),
        _ => current.task_state(remaining).map_err(|e| e.to_string()),
    }
}

/// The state a send gives its node: its argument, with the keys it leaves
/// out at their defaults, since a Rust state has every key.
fn send_state<S: State>(arg: &Value) -> std::result::Result<S, serde_json::Error> {
    match (arg, serde_json::to_value(S::default())) {
        (Value::Object(given), Ok(Value::Object(mut state))) => {
            state.extend(given.clone());
            S::deserialize(Value::Object(state))
        }
        _ => S::deserialize(arg),
    }
}

/// Runs the conditional edges of `node` after its task, Python's branch
/// writers: each route reads the state with only the node's `update`
/// applied (Python's fresh `local_read`), in the context of the task, and
/// its values go through its path map.
///
/// The fresh state is made before the future, which does not hold `update`.
pub(super) fn follow_branches<'a, S: State>(
    graph: &'a Inner<S>,
    current: &Start<S>,
    context: &'a Context,
    node: &'a str,
    update: Option<&S::Update>,
) -> impl Future<Output = Result<Route>> + std::marker::Send + 'a {
    let edges = graph.edges.get(node).filter(|edges| has_branches(edges));
    let fresh = edges.map(|_| current.fresh(update, context.remaining_steps));
    async move {
        match (edges, fresh) {
            (Some(edges), Some(fresh)) => {
                route_branches(edges, Arc::new(fresh?), context, node).await
            }
            _ => Ok(Route::default()),
        }
    }
}

async fn route_branches<S: State>(
    edges: &[Edge<S>],
    fresh: Arc<S>,
    context: &Context,
    node: &str,
) -> Result<Route> {
    let mut gotos = Vec::new();
    for edge in edges {
        let Edge::Conditional { route, path_map } = edge else { continue };
        for goto in route(Arc::clone(&fresh), context.clone()).await?.0 {
            match goto {
                Goto::Node(value) => {
                    let Some(to) = path_map.resolve(&value) else {
                        return Err(Error::InvalidInput(format!(
                            "the route after `{node}` chose undeclared target `{value}`"
                        )));
                    };
                    if to == START {
                        return Err(Error::Value(
                            "Branch did not return a valid destination".into(),
                        ));
                    }
                    if to != END {
                        gotos.push(Goto::Node(to.to_owned()));
                    }
                }
                Goto::Send { node: to, arg, timeout } => {
                    if to == END {
                        return Err(Error::InvalidUpdate(
                            "Cannot send a packet to the END node".into(),
                        ));
                    }
                    gotos.push(Goto::Send { node: to, arg, timeout });
                }
            }
        }
    }
    Ok(Route(gotos))
}

/// [`follow_branches`] outside a task, for `update_state(as_node=...)`: in
/// a context of its own.
pub(super) fn branches<'a, S: State>(
    graph: &'a Inner<S>,
    current: &Start<S>,
    scope: &Scope,
    node: &'a str,
    update: Option<&S::Update>,
) -> impl Future<Output = Result<Route>> + std::marker::Send + 'a {
    let edges = graph.edges.get(node).filter(|edges| has_branches(edges));
    let prepared = edges.map(|_| {
        let task = Task::new(node, None);
        let (triggers, path) = task_path(graph, current, &task);
        let context = Context {
            scope: Arc::new(scope.clone()),
            task: Arc::new(task),
            step: u64::try_from(current.step + 1).unwrap_or(0),
            checkpoint_id: Arc::from(current.id.as_str()),
            attempt: 1,
            first_attempt_time: None,
            triggers,
            path,
            remaining_steps: scope.step_limit.saturating_add(1),
            cell: Arc::default(),
            trace: None,
            node_error: None,
            resuming: false,
            clock: None,
            private: None,
        };
        let fresh = current.fresh(update, context.remaining_steps);
        (context, fresh)
    });
    async move {
        match (edges, prepared) {
            (Some(edges), Some((context, fresh))) => {
                route_branches(edges, Arc::new(fresh?), &context, node).await
            }
            _ => Ok(Route::default()),
        }
    }
}
