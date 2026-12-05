//! Running one node.

use std::panic::AssertUnwindSafe;
use std::sync::{Arc, Mutex, PoisonError};

use futures::FutureExt;
use langchain_core::callbacks::{EventData, EventType};
use langchain_core::{Error, Result};
use langgraph_checkpoint::{Interrupt, Task, TaskProgress};
use serde::Deserialize;
use serde::de::DeserializeOwned;
use serde_json::Value;
use tracing::Instrument;

use super::start::Start;
use crate::graph::{Inner, Node, State};
use crate::runtime::{
    Command, Context, DebugTask, DebugTaskResult, EventKind, Goto, Handoff, Scope, StreamMode,
    TaskCell, Trace, Write, json, to_json,
};

pub(super) enum Outcome<S: State> {
    Finished(Command<S::Update>),
    /// Failed for good and went to its error handler; its edges are not followed.
    Recovered(Command<S::Update>),
    /// Open questions, and the answers accepted so far.
    Interrupted(Vec<Interrupt>, Vec<Value>),
    /// Hands over to the graph around this one; this graph stops.
    Handoff(Handoff),
}

/// Runs a task, or reuses what it produced before.
pub(super) async fn run_task<S: State>(
    graph: &Inner<S>,
    current: &Start<S>,
    task: &Task,
    scope: &Arc<Scope>,
    remaining_steps: usize,
) -> Result<Outcome<S>> {
    let mut progress = current.progress.get(&task.id).cloned().unwrap_or_default();
    if let Some(result) = &progress.result {
        let command = decode(result)?;
        return Ok(match progress.error {
            Some(_) => Outcome::Recovered(command),
            None => Outcome::Finished(command),
        });
    }
    if !progress.interrupts.is_empty() && !accept_answers(&mut progress, task, scope) {
        return Ok(Outcome::Interrupted(progress.interrupts, progress.answers));
    }
    // Save answers before acting on them, so that a failure does not lose them.
    if progress != TaskProgress::default() {
        progress.error = None;
        save(scope, current, task, &progress).await?;
    }

    scope.emit(StreamMode::Tasks, &task.node, || Ok(EventKind::Started))?;
    let trace = scope.trace.as_ref().map(|trace| start_run(trace, task, current));
    scope.emit(StreamMode::Debug, &task.node, || {
        Ok(EventKind::TaskStart(DebugTask {
            task_id: task.id.clone(),
            step: current.step,
            arg: task.arg.clone(),
        }))
    })?;
    let report = |result: Option<&Command<S::Update>>, error: Option<&str>, open: &[Interrupt]| {
        scope.emit(StreamMode::Debug, &task.node, || {
            Ok(EventKind::TaskResult(DebugTaskResult {
                task_id: task.id.clone(),
                step: current.step,
                result: result.map(to_json).transpose()?,
                error: error.map(str::to_owned),
                interrupts: open.to_vec(),
            }))
        })
    };
    let node = graph.node(&task.node)?;
    let cache_key = match node.options.cache {
        Some(_) => Some(to_json(&(&task.node, &*current.state, &task.arg))?.to_string()),
        None => None,
    };
    let cached = cache_key.as_deref().and_then(|key| graph.cache().get(key));
    // Answers to interrupts are not part of the key, so such results stay private.
    let reusable = cached.is_none() && progress.answers.is_empty();
    let mut attempts = 0;
    let result = match cached {
        Some(command) => Ok(Outcome::Finished(decode(&command)?)),
        None => {
            node.options
                .retry
                .run(|| {
                    attempts += 1;
                    let context = Context {
                        scope: Arc::clone(scope),
                        task: Arc::new(task.clone()),
                        step: current.step,
                        attempt: attempts,
                        remaining_steps,
                        cell: Arc::new(Mutex::new(TaskCell {
                            answers: progress.answers.clone(),
                            ..TaskCell::default()
                        })),
                        trace: trace.clone(),
                    };
                    let span = tracing::info_span!(
                        "langgraph.node",
                        node = %task.node,
                        task_id = %task.id,
                        step = current.step,
                        attempt = attempts,
                        namespace = %scope.namespace,
                    );
                    attempt(node, Arc::clone(&current.state), context).instrument(span)
                })
                .await
        }
    };
    if let (Ok(Outcome::Finished(command)), Some(key), Some(policy), true) =
        (&result, cache_key, node.options.cache, reusable)
    {
        graph.cache().put(key, policy.ttl, to_json(command)?);
    }
    if let Some(trace) = &trace {
        end_run(trace, &result);
    }
    if let (Err(error), Some(handler)) = (&result, graph.handlers.get(&task.node))
        && !matches!(error, Error::Interrupted)
    {
        scope.emit(StreamMode::Tasks, &task.node, || Ok(EventKind::Failed(error.to_string())))?;
        let failure = serde_json::json!({ "node": task.node, "error": error.to_string() });
        progress.error = Some(error.to_string());
        let command = Command::goto(Goto::send(handler.clone(), failure)?);
        report(Some(&command), progress.error.as_deref(), &[])?;
        if scope.saver.is_some() {
            progress.result = Some(to_json(&command)?);
            progress.interrupts.clear();
            save(scope, current, task, &progress).await?;
        }
        return Ok(Outcome::Recovered(command));
    }
    if let Err(error) = &result {
        tracing::warn!(node = %task.node, task_id = %task.id, %error, "node failed");
    }
    match &result {
        Ok(Outcome::Recovered(command)) => report(Some(command), None, &[])?,
        Ok(Outcome::Handoff(_)) => report(None, None, &[])?,
        Ok(Outcome::Finished(command)) => {
            report(Some(command), None, &[])?;
            if let Some(update) = &command.update {
                scope.emit(StreamMode::Updates, &task.node, || {
                    Ok(EventKind::Update(to_json(update)?))
                })?;
            }
            scope.emit(StreamMode::Tasks, &task.node, || Ok(EventKind::Ended))?;
            // A lone result is part of the next checkpoint anyway.
            if current.tasks.len() > 1 && scope.saver.is_some() {
                progress.result = Some(to_json(command)?);
                progress.interrupts.clear();
                save(scope, current, task, &progress).await?;
            }
        }
        Ok(Outcome::Interrupted(open, answers)) => {
            progress.interrupts = open.clone();
            progress.answers = answers.clone();
            save(scope, current, task, &progress).await?;
            report(None, None, open)?;
            if let Some(sink) = &scope.sink {
                // Interrupts of subgraphs were already reported there.
                for open in open.iter().filter(|open| own(open, task)) {
                    let kind = EventKind::Interrupt(open.clone());
                    sink.send(&scope.namespace, &task.node, kind);
                }
            }
        }
        Err(error) => {
            progress.error = Some(error.to_string());
            save(scope, current, task, &progress).await?;
            report(None, progress.error.as_deref(), &[])?;
            scope
                .emit(StreamMode::Tasks, &task.node, || Ok(EventKind::Failed(error.to_string())))?;
        }
    }
    result
}

/// Reports the start of a node as a run inside the run of its graph.
fn start_run<S: State>(trace: &Trace, task: &Task, current: &Start<S>) -> Trace {
    let metadata = [
        ("langgraph_node", task.node.clone().into()),
        ("langgraph_step", (current.step + 1).into()),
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
fn end_run<S: State>(trace: &Trace, result: &Result<Outcome<S>>) {
    match result {
        Ok(Outcome::Finished(command) | Outcome::Recovered(command)) => {
            trace.emit(EventType::OnChainEnd, EventData::output(json(&command.update)));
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

async fn attempt<S: State>(node: &Node<S>, state: Arc<S>, context: Context) -> Result<Outcome<S>> {
    let cell = Arc::clone(&context.cell);
    let name = context.task.node.clone();
    // Built inside the guarded future so that a panic in the closure is caught too.
    let run = AssertUnwindSafe(async { (node.run)(state, context).await }).catch_unwind();
    let result = match node.options.timeout {
        Some(limit) => tokio::time::timeout(limit, run).await.map_err(|_| Error::Timeout(limit))?,
        None => run.await,
    }
    .unwrap_or_else(|_| Err(Error::Tool(format!("node `{name}` panicked"))));

    // Checked first, so a node that swallows the interrupt cannot carry on.
    let cell = std::mem::take(&mut *cell.lock().unwrap_or_else(PoisonError::into_inner));
    if !cell.pending.is_empty() {
        return Ok(Outcome::Interrupted(cell.pending, cell.answers));
    }
    // A subgraph handed over: this node returns what it asked for.
    if let Some(handoff) = cell.from_child {
        let update = match handoff.update {
            Value::Null => None,
            update => Some(S::Update::deserialize(update).map_err(|e| {
                Error::InvalidInput(format!("the update of a subgraph does not fit `{name}`: {e}"))
            })?),
        };
        return Ok(Outcome::Finished(Command { update, goto: handoff.goto }));
    }
    match cell.to_parent {
        Some(handoff) => Ok(Outcome::Handoff(handoff)),
        None => result.map(Outcome::Finished),
    }
}

/// Takes the answers to this task's questions. Those of subgraphs stay open
/// here until the subgraph has saved them. Returns whether anything was answered.
fn accept_answers(progress: &mut TaskProgress, task: &Task, scope: &Scope) -> bool {
    let mut any = false;
    let mut answers = Vec::new();
    progress.interrupts.retain(|open| match scope.answers.get(&open.id) {
        Some(answer) => {
            any = true;
            if own(open, task) {
                answers.push(answer.clone());
            }
            !own(open, task)
        }
        None => true,
    });
    progress.answers.append(&mut answers);
    any
}

fn own(open: &Interrupt, task: &Task) -> bool {
    open.id.strip_prefix(&task.id).is_some_and(|rest| rest.starts_with(':'))
}

async fn save<S>(
    scope: &Scope,
    current: &Start<S>,
    task: &Task,
    progress: &TaskProgress,
) -> Result<()> {
    match scope.writer() {
        Some((writer, key)) => {
            let write = Write::Progress {
                key: key.clone(),
                checkpoint_id: current.id.clone(),
                task_id: task.id.clone(),
                progress: progress.clone(),
            };
            writer.write(write).await
        }
        None => Ok(()),
    }
}

fn decode<U: DeserializeOwned>(value: &Value) -> Result<Command<U>> {
    serde::Deserialize::deserialize(value)
        .map_err(|e| Error::Parse(format!("saved result does not fit this graph: {e}")))
}
