//! The loop over steps.

use std::sync::{Arc, PoisonError};

use futures::stream::{self, StreamExt};
use langchain_core::{Error, Result};
use langgraph_checkpoint::checkpoint::progress::START as START_TASK;
use langgraph_checkpoint::{Source, Task};

use super::plan::Planner;
use super::start::Start;
use super::task::{Outcome, run_task};
use crate::graph::{Inner, START, State};
use crate::runtime::{EventKind, RunOutput, Scope, Status, StreamMode, json, to_json};
use langchain_core::callbacks::{EventData, EventType};

/// Runs until nothing is scheduled or somebody has to step in.
pub(crate) async fn run<S: State>(
    graph: &Inner<S>,
    mut current: Start<S>,
    scope: Arc<Scope>,
) -> Result<RunOutput<S>> {
    // Python's `interrupt_before or self.interrupt_before_nodes`: pauses
    // given to the run replace the compiled ones, for the graph it starts.
    let runtime = scope.pauses.as_deref().filter(|_| !scope.nested);
    let pick = |given: Option<&Vec<String>>, compiled: &[String]| -> Vec<String> {
        match given {
            Some(given) if !given.is_empty() => given.clone(),
            _ => compiled.to_vec(),
        }
    };
    let before =
        pick(runtime.and_then(|(before, _)| before.as_ref()), &graph.options.interrupt_before);
    let after = pick(runtime.and_then(|(_, after)| after.as_ref()), &graph.options.interrupt_after);
    // `"*"` pauses at every node, the hidden input task excepted.
    let pauses_at = |names: &[String], node: &str| {
        node != START_TASK && (names == ["*"] || names.iter().any(|name| name == node))
    };
    let pauses = |names: &[String], current: &Start<S>| {
        current.tasks.iter().any(|task| pauses_at(names, &task.node))
    };
    let continued = current.continued;
    current.apply_null_writes(graph)?;
    // Python's loop stops at `step > stop`, `stop` being the first step plus
    // `recursion_limit + 1`. New input takes a step of its own first, so a run
    // from new input executes at most `limit + 1` steps, one that continues
    // a saved checkpoint `limit + 2`, and the step after the last one it may
    // execute fails whether or not anything is left to run.
    let budget = scope.step_limit.saturating_add(if current.continued { 2 } else { 1 });
    let mut steps = 0;
    // Python streams the state a run continues from (`is_resuming`).
    if continued && graph.input_values {
        scope.emit(StreamMode::Values, "", || Ok(EventKind::State(to_json(&*current.state)?)))?;
    }
    // Python streams the checkpoint a run starts from at its first step.
    current.emit_checkpoint(graph, &scope)?;
    while !current.tasks.is_empty() {
        if !current.continued && pauses(&before, &current) {
            return paused(current, &scope);
        }
        // Python's `RunControl`: a drain stops the run before the step.
        if let Some(reason) = scope.control.as_ref().and_then(|control| control.drain_reason()) {
            scope.flush().await?;
            return Err(Error::Drained(reason));
        }
        current.resuming = current.continued;
        current.continued = false;
        // Writes in the background may have failed meanwhile.
        scope.check_writes()?;
        // Python's `RemainingSteps`: `stop - step`.
        let remaining = (budget - 1).saturating_sub(steps);
        steps += 1;

        // Deferred nodes wait while anything else is scheduled.
        let deferred = |task: &Task| graph.node(&task.node).is_ok_and(|node| node.options.defer);
        let held: Vec<Task> = if current.tasks.iter().all(deferred) {
            Vec::new()
        } else {
            current.tasks.iter().filter(|task| deferred(task)).cloned().collect()
        };
        let running: Vec<Task> =
            current.tasks.iter().filter(|task| !held.contains(task)).cloned().collect();
        // What the checkpoint saved for calls of tasks of the functional API:
        // the writes of tasks it did not schedule.
        *scope.calls.lock().unwrap_or_else(PoisonError::into_inner) = current
            .progress
            .iter()
            .filter(|(id, _)| !current.tasks.iter().any(|task| &task.id == *id))
            .map(|(id, progress)| (id.clone(), progress.clone()))
            .collect();

        // Tasks already started are allowed to finish when another one fails,
        // so that their work is kept.
        let runs = running.iter().map(|task| run_task(graph, &current, task, &scope, remaining));
        let outcomes: Vec<Result<Outcome<S>>> =
            stream::iter(runs.collect::<Vec<_>>()).buffered(scope.max_concurrency).collect().await;
        current.resuming = false;
        // The answer that named no interrupt is for the first step only.
        if !scope.nested {
            scope.null_answer.lock().unwrap_or_else(PoisonError::into_inner).take();
        }
        let mut commands = Vec::with_capacity(outcomes.len());
        let mut open = Vec::new();
        let mut interrupted = false;
        let mut handoff = None;
        for (task, outcome) in running.iter().zip(outcomes) {
            match outcome? {
                Outcome::Handoff(asked) => {
                    handoff.get_or_insert(asked);
                }
                Outcome::Finished(command) => {
                    current.keep_exit_writes(task, None, &command)?;
                    commands.push((command, task.node.clone()));
                }
                Outcome::Recovered(command, handler, ran) => {
                    // Python's `after_tick` keeps the handler's writes too.
                    let (handler_task, path) = *ran;
                    current.keep_exit_writes(&handler_task, Some(path), &command)?;
                    commands.push((command, handler));
                }
                Outcome::Interrupted(interrupts) => {
                    interrupted = true;
                    open.extend(interrupts);
                }
            }
        }
        if interrupted {
            // Python applies what the finished tasks wrote to the output of
            // the graph the run started (`_suppress_interrupt`).
            if !scope.nested {
                let updates: Vec<S::Update> =
                    commands.into_iter().filter_map(|(command, _)| command.update).collect();
                if !updates.is_empty() {
                    current.apply(updates)?;
                    scope.emit(StreamMode::Values, "", || {
                        Ok(EventKind::State(to_json(&*current.state)?))
                    })?;
                }
            }
            let status = if open.is_empty() { Status::Paused } else { Status::Interrupted(open) };
            return Ok(output(current, status));
        }
        // Not saved as a step: if the parent node runs again, so does this one.
        if let Some(handoff) = handoff {
            *scope.handoff.lock().unwrap_or_else(PoisonError::into_inner) = Some(handoff);
            return Ok(output(current, Status::Done));
        }

        let mut ran: Vec<String> = running.iter().map(|task| task.node.clone()).collect();
        let pause = running.iter().any(|task| pauses_at(&after, &task.node));
        let mut updates = Vec::with_capacity(commands.len());
        let mut routes = Vec::with_capacity(commands.len());
        for (command, node) in commands {
            updates.extend(command.update);
            routes.push((command.goto, node));
        }
        current.apply(updates)?;
        let mut planner = Planner::new(graph);
        for (route, node) in routes {
            planner.follow(route)?;
            // A failed node's edges are not followed; its handler's are.
            planner.leave(&node, &mut current.joins)?;
            if !ran.contains(&node) {
                ran.push(node);
            }
        }
        planner.keep(held);
        current.tasks = planner.finish();
        // Python tells the channels that the run is about to finish when no
        // node is triggered: only deferred nodes and sends are left.
        if current.tasks.iter().all(|task| task.arg.is_some() || deferred(task)) {
            current.finish()?;
        }
        // Python's `apply_writes`: a pulled task records its triggers; a
        // `Send` task's only trigger is `__pregel_push`, which has no
        // version, so it records nothing.
        let pushed: Vec<String> = ran
            .iter()
            .filter(|node| {
                **node != START
                    && running.iter().any(|task| task.node == **node)
                    && running.iter().all(|task| task.node != **node || task.arg.is_some())
            })
            .cloned()
            .collect();
        current.seen(ran.iter().filter(|node| !pushed.contains(node)).map(String::as_str));
        current.seen_untriggered(pushed.iter().map(String::as_str));
        current.step += 1;
        current.advance(&scope, Source::Loop).await?;
        let input_only = ran.iter().all(|node| node == START);
        if graph.input_values || !input_only {
            scope
                .emit(StreamMode::Values, "", || Ok(EventKind::State(to_json(&*current.state)?)))?;
            if let Some(trace) = scope.trace.as_ref().filter(|trace| !trace.quiet) {
                trace.emit(EventType::OnChainStream, EventData::chunk(json(&*current.state)));
            }
        }
        // Python streams a checkpoint after the values of its step.
        current.emit_checkpoint(graph, &scope)?;
        if pause {
            return paused(current, &scope);
        }
        if steps == budget {
            return Err(recursion_error(scope.step_limit));
        }
    }
    Ok(output(current, Status::Done))
}

/// Python's `GraphRecursionError`, with its message.
pub(super) fn recursion_error(limit: usize) -> Error {
    Error::LimitExceeded(format!(
        "Recursion limit of {limit} reached without hitting a stop condition. You can \
         increase the limit by setting the `recursion_limit` config key.\nFor \
         troubleshooting, visit: https://docs.langchain.com/oss/python/langgraph/errors/\
         GRAPH_RECURSION_LIMIT"
    ))
}

/// Stops at a configured breakpoint; like Python, the graph the run started
/// reports it as an update `{"__interrupt__": ()}`.
fn paused<S: State>(current: Start<S>, scope: &Scope) -> Result<RunOutput<S>> {
    if !scope.nested {
        scope.emit(StreamMode::Updates, "", || Ok(EventKind::Interrupt(Vec::new())))?;
    }
    Ok(output(current, Status::Paused))
}

fn output<S: State>(current: Start<S>, status: Status) -> RunOutput<S> {
    RunOutput { state: Arc::unwrap_or_clone(current.state), status }
}
