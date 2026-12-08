//! The loop over steps.

use std::sync::{Arc, PoisonError};

use futures::stream::{self, StreamExt};
use langchain_core::{Error, Result};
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
    let pauses = |names: &[String], current: &Start<S>| {
        !scope.nested && current.tasks.iter().any(|task| names.contains(&task.node))
    };
    // Python's loop stops at `step > stop`, `stop` being the first step plus
    // `recursion_limit + 1`. New input takes a step of its own first, so a run
    // from new input executes at most `limit + 1` steps, one that continues
    // a saved checkpoint `limit + 2`, and the step after the last one it may
    // execute fails whether or not anything is left to run.
    let budget = scope.step_limit.saturating_add(if current.continued { 2 } else { 1 });
    let mut steps = 0;
    while !current.tasks.is_empty() {
        if !current.continued && pauses(&graph.options.interrupt_before, &current) {
            return Ok(output(current, Status::Paused));
        }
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
        let running: Vec<&Task> =
            current.tasks.iter().filter(|task| !held.contains(task)).collect();

        // Tasks already started are allowed to finish when another one fails,
        // so that their work is kept.
        let runs = running.iter().map(|task| run_task(graph, &current, task, &scope, remaining));
        let outcomes: Vec<Result<Outcome<S>>> =
            stream::iter(runs.collect::<Vec<_>>()).buffered(scope.max_concurrency).collect().await;
        let mut commands = Vec::with_capacity(outcomes.len());
        let mut open = Vec::new();
        let mut handoff = None;
        for outcome in outcomes {
            match outcome? {
                Outcome::Handoff(asked) => {
                    handoff.get_or_insert(asked);
                }
                Outcome::Finished(command) => commands.push((command, true)),
                Outcome::Recovered(command) => commands.push((command, false)),
                Outcome::Interrupted(interrupts, _) => open.extend(interrupts),
            }
        }
        if !open.is_empty() {
            return Ok(output(current, Status::Interrupted(open)));
        }
        // Not saved as a step: if the parent node runs again, so does this one.
        if let Some(handoff) = handoff {
            *scope.handoff.lock().unwrap_or_else(PoisonError::into_inner) = Some(handoff);
            return Ok(output(current, Status::Done));
        }

        let ran: Vec<String> = running.iter().map(|task| task.node.clone()).collect();
        let pause = !scope.nested
            && running.iter().any(|task| graph.options.interrupt_after.contains(&task.node));
        // No copy is made unless a node kept the state.
        let state = Arc::make_mut(&mut current.state);
        let mut routes = Vec::with_capacity(commands.len());
        for (command, follow_edges) in commands {
            if let Some(update) = command.update {
                state.apply(update)?;
            }
            routes.push((command.goto, follow_edges));
        }
        let mut planner = Planner::new(graph, state);
        for (task, (route, follow_edges)) in running.iter().zip(routes) {
            planner.follow(route)?;
            if follow_edges {
                planner.leave(&task.node, &mut current.joins)?;
            }
        }
        planner.keep(held);
        current.tasks = planner.finish();
        current.seen(ran.iter().map(String::as_str));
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
        if pause && !current.tasks.is_empty() {
            return Ok(output(current, Status::Paused));
        }
        if steps == budget {
            return Err(recursion_error(scope.step_limit));
        }
    }
    Ok(output(current, Status::Done))
}

/// Python's `GraphRecursionError`, with its message.
fn recursion_error(limit: usize) -> Error {
    Error::LimitExceeded(format!(
        "Recursion limit of {limit} reached without hitting a stop condition. You can \
         increase the limit by setting the `recursion_limit` config key.\nFor \
         troubleshooting, visit: https://docs.langchain.com/oss/python/langgraph/errors/\
         GRAPH_RECURSION_LIMIT"
    ))
}

fn output<S: State>(current: Start<S>, status: Status) -> RunOutput<S> {
    RunOutput { state: Arc::unwrap_or_clone(current.state), status }
}
