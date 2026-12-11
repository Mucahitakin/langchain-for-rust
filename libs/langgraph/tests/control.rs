//! Steering runs, ported from `tests/test_pregel.py` and
//! `tests/test_retry.py`: `Command` as input, breakpoints given to a run,
//! `update_state` and `bulk_update_state`, time limits, error handlers and
//! drains.
#![allow(clippy::unwrap_used, clippy::panic)]

use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Duration;

use langchain_core::{Error, Result};
use langgraph::*;
use serde::{Deserialize, Serialize};
use serde_json::json;

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
struct Log(Vec<String>);

impl State for Log {
    type Update = String;

    fn apply(&mut self, update: String) -> Result<()> {
        self.0.push(update);
        Ok(())
    }
}

fn saved() -> CompileOptions {
    CompileOptions { checkpointer: Some(Arc::new(InMemorySaver::new())), ..Default::default() }
}

fn thread() -> RunConfig {
    RunConfig::thread("t").unwrap()
}

fn named(graph: StateGraph<Log>, name: &'static str) -> StateGraph<Log> {
    graph.add_node(name, move |_, _| async move { Ok(name.to_owned()) })
}

/// `a -> b`, with `c` reachable only by commands.
fn chain() -> Graph<Log> {
    named(named(named(StateGraph::new(), "a"), "b"), "c")
        .add_edge(START, "a")
        .add_edge("a", "b")
        .compile_with(saved())
        .unwrap()
}

#[tokio::test]
async fn commands_as_input_update_and_go_on() {
    let graph = chain();
    let _ = graph.invoke("in".into(), &thread()).await.unwrap();
    let command = Command::goto("c").with_update("x".to_owned());
    let out = graph.run(Input::Command(command), &thread()).await.unwrap();
    assert_eq!(out.state.0, ["in", "a", "b", "x", "c"]);
}

#[tokio::test]
async fn commands_as_input_fail_as_in_python() {
    let graph = chain();
    let message = |error: Error| error.to_string();
    // Nothing saved yet.
    let error = graph.run(Input::Continue, &thread()).await.unwrap_err();
    assert_eq!(message(error), "Received no input for __start__");
    let error = graph.run(Input::Command(Command::none()), &thread()).await.unwrap_err();
    assert_eq!(message(error), "Received empty Command input");
    let to_parent = Command::goto("a").to_parent();
    let error = graph.run(Input::Command(to_parent), &thread()).await.unwrap_err();
    assert!(matches!(&error, Error::InvalidUpdate(m) if m == "There is no parent graph"));
    let unsaved = named(StateGraph::<Log>::new(), "a").add_edge(START, "a").compile().unwrap();
    let resume = Input::Command(Command::resume(json!(1)));
    let error = unsaved.run(resume, &RunConfig::default()).await.unwrap_err();
    assert_eq!(message(error), "Cannot use Command(resume=...) without checkpointer");
}

#[tokio::test]
async fn runs_pause_where_they_are_told() {
    let graph = chain();
    let config = thread().with_interrupt_before(["*"]);
    let first = graph.invoke("in".into(), &config).await.unwrap();
    assert_eq!(first.status, Status::Paused);
    assert_eq!(graph.get_state(&thread()).await.unwrap().unwrap().next, ["a"]);
    // A run without pauses goes on to the end.
    let done = graph.run(Input::Continue, &thread()).await.unwrap();
    assert_eq!(done.state.0, ["in", "a", "b"]);

    // `interrupt_after` pauses even when nothing follows.
    let config = RunConfig::thread("u").unwrap().with_interrupt_after(["b"]);
    let paused = graph.invoke("in".into(), &config).await.unwrap();
    assert_eq!((paused.status, paused.state.0.len()), (Status::Paused, 3));
}

#[tokio::test]
async fn update_state_infers_the_node_as_python() {
    let graph = chain();
    // On a new thread the update is input: what follows `START` runs next.
    graph.update_state(&thread(), "x".into(), None).await.unwrap();
    assert_eq!(graph.get_state(&thread()).await.unwrap().unwrap().next, ["a"]);
    let out = graph.run(Input::Continue, &thread()).await.unwrap();
    assert_eq!(out.state.0, ["x", "a", "b"]);
    // After a run, as output of the node that wrote last.
    graph.update_state(&thread(), "y".into(), None).await.unwrap();
    let state = graph.get_state(&thread()).await.unwrap().unwrap();
    assert_eq!(state.metadata.unwrap().source, Some(checkpoint::Source::Update));
    assert!(state.next.is_empty());
    let error = graph.update_state(&thread(), "z".into(), Some("nope")).await.unwrap_err();
    assert!(matches!(&error, Error::InvalidUpdate(m) if m == "Node nope does not exist"));
}

#[tokio::test]
async fn bulk_updates_clear_and_check_as_python() {
    let graph = chain();
    let config = thread().with_interrupt_before(["b"]);
    let _ = graph.invoke("in".into(), &config).await.unwrap();
    assert_eq!(graph.get_state(&thread()).await.unwrap().unwrap().next, ["b"]);
    // `(None, END)` drops the tasks of the step.
    graph.bulk_update_state(&thread(), vec![vec![StateUpdate::clear()]]).await.unwrap();
    assert!(graph.get_state(&thread()).await.unwrap().unwrap().next.is_empty());

    let error = graph.bulk_update_state(&thread(), vec![]).await.unwrap_err();
    assert_eq!(error.to_string(), "No supersteps provided");
    let error = graph.bulk_update_state(&thread(), vec![vec![]]).await.unwrap_err();
    assert_eq!(error.to_string(), "No updates provided");
    let two = vec![StateUpdate::new("p".to_owned()), StateUpdate::as_node("q".to_owned(), "a")];
    let error = graph.bulk_update_state(&thread(), vec![two]).await.unwrap_err();
    assert_eq!(error.to_string(), "as_node is required when applying multiple updates");
    let both =
        vec![StateUpdate::as_node("p".to_owned(), "a"), StateUpdate::as_node("q".to_owned(), "b")];
    graph.bulk_update_state(&thread(), vec![both]).await.unwrap();
    let state = graph.get_state(&thread()).await.unwrap().unwrap();
    assert_eq!(state.state.0[state.state.0.len() - 2..], ["p", "q"]);
    // `a` is followed by `b`.
    assert_eq!(state.next, ["b"]);
}

#[tokio::test(start_paused = true)]
async fn time_limits_fail_with_pythons_message() {
    let graph = StateGraph::<Log>::new()
        .add_node_with("slow", NodeOptions::new().timeout(Duration::from_secs(1)), |_, _| async {
            tokio::time::sleep(Duration::from_secs(5)).await;
            Ok("late".to_owned())
        })
        .add_edge(START, "slow")
        .compile()
        .unwrap();
    let error = graph.invoke("in".into(), &RunConfig::default()).await.unwrap_err();
    let Error::NodeTimeout { kind, .. } = &error else { panic!("{error:?}") };
    assert_eq!(*kind, langchain_core::TimeoutKind::Run);
    assert!(
        error.to_string().starts_with("Node 'slow' exceeded its run timeout of 1.000s (elapsed: "),
        "{error}"
    );

    let zero = StateGraph::<Log>::new()
        .add_node_with("n", NodeOptions::new().timeout(Duration::ZERO), |_, _| async {
            Ok(String::new())
        })
        .add_edge(START, "n");
    let Err(Error::Value(message)) = zero.compile() else { panic!() };
    assert_eq!(message, "run_timeout must be greater than 0");
}

#[tokio::test(start_paused = true)]
async fn heartbeats_keep_idle_limits_from_firing() {
    let policy =
        |refresh_on| TimeoutPolicy::idle(Duration::from_secs(1)).with_refresh_on(refresh_on);
    for (refresh_on, beat, expected_ok) in [
        (RefreshOn::Heartbeat, true, true),
        (RefreshOn::Heartbeat, false, false),
        (RefreshOn::Auto, false, true),
    ] {
        let graph = StateGraph::<Log>::new()
            .add_node_with(
                "worker",
                NodeOptions::new().timeout(policy(refresh_on)),
                move |_, ctx: Context| async move {
                    for _ in 0..5 {
                        tokio::time::sleep(Duration::from_millis(600)).await;
                        if beat {
                            ctx.heartbeat();
                        } else {
                            // Progress that only `auto` counts.
                            ctx.emit("tick")?;
                        }
                    }
                    Ok("done".to_owned())
                },
            )
            .add_edge(START, "worker")
            .compile()
            .unwrap();
        let result = graph.invoke("in".into(), &RunConfig::default()).await;
        assert_eq!(result.is_ok(), expected_ok, "{refresh_on:?} {beat}: {result:?}");
        if let Err(error) = result {
            let message = error.to_string();
            assert!(
                message.starts_with(
                    "Node 'worker' exceeded its idle timeout of 1.000s without making progress (elapsed: "
                ),
                "{message}"
            );
        }
    }
}

#[tokio::test(start_paused = true)]
async fn sends_carry_their_own_time_limit() {
    let graph = StateGraph::<Log>::new()
        .add_node("fan", |_, _| async {
            let send = Goto::send_with_timeout("work", ["x"], Duration::from_millis(10))?;
            Ok(Command::<String>::goto(send))
        })
        .add_node("work", |_, _| async {
            tokio::time::sleep(Duration::from_secs(1)).await;
            Ok("worked".to_owned())
        })
        .add_edge(START, "fan")
        .compile()
        .unwrap();
    let error = graph.invoke("in".into(), &RunConfig::default()).await.unwrap_err();
    assert!(
        error.to_string().starts_with("Node 'work' exceeded its run timeout of 0.010s"),
        "{error}"
    );
}

#[tokio::test]
async fn error_handlers_run_in_the_same_step_with_the_error() {
    let runs = Arc::new(AtomicUsize::new(0));
    let counter = Arc::clone(&runs);
    let graph = StateGraph::<Log>::new()
        .add_node("bad", |_, _| async { Err::<String, _>(Error::Tool("boom".into())) })
        .add_node("next", |_, _| async { Ok("next".to_owned()) })
        .add_edge(START, "bad")
        .add_edge("bad", "next")
        .on_error("bad", move |_, ctx: Context, failure: NodeError| {
            counter.fetch_add(1, Ordering::SeqCst);
            let step = ctx.step();
            async move { Ok(format!("{} at {step}: {}", failure.node, failure.error)) }
        })
        .compile_with(saved())
        .unwrap();
    let out = graph.invoke("in".into(), &thread()).await.unwrap();
    // The failed node's edges are not followed; the handler ran in step 1.
    assert_eq!(out.state.0, ["in", "bad at 1: tool error: boom"]);
    assert_eq!(runs.load(Ordering::SeqCst), 1);
    let history = graph.history(&thread(), 10).await.unwrap();
    // Input, the step of `bad` and its handler, the end.
    assert_eq!(history.len(), 3);
}

#[tokio::test]
async fn default_error_handlers_are_nodes_of_their_own() {
    let defaults =
        NodeDefaults::default().error_handler(|_: Arc<Log>, _, failure: NodeError| async move {
            Ok(format!("handled {}", failure.node))
        });
    let graph = StateGraph::<Log>::new()
        .set_node_defaults(defaults.clone())
        .add_node("bad", |_, _| async { Err::<String, _>(Error::Tool("boom".into())) })
        .add_edge(START, "bad")
        .compile()
        .unwrap();
    let out = graph.invoke("in".into(), &RunConfig::default()).await.unwrap();
    assert_eq!(out.state.0, ["in", "handled bad"]);

    let taken = named(StateGraph::<Log>::new(), "__default_error_handler__")
        .set_node_defaults(defaults)
        .add_edge(START, "__default_error_handler__");
    let Err(Error::Value(message)) = taken.compile() else { panic!() };
    assert_eq!(
        message,
        "Auto-generated default error handler node `__default_error_handler__` already exists."
    );
}

#[tokio::test]
async fn drains_stop_before_the_next_step_and_continue_later() {
    let control = RunControl::new();
    let inner = control.clone();
    let graph = named(StateGraph::new(), "b")
        .add_node("a", move |_, _| {
            inner.request_drain("shutdown");
            async { Ok("a".to_owned()) }
        })
        .add_edge(START, "a")
        .add_edge("a", "b")
        .compile_with(saved())
        .unwrap();
    let error =
        graph.invoke("in".into(), &thread().with_control(control.clone())).await.unwrap_err();
    assert!(matches!(&error, Error::Drained(reason) if reason == "shutdown"));
    assert_eq!(error.to_string(), "Graph drained: shutdown");
    assert!(control.drain_requested());
    assert_eq!(graph.get_state(&thread()).await.unwrap().unwrap().next, ["b"]);
    let done = graph.run(Input::Continue, &thread()).await.unwrap();
    assert_eq!(done.state.0, ["in", "a", "b"]);
}

#[tokio::test]
async fn configs_bound_to_a_graph_apply_to_its_runs() {
    let graph = chain().with_config(thread());
    let out = graph.invoke("in".into(), &RunConfig::default()).await.unwrap();
    assert_eq!(out.state.0, ["in", "a", "b"]);
    // The thread came from the bound config.
    assert!(graph.get_state(&RunConfig::default()).await.unwrap().is_some());

    let plain = named(StateGraph::<Log>::new(), "a").add_edge(START, "a").compile().unwrap();
    let inputs = vec![Input::New("x".to_owned()), Input::New("y".to_owned())];
    let results = plain.batch(inputs, &[]).await.unwrap();
    let states: Vec<Vec<String>> = results.into_iter().map(|r| r.unwrap().state.0).collect();
    assert_eq!(states, [vec!["x", "a"], vec!["y", "a"]]);
    let three = vec![RunConfig::default(), RunConfig::default(), RunConfig::default()];
    let error = plain.batch(vec![Input::New("x".to_owned())], &three).await.unwrap_err();
    assert_eq!(
        error.to_string(),
        "config must be a list of the same length as inputs, but got 3 configs for 1 inputs"
    );
}
