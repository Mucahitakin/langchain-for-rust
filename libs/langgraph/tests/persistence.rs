//! Threads, interrupts, and recovery.

#![allow(clippy::unwrap_used, clippy::panic)]

use std::collections::BTreeMap;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

use langchain_core::{Error, Result};
use langgraph::checkpoint::Source;
use langgraph::*;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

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

fn open(output: &RunOutput<Log>) -> Vec<Interrupt> {
    match &output.status {
        Status::Interrupted(open) => open.clone(),
        other => panic!("expected an interrupt, got {other:?}"),
    }
}

fn by_id(answers: &[(&Interrupt, Value)]) -> Input<String> {
    let answers: BTreeMap<_, _> =
        answers.iter().map(|(open, value)| (open.id.clone(), value.clone())).collect();
    Input::Resume(Answers::ById(answers))
}

#[tokio::test]
async fn threads_remember_and_stay_apart() {
    let graph = StateGraph::<Log>::new()
        .add_node("a", |s: Arc<Log>, _| async move { Ok(s.0.len().to_string()) })
        .add_edge(START, "a")
        .compile_with(saved())
        .unwrap();
    for input in ["x", "y"] {
        let _ = graph.invoke(input.into(), &thread()).await.unwrap();
    }
    let state = graph.get_state(&thread()).await.unwrap().unwrap();
    assert_eq!(state.state.0, ["x", "1", "y", "3"]);
    assert!(state.next.is_empty());
    assert!(graph.get_state(&RunConfig::thread("u").unwrap()).await.unwrap().is_none());
    // Running without a thread would silently forget everything.
    assert!(graph.invoke("x".into(), &RunConfig::default()).await.is_err());
}

#[tokio::test]
async fn questions_are_answered_in_order() {
    let graph = StateGraph::<Log>::new()
        .add_node("ask", |_, ctx: Context| async move {
            let name: String = ctx.interrupt("name?")?;
            let age: u32 = ctx.interrupt(json!({"age of": name}))?;
            Ok(format!("{name} {age}"))
        })
        .add_edge(START, "ask")
        .compile_with(saved())
        .unwrap();
    let first = graph.invoke("in".into(), &thread()).await.unwrap();
    assert_eq!(open(&first)[0].value, json!("name?"));
    // Continuing without an answer asks again instead of skipping the question.
    let again = graph.run(Input::Continue, &thread()).await.unwrap();
    assert_eq!(open(&again), open(&first));
    assert!(graph.run(by_id(&[]), &thread()).await.is_err());
    let answer = |value| Input::Resume(Answers::One(value));
    let second = graph.run(answer(json!("Ada")), &thread()).await.unwrap();
    assert_eq!(open(&second)[0].value, json!({"age of": "Ada"}));
    // An old identifier no longer counts.
    assert!(graph.run(by_id(&[(&open(&first)[0], json!("Eve"))]), &thread()).await.is_err());
    // A wrong answer is refused without getting the thread stuck.
    let refused = graph.run(answer(json!("old")), &thread()).await.unwrap();
    assert!(open(&refused)[0].problem.is_some());
    let done = graph.run(answer(json!(36)), &thread()).await.unwrap();
    assert_eq!((done.status, done.state.0), (Status::Done, vec!["in".into(), "Ada 36".into()]));
    assert!(graph.run(answer(json!(1)), &thread()).await.is_err());
}

#[tokio::test]
async fn swallowing_an_interrupt_does_not_bypass_it() {
    let graph = StateGraph::<Log>::new()
        .add_node("ask", |_, ctx: Context| async move {
            let approved = ctx.interrupt("ok?").unwrap_or(true);
            Ok(format!("approved: {approved}"))
        })
        .add_edge(START, "ask")
        .compile_with(saved())
        .unwrap();
    assert_eq!(open(&graph.invoke("in".into(), &thread()).await.unwrap()).len(), 1);
}

/// A child that asks a question, called twice in parallel by a parent that also
/// counts how often the child's side effect ran.
fn nested(effects: &Arc<AtomicUsize>) -> Graph<Log> {
    let effects = Arc::clone(effects);
    let child = StateGraph::<Log>::new()
        .add_node("effect", move |_, _| {
            effects.fetch_add(1, Ordering::SeqCst);
            async { Ok("effect".to_owned()) }
        })
        .add_node(
            "ask",
            |s: Arc<Log>, ctx: Context| async move { ctx.interrupt::<String>(&s.0[0]) },
        )
        .add_edge(START, "effect")
        .add_edge("effect", "ask")
        .compile()
        .unwrap();
    StateGraph::<Log>::new()
        .add_node("parent", move |_, ctx: Context| {
            let child = child.clone();
            async move {
                let (a, b) = futures::join!(
                    ctx.invoke(&child, "x|y", "a?".into()),
                    ctx.invoke(&child, "x%7Cy", "b?".into()),
                );
                Ok(format!("{:?} {:?}", a?.0, b?.0))
            }
        })
        .add_edge(START, "parent")
        .compile_with(saved())
        .unwrap()
}

#[tokio::test]
async fn nested_graphs_pause_and_continue_without_repeating_work() {
    let effects = Arc::new(AtomicUsize::new(0));
    let graph = nested(&effects);
    let first = open(&graph.invoke("in".into(), &thread()).await.unwrap());
    assert_eq!(first.iter().map(|q| &q.value).collect::<Vec<_>>(), [&json!("a?"), &json!("b?")]);
    let one = Input::Resume(Answers::One(json!("A")));
    assert!(graph.run(one, &thread()).await.is_err());
    let second = graph.run(by_id(&[(&first[1], json!("B"))]), &thread()).await.unwrap();
    assert_eq!(open(&second), first[..1]);
    let done = graph.run(by_id(&[(&first[0], json!("A"))]), &thread()).await.unwrap();
    assert_eq!(done.state.0[1], r#"["a?", "effect", "A"] ["b?", "effect", "B"]"#);
    assert_eq!(effects.load(Ordering::SeqCst), 2);
}

#[tokio::test]
async fn finished_siblings_are_not_repeated_after_a_failure() {
    let (runs, broken) = (Arc::new(AtomicUsize::new(0)), Arc::new(AtomicBool::new(true)));
    let (counter, fault) = (Arc::clone(&runs), Arc::clone(&broken));
    let graph = StateGraph::<Log>::new()
        .add_node("good", move |_, _| {
            counter.fetch_add(1, Ordering::SeqCst);
            async { Ok("good".to_owned()) }
        })
        .add_node("bad", move |_, _| {
            let fails = fault.load(Ordering::SeqCst);
            async move { if fails { Err(Error::Tool("down".into())) } else { Ok("bad".to_owned()) } }
        })
        .add_edge(START, "good")
        .add_edge(START, "bad")
        .compile_with(saved())
        .unwrap();
    assert!(graph.invoke("in".into(), &thread()).await.is_err());
    let state = graph.get_state(&thread()).await.unwrap().unwrap();
    assert_eq!(state.state.0, ["in"]);
    assert_eq!(state.errors.len(), 1);
    broken.store(false, Ordering::SeqCst);
    let done = graph.run(Input::Continue, &thread()).await.unwrap();
    // Writes apply by node name, as in Python.
    assert_eq!(done.state.0, ["in", "bad", "good"]);
    assert_eq!(runs.load(Ordering::SeqCst), 1);
}

#[tokio::test]
async fn history_can_be_replayed_and_edited() {
    let graph = StateGraph::<Log>::new()
        .add_node("a", |_, _| async { Ok("a".to_owned()) })
        .add_node("b", |s: Arc<Log>, _| async move { Ok(s.0.join("")) })
        .add_edge(START, "a")
        .add_edge("a", "b")
        .compile_with(saved())
        .unwrap();
    let _ = graph.invoke("x".into(), &thread()).await.unwrap();
    let history = graph.history(&thread(), 10).await.unwrap();
    assert_eq!(history.iter().map(|s| s.step).collect::<Vec<_>>(), [2, 1, 0, -1]);
    let before_b = &history[1];
    assert_eq!((&before_b.next[..], before_b.source), (&["b".to_owned()][..], Source::Loop));

    let at = thread().at_checkpoint(&before_b.checkpoint_id);
    let replayed = graph.run(Input::Continue, &at).await.unwrap();
    assert_eq!(replayed.state.0, ["x", "a", "xa"]);

    let id = graph.update_state(&at, "!".into(), Some("a")).await.unwrap();
    let state = graph.get_state(&thread()).await.unwrap().unwrap();
    assert_eq!(
        (&state.checkpoint_id, &state.parent_id),
        (&id, &Some(before_b.checkpoint_id.clone()))
    );
    let edited = graph.run(Input::Continue, &thread()).await.unwrap();
    assert_eq!(edited.state.0, ["x", "a", "!", "xa!"]);
    assert!(graph.run(Input::Continue, &thread().at_checkpoint("?")).await.is_err());
}

#[tokio::test]
async fn configured_pauses_stop_before_and_after() {
    let build = |options: CompileOptions| {
        StateGraph::<Log>::new()
            .add_node("a", |_, _| async { Ok("a".to_owned()) })
            .add_node("b", |_, _| async { Ok("b".to_owned()) })
            .add_edge(START, "a")
            .add_edge("a", "b")
            .compile_with(options)
            .unwrap()
    };
    for options in [
        CompileOptions { interrupt_before: vec!["b".into()], ..saved() },
        CompileOptions { interrupt_after: vec!["a".into()], ..saved() },
    ] {
        let graph = build(options);
        let paused = graph.invoke("in".into(), &thread()).await.unwrap();
        assert_eq!((paused.status, paused.state.0.len()), (Status::Paused, 2));
        let done = graph.run(Input::Continue, &thread()).await.unwrap();
        assert_eq!((done.status, done.state.0.len()), (Status::Done, 3));
    }
}

#[tokio::test]
async fn one_thread_cannot_run_twice_at_once() {
    let graph = StateGraph::<Log>::new()
        .add_node("a", |_, _| async {
            tokio::task::yield_now().await;
            Ok("a".to_owned())
        })
        .add_edge(START, "a")
        .compile_with(saved())
        .unwrap();
    let config = thread();
    let (first, second) =
        tokio::join!(graph.invoke("1".into(), &config), graph.invoke("2".into(), &config));
    assert!(first.is_ok() && second.is_err());
    assert!(graph.invoke("3".into(), &config).await.is_ok());
}
