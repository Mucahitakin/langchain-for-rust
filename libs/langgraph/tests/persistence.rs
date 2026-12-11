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
    // As in Python, answers by identifier that name no open interrupt are
    // ignored: the question is asked again.
    let ignored = graph.run(by_id(&[]), &thread()).await.unwrap();
    assert_eq!(open(&ignored), open(&first));
    let answer = |value| Input::Resume(Answers::One(value));
    let second = graph.run(answer(json!("Ada")), &thread()).await.unwrap();
    assert_eq!(open(&second)[0].value, json!({"age of": "Ada"}));
    // An old identifier no longer counts. As in Python, the answer that
    // named no interrupt stays saved with the step until the step is done,
    // so the next question without an answer takes it again: "Ada" is no age.
    let stale = graph.run(by_id(&[(&open(&first)[0], json!("Eve"))]), &thread()).await;
    assert!(stale.unwrap_err().to_string().contains("unexpected answer"));
    // A wrong answer fails the run, as Python's `response_schema` raises,
    // without getting the thread stuck: the question stays open.
    let refused = graph.run(answer(json!("old")), &thread()).await.unwrap_err();
    assert!(refused.to_string().contains("unexpected answer"), "{refused}");
    let state = graph.get_state(&thread()).await.unwrap().unwrap();
    assert_eq!(state.interrupts.len(), 1);
    assert_eq!(state.interrupts[0].value, json!({"age of": "Ada"}));
    assert_eq!(state.interrupts[0].response_schema, None);
    let done = graph.run(answer(json!(36)), &thread()).await.unwrap();
    assert_eq!((done.status, done.state.0), (Status::Done, vec!["in".into(), "Ada 36".into()]));
    // With no interrupt open, Python takes the answer and carries on.
    let after = graph.run(answer(json!(1)), &thread()).await.unwrap();
    assert_eq!(after.status, Status::Done);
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
    let Err(Error::Value(message)) = graph.run(one, &thread()).await else { panic!() };
    assert_eq!(
        message,
        "When there are multiple pending interrupts, you must specify the interrupt id when \
         resuming. Docs: \
         https://docs.langchain.com/oss/python/langgraph/interrupts#handling-multiple-interrupts."
    );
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
    // Python's live state: what the finished sibling wrote shows, and only
    // the failed task is next.
    let state = graph.get_state(&thread()).await.unwrap().unwrap();
    assert_eq!(state.state.0, ["in", "good"]);
    assert_eq!(state.next, ["bad"]);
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
async fn one_thread_can_run_twice_at_once_like_python() {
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
    // Python has no lock: both runs finish, the checkpoint written last wins.
    assert!(first.is_ok() && second.is_ok());
    assert!(graph.invoke("3".into(), &config).await.is_ok());
}

#[tokio::test]
async fn a_response_schema_goes_out_with_the_question() {
    // Python's `interrupt(value, response_schema=...)`.
    let schema = json!({"type": "object", "properties": {"ok": {"type": "boolean"}}});
    let expected = schema.clone();
    let graph = StateGraph::<Log>::new()
        .add_node("ask", move |_, ctx: Context| {
            let schema = expected.clone();
            async move {
                let answer: Value = ctx.interrupt_with_schema("ok?", schema)?;
                Ok(answer.to_string())
            }
        })
        .add_edge(START, "ask")
        .compile_with(saved())
        .unwrap();
    let first = graph.invoke("in".into(), &thread()).await.unwrap();
    assert_eq!(open(&first)[0].response_schema, Some(schema.clone()));
    let saved = graph.get_state(&thread()).await.unwrap().unwrap();
    assert_eq!(saved.interrupts[0].response_schema, Some(schema));
    let done = graph.run(Input::Resume(Answers::One(json!({"ok": true}))), &thread()).await;
    assert_eq!(done.unwrap().state.0, ["in", "{\"ok\":true}"]);
}

#[tokio::test]
async fn nodes_see_their_execution_info_and_config() {
    // Python's `runtime.execution_info` and `get_config()` inside a node.
    let seen = Arc::new(std::sync::Mutex::new(None));
    let sink = Arc::clone(&seen);
    let graph = StateGraph::<Log>::new()
        .add_node("a", move |_, ctx: Context| {
            let sink = Arc::clone(&sink);
            async move {
                *sink.lock().unwrap() = Some((ctx.execution_info(), ctx.config()));
                Ok("x".to_owned())
            }
        })
        .add_edge(START, "a")
        .compile_with(saved())
        .unwrap();
    let config = thread()
        .with_run_id("run-1")
        .with_tags(["b", "a"])
        .with_metadata("user", "u")
        .with_step_limit(7);
    let _ = graph.invoke("in".into(), &config).await.unwrap();
    let (info, node) = seen.lock().unwrap().clone().unwrap();
    let saved = graph.get_state(&thread()).await.unwrap().unwrap();
    assert_eq!(info.thread_id.as_deref(), Some("t"));
    assert_eq!(info.run_id.as_deref(), Some("run-1"));
    assert_eq!(info.node_attempt, 1);
    assert!(info.node_first_attempt_time.is_some());
    assert_eq!(info.checkpoint_ns, format!("a:{}", info.task_id));
    assert_eq!(Some(info.checkpoint_id.as_str()), saved.parent_id.as_deref());
    assert_eq!(node.tags, ["b", "a"]);
    assert_eq!(node.run_name, "a");
    assert_eq!(node.recursion_limit, 7);
    assert_eq!(node.metadata["user"], "u");
    assert_eq!(node.metadata["langgraph_node"], "a");
    assert_eq!(node.metadata["langgraph_step"], 1);
    assert_eq!(node.metadata["langgraph_checkpoint_ns"], info.checkpoint_ns.as_str());
    assert_eq!(
        Value::Object(node.configurable),
        json!({"thread_id": "t", "checkpoint_ns": info.checkpoint_ns, "checkpoint_id": null})
    );
}

#[tokio::test]
async fn nodes_see_their_triggers_and_path_like_python() {
    // Python's `langgraph_triggers` and `langgraph_path` of
    // `prepare_single_task`: sorted trigger channels and `(PULL, node)` for a
    // scheduled node, `(PUSH,)` and `(PUSH, index, False)` for a sent run.
    type Seen = Arc<std::sync::Mutex<Vec<(String, Value, Value)>>>;
    let seen: Seen = Arc::default();
    let record = |seen: &Seen| {
        let seen = Arc::clone(seen);
        move |_: Arc<Log>, ctx: Context| {
            let seen = Arc::clone(&seen);
            async move {
                let metadata = ctx.config().metadata;
                assert_eq!(metadata["langgraph_triggers"], json!(ctx.triggers()));
                assert_eq!(&metadata["langgraph_path"], ctx.path());
                let entry = (
                    ctx.node().to_owned(),
                    metadata["langgraph_triggers"].clone(),
                    metadata["langgraph_path"].clone(),
                );
                seen.lock().unwrap().push(entry);
                Ok(Command::update(ctx.node().to_owned()))
            }
        }
    };
    let plan = Arc::clone(&seen);
    let graph = StateGraph::<Log>::new()
        .add_node("a", record(&seen))
        .add_node("b", record(&seen))
        .add_node("j", record(&seen))
        .add_node("plan", move |_, ctx: Context| {
            let seen = Arc::clone(&plan);
            async move {
                let path = ctx.path().clone();
                seen.lock().unwrap().push(("plan".into(), json!(ctx.triggers()), path));
                // The argument of a send is the input of the node: here its state.
                Ok(Command::goto(vec![Goto::send("w", ["1"])?, Goto::send("w", ["2"])?]))
            }
        })
        .add_node("w", record(&seen))
        .add_edge(START, "a")
        .add_edge("a", "b")
        .add_join(["a", "b"], "j")
        .add_edge("j", "plan")
        .compile()
        .unwrap();
    let _ = graph.invoke("in".into(), &RunConfig::default()).await.unwrap();
    let seen = seen.lock().unwrap().clone();
    let pull =
        |node: &str, triggers: Value| (node.to_owned(), triggers, json!(["__pregel_pull", node]));
    let push = |index: usize| {
        ("w".to_owned(), json!(["__pregel_push"]), json!(["__pregel_push", index, false]))
    };
    assert_eq!(
        seen,
        [
            pull("a", json!(["branch:to:a"])),
            pull("b", json!(["branch:to:b"])),
            pull("j", json!(["branch:to:j", "join:a+b:j"])),
            pull("plan", json!(["branch:to:plan"])),
            push(0),
            push(1),
        ]
    );
}

#[test]
fn configs_merge_like_python() {
    // Python's `merge_configs`.
    let base = thread().with_tags(["z", "a"]).with_metadata("k", 1).with_metadata("keep", 2);
    let other = RunConfig::default().with_tags(["a", "m"]).with_metadata("k", 3).with_run_id("r");
    let merged = base.merge(&other);
    // Python joins the tags as `[*base, *value]`: not sorted, repeats kept.
    assert_eq!(merged.tags(), ["z", "a", "a", "m"]);
    assert_eq!(Value::Object(merged.metadata().clone()), json!({"k": 3, "keep": 2}));
    assert_eq!((merged.thread_id(), merged.run_id()), (Some("t"), Some("r")));
    assert_eq!(merged.step_limit().unwrap(), RunConfig::default_step_limit().unwrap());
    let limited = merged.merge(&RunConfig::default().with_step_limit(5));
    assert_eq!(limited.step_limit().unwrap(), 5);
    assert_eq!(limited.merge(&RunConfig::default()).step_limit().unwrap(), 5);
    // A limit of 0 is not truthy, so Python keeps the one set before.
    assert_eq!(limited.merge(&RunConfig::default().with_step_limit(0)).step_limit().unwrap(), 5);
}

/// A node that asks a question and then fails on the first `failures` runs
/// that got past the question; with `fail_early`, those runs fail before
/// asking.
fn ask_then_fail(failures: usize, fail_early: bool) -> Graph<Log> {
    let left = Arc::new(std::sync::Mutex::new(failures));
    let asked = Arc::new(AtomicBool::new(false));
    StateGraph::<Log>::new()
        .add_node("ask", move |_, ctx: Context| {
            let (left, asked) = (Arc::clone(&left), Arc::clone(&asked));
            async move {
                let resumed = asked.swap(true, Ordering::SeqCst);
                let fail = || {
                    let mut left = left.lock().unwrap();
                    let failing = *left > 0;
                    *left = left.saturating_sub(1);
                    failing
                };
                if fail_early && resumed && fail() {
                    return Err(Error::Tool("failed before the question".into()));
                }
                let answer: String = ctx.interrupt("approve?")?;
                if !fail_early && fail() {
                    return Err(Error::Tool("failed after the answer".into()));
                }
                Ok(format!("answered:{answer}"))
            }
        })
        .add_edge(START, "ask")
        .compile_with(saved())
        .unwrap()
}

fn one(value: &str) -> Input<String> {
    Input::Resume(Answers::One(json!(value)))
}

#[tokio::test]
async fn an_answer_a_failed_node_took_is_kept_like_python() {
    // Python saves the answer `interrupt()` returned with the error of the
    // task, so the task gets it again when it runs again; its question still
    // shows as open.
    for by_id_map in [false, true] {
        let graph = ask_then_fail(1, false);
        let first = graph.invoke("in".into(), &thread()).await.unwrap();
        let question = open(&first)[0].clone();
        let resume = if by_id_map { by_id(&[(&question, json!("yes"))]) } else { one("yes") };
        let error = graph.run(resume, &thread()).await.unwrap_err();
        assert!(error.to_string().contains("failed after the answer"), "{error}");
        let state = graph.get_state(&thread()).await.unwrap().unwrap();
        assert_eq!(state.interrupts, std::slice::from_ref(&question));
        let done = graph.run(Input::Continue, &thread()).await.unwrap();
        assert_eq!(done.status, Status::Done);
        assert_eq!(done.state.0, ["in", "answered:yes"]);
    }
}

#[tokio::test]
async fn a_new_answer_does_not_replace_one_a_failed_node_took() {
    // Python's `test_a_card_whose_resumed_task_raised_is_not_refused`: the
    // question can be answered again, but the node gets the answer it took.
    let graph = ask_then_fail(1, false);
    let first = graph.invoke("in".into(), &thread()).await.unwrap();
    let question = open(&first)[0].clone();
    assert!(graph.run(by_id(&[(&question, json!("first"))]), &thread()).await.is_err());
    let done = graph.run(by_id(&[(&question, json!("second"))]), &thread()).await.unwrap();
    assert_eq!(done.state.0, ["in", "answered:first"]);
}

#[tokio::test]
async fn only_an_answer_that_names_no_interrupt_outlives_a_failure() {
    // A node that fails before it takes the answer: Python keeps only the
    // answer of `Command(resume=value)`, as a write of the step
    // (`NULL_TASK_ID`), not one given by interrupt id.
    let graph = ask_then_fail(1, true);
    let first = graph.invoke("in".into(), &thread()).await.unwrap();
    assert!(graph.run(one("yes"), &thread()).await.is_err());
    let done = graph.run(Input::Continue, &thread()).await.unwrap();
    assert_eq!(done.state.0, ["in", "answered:yes"]);

    let config = RunConfig::thread("by id").unwrap();
    let graph = ask_then_fail(1, true);
    let first_by_id = graph.invoke("in".into(), &config).await.unwrap();
    let question = open(&first_by_id)[0].clone();
    assert!(graph.run(by_id(&[(&question, json!("yes"))]), &config).await.is_err());
    let again = graph.run(Input::Continue, &config).await.unwrap();
    assert_eq!(open(&again), open(&first_by_id));
    assert_eq!(open(&first).len(), 1);
}

#[tokio::test]
async fn an_answer_refused_by_its_check_can_be_given_again() {
    // Python's invalid resume (`is_invalid_resume`): a Pydantic
    // `response_schema` refuses the answer before it is saved.
    let graph = StateGraph::<Log>::new()
        .add_node("ask", |_, ctx: Context| async move {
            let answer =
                ctx.interrupt_validated("even?", None, |answer: &Value| match answer.as_u64() {
                    Some(n) if n % 2 == 0 => Ok(n),
                    _ => Err(Error::InvalidInput(format!("{answer} is not even"))),
                })?;
            Ok(answer.to_string())
        })
        .add_edge(START, "ask")
        .compile_with(saved())
        .unwrap();
    let first = graph.invoke("in".into(), &thread()).await.unwrap();
    let question = open(&first)[0].clone();
    let refused = graph.run(by_id(&[(&question, json!(3))]), &thread()).await.unwrap_err();
    assert!(is_invalid_resume(&refused), "{refused}");
    assert!(refused.to_string().contains("3 is not even"), "{refused}");
    // Not kept: continuing asks again.
    let again = graph.run(Input::Continue, &thread()).await.unwrap();
    assert_eq!(open(&again), std::slice::from_ref(&question));
    let done = graph.run(by_id(&[(&question, json!(4))]), &thread()).await.unwrap();
    assert_eq!(done.state.0, ["in", "4"]);
    assert!(!is_invalid_resume(&Error::InvalidInput("other".into())));
}

#[tokio::test]
async fn subgraphs_see_pythons_checkpoint_namespace() {
    // Python: a subgraph's tasks have `parent_node:parent_task_id|node:task_id`,
    // the second subgraph a task runs `...|1|node:task_id`.
    let seen = Arc::new(std::sync::Mutex::new(Vec::new()));
    let sink = Arc::clone(&seen);
    let inner = StateGraph::<Log>::new()
        .add_node("leaf", move |_, ctx: Context| {
            let info = ctx.execution_info();
            assert_eq!(info.checkpoint_ns, ctx.config().metadata["langgraph_checkpoint_ns"]);
            sink.lock().unwrap().push((info.checkpoint_ns, info.task_id));
            async { Ok("leaf".to_owned()) }
        })
        .add_edge(START, "leaf")
        .compile()
        .unwrap();
    let outer = StateGraph::<Log>::new()
        .add_node("outer", move |_, ctx: Context| {
            let inner = inner.clone();
            async move {
                let _ = ctx.invoke(&inner, "one", "a".into()).await?;
                let _ = ctx.invoke(&inner, "two", "b".into()).await?;
                Ok(ctx.checkpoint_ns())
            }
        })
        .add_edge(START, "outer")
        .compile_with(saved())
        .unwrap();
    let output = outer.invoke("in".into(), &thread()).await.unwrap();
    let outer_ns = output.state.0[1].clone();
    assert!(outer_ns.starts_with("outer:") && !outer_ns.contains('|'), "{outer_ns}");
    let seen = seen.lock().unwrap().clone();
    assert_eq!(seen[0].0, format!("{outer_ns}|leaf:{}", seen[0].1));
    assert_eq!(seen[1].0, format!("{outer_ns}|1|leaf:{}", seen[1].1));
}

/// `a` and `b` side by side, each asking a question and counting its runs.
fn two_questions(runs: &Arc<std::sync::Mutex<BTreeMap<String, usize>>>) -> Graph<Log> {
    let mut graph = StateGraph::<Log>::new();
    for name in ["a", "b"] {
        let runs = Arc::clone(runs);
        graph = graph
            .add_node(name, move |_, ctx: Context| {
                *runs.lock().unwrap().entry(name.to_owned()).or_default() += 1;
                async move {
                    let answer: String = ctx.interrupt(format!("{name}?"))?;
                    Ok(format!("{name}:{answer}"))
                }
            })
            .add_edge(START, name);
    }
    graph.compile_with(saved()).unwrap()
}

#[tokio::test]
async fn unanswered_tasks_run_again_and_ask_again_like_python() {
    // Python runs every unfinished task of the step again, whether it got an
    // answer or not (`test_finished_task_does_not_report_answered_interrupt`:
    // `calls == {"a": 2, "b": 3}`).
    let runs = Arc::new(std::sync::Mutex::new(BTreeMap::new()));
    let graph = two_questions(&runs);
    let first = graph.invoke("in".into(), &thread()).await.unwrap();
    let again = graph.run(Input::Continue, &thread()).await.unwrap();
    assert_eq!(open(&again), open(&first));
    let a = open(&first).into_iter().find(|open| open.value == json!("a?")).unwrap();
    let b = open(&first).into_iter().find(|open| open.value == json!("b?")).unwrap();
    let after_a = graph.run(by_id(&[(&a, json!("yes"))]), &thread()).await.unwrap();
    assert_eq!(open(&after_a), std::slice::from_ref(&b));
    let done = graph.run(by_id(&[(&b, json!("ok"))]), &thread()).await.unwrap();
    assert_eq!(done.state.0, ["in", "a:yes", "b:ok"]);
    let runs = runs.lock().unwrap().clone();
    assert_eq!(runs, BTreeMap::from([("a".to_owned(), 3), ("b".to_owned(), 4)]));
}

#[tokio::test]
async fn reapplied_results_are_reported_like_cached_ones() {
    // Python reports a task whose saved writes it reapplies as starting, and
    // its update as cached (`output_writes(..., cached=True)`), with no
    // result event.
    let runs = Arc::new(std::sync::Mutex::new(BTreeMap::new()));
    let graph = two_questions(&runs);
    let first = graph.invoke("in".into(), &thread()).await.unwrap();
    let a = open(&first).into_iter().find(|open| open.value == json!("a?")).unwrap();
    let b = open(&first).into_iter().find(|open| open.value == json!("b?")).unwrap();
    let _ = graph.run(by_id(&[(&a, json!("yes"))]), &thread()).await.unwrap();
    let modes = [StreamMode::Updates, StreamMode::Tasks, StreamMode::Debug];
    let items: Vec<_> =
        futures::StreamExt::collect(graph.stream(by_id(&[(&b, json!("ok"))]), thread(), &modes))
            .await;
    let mut seen: BTreeMap<String, Vec<String>> = BTreeMap::new();
    for item in items {
        if let StreamItem::Event(event) = item.unwrap() {
            let kind = match event.kind {
                EventKind::TaskStart(_) => "started".to_owned(),
                EventKind::Debug(debug) if debug.kind == "task" => "debug start".to_owned(),
                EventKind::Debug(debug) if debug.kind == "task_result" => "debug result".to_owned(),
                EventKind::Update(value) => format!("update {value}"),
                EventKind::CachedUpdate(value) => format!("cached {value}"),
                EventKind::TaskResult(_) => "ended".to_owned(),
                _ => continue,
            };
            seen.entry(event.node).or_default().push(kind);
        }
    }
    assert_eq!(seen["a"], ["started", "debug start", "cached \"a:yes\""]);
    assert_eq!(seen["b"], ["started", "debug start", "update \"b:ok\"", "ended", "debug result"]);
}

#[tokio::test]
async fn strict_resumes_reject_unknown_and_ambiguous_answers() {
    let effects = Arc::new(AtomicUsize::new(0));
    let graph = nested(&effects);
    let first = open(&graph.invoke("in".into(), &thread()).await.unwrap());
    let strict = thread().with_strict_resume(true);
    let reason = |error: Error| match error {
        Error::UnknownInterrupt { reason, pending_ids, .. } => (reason, pending_ids.len()),
        other => panic!("{other}"),
    };
    let one = Input::Resume(Answers::One(json!("A")));
    assert_eq!(reason(graph.run(one, &strict).await.unwrap_err()), ("ambiguous".into(), 2));
    let empty = Input::Resume(Answers::ById(BTreeMap::new()));
    assert_eq!(reason(graph.run(empty, &strict).await.unwrap_err()), ("empty_map".into(), 2));
    let unknown = "0123456789abcdef0123456789abcdef".to_owned();
    let stale = Input::Resume(Answers::ById(BTreeMap::from([(unknown, json!("x"))])));
    assert_eq!(reason(graph.run(stale, &strict).await.unwrap_err()), ("not_pending".into(), 2));
    // An object keyed by interrupt ids is a map of answers, as in Python.
    let map: serde_json::Map<String, Value> = first
        .iter()
        .map(|q| (q.id.clone(), json!(q.value.as_str().unwrap().to_uppercase())))
        .collect();
    let done = graph.run(Input::Resume(Answers::One(Value::Object(map))), &strict).await.unwrap();
    assert_eq!(done.state.0[1], r#"["a?", "effect", "A?"] ["b?", "effect", "B?"]"#);
}

#[tokio::test]
async fn a_checkpoint_without_channel_versions_is_not_forked() {
    // Python's `forks` needs `is_resuming`: going back to a checkpoint with
    // no channel versions saves no fork checkpoint.
    #[derive(Debug, Clone, Default, Serialize, Deserialize)]
    #[serde(default)]
    struct Fields {
        log: Vec<String>,
    }
    impl State for Fields {
        type Update = String;

        fn apply(&mut self, update: String) -> Result<()> {
            self.log.push(update);
            Ok(())
        }
    }
    let saver: Arc<dyn CheckpointSaver> = Arc::new(InMemorySaver::new());
    let graph = StateGraph::<Fields>::new()
        .add_node("a", |_, _| async { Ok("a".to_owned()) })
        .add_edge(START, "a")
        .compile_with(CompileOptions {
            checkpointer: Some(Arc::clone(&saver)),
            ..Default::default()
        })
        .unwrap();
    let empty = checkpoint::Checkpoint::empty();
    let metadata = checkpoint::CheckpointMetadata {
        source: Some(Source::Loop),
        step: Some(0),
        ..Default::default()
    };
    let _ = saver
        .put(&CheckpointConfig::new("t"), &empty, &metadata, &empty.channel_versions)
        .await
        .unwrap();
    let _ = graph.run(Input::Continue, &thread().at_checkpoint(&empty.id)).await.unwrap();
    let all = saver
        .list(
            Some(&CheckpointConfig { thread_id: "t".into(), ..Default::default() }),
            &ListOptions::default(),
        )
        .await
        .unwrap();
    assert!(all.iter().all(|t| t.metadata.source != Some(Source::Fork)), "{all:?}");
    assert_eq!(all.len(), 1);
}

#[tokio::test]
async fn a_finished_siblings_edges_are_kept_after_a_failure() {
    // Python's edges are writes of the node's own task (`branch:to:X`), so
    // they are saved with its other writes when a sibling fails, and the
    // nodes they lead to run after the resume without it running again.
    let (runs, broken) = (Arc::new(AtomicUsize::new(0)), Arc::new(AtomicBool::new(true)));
    let (counter, fault) = (Arc::clone(&runs), Arc::clone(&broken));
    let routes = Arc::new(AtomicUsize::new(0));
    let routed = Arc::clone(&routes);
    let graph = StateGraph::<Log>::new()
        .add_node("good", move |_, _| {
            counter.fetch_add(1, Ordering::SeqCst);
            async { Ok("good".to_owned()) }
        })
        .add_node("bad", move |_, _| {
            let fails = fault.load(Ordering::SeqCst);
            async move { if fails { Err(Error::Tool("down".into())) } else { Ok("bad".to_owned()) } }
        })
        .add_node("after", |_, _| async { Ok("after".to_owned()) })
        .add_node("chosen", |_, _| async { Ok("chosen".to_owned()) })
        .add_edge(START, "good")
        .add_edge(START, "bad")
        .add_edge("good", "after")
        .add_conditional_edges(
            "good",
            move |state: &Log| {
                routed.fetch_add(1, Ordering::SeqCst);
                // The route reads the state with the node's own write.
                assert_eq!(state.0, ["in", "good"]);
                "chosen"
            },
            ["chosen"],
        )
        .compile_with(saved())
        .unwrap();
    assert!(graph.invoke("in".into(), &thread()).await.is_err());
    broken.store(false, Ordering::SeqCst);
    let done = graph.run(Input::Continue, &thread()).await.unwrap();
    let mut tail = done.state.0[3..].to_vec();
    tail.sort();
    assert_eq!(done.state.0[..3], ["in", "bad", "good"]);
    assert_eq!(tail, ["after", "chosen"]);
    assert_eq!((runs.load(Ordering::SeqCst), routes.load(Ordering::SeqCst)), (1, 1));
}
