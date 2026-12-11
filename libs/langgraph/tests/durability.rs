//! Durability modes, debug events, tool progress, and special state fields.

#![allow(clippy::unwrap_used, clippy::panic)]

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::time::Duration;

use async_trait::async_trait;
use futures::StreamExt;
use langchain_core::messages::{ToolCall, ToolMessage};
use langchain_core::{Error, Result};
use langgraph::checkpoint::{ChannelVersions, Checkpoint, CheckpointTuple, Source};
use langgraph::runtime::DebugPayload;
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

const MODES: [Durability; 3] = [Durability::Sync, Durability::Async, Durability::Exit];

/// A saver that takes its time, and may break after some checkpoints.
#[derive(Default)]
struct Slow {
    inner: InMemorySaver,
    delay: Duration,
    fail_from: Option<usize>,
    puts: AtomicUsize,
}

#[async_trait]
impl CheckpointSaver for Slow {
    async fn put(
        &self,
        config: &CheckpointConfig,
        checkpoint: &Checkpoint,
        metadata: &CheckpointMetadata,
        new_versions: &ChannelVersions,
    ) -> Result<CheckpointConfig> {
        tokio::time::sleep(self.delay).await;
        let count = self.puts.fetch_add(1, Ordering::SeqCst);
        if self.fail_from.is_some_and(|from| count >= from) {
            return Err(Error::Transport { message: "disk full".into(), retryable: false });
        }
        self.inner.put(config, checkpoint, metadata, new_versions).await
    }

    async fn put_writes(
        &self,
        config: &CheckpointConfig,
        writes: &[(String, serde_json::Value)],
        task_id: &str,
        task_path: &str,
    ) -> Result<()> {
        self.inner.put_writes(config, writes, task_id, task_path).await
    }

    async fn get_tuple(&self, config: &CheckpointConfig) -> Result<Option<CheckpointTuple>> {
        self.inner.get_tuple(config).await
    }

    async fn list(
        &self,
        config: Option<&CheckpointConfig>,
        options: &ListOptions,
    ) -> Result<Vec<CheckpointTuple>> {
        self.inner.list(config, options).await
    }

    async fn delete_thread(&self, thread_id: &str) -> Result<()> {
        self.inner.delete_thread(thread_id).await
    }
}

fn with(saver: Arc<dyn CheckpointSaver>) -> CompileOptions {
    CompileOptions { checkpointer: Some(saver), ..Default::default() }
}

fn thread(mode: Durability) -> RunConfig {
    RunConfig::thread("t").unwrap().with_durability(mode)
}

/// `a`, `b`, and `c` in a row, each taking 100 ms.
fn chain(saver: Arc<dyn CheckpointSaver>) -> Graph<Log> {
    let mut graph = StateGraph::<Log>::new();
    for name in ["a", "b", "c"] {
        graph = graph.add_node(name, move |_, _| async move {
            tokio::time::sleep(Duration::from_millis(100)).await;
            Ok(name.to_owned())
        });
    }
    graph
        .add_edge(START, "a")
        .add_edge("a", "b")
        .add_edge("b", "c")
        .compile_with(with(saver))
        .unwrap()
}

#[tokio::test(start_paused = true)]
async fn async_writes_overlap_the_next_step_and_exit_writes_once() {
    let mut took = Vec::new();
    for mode in MODES {
        let saver = Arc::new(Slow { delay: Duration::from_millis(100), ..Slow::default() });
        let graph = chain(saver.clone());
        let started = tokio::time::Instant::now();
        let output = graph.invoke("in".into(), &thread(mode)).await.unwrap();
        took.push(started.elapsed());
        assert_eq!(output.state.0, ["in", "a", "b", "c"]);
        // Everything is written before the run returns.
        let history = graph.history(&thread(mode), 10).await.unwrap();
        let steps: Vec<i64> = history.iter().map(|snapshot| snapshot.step).collect();
        match mode {
            Durability::Exit => {
                assert_eq!(steps, [3]);
                assert_eq!(history[0].parent_id, None);
            }
            // The input is saved first, at step -1, like Python.
            _ => assert_eq!(steps, [3, 2, 1, 0, -1]),
        }
        assert_eq!(history[0].state.0, ["in", "a", "b", "c"]);
    }
    // Five writes (the input first) and three nodes of 100 ms each: one after
    // the other when synchronous, writes chained in the background while the
    // nodes run, a single write at exit.
    assert!(took[0] >= Duration::from_millis(700), "{took:?}");
    assert!(took[1] < Duration::from_millis(650), "{took:?}");
    assert!(took[2] < Duration::from_millis(450), "{took:?}");
}

#[tokio::test(start_paused = true)]
async fn a_dropped_run_still_writes_what_it_queued() {
    // Python's loop waits for its checkpointer writes on exit, also when the
    // run is cancelled.
    for (mode, expected) in [(Durability::Async, vec![2, 1, 0, -1]), (Durability::Exit, vec![2])] {
        let saver = Arc::new(Slow { delay: Duration::from_millis(100), ..Slow::default() });
        let graph = chain(saver.clone());
        // `b` ends at 200 ms; most writes are still queued at 250 ms.
        let config = thread(mode);
        let run = graph.invoke("in".into(), &config);
        assert!(tokio::time::timeout(Duration::from_millis(250), run).await.is_err());
        tokio::time::sleep(Duration::from_secs(5)).await;
        let history = graph.history(&thread(mode), 10).await.unwrap();
        let steps: Vec<i64> = history.iter().map(|snapshot| snapshot.step).collect();
        assert_eq!(steps, expected, "{mode:?}");
        assert_eq!(history[0].state.0, ["in", "a", "b"]);
    }
}

#[tokio::test]
async fn interrupts_resume_in_every_mode() {
    for mode in MODES {
        let graph = StateGraph::<Log>::new()
            .add_node("a", |_, _| async { Ok("a".to_owned()) })
            .add_node("ask", |_, ctx: Context| async move { ctx.interrupt::<String>("name?") })
            .add_node("c", |_, _| async { Ok("c".to_owned()) })
            .add_edge(START, "a")
            .add_edge("a", "ask")
            .add_edge("ask", "c")
            .compile_with(with(Arc::new(InMemorySaver::new())))
            .unwrap();
        let first = graph.invoke("in".into(), &thread(mode)).await.unwrap();
        assert!(matches!(first.status, Status::Interrupted(ref open) if open.len() == 1));
        let saved = graph.get_state(&thread(mode)).await.unwrap().unwrap();
        assert_eq!((saved.state.0.len(), saved.interrupts.len()), (2, 1), "{mode:?}");
        assert_eq!(saved.next, ["ask"]);

        let answer = Input::Resume(Answers::One(json!("Ada")));
        let done = graph.run(answer, &thread(mode)).await.unwrap();
        assert_eq!(done.status, Status::Done);
        assert_eq!(done.state.0, ["in", "a", "Ada", "c"]);
        let history = graph.history(&thread(mode), 10).await.unwrap();
        if mode == Durability::Exit {
            // One checkpoint per run, chained.
            assert_eq!(history.len(), 2);
            assert_eq!(history[0].parent_id.as_ref(), Some(&history[1].checkpoint_id));
        } else {
            // Input, `a`, `ask` (interrupted), resume input and `c`.
            assert_eq!(history.len(), 5);
        }
    }
}

#[tokio::test]
async fn failures_are_saved_and_continued_in_every_mode() {
    for mode in MODES {
        let (runs, broken) = (Arc::new(AtomicUsize::new(0)), Arc::new(AtomicBool::new(true)));
        let (counter, fault) = (Arc::clone(&runs), Arc::clone(&broken));
        let graph =
            StateGraph::<Log>::new()
                .add_node("good", move |_, _| {
                    counter.fetch_add(1, Ordering::SeqCst);
                    async { Ok("good".to_owned()) }
                })
                .add_node("bad", move |_, _| {
                    let fails = fault.load(Ordering::SeqCst);
                    async move {
                        if fails { Err(Error::Tool("down".into())) } else { Ok("bad".to_owned()) }
                    }
                })
                .add_edge(START, "good")
                .add_edge(START, "bad")
                .compile_with(with(Arc::new(InMemorySaver::new())))
                .unwrap();
        assert!(graph.invoke("in".into(), &thread(mode)).await.is_err());
        let state = graph.get_state(&thread(mode)).await.unwrap().unwrap();
        // Python's live state includes the finished sibling.
        assert_eq!((state.state.0.len(), state.errors.len()), (2, 1), "{mode:?}");
        broken.store(false, Ordering::SeqCst);
        let done = graph.run(Input::Continue, &thread(mode)).await.unwrap();
        // Writes apply in task order, by node name, as in Python.
        assert_eq!(done.state.0, ["in", "bad", "good"]);
        // The finished sibling was saved and is not repeated.
        assert_eq!(runs.load(Ordering::SeqCst), 1, "{mode:?}");
    }
}

#[tokio::test(start_paused = true)]
async fn a_failed_write_fails_the_run_in_every_mode() {
    for mode in MODES {
        let saver = Arc::new(Slow {
            delay: Duration::from_millis(10),
            fail_from: Some(if mode == Durability::Exit { 0 } else { 2 }),
            ..Slow::default()
        });
        let error = chain(saver).invoke("in".into(), &thread(mode)).await.unwrap_err();
        assert!(error.to_string().contains("disk full"), "{mode:?}: {error}");
    }
}

#[tokio::test]
async fn nested_graphs_write_through_the_same_writer() {
    for mode in MODES {
        let child = StateGraph::<Log>::new()
            .add_node("ask", |_, ctx: Context| async move { ctx.interrupt::<String>("child?") })
            .add_edge(START, "ask")
            .compile()
            .unwrap();
        let graph = StateGraph::<Log>::new()
            .add_node("parent", move |_, ctx: Context| {
                let child = child.clone();
                async move { Ok(ctx.invoke(&child, "child", "c".into()).await?.0.join(",")) }
            })
            .add_edge(START, "parent")
            .compile_with(with(Arc::new(InMemorySaver::new())))
            .unwrap();
        let first = graph.invoke("in".into(), &thread(mode)).await.unwrap();
        assert!(matches!(first.status, Status::Interrupted(_)), "{mode:?}");
        let answer = Input::Resume(Answers::One(json!("yes")));
        let done = graph.run(answer, &thread(mode)).await.unwrap();
        assert_eq!(done.state.0, ["in", "c,yes"], "{mode:?}");
    }
}

fn describe(event: &Event) -> String {
    let EventKind::Debug(debug) = &event.kind else { panic!("unexpected {event:?}") };
    let payload = &debug.payload;
    match debug.kind.as_str() {
        "checkpoint" => format!(
            "checkpoint {} {} {} next {}",
            debug.step, payload["metadata"]["source"], payload["values"], payload["next"]
        ),
        "task" => format!("task {} {} {}", payload["name"], debug.step, payload["input"]),
        "task_result" => format!(
            "result {} {} {} {} {}",
            payload["name"], debug.step, payload["result"], payload["error"], payload["interrupts"]
        ),
        other => panic!("unexpected {other}"),
    }
}

#[tokio::test]
async fn debug_mode_reports_checkpoints_and_tasks() {
    let graph = StateGraph::<Log>::new()
        .add_node("a", |_, _| async { Ok(Command::goto(Goto::send("b", 5)?)) })
        .add_node_with_input("b", |n: u32, _| async move { Ok(format!("b{n}")) })
        .add_node("ask", |_, ctx: Context| async move { ctx.interrupt::<String>("?") })
        .add_edge(START, "a")
        .add_edge("b", "ask")
        .compile_with(with(Arc::new(InMemorySaver::new())))
        .unwrap();
    let config = thread(Durability::Sync);
    let items: Vec<_> =
        graph.stream(Input::New("in".into()), config.clone(), &[StreamMode::Debug]).collect().await;
    let mut events = Vec::new();
    let mut payloads = Vec::new();
    for item in items {
        match item.unwrap() {
            StreamItem::Event(event) => {
                let EventKind::Debug(debug) = &event.kind else { panic!("{event:?}") };
                payloads.push(debug.clone());
                events.push(describe(&event));
            }
            StreamItem::Output(output) => assert!(matches!(output.status, Status::Interrupted(_))),
        }
    }
    // Python's `test_debug_retry`/`map_debug_*` shapes: checkpoints at the
    // step they were saved, tasks at the step they run in.
    assert_eq!(
        events[..9],
        [
            r#"checkpoint -1 "input" [] next ["__start__"]"#,
            r#"checkpoint 0 "loop" ["in"] next ["a"]"#,
            r#"task "a" 1 ["in"]"#,
            r#"result "a" 1 {} null []"#,
            r#"checkpoint 1 "loop" ["in"] next ["b"]"#,
            r#"task "b" 2 5"#,
            r#"result "b" 2 {"__root__":"b5"} null []"#,
            r#"checkpoint 2 "loop" ["in","b5"] next ["ask"]"#,
            r#"task "ask" 3 ["in","b5"]"#,
        ]
    );
    // Python reports the questions of an interrupted task as its result.
    assert!(
        events[9].starts_with(r#"result "ask" 3 {} null [{"value":"?","id":"#),
        "{}",
        events[9]
    );
    assert!(events[9].ends_with(r#""response_schema":null}]"#));
    let checkpoints: Vec<&DebugPayload> =
        payloads.iter().filter(|debug| debug.kind == "checkpoint").map(|d| &**d).collect();
    let configurable = |debug: &DebugPayload, key: &str| {
        debug.payload["config"]["configurable"][key].as_str().map(str::to_owned)
    };
    // Identifiers tie tasks to the checkpoints that scheduled them.
    assert_eq!(
        checkpoints[2].payload["parent_config"]["configurable"]["checkpoint_id"],
        checkpoints[1].payload["config"]["configurable"]["checkpoint_id"]
    );
    assert_eq!(configurable(checkpoints[0], "thread_id"), Some("t".to_owned()));
    assert_eq!(configurable(checkpoints[0], "checkpoint_ns"), Some(String::new()));
    assert_eq!(checkpoints[0].payload["parent_config"], Value::Null);
    let tasks = &checkpoints[2].payload["tasks"];
    assert_eq!(tasks[0]["name"], "b");
    assert_eq!(tasks[0]["interrupts"], json!([]));
    assert_eq!(tasks[0]["state"], Value::Null);
    let started = payloads.iter().filter(|debug| debug.kind == "task").nth(1).unwrap();
    assert_eq!(started.payload["id"], tasks[0]["id"]);
    assert_eq!(started.payload["triggers"], json!(["__pregel_push"]));
    let latest = graph.get_state(&config).await.unwrap().unwrap();
    assert_eq!(Some(latest.checkpoint_id), configurable(checkpoints[3], "checkpoint_id"));

    // Failures carry the error.
    let broken = StateGraph::<Log>::new()
        .add_node("broken", |_, _| async { Err::<String, _>(Error::Tool("down".into())) })
        .add_edge(START, "broken")
        .compile()
        .unwrap();
    let items: Vec<_> = broken
        .stream(Input::New("in".into()), RunConfig::default(), &[StreamMode::Debug])
        .collect()
        .await;
    let last = items.iter().rev().find_map(|item| match item {
        Ok(StreamItem::Event(event)) => Some(describe(event)),
        _ => None,
    });
    assert_eq!(last.unwrap(), r#"result "broken" 1 {} "tool error: down" []"#);
    assert!(items.last().unwrap().is_err());
}

#[tokio::test]
async fn nodes_report_tool_progress() {
    let graph = StateGraph::<Log>::new()
        .add_node("tools", |_, ctx: Context| async move {
            assert!(ctx.tool_progress("too early").is_err());
            let call = ToolCall {
                extras: Default::default(),
                id: "c1".into(),
                name: "search".into(),
                args: json!({}),
            };
            ctx.tool_started(&call);
            ctx.tool_progress(json!({"done": 0.5}))?;
            ctx.tool_progress_for("c2", "other call")?;
            ctx.tool_ended(&ToolMessage {
                tool_call_id: "c1".into(),
                name: "search".into(),
                content: "found".into(),
                content_blocks: Vec::new(),
                is_error: false,
                artifact: None,
                ..ToolMessage::default()
            });
            assert!(ctx.tool_progress("too late").is_err());
            Ok("done".to_owned())
        })
        .add_edge(START, "tools")
        .compile()
        .unwrap();
    let items: Vec<_> = graph
        .stream(Input::New("in".into()), RunConfig::default(), &[StreamMode::Tools])
        .collect()
        .await;
    let seen: Vec<String> = items
        .into_iter()
        .filter_map(|item| match item.unwrap() {
            StreamItem::Event(event) => Some(match event.kind {
                EventKind::ToolStarted(call) => format!("start {}", call.id),
                EventKind::ToolProgress { tool_call_id, data } => {
                    format!("progress {tool_call_id} {data}")
                }
                EventKind::ToolEnded(result) => format!("end {}", result.tool_call_id),
                other => panic!("unexpected {other:?}"),
            }),
            StreamItem::Output(_) => None,
        })
        .collect();
    assert_eq!(
        seen,
        ["start c1", r#"progress c1 {"done":0.5}"#, r#"progress c2 "other call""#, "end c1"]
    );
}

#[test]
fn all_modes_include_debug() {
    assert!(StreamMode::ALL.contains(&StreamMode::Debug));
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
struct Notes {
    lines: Vec<String>,
    /// Lives for one run only.
    connection: Untracked<Arc<u32>>,
}

#[derive(Debug, Default, Serialize, Deserialize)]
struct NotesUpdate {
    lines: Option<Change<Vec<String>>>,
    #[serde(skip)]
    connection: Option<Arc<u32>>,
}

impl State for Notes {
    type Update = NotesUpdate;

    fn apply(&mut self, update: NotesUpdate) -> Result<()> {
        if let Some(lines) = update.lines {
            lines.apply_to(&mut self.lines, |lines, more| lines.extend(more));
        }
        if let Some(connection) = update.connection {
            self.connection.set(connection);
        }
        Ok(())
    }
}

fn lines(lines: &[&str]) -> NotesUpdate {
    let lines = lines.iter().map(|line| (*line).to_owned()).collect();
    NotesUpdate { lines: Some(Change::Merge(lines)), connection: None }
}

#[test]
fn overwrite_round_trips_as_json() {
    let merge: Change<Vec<u32>> = vec![1].into();
    let overwrite = Change::Overwrite(vec![2]);
    assert_eq!(serde_json::to_value(&merge).unwrap(), json!([1]));
    assert_eq!(serde_json::to_value(&overwrite).unwrap(), json!({"__overwrite__": [2]}));
    for change in [merge, overwrite] {
        let back: Change<Vec<u32>> =
            serde_json::from_value(serde_json::to_value(&change).unwrap()).unwrap();
        assert_eq!(back, change);
    }
    assert!(serde_json::from_value::<Change<Vec<u32>>>(json!({"__overwrite__": "x"})).is_err());
}

#[tokio::test]
async fn overwrites_bypass_the_reducer_and_untracked_fields_are_not_saved() {
    let graph = StateGraph::<Notes>::new()
        .add_node("open", |_, _| async {
            Ok(NotesUpdate { connection: Some(Arc::new(7)), ..lines(&["opened"]) })
        })
        .add_node("reset", |_, _| async {
            let only = vec!["reset".to_owned()];
            Ok(NotesUpdate { lines: Some(Change::Overwrite(only)), connection: None })
        })
        .add_node("use", |state: Arc<Notes>, ctx: Context| async move {
            let seen = format!("{:?}", state.connection.get());
            if state.lines.iter().any(|line| line == "reset") {
                let answer: String = ctx.interrupt("go on?")?;
                return Ok(lines(&[&format!("{seen} {answer}")]));
            }
            Ok(lines(&[&seen]))
        })
        .add_edge(START, "open")
        .add_conditional_edges(
            "open",
            |state: &Notes| if state.lines[0] == "ask" { "reset" } else { "use" },
            ["reset", "use"],
        )
        .add_edge("reset", "use")
        .compile_with(with(Arc::new(InMemorySaver::new())))
        .unwrap();

    let config = RunConfig::thread("plain").unwrap();
    let output = graph.invoke(lines(&["plain"]), &config).await.unwrap();
    assert_eq!(output.state.lines, ["plain", "opened", "Some(7)"]);
    assert_eq!(output.state.connection.get().map(|c| **c), Some(7));
    // Not in the checkpoint.
    let saved = graph.get_state(&config).await.unwrap().unwrap();
    assert_eq!(saved.state.connection.get(), None);

    // After an interrupt the node runs again from the saved state, without it.
    let config = RunConfig::thread("ask").unwrap();
    let first = graph.invoke(lines(&["ask"]), &config).await.unwrap();
    assert!(matches!(first.status, Status::Interrupted(_)));
    assert_eq!(first.state.lines, ["reset"]);
    let answer = Input::Resume(Answers::One(json!("yes")));
    let done = graph.run(answer, &config).await.unwrap();
    assert_eq!(done.state.lines, ["reset", "None yes"]);
    assert_eq!(graph.get_state(&config).await.unwrap().unwrap().source, Source::Loop);
}
