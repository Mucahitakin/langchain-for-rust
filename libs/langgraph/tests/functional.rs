//! Workflows written as functions: entrypoints and tasks.

#![allow(clippy::unwrap_used, clippy::panic)]

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::time::Duration;

use futures::StreamExt;
use langchain_core::{Error, Result};
use langgraph::func::{EntryContext, Entrypoint, Final, Task};
use langgraph::*;
use serde_json::{Value, json};

fn thread() -> RunConfig {
    RunConfig::thread("t").unwrap()
}

fn saver() -> Arc<dyn CheckpointSaver> {
    Arc::new(InMemorySaver::new())
}

/// A task that doubles its input and counts its runs.
fn double(runs: &Arc<AtomicUsize>) -> Task<i64, i64> {
    let runs = Arc::clone(runs);
    Task::new("double", move |x: i64, _| {
        runs.fetch_add(1, Ordering::SeqCst);
        async move { Ok(x * 2) }
    })
    .unwrap()
}

fn open<T>(output: &RunOutput<T>) -> Vec<Interrupt> {
    match &output.status {
        Status::Interrupted(open) => open.clone(),
        other => panic!("expected an interrupt, got {other:?}"),
    }
}

#[tokio::test]
async fn runs_without_a_checkpointer() {
    let runs = Arc::new(AtomicUsize::new(0));
    let double = double(&runs);
    let workflow = Entrypoint::builder("workflow")
        .build(move |x: i64, ctx: EntryContext| {
            let double = double.clone();
            async move { Ok(double.call(&ctx, x).await? + 1) }
        })
        .unwrap();
    let output = workflow.invoke(20, &RunConfig::default()).await.unwrap();
    assert_eq!((output.state, output.status), (Some(41), Status::Done));
    assert_eq!(runs.load(Ordering::SeqCst), 1);
    // Interrupts need somewhere to keep the question.
    let asking = Entrypoint::builder("asking")
        .build(|_: (), ctx: EntryContext| async move { ctx.interrupt::<bool>("ok?") })
        .unwrap();
    assert!(asking.invoke((), &RunConfig::default()).await.is_err());
}

#[tokio::test(start_paused = true)]
async fn tasks_run_at_the_same_time() {
    let slow = Task::new("slow", |x: u64, _| async move {
        tokio::time::sleep(Duration::from_millis(100)).await;
        Ok(x)
    })
    .unwrap();
    let workflow = Entrypoint::builder("fan_out")
        .checkpointer(saver())
        .build(move |n: u64, ctx: EntryContext| {
            let slow = slow.clone();
            async move {
                let calls: Vec<_> = (0..n).map(|i| slow.call(&ctx, i)).collect();
                let results = futures::future::try_join_all(calls).await?;
                Ok(results.into_iter().sum::<u64>())
            }
        })
        .unwrap();
    let started = tokio::time::Instant::now();
    let output = workflow.invoke(10, &thread()).await.unwrap();
    assert_eq!(output.state, Some(45));
    assert!(started.elapsed() < Duration::from_millis(150), "{:?}", started.elapsed());
}

#[tokio::test]
async fn interrupts_resume_without_repeating_finished_tasks() {
    let runs = Arc::new(AtomicUsize::new(0));
    let double = double(&runs);
    let workflow = Entrypoint::builder("review")
        .checkpointer(saver())
        .build(move |x: i64, ctx: EntryContext| {
            let double = double.clone();
            async move {
                let (a, b) = futures::try_join!(double.call(&ctx, x), double.call(&ctx, x + 1))?;
                let approved: bool = ctx.interrupt(json!({ "sum": a + b }))?;
                let note: String = ctx.interrupt("note?")?;
                let c = double.call(&ctx, a + b).await?;
                Ok(format!("{approved} {note} {c}"))
            }
        })
        .unwrap();
    let first = workflow.invoke(1, &thread()).await.unwrap();
    assert_eq!(first.state, None);
    assert_eq!(open(&first)[0].value, json!({ "sum": 6 }));
    assert_eq!(workflow.interrupts(&thread()).await.unwrap(), open(&first));
    let answer = |value| Input::Resume(Answers::One(value));
    let second = workflow.run(answer(json!(true)), &thread()).await.unwrap();
    assert_eq!(open(&second)[0].value, json!("note?"));
    let done = workflow.run(answer(json!("fine")), &thread()).await.unwrap();
    assert_eq!((done.state.as_deref(), done.status), (Some("true fine 12"), Status::Done));
    // Two tasks before the questions, one after: none ran twice.
    assert_eq!(runs.load(Ordering::SeqCst), 3);
}

#[tokio::test]
async fn questions_inside_tasks_pause_the_workflow() {
    let runs = Arc::new(AtomicUsize::new(0));
    let counter = Arc::clone(&runs);
    let ask = Task::new("ask", move |question: String, ctx: Context| {
        counter.fetch_add(1, Ordering::SeqCst);
        async move { ctx.interrupt::<String>(question) }
    })
    .unwrap();
    let workflow = Entrypoint::builder("both")
        .checkpointer(saver())
        .build(move |_: (), ctx: EntryContext| {
            let ask = ask.clone();
            async move {
                let (a, b) =
                    futures::join!(ask.call(&ctx, "a?".into()), ask.call(&ctx, "b?".into()));
                Ok(format!("{}{}", a?, b?))
            }
        })
        .unwrap();
    let first = open(&workflow.invoke((), &thread()).await.unwrap());
    assert_eq!(first.iter().map(|q| &q.value).collect::<Vec<_>>(), [&json!("a?"), &json!("b?")]);
    assert!(first.iter().all(|q| q.node == "ask"));
    let answers = first.iter().zip(["A", "B"]).map(|(q, a)| (q.id.clone(), json!(a))).collect();
    let done = workflow.run(Input::Resume(Answers::ById(answers)), &thread()).await.unwrap();
    assert_eq!(done.state.as_deref(), Some("AB"));
}

#[tokio::test]
async fn failures_continue_with_saved_task_results() {
    let runs = Arc::new(AtomicUsize::new(0));
    let double = double(&runs);
    let broken = Arc::new(AtomicBool::new(true));
    let fault = Arc::clone(&broken);
    let flaky = Task::new("flaky", move |x: i64, _| {
        let fails = fault.load(Ordering::SeqCst);
        async move { if fails { Err(Error::Tool("down".into())) } else { Ok(x + 1) } }
    })
    .unwrap();
    let workflow = Entrypoint::builder("pipeline")
        .checkpointer(saver())
        .build(move |x: i64, ctx: EntryContext| {
            let (double, flaky) = (double.clone(), flaky.clone());
            async move {
                let a = double.call(&ctx, x).await?;
                flaky.call(&ctx, a).await
            }
        })
        .unwrap();
    assert!(workflow.invoke(5, &thread()).await.is_err());
    broken.store(false, Ordering::SeqCst);
    let done = workflow.run(Input::Continue, &thread()).await.unwrap();
    assert_eq!(done.state, Some(11));
    assert_eq!(runs.load(Ordering::SeqCst), 1);
    // A new run on the thread starts fresh.
    let again = workflow.invoke(1, &thread()).await.unwrap();
    assert_eq!(again.state, Some(3));
    assert_eq!(runs.load(Ordering::SeqCst), 2);
}

#[tokio::test]
async fn retries_and_cache_of_tasks() {
    let attempts = Arc::new(AtomicUsize::new(0));
    let counter = Arc::clone(&attempts);
    let retry = RetryPolicy::new().with_initial_interval(Duration::ZERO).with_jitter(false);
    let options = NodeOptions::new().retry(retry).cache(CachePolicy::default());
    let shaky = Task::with_options("shaky", options, move |x: i64, _| {
        let attempt = counter.fetch_add(1, Ordering::SeqCst);
        async move {
            if attempt == 0 { Err(Error::Timeout(Duration::from_secs(1))) } else { Ok(x * 10) }
        }
    })
    .unwrap();
    let workflow = Entrypoint::builder("cached")
        .cache(Arc::new(InMemoryCache::new()))
        .build(move |x: i64, ctx: EntryContext| {
            let shaky = shaky.clone();
            async move { shaky.call(&ctx, x).await }
        })
        .unwrap();
    assert_eq!(workflow.invoke(4, &RunConfig::default()).await.unwrap().state, Some(40));
    assert_eq!(attempts.load(Ordering::SeqCst), 2);
    assert_eq!(workflow.invoke(4, &RunConfig::default()).await.unwrap().state, Some(40));
    assert_eq!(attempts.load(Ordering::SeqCst), 2);
    assert_eq!(workflow.invoke(5, &RunConfig::default()).await.unwrap().state, Some(50));
    assert_eq!(attempts.load(Ordering::SeqCst), 3);
}

#[tokio::test]
async fn previous_state_and_final() {
    let counter = Entrypoint::builder("counter")
        .checkpointer(saver())
        .build(|step: i64, ctx: EntryContext| async move {
            Ok(ctx.previous_state::<i64>()?.unwrap_or(0) + step)
        })
        .unwrap();
    assert_eq!(counter.invoke(1, &thread()).await.unwrap().state, Some(1));
    assert_eq!(counter.invoke(2, &thread()).await.unwrap().state, Some(3));
    let other = RunConfig::thread("other").unwrap();
    assert_eq!(counter.invoke(5, &other).await.unwrap().state, Some(5));
    assert_eq!(counter.saved_state::<i64>(&thread()).await.unwrap(), Some(3));

    // Returns the previous total, but saves the new one.
    let totals = Entrypoint::builder("totals")
        .checkpointer(saver())
        .build_final(|step: i64, ctx: EntryContext| async move {
            let previous = ctx.previous_state::<i64>()?.unwrap_or(0);
            Ok(Final::new(previous, previous + step))
        })
        .unwrap();
    assert_eq!(totals.invoke(1, &thread()).await.unwrap().state, Some(0));
    assert_eq!(totals.invoke(2, &thread()).await.unwrap().state, Some(1));
    assert_eq!(totals.invoke(3, &thread()).await.unwrap().state, Some(3));
    assert_eq!(totals.saved_state::<i64>(&thread()).await.unwrap(), Some(6));
}

#[tokio::test]
async fn streams_custom_events_updates_and_values() {
    let shout = Task::new("shout", |word: String, ctx: Context| async move {
        ctx.emit(json!({ "progress": &word }))?;
        Ok(word.to_uppercase())
    })
    .unwrap();
    let workflow = Entrypoint::builder("talk")
        .checkpointer(saver())
        .build(move |words: Vec<String>, ctx: EntryContext| {
            let shout = shout.clone();
            async move {
                ctx.emit("begin")?;
                let mut out = Vec::new();
                for word in words {
                    out.push(shout.call(&ctx, word).await?);
                }
                Ok(out.join(" "))
            }
        })
        .unwrap();
    let modes = [StreamMode::Custom, StreamMode::Updates, StreamMode::Values];
    let input = Input::New(vec!["hi".to_owned(), "there".to_owned()]);
    let items: Vec<_> = workflow.stream(input, thread(), &modes).collect().await;
    let mut seen: Vec<(String, String, Value)> = Vec::new();
    let mut output = None;
    for item in items {
        match item.unwrap() {
            StreamItem::Event(event) => {
                let (kind, value) = match event.kind {
                    EventKind::Custom(value) => ("custom", value),
                    EventKind::Update(value) => ("update", value),
                    EventKind::State(value) => ("values", value),
                    other => panic!("unexpected event {other:?}"),
                };
                // Python: a task is one of the entrypoint's graph, so its
                // events have the entrypoint's namespace.
                assert!(event.namespace.is_empty());
                seen.push((kind.into(), event.node, value));
            }
            StreamItem::Output(done) => output = Some(done),
        }
    }
    let expected = [
        ("custom", "talk", json!("begin")),
        ("custom", "shout", json!({ "progress": "hi" })),
        ("update", "shout", json!("HI")),
        ("custom", "shout", json!({ "progress": "there" })),
        ("update", "shout", json!("THERE")),
        ("update", "talk", json!("HI THERE")),
        ("values", "", json!("HI THERE")),
    ];
    let expected: Vec<_> =
        expected.into_iter().map(|(k, n, v)| (k.to_owned(), n.to_owned(), v)).collect();
    assert_eq!(seen, expected);
    assert_eq!(output.unwrap().state.as_deref(), Some("HI THERE"));
}

#[tokio::test]
async fn tasks_work_inside_graph_nodes() {
    #[derive(Debug, Clone, Default, serde::Serialize, serde::Deserialize)]
    struct Sum(i64);
    impl State for Sum {
        type Update = i64;
        fn apply(&mut self, update: i64) -> Result<()> {
            self.0 += update;
            Ok(())
        }
    }
    let runs = Arc::new(AtomicUsize::new(0));
    let double = double(&runs);
    let graph = StateGraph::<Sum>::new()
        .add_node("node", move |state: Arc<Sum>, ctx: Context| {
            let double = double.clone();
            async move {
                let doubled = double.call(&ctx, state.0).await?;
                let extra: i64 = ctx.interrupt("extra?")?;
                Ok(doubled + extra)
            }
        })
        .add_edge(START, "node")
        .compile_with(CompileOptions { checkpointer: Some(saver()), ..Default::default() })
        .unwrap();
    let first = graph.invoke(3, &thread()).await.unwrap();
    assert_eq!(open(&first).len(), 1);
    let done = graph.run(Input::Resume(Answers::One(json!(1))), &thread()).await.unwrap();
    assert_eq!(done.state.0, 3 + 6 + 1);
    assert_eq!(runs.load(Ordering::SeqCst), 1);
}

#[test]
fn bad_names_are_refused() {
    assert!(Task::<i64, i64>::new("", |x, _| async move { Ok(x) }).is_err());
    let built = Entrypoint::builder(START).build(|x: i64, _| async move { Ok(x) });
    assert!(built.is_err());
}

#[tokio::test]
async fn result_type() -> Result<()> {
    let echo = Entrypoint::builder("echo").build(|x: String, _| async move { Ok(x) })?;
    let output = echo.invoke("x".into(), &RunConfig::default()).await?;
    assert_eq!(output.state.as_deref(), Some("x"));
    Ok(())
}

#[tokio::test]
async fn tasks_see_pythons_checkpoint_namespace() {
    // A `@task` runs as a task of the graph that calls it: Python's
    // `langgraph_checkpoint_ns` of it is `caller|name:task_id`, the caller's
    // being `workflow:task_id` (`prepare_push_task_functional`).
    let seen = Arc::new(std::sync::Mutex::new(Vec::new()));
    let sink = Arc::clone(&seen);
    let probe = Task::new("probe", move |_: (), ctx: Context| {
        let info = ctx.execution_info();
        sink.lock().unwrap().push((info.checkpoint_ns, info.task_id, ctx.checkpoint_ns()));
        async { Ok(()) }
    })
    .unwrap();
    let workflow = Entrypoint::builder("workflow")
        .checkpointer(saver())
        .build(move |_: (), ctx: EntryContext| {
            let probe = probe.clone();
            async move {
                probe.call(&ctx, ()).await?;
                Ok(ctx.checkpoint_ns())
            }
        })
        .unwrap();
    let output = workflow.invoke((), &thread()).await.unwrap();
    let entry_ns = output.state.unwrap();
    assert!(entry_ns.starts_with("workflow:") && !entry_ns.contains('|'), "{entry_ns}");
    let (ns, task_id, from_context) = seen.lock().unwrap()[0].clone();
    assert_eq!(ns, format!("{entry_ns}|probe:{task_id}"));
    assert_eq!(from_context, ns);
}
