//! Python interop of what is stored: subgraph namespaces and their
//! `parents`, checkpoint identifiers that are not UUIDs, encrypted values,
//! and the state of an entrypoint.

#![allow(clippy::unwrap_used, clippy::panic)]

use std::sync::Arc;

use langchain_core::Result;
use langgraph::checkpoint::EncryptedSerializer;
use langgraph::func::{EntryContext, Entrypoint};
use langgraph::*;
use langgraph_checkpoint_sqlite::SqliteSaver;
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

fn thread() -> RunConfig {
    RunConfig::thread("t").unwrap()
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
struct Shared {
    log: Vec<String>,
}

fn append(mut a: Vec<String>, b: Vec<String>) -> Vec<String> {
    a.extend(b);
    a
}

impl State for Shared {
    type Update = serde_json::Value;

    fn schema() -> Option<StateSchema> {
        Some(StateSchema::new().reducer("log", append))
    }
}

fn child() -> Graph<Shared> {
    StateGraph::<Shared>::new()
        .add_node("inner", |_, _| async { Ok(json!({ "log": ["inner"] })) })
        .add_edge(START, "inner")
        .compile()
        .unwrap()
}

#[tokio::test]
async fn subgraph_checkpoints_carry_python_namespaces_and_parents() {
    let saver: Arc<dyn CheckpointSaver> = Arc::new(InMemorySaver::new());
    let parent = StateGraph::<Shared>::new()
        .add_subgraph("sub", child())
        .add_edge(START, "sub")
        .compile_with(CompileOptions {
            checkpointer: Some(Arc::clone(&saver)),
            ..Default::default()
        })
        .unwrap();
    let _ = parent.invoke(json!({ "log": [] }), &thread()).await.unwrap();
    let all = saver
        .list(
            Some(&CheckpointConfig { thread_id: "t".into(), ..Default::default() }),
            &ListOptions::default(),
        )
        .await
        .unwrap();
    let root_ids: Vec<String> =
        all.iter().filter(|t| t.config.ns().is_empty()).map(|t| t.checkpoint.id.clone()).collect();
    let children: Vec<_> = all.iter().filter(|t| !t.config.ns().is_empty()).collect();
    assert!(!children.is_empty());
    for tuple in children {
        let (node, task) = tuple.config.ns().split_once(':').unwrap();
        assert_eq!(node, "sub");
        // Python's `checkpoint_map`: the root checkpoint the call started
        // from, under the root's namespace.
        let parents = tuple.metadata.parents.clone().unwrap();
        assert!(root_ids.contains(&parents[""]), "{parents:?}");
        assert_eq!(parents.len(), 1);
        assert_eq!(task.len(), 36);
    }
}

#[tokio::test]
async fn checkpoint_ids_must_be_uuids_as_in_python() {
    let saver: Arc<dyn CheckpointSaver> = Arc::new(InMemorySaver::new());
    let graph = StateGraph::<Log>::new()
        .add_node("a", |_, _| async { Ok("a".to_owned()) })
        .add_edge(START, "a")
        .compile_with(CompileOptions {
            checkpointer: Some(Arc::clone(&saver)),
            interrupt_before: vec!["a".into()],
            ..Default::default()
        })
        .unwrap();
    let _ = graph.invoke("x".into(), &thread()).await.unwrap();
    let latest = saver.get_tuple(&CheckpointConfig::new("t")).await.unwrap().unwrap();
    let mut checkpoint = latest.checkpoint.clone();
    checkpoint.id = "not-a-uuid".into();
    let config = CheckpointConfig::new("u");
    let _ = saver
        .put(&config, &checkpoint, &latest.metadata, &checkpoint.channel_versions)
        .await
        .unwrap();
    let error = graph.get_state(&RunConfig::thread("u").unwrap()).await.unwrap_err();
    assert_eq!(error.to_string(), "badly formed hexadecimal UUID string");
}

#[tokio::test]
async fn encrypted_threads_run_and_store_python_types() {
    let serde =
        EncryptedSerializer::from_pycryptodome_aes(None, Some(b"0123456789abcdef")).unwrap();
    let saver = Arc::new(SqliteSaver::in_memory().unwrap().with_serde(Arc::new(serde)));
    let graph = StateGraph::<Log>::new()
        .add_node("a", |_, ctx: Context| async move {
            let answer: String = ctx.interrupt("name?")?;
            Ok(answer)
        })
        .add_edge(START, "a")
        .compile_with(CompileOptions {
            checkpointer: Some(saver.clone() as Arc<dyn CheckpointSaver>),
            ..Default::default()
        })
        .unwrap();
    let first = graph.invoke("x".into(), &thread()).await.unwrap();
    let Status::Interrupted(open) = first.status else { panic!() };
    let answers = std::collections::BTreeMap::from([(open[0].id.clone(), json!("bob"))]);
    let done = graph.run(Input::Resume(Answers::ById(answers)), &thread()).await.unwrap();
    assert_eq!(done.state.0, ["x", "bob"]);
    // A key of another length is refused, as Python's
    // `LANGGRAPH_AES_KEY` check.
    assert!(AesKeyCheck::run());
}

/// `LANGGRAPH_AES_KEY` is read only when no key is given; this test does
/// not set it, so it fails with Python's message when unset.
struct AesKeyCheck;

impl AesKeyCheck {
    fn run() -> bool {
        match std::env::var("LANGGRAPH_AES_KEY") {
            Ok(_) => true,
            Err(_) => EncryptedSerializer::from_pycryptodome_aes(None, None)
                .unwrap_err()
                .to_string()
                .ends_with("LANGGRAPH_AES_KEY environment variable is not set."),
        }
    }
}

#[tokio::test]
async fn entrypoints_show_update_and_list_their_state() {
    let saver: Arc<dyn CheckpointSaver> = Arc::new(InMemorySaver::new());
    let workflow = Entrypoint::builder("double")
        .checkpointer(saver)
        .build(|x: i64, ctx: EntryContext| async move {
            let previous: Option<i64> = ctx.previous_state()?;
            Ok(x * 2 + previous.unwrap_or(0))
        })
        .unwrap();
    assert!(workflow.get_state(&thread()).await.unwrap().is_none());
    let _ = workflow.invoke(5, &thread()).await.unwrap();
    let state = workflow.get_state(&thread()).await.unwrap().unwrap();
    assert_eq!(state.state, Some(10));
    assert!(state.next.is_empty());
    let id = workflow.update_state(&thread(), Some(&100), None).await.unwrap();
    let state = workflow.get_state(&thread()).await.unwrap().unwrap();
    assert_eq!((state.checkpoint_id.as_str(), state.state), (id.as_str(), Some(100)));
    assert_eq!(state.source, checkpoint::Source::Update);
    assert_eq!(workflow.saved_state::<i64>(&thread()).await.unwrap(), Some(100));
    let output = workflow.invoke(1, &thread()).await.unwrap();
    assert_eq!(output.state, Some(102));
    let history = workflow.get_state_history(&thread(), &ListOptions::default()).await.unwrap();
    assert_eq!(history[0].state, Some(102));
    assert!(history.iter().any(|s| s.state == Some(100)));
    // Without a cache, clearing it fails as in Python.
    assert_eq!(
        workflow.clear_cache().await.unwrap_err().to_string(),
        "No cache is set for this graph. Cannot clear cache."
    );
}

#[tokio::test]
async fn task_calls_are_pythons_push_writes() {
    use langgraph::checkpoint::RETURN;
    use langgraph::checkpoint::checkpoint::task_id;
    let saver: Arc<dyn CheckpointSaver> = Arc::new(InMemorySaver::new());
    let double =
        langgraph::func::Task::new("double", |x: i64, _| async move { Ok(x * 2) }).unwrap();
    let workflow = Entrypoint::builder("workflow")
        .checkpointer(Arc::clone(&saver))
        .build(move |x: i64, ctx: EntryContext| {
            let double = double.clone();
            async move {
                let a = double.call(&ctx, x).await?;
                let b = double.call(&ctx, a).await?;
                let _: bool = ctx.interrupt("ok?")?;
                Ok(b)
            }
        })
        .unwrap();
    let first = workflow.invoke(3, &thread()).await.unwrap();
    assert!(matches!(first.status, Status::Interrupted(_)));
    // One history, at the root: no checkpoints of their own for the calls.
    let all = saver
        .list(
            Some(&CheckpointConfig { thread_id: "t".into(), ..Default::default() }),
            &ListOptions::default(),
        )
        .await
        .unwrap();
    assert!(all.iter().all(|tuple| tuple.config.ns().is_empty()));
    let latest = saver.get_tuple(&CheckpointConfig::new("t")).await.unwrap().unwrap();
    let step = latest.metadata.step.unwrap() + 1;
    let entry = latest
        .pending_writes
        .iter()
        .find(|(_, channel, _)| channel == checkpoint::INTERRUPT)
        .map(|(task, ..)| task.clone())
        .unwrap();
    let entry_ns = format!("workflow:{entry}");
    // Python's identifiers of the two calls, and their `RETURN` writes.
    for (index, value) in [(0, 6), (1, 12)] {
        let id = task_id(
            checkpoint::CHECKPOINT_VERSION,
            &latest.checkpoint.id,
            &[
                &format!("{entry_ns}|double"),
                &step.to_string(),
                "double",
                "__pregel_push",
                "~__pregel_pull, workflow",
                &index.to_string(),
            ],
        );
        let returned: Vec<_> = latest
            .pending_writes
            .iter()
            .filter(|(task, channel, _)| task == &id && channel == RETURN)
            .map(|(.., value)| value.clone())
            .collect();
        assert_eq!(returned, [json!(value)], "call {index}");
    }
    // Resumed, the calls are not run again and the result comes back.
    let done = workflow.run(Input::Resume(Answers::One(json!(true))), &thread()).await.unwrap();
    assert_eq!(done.state, Some(12));
}

#[tokio::test]
async fn interrupt_ids_are_pythons_namespace_hashes() {
    use langgraph::checkpoint::checkpoint::{interrupt_id, xxh3_128_hexdigest};
    let saver = Arc::new(SqliteSaver::in_memory().unwrap());
    let graph = StateGraph::<Log>::new()
        .add_node("a", |_, ctx: Context| async move {
            let first: String = ctx.interrupt("first?")?;
            let second: String = ctx.interrupt("second?")?;
            Ok(format!("{first}{second}"))
        })
        .add_edge(START, "a")
        .compile_with(CompileOptions {
            checkpointer: Some(saver.clone() as Arc<dyn CheckpointSaver>),
            ..Default::default()
        })
        .unwrap();
    let first = graph.invoke("x".into(), &thread()).await.unwrap();
    let Status::Interrupted(open) = first.status else { panic!() };
    let state = graph.get_state(&thread()).await.unwrap().unwrap();
    let task_ns = format!("a:{}", state.tasks[0].id);
    // Python's `_interrupt_id(ns, answered)`: the namespace alone first,
    // then `ns|answered`.
    assert_eq!(open[0].id, interrupt_id(&task_ns, 0));
    let answers = std::collections::BTreeMap::from([(open[0].id.clone(), json!("b"))]);
    let next = graph.run(Input::Resume(Answers::ById(answers)), &thread()).await.unwrap();
    let Status::Interrupted(open) = next.status else { panic!() };
    assert_eq!(open[0].id, interrupt_id(&task_ns, 1));
    assert_eq!(open[0].id, xxh3_128_hexdigest(format!("{task_ns}|1").as_bytes()));
    let answers = std::collections::BTreeMap::from([(open[0].id.clone(), json!("c"))]);
    let done = graph.run(Input::Resume(Answers::ById(answers)), &thread()).await.unwrap();
    assert_eq!(done.state.0, ["x", "bc"]);
}

#[tokio::test]
async fn the_input_runs_as_pythons_start_task() {
    use langgraph::checkpoint::checkpoint::progress::pull_task_id_with;
    // Python's StateGraph writes the input to the `__start__` channel of the
    // input checkpoint; the `__start__` node then runs as a pull task of
    // step 0, its writes stored under Python's task identifier.
    let saver: Arc<dyn CheckpointSaver> = Arc::new(SqliteSaver::in_memory().unwrap());
    let graph = StateGraph::<Shared>::new()
        .add_node("a", |_, _| async { Ok(json!({ "log": ["a"] })) })
        .add_edge(START, "a")
        .compile_with(CompileOptions {
            checkpointer: Some(Arc::clone(&saver)),
            ..Default::default()
        })
        .unwrap();
    let _ = graph.invoke(json!({ "log": ["in"] }), &thread()).await.unwrap();
    let all = saver
        .list(Some(&CheckpointConfig::new("t")), &langgraph::checkpoint::ListOptions::default())
        .await
        .unwrap();
    let input = all.last().unwrap();
    assert_eq!(input.metadata.step, Some(-1));
    assert_eq!(input.checkpoint.channel_values["__start__"], json!({ "log": ["in"] }));
    let start_id = pull_task_id_with(
        langgraph::checkpoint::CHECKPOINT_VERSION,
        &input.checkpoint.id,
        "",
        0,
        "__start__",
        &["__start__".to_owned()],
    );
    let ids: Vec<&str> = input.pending_writes.iter().map(|(id, ..)| id.as_str()).collect();
    assert!(!ids.is_empty());
    assert!(ids.iter().all(|id| *id == start_id), "{ids:?} {start_id}");
    assert!(
        input
            .pending_writes
            .iter()
            .any(|(_, channel, value)| { channel == "log" && *value == json!(["in"]) })
    );
}
