//! How checkpoints store delta channels, task identifiers derived as
//! Python derives them, and `update_state` as Python's.

#![allow(clippy::unwrap_used, clippy::panic)]

use std::sync::Arc;

use langchain_core::Result;
use langgraph::channels::DeltaChannel;
use langgraph::checkpoint::checkpoint::progress::{
    error_handler_task_id, pull_task_id, pull_task_id_with, push_task_id, update_task_id,
};
use langgraph::checkpoint::{CheckpointTuple, Source};
use langgraph::*;
use langgraph_checkpoint_sqlite::SqliteSaver;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
struct Items {
    items: Vec<i64>,
    #[serde(default)]
    note: String,
}

fn append(state: Value, writes: Vec<Value>) -> Result<Value> {
    let mut items = state.as_array().cloned().unwrap_or_default();
    for write in writes {
        match write {
            Value::Array(more) => items.extend(more),
            other => items.push(other),
        }
    }
    Ok(Value::Array(items))
}

impl State for Items {
    type Update = Value;

    fn schema() -> Option<StateSchema> {
        let delta = DeltaChannel::new(append, json!([])).with_snapshot_frequency(2).unwrap();
        Some(StateSchema::new().channel("items", delta))
    }
}

fn options(saver: Arc<dyn CheckpointSaver>) -> CompileOptions {
    CompileOptions { checkpointer: Some(saver), ..Default::default() }
}

fn thread() -> RunConfig {
    RunConfig::thread("t").unwrap()
}

/// `START -> add -> END`, `add` appending one more item.
fn adder(saver: Arc<dyn CheckpointSaver>) -> Graph<Items> {
    StateGraph::<Items>::new()
        .add_node("add", |state: Arc<Items>, _| async move {
            Ok(json!({ "items": [state.items.len() + 1] }))
        })
        .add_edge(START, "add")
        .compile_with(options(saver))
        .unwrap()
}

/// The checkpoints of the thread, oldest first.
async fn checkpoints(saver: &dyn CheckpointSaver) -> Vec<CheckpointTuple> {
    let mut all =
        saver.list(Some(&CheckpointConfig::new("t")), &ListOptions::default()).await.unwrap();
    all.reverse();
    all
}

fn counters(tuple: &CheckpointTuple) -> Option<Value> {
    tuple.metadata.extra.get("counters_since_delta_snapshot").cloned()
}

async fn snapshots_on_cadence(saver: Arc<dyn CheckpointSaver>) {
    let graph = adder(Arc::clone(&saver));
    for _ in 0..3 {
        let _ = graph.invoke(json!({}), &thread()).await.unwrap();
    }
    let all = checkpoints(&*saver).await;
    assert_eq!(all.len(), 9);
    let stored: Vec<Option<Value>> =
        all.iter().map(|t| t.checkpoint.channel_values.get("items").cloned()).collect();
    let snapshot = Some(json!({"__delta_snapshot__": [1, 2]}));
    // The second update snapshots; later checkpoints keep the stored value
    // until the channel is written again.
    assert_eq!(
        stored,
        [None, None, None, None, None, snapshot.clone(), snapshot.clone(), snapshot, None]
    );
    let counts: Vec<Option<Value>> = all.iter().map(counters).collect();
    assert_eq!(
        counts,
        [
            Some(json!({"items": [0, 1]})),
            Some(json!({"items": [0, 2]})),
            Some(json!({"items": [1, 3]})),
            Some(json!({"items": [1, 4]})),
            Some(json!({"items": [1, 5]})),
            None,
            Some(json!({"items": [0, 1]})),
            Some(json!({"items": [0, 2]})),
            Some(json!({"items": [1, 3]})),
        ]
    );
    // Only written channels have a version.
    assert!(!all[1].checkpoint.channel_versions.contains_key("items"));
    assert!(all[2].checkpoint.channel_versions.contains_key("items"));
    // Every checkpoint reads back its value, rebuilt from the writes.
    let state = graph.get_state(&thread()).await.unwrap().unwrap();
    assert_eq!(state.state.items, [1, 2, 3]);
    let history = graph.history(&thread(), 100).await.unwrap();
    let items: Vec<Vec<i64>> = history.iter().rev().map(|s| s.state.items.clone()).collect();
    let expected: Vec<Vec<i64>> = vec![
        vec![],
        vec![],
        vec![1],
        vec![1],
        vec![1],
        vec![1, 2],
        vec![1, 2],
        vec![1, 2],
        vec![1, 2, 3],
    ];
    assert_eq!(items, expected);
}

#[tokio::test]
async fn delta_channels_snapshot_on_cadence_in_memory() {
    snapshots_on_cadence(Arc::new(InMemorySaver::new())).await;
}

#[tokio::test]
async fn delta_channels_snapshot_on_cadence_in_sqlite() {
    snapshots_on_cadence(Arc::new(SqliteSaver::in_memory().unwrap())).await;
}

#[tokio::test]
async fn an_overwrite_snapshots_at_once() {
    let saver: Arc<dyn CheckpointSaver> = Arc::new(InMemorySaver::new());
    let graph = StateGraph::<Items>::new()
        .add_node("reset", |_, _| async { Ok(json!({ "items": {"__overwrite__": [7]} })) })
        .add_edge(START, "reset")
        .compile_with(options(Arc::clone(&saver)))
        .unwrap();
    let _ = graph.invoke(json!({ "items": [1] }), &thread()).await.unwrap();
    let all = checkpoints(&*saver).await;
    let last = all.last().unwrap();
    assert_eq!(last.checkpoint.channel_values["items"], json!({"__delta_snapshot__": [7]}));
    assert_eq!(counters(last), None);
    // The input's write is replayed for the step before.
    let at = thread().at_checkpoint(&all[1].checkpoint.id);
    assert_eq!(graph.get_state(&at).await.unwrap().unwrap().state.items, [1]);
}

#[tokio::test]
async fn a_fork_snapshots_what_its_parent_s_writes_touch() {
    let saver: Arc<dyn CheckpointSaver> = Arc::new(InMemorySaver::new());
    let graph = adder(Arc::clone(&saver));
    let _ = graph.invoke(json!({}), &thread()).await.unwrap();
    let _ = graph.invoke(json!({}), &thread()).await.unwrap();
    let all = checkpoints(&*saver).await;
    // Updating the checkpoint before the second `add` runs: the thread has
    // moved past it, so the update's writes are not stored on it.
    let before_add = &all[4];
    assert_eq!(before_add.checkpoint.channel_values.get("items"), None);
    let at = thread().at_checkpoint(&before_add.checkpoint.id);
    graph.update_state(&at, json!({ "items": [10] }), Some("add")).await.unwrap();
    let state = graph.get_state(&thread()).await.unwrap().unwrap();
    assert_eq!(state.state.items, [1, 10]);
    let latest = saver.get_tuple(&CheckpointConfig::new("t")).await.unwrap().unwrap();
    assert_eq!(latest.checkpoint.channel_values["items"], json!({"__delta_snapshot__": [1, 10]}));
    let reread = saver.get_tuple(&before_add.config).await.unwrap().unwrap();
    assert_eq!(reread.pending_writes, before_add.pending_writes);
    // The original branch still reads its own writes.
    let original = thread().at_checkpoint(&all[5].checkpoint.id);
    assert_eq!(graph.get_state(&original).await.unwrap().unwrap().state.items, [1, 2]);
    // Running again from the old checkpoint forks: the fork snapshots.
    let output = graph.run(Input::Continue, &at).await.unwrap();
    assert_eq!(output.state.items, [1, 2]);
    let fork = checkpoints(&*saver)
        .await
        .into_iter()
        .find(|t| t.metadata.source == Some(Source::Fork))
        .unwrap();
    assert_eq!(fork.checkpoint.channel_values["items"], json!({"__delta_snapshot__": [1]}));
}

#[tokio::test]
async fn exit_durability_stores_snapshots_of_what_the_run_wrote() {
    let saver: Arc<dyn CheckpointSaver> = Arc::new(InMemorySaver::new());
    let graph = adder(Arc::clone(&saver));
    let config = thread().with_durability(Durability::Exit);
    let _ = graph.invoke(json!({}), &config).await.unwrap();
    let _ = graph.invoke(json!({}), &config).await.unwrap();
    let _ = graph.invoke(json!({}), &config).await.unwrap();
    // Python's `_put_exit_delta_writes`: one checkpoint per run; what a
    // run wrote to a delta channel its checkpoint does not snapshot is
    // stored on the checkpoint it started from, or on an empty one made
    // for the first run (`{"step": -2}`).
    let all = checkpoints(&*saver).await;
    assert_eq!(all.len(), 4);
    let (stub, first, second, third) = (&all[0], &all[1], &all[2], &all[3]);
    assert_eq!(stub.metadata.step, Some(-2));
    assert!(stub.checkpoint.channel_values.is_empty());
    let anchored: Vec<_> =
        stub.pending_writes.iter().map(|(t, c, v)| (t.clone(), c.clone(), v.clone())).collect();
    assert_eq!(anchored.len(), 1);
    assert_eq!((anchored[0].1.as_str(), anchored[0].2.clone()), ("items", json!([1])));
    assert!(anchored[0].0.starts_with("ffffffff-0000-0001-"), "{}", anchored[0].0);
    assert_eq!(
        first.parent_config.as_ref().unwrap().checkpoint_id.as_ref(),
        Some(&stub.checkpoint.id)
    );
    assert!(!first.checkpoint.channel_values.contains_key("items"));
    // The second run's update is due: it snapshots, nothing is anchored.
    assert_eq!(second.checkpoint.channel_values["items"], json!({"__delta_snapshot__": [1, 2]}));
    assert!(first.pending_writes.iter().all(|(_, channel, _)| channel != "items"));
    // The third is anchored on the second.
    assert!(!third.checkpoint.channel_values.contains_key("items"));
    let on_second: Vec<_> = second
        .pending_writes
        .iter()
        .filter(|(_, c, _)| c == "items")
        .map(|(.., v)| v.clone())
        .collect();
    assert_eq!(on_second, [json!([3])]);
    // The counters of the steps of the run, as a run that stores them all.
    assert_eq!(counters(third), Some(json!({"items": [1, 3]})));
    assert_eq!(graph.get_state(&thread()).await.unwrap().unwrap().state.items, [1, 2, 3]);
}

#[tokio::test]
async fn a_saver_is_needed_to_rebuild_a_delta_channel() {
    let saver: Arc<dyn CheckpointSaver> = Arc::new(InMemorySaver::new());
    let _ = adder(Arc::clone(&saver)).invoke(json!({}), &thread()).await.unwrap();
    // The values of a fresh thread with an update are snapshots.
    let other = RunConfig::thread("fresh").unwrap();
    adder(Arc::clone(&saver))
        .update_state(&other, json!({ "items": [5] }), Some("add"))
        .await
        .unwrap();
    let fresh = saver.get_tuple(&CheckpointConfig::new("fresh")).await.unwrap().unwrap();
    assert_eq!(fresh.checkpoint.channel_values["items"], json!({"__delta_snapshot__": [5]}));
    assert_eq!(counters(&fresh), None);
}

// --- task identifiers -------------------------------------------------------

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
struct Log(Vec<String>);

impl State for Log {
    type Update = String;

    fn apply(&mut self, update: String) -> Result<()> {
        self.0.push(update);
        Ok(())
    }
}

fn log_options(saver: &Arc<dyn CheckpointSaver>, before: &[&str]) -> CompileOptions {
    CompileOptions {
        checkpointer: Some(Arc::clone(saver)),
        interrupt_before: before.iter().map(|node| (*node).to_owned()).collect(),
        ..Default::default()
    }
}

fn memory() -> Arc<dyn CheckpointSaver> {
    Arc::new(InMemorySaver::new())
}

#[tokio::test]
async fn task_ids_are_derived_as_in_python() {
    let graph = StateGraph::<Log>::new()
        .add_node("a", |_, _| async { Ok("a".to_owned()) })
        .add_node("b", |_, _| async { Ok("b".to_owned()) })
        .add_node("c", |_, _| async { Ok("c".to_owned()) })
        .add_edge(START, "a")
        .add_edge(START, "b")
        .add_join(["a", "b"], "c")
        .compile_with(log_options(&memory(), &["c"]))
        .unwrap();
    let _ = graph.invoke("x".into(), &thread()).await.unwrap();
    let history = graph.history(&thread(), 10).await.unwrap();
    // The input step: Python's `__start__` task, triggered by `__start__`.
    let input = history.iter().find(|s| s.step == -1).unwrap();
    assert_eq!(input.tasks[0].id, pull_task_id(&input.checkpoint_id, "", 0, START));
    let first = history.iter().find(|s| s.step == 0).unwrap();
    let ids: Vec<&str> = first.tasks.iter().map(|t| t.id.as_str()).collect();
    assert_eq!(
        ids,
        [
            pull_task_id(&first.checkpoint_id, "", 1, "a"),
            pull_task_id(&first.checkpoint_id, "", 1, "b")
        ]
    );
    // A node joined into is also triggered by the join's channel.
    let state = graph.get_state(&thread()).await.unwrap().unwrap();
    assert_eq!(state.next, ["c"]);
    let triggers = ["branch:to:c".to_owned(), "join:a+b:c".to_owned()];
    assert_eq!(
        state.tasks[0].id,
        pull_task_id_with(4, &state.checkpoint_id, "", state.step + 1, "c", &triggers)
    );
}

#[tokio::test]
async fn sends_and_updates_get_python_ids() {
    let saver = memory();
    let graph = StateGraph::<Log>::new()
        .add_node("fan", |_, _| async {
            Ok(Command::update("fan".to_owned())
                .then(vec![Goto::send("w", "1")?, Goto::send("w", "2")?]))
        })
        .add_node("w", |_, _| async { Ok("w".to_owned()) })
        .add_edge(START, "fan")
        .compile_with(log_options(&saver, &["w"]))
        .unwrap();
    let _ = graph.invoke("x".into(), &thread()).await.unwrap();
    let state = graph.get_state(&thread()).await.unwrap().unwrap();
    let ids: Vec<&str> = state.tasks.iter().map(|t| t.id.as_str()).collect();
    let step = state.step + 1;
    assert_eq!(
        ids,
        [
            push_task_id(&state.checkpoint_id, "", step, "w", 0),
            push_task_id(&state.checkpoint_id, "", step, "w", 1)
        ]
    );
    // An update for a node not scheduled is saved under Python's
    // `uuid5(checkpoint_id, "__interrupt__")`.
    graph.update_state(&thread(), "u".into(), Some("fan")).await.unwrap();
    let updated = saver.get_tuple(&state.config.clone()).await.unwrap().unwrap();
    let writers: Vec<&str> =
        updated.pending_writes.iter().map(|(task, ..)| task.as_str()).collect();
    assert!(writers.contains(&update_task_id(&state.checkpoint_id, 0).as_str()), "{writers:?}");
}

#[tokio::test]
async fn error_handlers_get_python_ids() {
    let recorder = Arc::new(Paths::default());
    let saver: Arc<dyn CheckpointSaver> = recorder.clone();
    let graph = StateGraph::<Log>::new()
        .add_node("boom", |_, _| async {
            Err::<String, _>(langchain_core::Error::Value("no".into()))
        })
        .on_error("boom", |_, _, _| async { Ok("fixed".to_owned()) })
        .add_edge(START, "boom")
        .compile_with(log_options(&saver, &[]))
        .unwrap();
    let output = graph.invoke("x".into(), &thread()).await.unwrap();
    assert!(output.state.0.contains(&"fixed".to_owned()), "{:?}", output.state);
    let history = graph.history(&thread(), 10).await.unwrap();
    let before = history.iter().find(|s| s.next == ["boom"]).unwrap();
    let failed = &before.tasks[0].id;
    let tuple = saver.get_tuple(&before.config).await.unwrap().unwrap();
    let handler = "__error_handler__boom";
    let expected =
        error_handler_task_id(4, &before.checkpoint_id, "", before.step + 1, handler, failed);
    assert!(
        tuple.pending_writes.iter().any(|(task, ..)| *task == expected),
        "{:?}",
        tuple.pending_writes
    );
    // Stored at Python's path of the handler, `(*failed.path[:3],
    // "node_error_handler", False)`.
    let paths = recorder.paths.lock().unwrap().clone();
    let handler_paths: Vec<&String> =
        paths.iter().filter(|(task, _)| *task == expected).map(|(_, path)| path).collect();
    assert!(!handler_paths.is_empty());
    assert!(
        handler_paths
            .iter()
            .all(|path| *path == "~__pregel_pull, boom, node_error_handler, 0000000000"),
        "{handler_paths:?}"
    );
}

/// Keeps the task identifier and path of every `put_writes`.
#[derive(Default)]
struct Paths {
    inner: InMemorySaver,
    paths: std::sync::Mutex<Vec<(String, String)>>,
}

#[async_trait::async_trait]
impl CheckpointSaver for Paths {
    async fn put(
        &self,
        config: &CheckpointConfig,
        checkpoint: &langgraph::checkpoint::Checkpoint,
        metadata: &langgraph::checkpoint::CheckpointMetadata,
        new_versions: &langgraph::checkpoint::ChannelVersions,
    ) -> Result<CheckpointConfig> {
        self.inner.put(config, checkpoint, metadata, new_versions).await
    }

    async fn put_writes(
        &self,
        config: &CheckpointConfig,
        writes: &[(String, Value)],
        task_id: &str,
        task_path: &str,
    ) -> Result<()> {
        self.paths.lock().unwrap().push((task_id.to_owned(), task_path.to_owned()));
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

// --- update_state -----------------------------------------------------------

fn chain(saver: &Arc<dyn CheckpointSaver>) -> Graph<Log> {
    StateGraph::<Log>::new()
        .add_node("a", |_, _| async { Ok("a".to_owned()) })
        .add_node("b", |_, _| async { Ok("b".to_owned()) })
        .add_node("c", |_, _| async { Ok("c".to_owned()) })
        .add_edge(START, "a")
        .add_edge("a", "b")
        .compile_with(log_options(saver, &["b", "c"]))
        .unwrap()
}

#[tokio::test]
async fn a_copy_takes_follow_up_updates() {
    let saver = memory();
    let graph = chain(&saver);
    let _ = graph.invoke("x".into(), &thread()).await.unwrap();
    let before = graph.get_state(&thread()).await.unwrap().unwrap();
    assert_eq!(before.next, ["b"]);
    let update = StateUpdate::copy_with(vec![StateUpdate::as_node("from b".to_owned(), "b")]);
    let id = graph.bulk_update_state(&thread(), vec![vec![update]]).await.unwrap();
    let after = graph.get_state(&thread()).await.unwrap().unwrap();
    assert_eq!(after.checkpoint_id, id);
    assert_eq!(after.state.0, ["x", "a", "from b"]);
    assert_eq!(after.source, Source::Update);
    // Its parent is the copy, a sibling of the checkpoint it copied.
    let copy_config = after.parent_config.clone().unwrap();
    let copy = saver.get_tuple(&copy_config).await.unwrap().unwrap();
    assert_eq!(copy.metadata.source, Some(Source::Fork));
    assert_eq!(copy.metadata.step, Some(before.step + 1));
    assert_eq!(copy.parent_config, before.parent_config);
    // The update is saved for the task of `b` scheduled at the copy.
    let copied =
        graph.get_state(&thread().at_checkpoint(&copy.checkpoint.id)).await.unwrap().unwrap();
    let task = &copied.tasks[0];
    assert_eq!(task.name, "b");
    assert!(copy.pending_writes.iter().all(|(id, ..)| *id == task.id));
    assert_eq!(task.result.as_ref().unwrap()["update"], json!("from b"));
}

#[tokio::test]
async fn update_state_takes_a_command() {
    let graph = chain(&memory());
    let _ = graph.invoke("x".into(), &thread()).await.unwrap();
    let command = Command::update("y".to_owned()).then("c");
    graph.update_state_command(&thread(), command, Some("a")).await.unwrap();
    let state = graph.get_state(&thread()).await.unwrap().unwrap();
    assert_eq!(state.state.0, ["x", "a", "y"]);
    assert_eq!(state.next, ["b", "c"]);
}

// --- subgraphs --------------------------------------------------------------

#[tokio::test]
async fn a_subgraph_without_checkpoints_has_no_metadata() {
    let child = StateGraph::<Log>::new()
        .add_node("inner", |_, _| async { Ok("inner".to_owned()) })
        .add_edge(START, "inner")
        .compile()
        .unwrap();
    let parent = StateGraph::<Log>::new()
        .add_subgraph("sub", child)
        .add_edge(START, "sub")
        .compile_with(log_options(&memory(), &["sub"]))
        .unwrap();
    let _ = parent.invoke("x".into(), &thread()).await.unwrap();
    let state = parent.get_state_with(&thread(), true).await.unwrap().unwrap();
    let task = &state.tasks[0];
    let Some(TaskState::Snapshot(sub)) = &task.state else { panic!("{:?}", task.state) };
    assert_eq!(sub.metadata, None);
    assert_eq!(sub.created_at, None);
    assert_eq!(sub.parent_config, None);
    assert_eq!(sub.state, json!({}));
    assert_eq!(sub.config.checkpoint_ns.as_deref(), Some(format!("sub:{}", task.id).as_str()));
    assert_eq!(sub.config.checkpoint_id, None);
    let json = TaskState::Snapshot(sub.clone()).to_json();
    assert_eq!(json["metadata"], Value::Null);
    assert_eq!(json["created_at"], Value::Null);
}

#[tokio::test]
async fn exit_durability_keeps_what_error_handlers_wrote() {
    // Python's `after_tick` keeps every write of the step for the exit
    // anchor, the error handler's included.
    let saver: Arc<dyn CheckpointSaver> = Arc::new(InMemorySaver::new());
    let graph = StateGraph::<Items>::new()
        .add_node("boom", |_: Arc<Items>, _| async {
            Err::<Value, _>(langchain_core::Error::Value("no".into()))
        })
        .on_error("boom", |_, _, _| async { Ok(json!({ "items": [9] })) })
        .add_edge(START, "boom")
        .compile_with(options(Arc::clone(&saver)))
        .unwrap();
    let config = thread().with_durability(Durability::Exit);
    let output = graph.invoke(json!({}), &config).await.unwrap();
    assert_eq!(output.state.items, [9]);
    let all = checkpoints(&*saver).await;
    assert_eq!(all.len(), 2);
    let stub = &all[0];
    assert_eq!(stub.metadata.step, Some(-2));
    let anchored: Vec<_> = stub
        .pending_writes
        .iter()
        .filter(|(_, channel, _)| channel == "items")
        .map(|(id, _, value)| (id.clone(), value.clone()))
        .collect();
    assert_eq!(anchored.len(), 1, "{:?}", stub.pending_writes);
    assert!(anchored[0].0.starts_with("ffffffff-0000-0001-"), "{}", anchored[0].0);
    assert_eq!(anchored[0].1, json!([9]));
    assert_eq!(graph.get_state(&thread()).await.unwrap().unwrap().state.items, [9]);
}
