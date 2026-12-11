//! Checkpoints as Python LangGraph writes them: steps, metadata, channels,
//! pending writes, history filters, and cache keys.

#![allow(clippy::unwrap_used)]

use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use langchain_core::Result;
use langgraph::checkpoint::{CheckpointSaver, InMemorySaver, Source};
use langgraph::*;
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value, json};

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
struct Log(Vec<String>);

impl State for Log {
    type Update = String;

    fn apply(&mut self, update: String) -> Result<()> {
        self.0.push(update);
        Ok(())
    }
}

fn with(saver: &Arc<InMemorySaver>) -> CompileOptions {
    CompileOptions { checkpointer: Some(saver.clone()), ..Default::default() }
}

fn chain(saver: &Arc<InMemorySaver>) -> Graph<Log> {
    StateGraph::<Log>::new()
        .add_node("a", |_, _| async { Ok("a".to_owned()) })
        .add_node("b", |_, ctx: Context| async move { ctx.interrupt::<String>("name?") })
        .add_edge(START, "a")
        .add_edge("a", "b")
        .compile_with(with(saver))
        .unwrap()
}

#[tokio::test]
async fn snapshots_carry_python_metadata_configs_and_tasks() {
    let saver = Arc::new(InMemorySaver::new());
    let graph = chain(&saver);
    let config = RunConfig::thread("t").unwrap().with_metadata("user", "u1");
    let _ = graph.invoke("in".into(), &config).await.unwrap();

    let history = graph.history(&config, 10).await.unwrap();
    let steps: Vec<i64> = history.iter().map(|snapshot| snapshot.step).collect();
    assert_eq!(steps, [1, 0, -1]);
    let sources: Vec<Source> = history.iter().map(|snapshot| snapshot.source).collect();
    assert_eq!(sources, [Source::Loop, Source::Loop, Source::Input]);

    let input = &history[2];
    assert_eq!(input.next, ["__start__"]);
    assert!(input.state.0.is_empty());
    assert!(input.parent_config.is_none());
    assert_eq!(input.tasks[0].name, "__start__");
    // The `__start__` task finished: its result is the input.
    assert!(input.tasks[0].result.is_some());

    let latest = &history[0];
    assert_eq!(latest.state.0, ["in", "a"]);
    assert_eq!(latest.next, ["b"]);
    assert_eq!(latest.config.thread_id, "t");
    assert_eq!(latest.config.checkpoint_id.as_ref(), Some(&latest.checkpoint_id));
    assert_eq!(
        latest.parent_config.as_ref().and_then(|c| c.checkpoint_id.as_ref()),
        Some(&history[1].checkpoint_id)
    );
    let created_at = latest.created_at.clone().unwrap();
    assert!(created_at.ends_with("+00:00"), "{created_at}");
    let metadata = latest.metadata.clone().unwrap();
    assert_eq!(metadata.source, Some(Source::Loop));
    assert_eq!(metadata.step, Some(1));
    assert_eq!(metadata.extra.get("user"), Some(&json!("u1")));
    assert!(metadata.parents.as_ref().is_some_and(|parents| parents.is_empty()));
    let task = &latest.tasks[0];
    assert_eq!((task.name.as_str(), task.path.as_str()), ("b", "~__pregel_pull, b"));
    assert_eq!(task.interrupts.len(), 1);
    assert_eq!(task.interrupts[0].value, json!("name?"));
    assert!(task.result.is_none() && task.error.is_none());
    // Identifiers increase with time, so they sort like the history.
    assert!(history[0].checkpoint_id > history[1].checkpoint_id);
}

#[tokio::test]
async fn the_saved_layout_is_python_v4() {
    let saver = Arc::new(InMemorySaver::new());
    let graph = chain(&saver);
    let config = RunConfig::thread("t").unwrap();
    let _ = graph.invoke("in".into(), &config).await.unwrap();

    let all = saver.list(None, &ListOptions::default()).await.unwrap();
    assert_eq!(all.len(), 3);
    let (latest, input) = (&all[0], &all[2]);
    assert_eq!(input.checkpoint.v, 4);
    assert_eq!(input.checkpoint.channel_values["__start__"], json!("in"));
    assert_eq!(latest.checkpoint.channel_values["__root__"], json!(["in", "a"]));
    assert_eq!(latest.checkpoint.channel_values["branch:to:b"], Value::Null);
    // The interrupt of `b` is a pending write of the latest checkpoint.
    let channels: Vec<&str> =
        latest.pending_writes.iter().map(|(_, channel, _)| channel.as_str()).collect();
    assert_eq!(channels, ["__interrupt__"]);
    // `a` wrote its update to the checkpoint before. Its edge is followed
    // when the step ends, not written with it.
    let middle: Vec<(&str, &Value)> =
        all[1].pending_writes.iter().map(|(_, channel, value)| (channel.as_str(), value)).collect();
    assert_eq!(middle, [("__root__", &json!("a"))]);
    for version in latest.checkpoint.channel_versions.values() {
        // Python: `f"{counter:032}.{random.random():016}"`.
        let (counter, random) = version.split_once('.').unwrap();
        assert_eq!(counter.len(), 32, "{version}");
        assert!(random.parse::<f64>().is_ok_and(|r| (0.0..1.0).contains(&r)), "{version}");
    }
    assert!(latest.checkpoint.versions_seen.contains_key("a"));
}

#[tokio::test]
async fn versions_are_global_and_seen_only_for_triggers_as_python() {
    let saver = Arc::new(InMemorySaver::new());
    let graph = chain(&saver);
    let config = RunConfig::thread("t").unwrap();
    let _ = graph.invoke("in".into(), &config).await.unwrap();
    let all = saver.list(None, &ListOptions::default()).await.unwrap();
    let counter = |version: &str| version.split_once('.').unwrap().0.parse::<u64>().unwrap();
    let counters = |versions: &checkpoint::ChannelVersions| -> Vec<(String, u64)> {
        versions.iter().map(|(channel, version)| (channel.clone(), counter(version))).collect()
    };
    // Python's `apply_writes`: what a step changes gets the version after
    // the highest of all channels; a node records the versions of its
    // trigger channels only, and the input task `__input__` records none.
    let latest = &all[0].checkpoint;
    assert_eq!(
        counters(&latest.channel_versions),
        [
            ("__root__".to_owned(), 3),
            ("__start__".to_owned(), 2),
            ("branch:to:a".to_owned(), 3),
            ("branch:to:b".to_owned(), 3),
        ]
    );
    let seen: Vec<(String, Vec<(String, u64)>)> = latest
        .versions_seen
        .iter()
        .map(|(node, versions)| (node.clone(), counters(versions)))
        .collect();
    assert_eq!(
        seen,
        [
            ("__input__".to_owned(), vec![]),
            ("__start__".to_owned(), vec![("__start__".to_owned(), 1)]),
            ("a".to_owned(), vec![("branch:to:a".to_owned(), 2)]),
        ]
    );
}

#[tokio::test]
async fn history_filters_by_metadata_and_position() {
    let saver = Arc::new(InMemorySaver::new());
    let graph = chain(&saver);
    let config = RunConfig::thread("t").unwrap();
    let _ = graph.invoke("in".into(), &config).await.unwrap();

    let filter: Map<String, Value> = [("source".to_owned(), json!("input"))].into_iter().collect();
    let options = ListOptions { filter: Some(filter), ..ListOptions::default() };
    let inputs = graph.get_state_history(&config, &options).await.unwrap();
    assert_eq!(inputs.len(), 1);
    assert_eq!(inputs[0].step, -1);

    let all = graph.history(&config, 10).await.unwrap();
    let before = ListOptions {
        before: Some(all[0].config.clone()),
        limit: Some(1),
        ..ListOptions::default()
    };
    let older = graph.get_state_history(&config, &before).await.unwrap();
    assert_eq!(older.len(), 1);
    assert_eq!(older[0].checkpoint_id, all[1].checkpoint_id);
}

#[tokio::test]
async fn subgraph_checkpoints_name_their_parents() {
    let saver = Arc::new(InMemorySaver::new());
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
        .compile_with(with(&saver))
        .unwrap();
    let config = RunConfig::thread("t").unwrap();
    let _ = graph.invoke("in".into(), &config).await.unwrap();

    let all = saver.list(None, &ListOptions::default()).await.unwrap();
    let nested: Vec<_> = all
        .iter()
        .filter(|tuple| !tuple.config.checkpoint_ns.as_deref().unwrap_or("").is_empty())
        .collect();
    assert!(!nested.is_empty());
    let root_ids: Vec<&String> = all
        .iter()
        .filter(|tuple| tuple.config.checkpoint_ns.as_deref().unwrap_or("").is_empty())
        .filter_map(|tuple| tuple.config.checkpoint_id.as_ref())
        .collect();
    for tuple in nested {
        let parents = tuple.metadata.parents.as_ref().unwrap();
        let parent = parents.get("").unwrap();
        assert!(root_ids.contains(&parent), "{parents:?}");
    }
}

#[tokio::test]
async fn resuming_does_not_repeat_finished_tasks() {
    let saver = Arc::new(InMemorySaver::new());
    let runs = Arc::new(AtomicUsize::new(0));
    let counter = Arc::clone(&runs);
    let graph = StateGraph::<Log>::new()
        .add_node("count", move |_, _| {
            counter.fetch_add(1, Ordering::SeqCst);
            async { Ok("counted".to_owned()) }
        })
        .add_node("ask", |_, ctx: Context| async move { ctx.interrupt::<String>("?") })
        .add_edge(START, "count")
        .add_edge(START, "ask")
        .compile_with(with(&saver))
        .unwrap();
    let config = RunConfig::thread("t").unwrap();
    let first = graph.invoke("in".into(), &config).await.unwrap();
    assert!(matches!(first.status, Status::Interrupted(_)));
    let saved = graph.get_state(&config).await.unwrap().unwrap();
    let count = saved.tasks.iter().find(|task| task.name == "count").unwrap();
    assert!(count.result.is_some());
    let done = graph.run(Input::Resume(Answers::One(json!("ok"))), &config).await.unwrap();
    assert_eq!(done.state.0, ["in", "ok", "counted"]);
    assert_eq!(runs.load(Ordering::SeqCst), 1);
}

#[tokio::test]
async fn cache_keys_come_from_the_key_function() {
    let calls = Arc::new(AtomicUsize::new(0));
    let counter = Arc::clone(&calls);
    // Every input gets the same key, so the second run is served from the cache.
    let policy = CachePolicy::new().with_key_func(|_input: &Value| "same".to_owned());
    let graph = StateGraph::<Log>::new()
        .add_node_with("slow", NodeOptions::new().cache(policy), move |_, _| {
            counter.fetch_add(1, Ordering::SeqCst);
            async { Ok("computed".to_owned()) }
        })
        .add_edge(START, "slow")
        .compile_with(CompileOptions {
            cache: Some(Arc::new(InMemoryCache::new())),
            ..Default::default()
        })
        .unwrap();
    for input in ["x", "y"] {
        let output = graph.invoke(input.into(), &RunConfig::default()).await.unwrap();
        assert_eq!(output.state.0, [input, "computed"]);
    }
    assert_eq!(calls.load(Ordering::SeqCst), 1);
}

#[tokio::test]
async fn a_node_run_by_send_records_no_versions_as_python() {
    let saver = Arc::new(InMemorySaver::new());
    // `work` runs pulled by its edge, then once more by a `Send`.
    let graph = StateGraph::<Log>::new()
        .add_node("fan", |_, _| async { Ok(Command::<String>::goto(Goto::send("work", ["x"])?)) })
        .add_node("work", |_, _| async { Ok("worked".to_owned()) })
        .add_edge(START, "work")
        .add_conditional_edges(
            "work",
            |state: &Log| if state.0.len() < 3 { "fan" } else { END },
            ["fan", END],
        )
        .compile_with(with(&saver))
        .unwrap();
    let config = RunConfig::thread("t").unwrap();
    let out = graph.invoke("in".into(), &config).await.unwrap();
    assert_eq!(out.state.0, ["in", "worked", "worked"]);
    let all = saver.list(None, &ListOptions::default()).await.unwrap();
    let seen = &all[0].checkpoint.versions_seen;
    let counter = |node: &str, channel: &str| {
        seen[node][channel].split_once('.').unwrap().0.parse::<u64>().unwrap()
    };
    // Python: a push task's only trigger is `__pregel_push`, which has no
    // version, so the `Send` run leaves what the pulled run recorded.
    assert_eq!(seen["work"].keys().collect::<Vec<_>>(), ["branch:to:work"]);
    assert_eq!(counter("work", "branch:to:work"), 2);
    assert_eq!(counter("fan", "branch:to:fan"), 3);
}
