//! Defaults that follow Python LangGraph: retries, caching, concurrency, durability.

#![allow(clippy::unwrap_used)]

use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Duration;

use futures::StreamExt;
use langchain_core::{Error, Result};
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

/// A graph of one node that always fails with `error`, counting its attempts.
fn failing(options: NodeOptions, error: fn() -> Error) -> (Graph<Log>, Arc<AtomicUsize>) {
    let calls = Arc::new(AtomicUsize::new(0));
    let counter = Arc::clone(&calls);
    let graph = StateGraph::<Log>::new()
        .add_node_with("flaky", options, move |_, _| {
            counter.fetch_add(1, Ordering::SeqCst);
            async move { Err::<String, _>(error()) }
        })
        .add_edge(START, "flaky")
        .compile()
        .unwrap();
    (graph, calls)
}

async fn attempts(options: NodeOptions, error: fn() -> Error) -> usize {
    let (graph, calls) = failing(options, error);
    assert!(graph.invoke("in".into(), &RunConfig::default()).await.is_err());
    calls.load(Ordering::SeqCst)
}

#[tokio::test(start_paused = true)]
async fn retry_policy_has_python_defaults() {
    let policy = RetryPolicy::default();
    assert_eq!(policy.initial_interval, Duration::from_millis(500));
    assert!((policy.backoff_factor - 2.0).abs() < f64::EPSILON);
    assert_eq!(policy.max_interval, Duration::from_secs(128));
    assert_eq!(policy.max_attempts, 3);
    assert!(policy.jitter);

    let retried = NodeOptions::new().retry(RetryPolicy::default());
    // Errors Python retries: three attempts in all.
    assert_eq!(attempts(retried.clone(), || Error::Tool("boom".into())).await, 3);
    // A `ValueError` is not retried.
    assert_eq!(attempts(retried.clone(), || Error::InvalidInput("bad".into())).await, 1);
    // Provider SDK errors are plain exceptions in Python: retried at any status.
    assert_eq!(attempts(retried.clone(), || provider(503)).await, 3);
    assert_eq!(attempts(retried, || provider(429)).await, 3);
    // Without a policy a node runs once.
    assert_eq!(attempts(NodeOptions::new(), || Error::Tool("boom".into())).await, 1);
}

fn provider(status: u16) -> Error {
    Error::Provider {
        provider: "p".into(),
        status: Some(status),
        message: String::new(),
        retryable: true,
        retry_after: None,
    }
}

#[tokio::test(start_paused = true)]
async fn the_first_matching_policy_applies() {
    let tools = RetryPolicy::new()
        .with_max_attempts(2)
        .with_retry_on(|error| matches!(error, Error::Tool(_)));
    let everything = RetryPolicy::new().with_max_attempts(5).with_retry_on(|_| true);
    let options = NodeOptions::new().retry_policies([tools, everything]);
    assert_eq!(attempts(options.clone(), || Error::Tool("boom".into())).await, 2);
    assert_eq!(attempts(options, || Error::InvalidInput("bad".into())).await, 5);
    // Interrupts and handoffs are never retried.
    let always = NodeOptions::new().retry(RetryPolicy::new().with_retry_on(|_| true));
    assert_eq!(attempts(always, || Error::Handoff).await, 1);
}

#[tokio::test(start_paused = true)]
async fn waits_grow_as_in_python() {
    let policy = RetryPolicy::new().with_jitter(false);
    let options = NodeOptions::new().retry(policy.with_max_attempts(4));
    let started = tokio::time::Instant::now();
    assert_eq!(attempts(options, || Error::Tool("boom".into())).await, 4);
    // 0.5 + 1 + 2 seconds.
    assert_eq!(started.elapsed(), Duration::from_millis(3500));
}

fn cached_graph(cache: Option<Arc<dyn Cache>>, calls: &Arc<AtomicUsize>) -> Graph<Log> {
    let counter = Arc::clone(calls);
    StateGraph::<Log>::new()
        .add_node_with("slow", NodeOptions::new().cache(CachePolicy::default()), move |_, _| {
            counter.fetch_add(1, Ordering::SeqCst);
            async { Ok("computed".to_owned()) }
        })
        .add_edge(START, "slow")
        .compile_with(CompileOptions { cache, ..Default::default() })
        .unwrap()
}

#[tokio::test]
async fn nothing_is_cached_without_a_compile_cache() {
    let calls = Arc::new(AtomicUsize::new(0));
    let graph = cached_graph(None, &calls);
    for _ in 0..2 {
        let _ = graph.invoke("same".into(), &RunConfig::default()).await.unwrap();
    }
    assert_eq!(calls.load(Ordering::SeqCst), 2);
    // Python raises `ValueError` without a cache.
    for nodes in [None, Some(&["slow"][..])] {
        let error = graph.clear_cache(nodes).await.unwrap_err();
        assert!(matches!(error, Error::Value(_)));
        assert_eq!(error.to_string(), "No cache is set for this graph. Cannot clear cache.");
    }
}

#[tokio::test]
async fn cached_results_are_marked_in_the_updates_stream() {
    let calls = Arc::new(AtomicUsize::new(0));
    let graph = cached_graph(Some(Arc::new(InMemoryCache::new())), &calls);
    let modes = [StreamMode::Updates, StreamMode::Tasks, StreamMode::Debug];
    let events = |graph: Graph<Log>| async move {
        let items: Vec<_> =
            graph.stream(Input::New("same".into()), RunConfig::default(), &modes).collect().await;
        items
            .into_iter()
            .filter_map(|item| match item.unwrap() {
                StreamItem::Event(event) => Some(match event.kind {
                    EventKind::Update(value) => (event.node, value),
                    EventKind::CachedUpdate(value) => (event.node, json!({ "cached": value })),
                    EventKind::TaskStart(_) => (event.node, json!("started")),
                    EventKind::TaskResult(_) => (event.node, json!("ended")),
                    EventKind::Debug(debug) if debug.kind == "task" => {
                        (event.node, json!("debug start"))
                    }
                    EventKind::Debug(debug) if debug.kind == "task_result" => {
                        (event.node, json!("debug result"))
                    }
                    _ => return None,
                }),
                StreamItem::Output(_) => None,
            })
            .collect::<Vec<(String, Value)>>()
    };
    let first = events(graph.clone()).await;
    assert_eq!(
        first,
        [
            ("slow".to_owned(), json!("started")),
            ("slow".to_owned(), json!("debug start")),
            ("slow".to_owned(), json!("computed")),
            ("slow".to_owned(), json!("ended")),
            ("slow".to_owned(), json!("debug result")),
        ]
    );
    // Python: one chunk `{"slow": ..., "__metadata__": {"cached": True}}`;
    // the task is reported as it starts, but has no result event.
    let second = events(graph).await;
    assert_eq!(
        second,
        [
            ("slow".to_owned(), json!("started")),
            ("slow".to_owned(), json!("debug start")),
            ("slow".to_owned(), json!({ "cached": "computed" })),
        ]
    );
    assert_eq!(calls.load(Ordering::SeqCst), 1);
}

#[tokio::test]
async fn nodes_of_a_step_are_not_limited_by_default() {
    // Every node waits for all others; a limit below 100 would never finish.
    let barrier = Arc::new(tokio::sync::Barrier::new(100));
    let mut graph = StateGraph::<Log>::new();
    for index in 0..100 {
        let name = format!("n{index}");
        let barrier = Arc::clone(&barrier);
        graph = graph
            .add_node(name.clone(), move |_, _| {
                let barrier = Arc::clone(&barrier);
                async move {
                    barrier.wait().await;
                    Ok("done".to_owned())
                }
            })
            .add_edge(START, &name);
    }
    let graph = graph.compile().unwrap();
    let config = RunConfig::default();
    let run = graph.invoke("in".into(), &config);
    let output = tokio::time::timeout(Duration::from_secs(10), run).await.unwrap().unwrap();
    assert_eq!(output.state.0.len(), 101);
}

#[tokio::test]
async fn runs_of_one_thread_may_overlap() {
    let gate = Arc::new(tokio::sync::Barrier::new(2));
    let shared = Arc::clone(&gate);
    let graph = StateGraph::<Log>::new()
        .add_node("wait", move |_, _| {
            let gate = Arc::clone(&shared);
            async move {
                gate.wait().await;
                Ok("waited".to_owned())
            }
        })
        .add_edge(START, "wait")
        .compile_with(CompileOptions {
            checkpointer: Some(Arc::new(InMemorySaver::new())),
            ..Default::default()
        })
        .unwrap();
    let config = RunConfig::thread("t").unwrap();
    // Both runs must be inside the node at once to get past the barrier.
    let (first, second) = tokio::time::timeout(
        Duration::from_secs(10),
        futures::future::join(graph.invoke("a".into(), &config), graph.invoke("b".into(), &config)),
    )
    .await
    .unwrap();
    assert_eq!(first.unwrap().status, Status::Done);
    assert_eq!(second.unwrap().status, Status::Done);
    assert!(graph.get_state(&config).await.unwrap().is_some());
}

#[test]
fn durability_is_async_by_default() {
    assert_eq!(Durability::default(), Durability::Async);
}

#[tokio::test]
async fn the_default_step_limit_is_pythons() {
    // `LANGGRAPH_DEFAULT_RECURSION_LIMIT` is not set in tests.
    if std::env::var_os("LANGGRAPH_DEFAULT_RECURSION_LIMIT").is_none() {
        assert_eq!(RunConfig::default_step_limit().unwrap(), 10_007);
        assert_eq!(RunConfig::default().step_limit().unwrap(), 10_007);
    }
}

#[tokio::test]
async fn a_step_limit_below_one_is_refused_like_python() {
    let (graph, calls) = failing(NodeOptions::new(), || Error::Tool("boom".into()));
    let config = RunConfig::default().with_step_limit(0);
    let error = graph.invoke("in".into(), &config).await.unwrap_err();
    assert_eq!(error.to_string(), "recursion_limit must be at least 1");
    // Refused before anything runs.
    assert_eq!(calls.load(Ordering::SeqCst), 0);
}
