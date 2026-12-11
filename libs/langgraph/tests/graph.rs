//! Steps, edges, and streaming.

#![allow(clippy::unwrap_used, clippy::panic)]

use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Duration;

use futures::StreamExt;
use langchain_core::testing::FakeChatModel;
use langchain_core::{AiMessage, ChatRequest, Error, Result};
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

type Built = StateGraph<Log>;

/// Adds a node that logs its name after a delay.
fn node(graph: Built, name: &'static str, delay_ms: u64) -> Built {
    graph.add_node(name, move |_, _| async move {
        tokio::time::sleep(Duration::from_millis(delay_ms)).await;
        Ok(name.to_owned())
    })
}

async fn logged(graph: Built) -> Vec<String> {
    let output = graph.compile().unwrap().invoke("in".into(), &RunConfig::default()).await.unwrap();
    assert_eq!(output.status, Status::Done);
    output.state.0
}

#[tokio::test(start_paused = true)]
async fn parallel_updates_are_applied_in_schedule_order_and_joined_once() {
    // `a` finishes last and `b` takes one step more than `a`.
    let mut graph = Built::new();
    for (name, delay) in [("a", 50), ("b", 1), ("b2", 1), ("end", 1)] {
        graph = node(graph, name, delay);
    }
    let graph = graph
        .add_edge(START, "a")
        .add_edge(START, "b")
        .add_edge("b", "b2")
        .add_join(["a", "b2"], "end")
        .add_edge("end", END);
    assert_eq!(logged(graph).await, ["in", "a", "b", "b2", "end"]);
}

#[tokio::test]
async fn nodes_reached_by_several_edges_run_once_but_sends_run_each() {
    let graph = node(node(Built::new(), "a", 0), "b", 0)
        .add_node("plan", |_, _| async {
            Ok(Command::goto(vec![Goto::send("work", 1)?, Goto::send("work", 2)?]))
        })
        .add_node_with_input("work", |n: u32, _| async move { Ok(format!("w{n}")) })
        .add_edge(START, "a")
        .add_edge(START, "b")
        .add_edge("a", "plan")
        .add_edge("b", "plan");
    assert_eq!(logged(graph).await, ["in", "a", "b", "w1", "w2"]);
}

#[tokio::test]
async fn routes_can_loop_and_are_limited() {
    let looped = |limit: usize| {
        node(Built::new(), "a", 0).add_edge(START, "a").add_conditional_edges(
            "a",
            move |s: &Log| if s.0.len() > limit { END } else { "a" },
            ["a", END],
        )
    };
    assert_eq!(logged(looped(3)).await.len(), 4);
    let graph = looped(usize::MAX - 1).compile().unwrap();
    let config = RunConfig::default().with_step_limit(5);
    assert!(matches!(graph.invoke("".into(), &config).await, Err(Error::LimitExceeded(_))));
}

#[tokio::test]
async fn mistakes_are_found() {
    let a = || node(Built::new(), "a", 0);
    // Python's `ValueError`s, with its messages.
    for (broken, expected) in [
        (a(), "Graph must have an entrypoint: add at least one edge from START to another node"),
        (a().add_edge(START, "x"), "Found edge ending at unknown node `x`"),
        (a().add_edge(START, "a").add_edge("x", "a"), "Found edge starting at unknown node 'x'"),
        (node(a(), "a", 0).add_edge(START, "a"), "Node `a` already present."),
        (node(a(), END, 0).add_edge(START, "a"), "Node `__end__` is reserved."),
        (a().add_edge(START, "a").add_join(["a", "x"], "a"), "Need to add_node `x` first"),
        (
            a().add_edge(START, "a").add_conditional_edges("a", |_: &Log| "a", ["x"]),
            "At 'a' node, 'condition' branch found unknown target 'x'",
        ),
    ] {
        let Err(Error::Value(message)) = broken.compile() else { panic!("{expected}") };
        assert_eq!(message, expected);
    }
    let undeclared = a().add_edge(START, "a").add_conditional_edges("a", |_: &Log| "a", [END]);
    assert!(undeclared.compile().unwrap().invoke("".into(), &RunConfig::default()).await.is_err());
    let unknown = Built::new()
        .add_node("a", |_, _| async { Ok(Command::goto("nowhere")) })
        .add_edge(START, "a");
    // As in Python, a goto to a node that does not exist writes to a channel
    // that does not exist, which is ignored with a warning.
    let out = unknown.compile().unwrap().invoke("".into(), &RunConfig::default()).await.unwrap();
    assert_eq!(out.state.0, [""]);
}

#[tokio::test(start_paused = true)]
async fn retries_timeouts_and_contains_panics() {
    let calls = Arc::new(AtomicUsize::new(0));
    let counter = Arc::clone(&calls);
    // A policy of LangChain's core converts, retrying what reports itself retryable.
    let options = NodeOptions::new()
        .retry(langchain_core::utils::RetryPolicy::default())
        .timeout(Duration::from_secs(1));
    let graph = Built::new()
        .add_node_with("slow", options, move |_, _| {
            let first = counter.fetch_add(1, Ordering::SeqCst) == 0;
            async move {
                if first {
                    std::future::pending::<()>().await;
                }
                Ok("ok".to_owned())
            }
        })
        .add_edge(START, "slow");
    assert_eq!(logged(graph).await, ["in", "ok"]);
    assert_eq!(calls.load(Ordering::SeqCst), 2);

    let graph = Built::new()
        .add_node("a", |state: Arc<Log>, _| async move { Ok(state.0[7].clone()) })
        .add_edge(START, "a")
        .compile()
        .unwrap();
    let error = graph.invoke("".into(), &RunConfig::default()).await.unwrap_err();
    assert!(error.to_string().contains("node `a` panicked"));
}

#[tokio::test]
async fn streams_everything_in_order_and_ends() {
    let model = Arc::new(FakeChatModel::new([Ok(AiMessage::new("hi"))]));
    let inner = Built::new()
        .add_node("deep", |_, ctx: Context| async move {
            ctx.emit(json!("from below"))?;
            Ok("deep".to_owned())
        })
        .add_edge(START, "deep")
        .compile()
        .unwrap();
    let graph = Built::new()
        .add_node("a", move |_, ctx: Context| {
            let (model, inner) = (Arc::clone(&model), inner.clone());
            async move {
                // Background work that keeps the context must not hold the stream open.
                let kept = ctx.clone();
                tokio::spawn(async move {
                    std::future::pending::<()>().await;
                    drop(kept);
                });
                assert_eq!(ctx.context::<u32>(), Some(&7));
                ctx.invoke(&inner, "sub", String::new()).await?;
                Ok(ctx.generate(&*model, &ChatRequest::new(vec![])).await?.text())
            }
        })
        .add_edge(START, "a")
        .compile()
        .unwrap();
    let modes = [
        StreamMode::Values,
        StreamMode::Updates,
        StreamMode::Messages,
        StreamMode::Custom,
        StreamMode::Tasks,
    ];
    let config = RunConfig::default().with_context(7u32);
    let items: Vec<_> = graph.stream(Input::New("in".into()), config, &modes).collect().await;
    let kinds: Vec<_> = items
        .iter()
        .map(|item| match item.as_ref().unwrap() {
            StreamItem::Output(output) => format!("output {:?}", output.state.0),
            StreamItem::Event(event) => {
                let at = if event.namespace.is_empty() { "" } else { "sub/" };
                let kind = match &event.kind {
                    EventKind::State(value) => format!("state {value}"),
                    EventKind::Update(value) => format!("update {value}"),
                    EventKind::Message { message: StreamMessage::Chunk(chunk), .. } => {
                        format!("message {}", chunk.text())
                    }
                    EventKind::Custom(value) => format!("custom {value}"),
                    EventKind::TaskStart(_) => "started".into(),
                    EventKind::TaskResult(_) => "ended".into(),
                    other => panic!("unexpected {other:?}"),
                };
                format!("{at}{} {kind}", event.node)
            }
        })
        .collect();
    assert_eq!(
        kinds,
        [
            // Values after the input of each graph, like Python.
            r#" state ["in"]"#,
            "a started",
            r#"sub/ state [""]"#,
            "sub/deep started",
            "sub/deep custom \"from below\"",
            "sub/deep update \"deep\"",
            "sub/deep ended",
            "sub/ state [\"\",\"deep\"]",
            "a message hi",
            "a update \"hi\"",
            "a ended",
            " state [\"in\",\"hi\"]",
            "output [\"in\", \"hi\"]",
        ]
    );
}

#[tokio::test(start_paused = true)]
async fn deferred_node_waits_for_the_longer_branch() {
    // Without defer, `sum` would run in step 2 next to `b2`.
    let graph = node(node(node(Built::new(), "a", 1), "b", 1), "b2", 1)
        .add_node_with("sum", NodeOptions::new().defer(), |_, _| async { Ok("sum".to_owned()) })
        .add_edge(START, "a")
        .add_edge(START, "b")
        .add_edge("b", "b2")
        .add_edge("a", "sum")
        .add_edge("b2", "sum");
    assert_eq!(logged(graph).await, ["in", "a", "b", "b2", "sum"]);
}

#[tokio::test(start_paused = true)]
async fn failed_node_goes_to_its_error_handler_and_attempts_are_counted() {
    let graph = Built::new()
        .add_node_with(
            "flaky",
            NodeOptions::new().retry(RetryPolicy::default()),
            |_, ctx| async move {
                Err::<String, _>(Error::Timeout(Duration::from_millis(ctx.attempt().into())))
            },
        )
        .add_node("never", |_, _| async { Ok("never".to_owned()) })
        .add_edge(START, "flaky")
        .add_edge("flaky", "never")
        .on_error("flaky", |_, _, failure: NodeError| async move {
            Ok(format!("{} failed: {}", failure.node, failure.error))
        });
    let log = logged(graph).await;
    assert_eq!(log.len(), 2, "{log:?}");
    // The third attempt failed with its own number.
    assert!(log[1].starts_with("flaky failed:") && log[1].contains("3ms"), "{log:?}");

    let unknown = Built::new()
        .add_node("a", |_, _| async { Ok(String::new()) })
        .add_edge(START, "a")
        .on_error("missing", |_, _, _| async { Ok(String::new()) });
    let Err(Error::Value(message)) = unknown.compile() else { panic!() };
    assert_eq!(message, "Need to add_node `missing` first");
}

#[tokio::test(start_paused = true)]
async fn cached_node_runs_once_per_state() {
    let calls = Arc::new(AtomicUsize::new(0));
    let counter = Arc::clone(&calls);
    let policy = CachePolicy::new().with_ttl(Duration::from_secs(60));
    // On Tokio's clock, so that paused time expires entries.
    let start = tokio::time::Instant::now();
    let clock = move || u64::try_from(start.elapsed().as_millis()).unwrap();
    let cache: Arc<dyn Cache> = Arc::new(InMemoryCache::new().with_clock(clock));
    let graph = Built::new()
        .add_node_with("slow", NodeOptions::new().cache(policy), move |_, _| {
            counter.fetch_add(1, Ordering::SeqCst);
            async { Ok("computed".to_owned()) }
        })
        .add_edge(START, "slow")
        .compile_with(CompileOptions { cache: Some(cache), ..Default::default() })
        .unwrap();
    let config = RunConfig::default();
    for _ in 0..2 {
        let output = graph.invoke("same".into(), &config).await.unwrap();
        assert_eq!(output.state.0, ["same", "computed"]);
    }
    assert_eq!(calls.load(Ordering::SeqCst), 1);
    let _ = graph.invoke("other".into(), &config).await.unwrap();
    assert_eq!(calls.load(Ordering::SeqCst), 2);
    tokio::time::advance(Duration::from_secs(61)).await;
    let _ = graph.invoke("same".into(), &config).await.unwrap();
    assert_eq!(calls.load(Ordering::SeqCst), 3);
}

#[tokio::test]
async fn remaining_steps_count_down() {
    let graph = Built::new()
        .add_node("count", |state: Arc<Log>, ctx: Context| async move {
            let route = if state.0.len() < 3 { "count" } else { END };
            Ok(Command::update(ctx.remaining_steps().to_string()).then(route))
        })
        .add_edge(START, "count")
        .compile()
        .unwrap();
    let config = RunConfig::default().with_step_limit(10);
    let output = graph.invoke("in".into(), &config).await.unwrap();
    // Python's `RemainingSteps`: the input's own step was the first.
    assert_eq!(output.state.0, ["in", "9", "8", "7"]);
}

#[test]
fn draws_mermaid() {
    let graph = node(node(Built::new(), "a", 0), "end", 0)
        .add_node("b c", |_, _| async { Ok(String::new()) })
        .add_edge(START, "a")
        .add_conditional_edges("a", |_: &Log| "b c", ["b c", END])
        .add_edge("b c", "end")
        .compile()
        .unwrap();
    let options = langgraph::drawing::MermaidOptions { with_styles: false, ..Default::default() };
    assert_eq!(
        graph.get_graph(false).draw_mermaid_with(&options).unwrap(),
        r"graph TD;
	__start__ --> a;
	a -.-> __end__;
	a -.-> b\20c;
	b\20c --> end;
	end --> __end__;
"
    );
}

#[tokio::test]
async fn a_subgraph_hands_over_to_its_parent() {
    let child = Built::new()
        .add_node("triage", |state: Arc<Log>, ctx: Context| async move {
            if state.0.last().is_some_and(|text| text.contains("bill")) {
                return Err(ctx.to_parent("billing", "triage: billing"));
            }
            Ok("triage: self".to_owned())
        })
        .add_node("never", |_, _| async { Ok("never".to_owned()) })
        .add_edge(START, "triage")
        .add_edge("triage", "never")
        .compile()
        .unwrap();
    let parent = Built::new()
        .add_node("front", move |state: Arc<Log>, ctx: Context| {
            let child = child.clone();
            async move {
                let last = state.0.last().cloned().unwrap_or_default();
                let done = ctx.invoke(&child, "triage", last).await?;
                Ok(format!("front saw {}", done.0.len()))
            }
        })
        .add_node("billing", |_, _| async { Ok("billing".to_owned()) })
        .add_node("after", |_, _| async { Ok("after".to_owned()) })
        .add_edge(START, "front")
        .add_edge("front", "after")
        .compile()
        .unwrap();
    let config = RunConfig::default();
    let output = parent.invoke("my bill".into(), &config).await.unwrap();
    // The edge after `front` is followed too, as for any update of `front`.
    // Both run in the next step; their writes apply by node name, as in Python.
    assert_eq!(output.state.0, ["my bill", "triage: billing", "after", "billing"]);
    let output = parent.invoke("hello".into(), &config).await.unwrap();
    assert_eq!(output.state.0, ["hello", "front saw 3", "after"]);

    // A graph that runs on its own has no parent.
    let alone = Built::new()
        .add_node("a", |_, ctx: Context| async move { Err::<String, _>(ctx.to_parent("x", ())) })
        .add_edge(START, "a")
        .compile()
        .unwrap();
    assert!(alone.invoke("".into(), &config).await.is_err());
}
