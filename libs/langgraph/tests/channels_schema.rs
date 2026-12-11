//! Python's channel model: channels, state schemas with reducers and managed
//! values, input and output schemas, node inputs and sends, conditional
//! edges, and the low-level `Pregel` API, ported from `tests/test_pregel.py`
//! and the channel tests of LangGraph.
#![allow(clippy::unwrap_used)]

use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use langchain_core::Error;
use langgraph::channels::{
    AnyValue, BinaryOperatorAggregate, Channel, DeltaChannel, EphemeralValue, LastValue,
    NamedBarrierValue, Topic, UntrackedValue,
};
use langgraph::pregel::{NodeBuilder, Pregel, PregelOutput, Send};
use langgraph::*;
use langgraph_checkpoint::{CheckpointConfig, CheckpointSaver, InMemorySaver, ThreadKey};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

const CONCURRENT: &str = "At key 'hello': Can receive only one value per step. Use an Annotated \
                          key to handle multiple values.\nFor troubleshooting, visit: \
                          https://docs.langchain.com/oss/python/langgraph/errors/\
                          INVALID_CONCURRENT_GRAPH_UPDATE";

// --- channels ---------------------------------------------------------------

#[test]
fn last_value_takes_one_value_per_step() {
    let mut channel = LastValue::new();
    channel.set_key("hello");
    assert_eq!(channel.get(), None);
    assert!(!channel.update(vec![]).unwrap());
    assert!(channel.update(vec![json!(1)]).unwrap());
    assert_eq!(channel.get(), Some(json!(1)));
    let error = channel.update(vec![json!(2), json!(3)]).unwrap_err();
    assert_eq!(error.to_string(), CONCURRENT);
    assert!(matches!(error, Error::InvalidUpdate(_)));
}

#[test]
fn any_value_keeps_the_last_and_is_emptied_by_an_empty_step() {
    let mut channel = AnyValue::new();
    assert!(channel.update(vec![json!(1), json!(2)]).unwrap());
    assert_eq!(channel.get(), Some(json!(2)));
    assert!(channel.update(vec![]).unwrap());
    assert_eq!(channel.get(), None);
    assert!(!channel.update(vec![]).unwrap());
}

#[test]
fn ephemeral_value_lasts_one_step() {
    let mut channel = EphemeralValue::new();
    channel.set_key("e");
    assert!(channel.update(vec![json!("a")]).unwrap());
    assert_eq!(channel.get(), Some(json!("a")));
    assert!(channel.update(vec![]).unwrap());
    assert_eq!(channel.get(), None);
    assert!(channel.update(vec![json!(1), json!(2)]).is_err());
    let mut unguarded = EphemeralValue::with_guard(false);
    assert!(unguarded.update(vec![json!(1), json!(2)]).unwrap());
    assert_eq!(unguarded.get(), Some(json!(2)));
}

#[test]
fn topic_collects_values_of_a_step_or_of_all_steps() {
    let mut topic = Topic::new();
    assert!(topic.update(vec![json!("a"), json!(["b", "c"])]).unwrap());
    assert_eq!(topic.get(), Some(json!(["a", "b", "c"])));
    assert!(topic.update(vec![]).unwrap());
    assert_eq!(topic.get(), None);
    let mut all = Topic::accumulating();
    all.update(vec![json!(1)]).unwrap();
    assert!(!all.update(vec![]).unwrap());
    all.update(vec![json!(2)]).unwrap();
    assert_eq!(all.get(), Some(json!([1, 2])));
    let restored = all.from_checkpoint(all.checkpoint()).unwrap();
    assert_eq!(restored.get(), Some(json!([1, 2])));
}

#[test]
fn untracked_values_are_not_saved() {
    let mut channel = UntrackedValue::new();
    channel.update(vec![json!(1)]).unwrap();
    assert_eq!(channel.get(), Some(json!(1)));
    assert_eq!(channel.checkpoint(), None);
    assert!(channel.is_untracked());
}

#[test]
fn binary_operator_aggregate_reduces_and_overwrites() {
    let mut total = BinaryOperatorAggregate::typed(|a: i64, b: i64| a + b).unwrap();
    total.set_key("total");
    assert_eq!(total.get(), Some(json!(0)));
    total.update(vec![json!(1), json!(2)]).unwrap();
    assert_eq!(total.get(), Some(json!(3)));
    total.update(vec![json!(1), json!({ "__overwrite__": 10 }), json!(5)]).unwrap();
    // As in Python, writes after an overwrite in the same step are ignored.
    assert_eq!(total.get(), Some(json!(10)));
    let error = total
        .update(vec![json!({ "__overwrite__": 1 }), json!({ "__overwrite__": 2 })])
        .unwrap_err();
    assert!(error.to_string().starts_with(
        "Can receive only one Overwrite value per super-step.
"
    ));
}

#[test]
fn named_barrier_waits_for_every_name() {
    let mut barrier = NamedBarrierValue::new(["a", "b"]);
    barrier.set_key("join");
    assert!(barrier.update(vec![json!("a")]).unwrap());
    assert!(!barrier.is_available());
    assert!(barrier.update(vec![json!("b")]).unwrap());
    assert!(barrier.is_available());
    assert!(barrier.consume());
    assert!(!barrier.is_available());
    let error = barrier.update(vec![json!("c")]).unwrap_err();
    assert_eq!(error.to_string(), "At key 'join': Value c not in {'a', 'b'}");
}

#[test]
fn delta_channel_saves_snapshots() {
    let append = |mut base: Value, writes: Vec<Value>| {
        if let Value::Array(items) = &mut base {
            items.extend(writes);
        }
        Ok(base)
    };
    let error = DeltaChannel::new(append, json!([])).with_snapshot_frequency(0).unwrap_err();
    assert!(error.to_string().ends_with("snapshot_frequency must be a positive int, got 0"));
    let mut channel = DeltaChannel::new(append, json!([]));
    channel.update(vec![json!(1), json!(2)]).unwrap();
    assert_eq!(channel.checkpoint(), None);
    let saved = channel.saved().unwrap();
    assert_eq!(channel.from_checkpoint(Some(saved)).unwrap().get(), Some(json!([1, 2])));
}

// --- state schemas ----------------------------------------------------------

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
struct Hello {
    hello: String,
}

impl State for Hello {
    type Update = Value;

    fn schema() -> Option<StateSchema> {
        Some(StateSchema::new())
    }
}

#[tokio::test]
async fn last_value_keys_refuse_two_writes_in_a_step() {
    // test_invoke_two_processes_two_in_two_out_invalid, StateGraph part.
    let graph = StateGraph::<Hello>::new()
        .add_node("one", |_, _| async { Ok(json!({ "hello": "world" })) })
        .add_node("two", |_, _| async { Ok(json!({ "hello": "world" })) })
        .set_conditional_entry_point(|_: &Hello, _: &Context| vec!["one", "two"], PathMap::any())
        .compile()
        .unwrap();
    let error = graph.invoke(json!({ "hello": "there" }), &RunConfig::default()).await.unwrap_err();
    assert!(matches!(error, Error::InvalidUpdate(_)));
    assert_eq!(error.to_string(), CONCURRENT);
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
struct Notes {
    topic: String,
    notes: Vec<String>,
    scratch: Option<String>,
    remaining_steps: usize,
    is_last_step: bool,
}

impl State for Notes {
    type Update = Value;

    fn schema() -> Option<StateSchema> {
        Some(
            StateSchema::new()
                .reducer("notes", |mut a: Vec<String>, b: Vec<String>| {
                    a.extend(b);
                    a
                })
                .channel("scratch", EphemeralValue::new())
                .managed("remaining_steps", ManagedValue::RemainingSteps)
                .managed("is_last_step", ManagedValue::IsLastStep),
        )
    }
}

#[tokio::test]
async fn reducers_merge_writes_of_parallel_nodes() {
    let graph = StateGraph::<Notes>::new()
        .add_node("a", |_, _| async { Ok(json!({ "notes": ["a"] })) })
        .add_node("b", |_, _| async { Ok(json!({ "notes": ["b"], "scratch": "tmp" })) })
        .add_node("c", |state: Arc<Notes>, _| async move {
            // The ephemeral value written in the step before is still there.
            Ok(json!({ "notes": [format!("c saw {:?}", state.scratch)] }))
        })
        .add_edge(START, "a")
        .add_edge(START, "b")
        .add_join(["a", "b"], "c")
        .compile()
        .unwrap();
    let out = graph.invoke(json!({ "topic": "t", "notes": ["0"] }), &RunConfig::default()).await;
    let state = out.unwrap().state;
    assert_eq!(state.notes, ["0", "a", "b", "c saw Some(\"tmp\")"]);
    assert_eq!(state.topic, "t");
    // Gone after the step that read it.
    assert_eq!(state.scratch, None);
}

#[tokio::test]
async fn overwrite_replaces_a_reduced_key() {
    let graph = StateGraph::<Notes>::new()
        .add_node("a", |_, _| async { Ok(json!({ "notes": { "__overwrite__": ["only"] } })) })
        .add_edge(START, "a")
        .compile()
        .unwrap();
    let out = graph.invoke(json!({ "notes": ["x", "y"] }), &RunConfig::default()).await.unwrap();
    assert_eq!(out.state.notes, ["only"]);
}

#[tokio::test]
async fn managed_values_are_read_by_nodes_and_routes() {
    // Python's `RemainingSteps` is `stop - step`, `IsLastStep` `step == stop - 1`.
    let seen = Arc::new(std::sync::Mutex::new(Vec::new()));
    let log = Arc::clone(&seen);
    let graph = StateGraph::<Notes>::new()
        .add_node("loop", move |state: Arc<Notes>, ctx: Context| {
            let log = Arc::clone(&log);
            async move {
                assert_eq!(state.remaining_steps, ctx.remaining_steps());
                assert_eq!(state.is_last_step, ctx.is_last_step());
                log.lock().unwrap().push((state.remaining_steps, state.is_last_step));
                Ok(json!({ "notes": ["x"] }))
            }
        })
        .add_edge(START, "loop")
        .add_conditional_edges_with(
            "loop",
            |state: &Notes, ctx: &Context| {
                assert_eq!(state.remaining_steps, ctx.remaining_steps());
                if state.remaining_steps <= 2 { END } else { "loop" }
            },
            PathMap::list(["loop", END]),
        )
        .compile()
        .unwrap();
    let config = RunConfig::default().with_recursion_limit(4);
    let out = graph.invoke(json!({}), &config).await.unwrap();
    // The first step runs `START`, as in Python.
    assert_eq!(*seen.lock().unwrap(), [(3, false), (2, false)]);
    assert_eq!(out.state.notes.len(), 2);
    // Not stored.
    assert_eq!(out.state.remaining_steps, 0);

    let last = StateGraph::<Notes>::new()
        .add_node("loop", |state: Arc<Notes>, _| async move {
            Ok(json!({ "topic": if state.is_last_step { "last" } else { "more" } }))
        })
        .add_edge(START, "loop")
        .add_conditional_edges_with(
            "loop",
            |state: &Notes, _: &Context| if state.topic == "last" { END } else { "loop" },
            PathMap::any(),
        )
        .compile()
        .unwrap();
    let out = last.invoke(json!({}), &config).await.unwrap();
    assert_eq!(out.state.topic, "last");
}

// --- input and output schemas, node inputs ---------------------------------

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
struct Overall {
    question: String,
    answer: String,
    private: String,
}

impl State for Overall {
    type Update = Value;

    fn schema() -> Option<StateSchema> {
        Some(StateSchema::new())
    }
}

#[derive(Debug, Deserialize)]
struct Question {
    question: String,
}

#[derive(Debug, PartialEq, Deserialize)]
struct Answer {
    answer: String,
}

#[tokio::test]
async fn input_and_output_schemas_filter_keys() {
    let graph = StateGraph::<Overall>::new()
        .input_schema::<Question>()
        .output_schema::<Answer>()
        .add_node_with_input("think", |input: Question, _| async move {
            Ok(json!({ "private": format!("about {}", input.question) }))
        })
        .add_node("answer", |state: Arc<Overall>, _| async move {
            Ok(json!({ "answer": format!("{}!", state.private) }))
        })
        .add_edge(START, "think")
        .add_edge("think", "answer")
        .compile()
        .unwrap();
    // Keys outside the input schema are not written by the input.
    let input = json!({ "question": "life", "answer": "ignored" });
    let out = graph.invoke(input, &RunConfig::default()).await.unwrap();
    assert_eq!(out.state.private, "about life");
    assert_eq!(graph.output(&out.state).unwrap(), json!({ "answer": "about life!" }));
    let answer: Answer = graph.output_as(&out.state).unwrap();
    assert_eq!(answer, Answer { answer: "about life!".into() });
}

#[tokio::test]
async fn a_typed_input_may_have_keys_only_sends_give() {
    // Python adds the keys of a node's input schema as channels; a node
    // started by the state reads only those with a value.
    #[derive(Deserialize)]
    struct Job {
        question: String,
        extra: u32,
    }
    let graph = StateGraph::<Overall>::new()
        .add_node("plan", |_, _| async {
            Ok(Command::goto(Goto::send("job", json!({ "question": "q", "extra": 7 }))?))
        })
        .add_node_with_input("job", |job: Job, _| async move {
            Ok(json!({ "answer": format!("{} {}", job.question, job.extra) }))
        })
        .add_edge(START, "plan")
        .compile()
        .unwrap();
    let out = graph.invoke(json!({}), &RunConfig::default()).await.unwrap();
    assert_eq!(out.state.answer, "q 7");

    let pulled = StateGraph::<Overall>::new()
        .add_node_with_input("job", |_: Job, _| async { Ok(json!({})) })
        .add_edge(START, "job")
        .compile()
        .unwrap();
    let error = pulled.invoke(json!({ "question": "q" }), &RunConfig::default()).await;
    assert!(error.unwrap_err().to_string().contains("missing field `extra`"));
}

#[tokio::test]
async fn the_argument_of_a_send_is_the_input_of_the_node() {
    // Python: `Send(node, arg)` runs the node on `arg`, not on the state.
    let graph = StateGraph::<Notes>::new()
        .add_node("plan", |_, _| async {
            Ok(Command::goto(vec![
                Goto::send("work", json!({ "topic": "one" }))?,
                Goto::send("work", json!({ "topic": "two" }))?,
            ]))
        })
        .add_node("work", |state: Arc<Notes>, _| async move {
            // The state is the argument: no notes, and its own topic.
            Ok(json!({ "notes": [format!("{}:{}", state.topic, state.notes.len())] }))
        })
        .add_node_with_input("count", |n: u32, _| async move { Ok(json!({ "notes": [n] })) })
        .add_edge(START, "plan")
        .compile()
        .unwrap();
    let out = graph.invoke(json!({ "topic": "t", "notes": ["0"] }), &RunConfig::default()).await;
    assert_eq!(out.unwrap().state.notes, ["0", "one:0", "two:0"]);

    let wrong = StateGraph::<Notes>::new()
        .add_node("plan", |_, _| async { Ok(Command::goto(Goto::send("work", 5)?)) })
        .add_node("work", |_, _| async { Ok(json!({})) })
        .add_edge(START, "plan")
        .compile()
        .unwrap();
    let error = wrong.invoke(json!({}), &RunConfig::default()).await.unwrap_err();
    assert!(error.to_string().contains("not its state"), "{error}");
}

// --- conditional edges --------------------------------------------------------

#[tokio::test]
async fn path_maps_translate_route_values() {
    let graph = StateGraph::<Notes>::new()
        .add_node("a", |_, _| async { Ok(json!({ "notes": ["a"] })) })
        .add_node("b", |_, _| async { Ok(json!({ "notes": ["b"] })) })
        .add_conditional_edges_with(
            START,
            |state: &Notes, _: &Context| state.topic.clone(),
            PathMap::map([("left", "a"), ("right", "b"), ("stop", END)]),
        )
        .compile()
        .unwrap();
    let run = |topic: &str| {
        let graph = graph.clone();
        let input = json!({ "topic": topic });
        async move { graph.invoke(input, &RunConfig::default()).await }
    };
    assert_eq!(run("left").await.unwrap().state.notes, ["a"]);
    assert_eq!(run("right").await.unwrap().state.notes, ["b"]);
    assert!(run("stop").await.unwrap().state.notes.is_empty());
    // Python raises a KeyError for a value the path map does not have.
    assert!(run("a").await.unwrap_err().to_string().contains("undeclared target `a`"));
    let mermaid = graph.get_graph(false).draw_mermaid().unwrap();
    assert!(mermaid.contains("-. &nbsp;left&nbsp; .->"), "{mermaid}");
    assert!(mermaid.contains("-. &nbsp;stop&nbsp; .->"), "{mermaid}");
}

#[tokio::test]
async fn routes_read_only_the_writes_of_their_node() {
    // Python's branch reads the state of the step with only its own node's
    // writes applied (`fresh=True`).
    let seen = Arc::new(std::sync::Mutex::new(Vec::new()));
    let log = Arc::clone(&seen);
    let graph = StateGraph::<Notes>::new()
        .add_node("a", |_, _| async { Ok(json!({ "notes": ["a"] })) })
        .add_node("b", |_, _| async { Ok(json!({ "notes": ["b"] })) })
        .add_edge(START, "a")
        .add_edge(START, "b")
        .add_conditional_edges_with(
            "a",
            move |state: &Notes, _: &Context| {
                log.lock().unwrap().push(state.notes.clone());
                END
            },
            PathMap::list([END]),
        )
        .compile()
        .unwrap();
    let _ = graph.invoke(json!({ "notes": ["0"] }), &RunConfig::default()).await.unwrap();
    assert_eq!(*seen.lock().unwrap(), [vec!["0".to_owned(), "a".to_owned()]]);
}

#[tokio::test]
async fn a_route_may_not_lead_to_start() {
    let graph = StateGraph::<Notes>::new()
        .add_node("a", |_, _| async { Ok(json!({})) })
        .add_edge(START, "a")
        .add_conditional_edges_with("a", |_: &Notes, _: &Context| START, PathMap::any())
        .compile()
        .unwrap();
    let error = graph.invoke(json!({}), &RunConfig::default()).await.unwrap_err();
    assert!(error.to_string().ends_with("Branch did not return a valid destination"));
}

#[tokio::test]
async fn sequences_add_nodes_and_edges() {
    let graph = StateGraph::<Notes>::new()
        .add_sequence([
            ("one", SequenceNode::new(|_, _| async { Ok(json!({ "notes": ["1"] })) })),
            ("two", SequenceNode::new(|_, _| async { Ok(json!({ "notes": ["2"] })) })),
        ])
        .add_edge(START, "one")
        .compile()
        .unwrap();
    let out = graph.invoke(json!({}), &RunConfig::default()).await.unwrap();
    assert_eq!(out.state.notes, ["1", "2"]);

    let empty = StateGraph::<Notes>::new()
        .add_sequence(Vec::<(&str, SequenceNode<Notes>)>::new())
        .compile();
    assert!(empty.err().unwrap().to_string().contains("Sequence requires at least one node."));
    let twice = StateGraph::<Notes>::new()
        .add_node("one", |_, _| async { Ok(json!({})) })
        .add_sequence([("one", SequenceNode::new(|_, _| async { Ok(json!({})) }))])
        .compile();
    assert!(twice.err().unwrap().to_string().contains("Node names must be unique"));
}

#[tokio::test]
async fn destinations_are_checked_and_drawn() {
    let graph = StateGraph::<Notes>::new()
        .add_node_with(
            "a",
            NodeOptions::new().labeled_destinations([("b", "go b"), (END, END)]),
            |_, _| async { Ok(Command::goto("b")) },
        )
        .add_node("b", |_, _| async { Ok(json!({ "notes": ["b"] })) })
        .add_edge(START, "a")
        .compile()
        .unwrap();
    assert!(graph.get_graph(false).draw_mermaid().unwrap().contains("-. &nbsp;go b&nbsp; .->"));
    let out = graph.invoke(json!({}), &RunConfig::default()).await.unwrap();
    assert_eq!(out.state.notes, ["b"]);
    let unknown = StateGraph::<Notes>::new()
        .add_node_with("a", NodeOptions::new().destinations(["nowhere"]), |_, _| async {
            Ok(json!({}))
        })
        .add_edge(START, "a")
        .compile();
    assert!(unknown.is_err());
}

#[tokio::test]
async fn node_defaults_apply_to_nodes_without_their_own() {
    let calls = Arc::new(AtomicUsize::new(0));
    let counted = Arc::clone(&calls);
    let graph = StateGraph::<Notes>::new()
        .set_node_defaults(NodeDefaults::new().retry(RetryPolicy {
            initial_interval: std::time::Duration::ZERO,
            max_attempts: 3,
            jitter: false,
            ..RetryPolicy::default()
        }))
        .add_node("flaky", move |_, _| {
            let counted = Arc::clone(&counted);
            async move {
                if counted.fetch_add(1, Ordering::SeqCst) < 2 {
                    return Err(Error::Timeout(std::time::Duration::from_millis(1)));
                }
                Ok(json!({}))
            }
        })
        .add_edge(START, "flaky")
        .compile()
        .unwrap();
    let _ = graph.invoke(json!({}), &RunConfig::default()).await.unwrap();
    assert_eq!(calls.load(Ordering::SeqCst), 3);
}

// --- low-level Pregel ---------------------------------------------------------

async fn add_one(x: Value) -> langchain_core::Result<Value> {
    Ok(json!(x.as_i64().unwrap() + 1))
}

#[tokio::test]
async fn pregel_single_process_in_out() {
    // test_invoke_single_process_in_out
    let app = Pregel::new()
        .add_node(
            "one",
            NodeBuilder::new().subscribe_only("input").call(add_one).write_to(["output"]),
        )
        .add_channel("input", LastValue::new())
        .add_channel("output", LastValue::new())
        .input_channel("input")
        .output_channel("output");
    let config = RunConfig::default();
    assert_eq!(app.invoke(json!(2), &config).await.unwrap(), json!(3));
    let keyed = app.invoke_with_output_keys(json!(2), &config, ["output"]).await.unwrap();
    assert_eq!(keyed, json!({ "output": 3 }));
}

#[tokio::test]
async fn pregel_write_kwargs() {
    // test_invoke_single_process_in_write_kwargs
    let node = NodeBuilder::new()
        .subscribe_only("input")
        .call(add_one)
        .write_to(["output"])
        .write_value("fixed", json!(5))
        .write_mapped("output_plus_one", |x| Ok(json!(x.as_i64().unwrap() + 1)));
    let app = Pregel::new()
        .add_node("one", node)
        .add_channel("input", LastValue::new())
        .add_channel("output", LastValue::new())
        .add_channel("fixed", LastValue::new())
        .add_channel("output_plus_one", LastValue::new())
        .output_channels(["output", "fixed", "output_plus_one"])
        .input_channel("input");
    let out = app.invoke(json!(2), &RunConfig::default()).await.unwrap();
    assert_eq!(out, json!({ "output": 3, "fixed": 5, "output_plus_one": 4 }));
}

#[tokio::test]
async fn pregel_dict_input_and_output() {
    // test_invoke_single_process_in_dict_out_dict
    let app = Pregel::new()
        .add_node(
            "one",
            NodeBuilder::new().subscribe_only("input").call(add_one).write_to(["output"]),
        )
        .add_channel("input", LastValue::new())
        .add_channel("output", LastValue::new())
        .input_channels(["input"])
        .output_channels(["output"]);
    let out = app.invoke(json!({ "input": 2 }), &RunConfig::default()).await.unwrap();
    assert_eq!(out, json!({ "output": 3 }));
    let error = app.invoke(json!(2), &RunConfig::default()).await.unwrap_err();
    assert!(error.to_string().ends_with("Expected chunk to be a dict, got int"));
}

fn two_processes() -> Pregel {
    Pregel::new()
        .add_node(
            "one",
            NodeBuilder::new().subscribe_only("input").call(add_one).write_to(["inbox"]),
        )
        .add_node(
            "two",
            NodeBuilder::new().subscribe_only("inbox").call(add_one).write_to(["output"]),
        )
        .add_channel("inbox", LastValue::new())
        .add_channel("output", LastValue::new())
        .add_channel("input", LastValue::new())
        .input_channel("input")
        .output_channel("output")
}

#[tokio::test]
async fn pregel_two_processes_and_the_recursion_limit() {
    // test_invoke_two_processes_in_out
    let app = two_processes();
    assert_eq!(app.invoke(json!(2), &RunConfig::default()).await.unwrap(), json!(4));
    let limited = RunConfig::default().with_recursion_limit(1);
    let error = app.invoke(json!(2), &limited).await.unwrap_err();
    assert!(error.to_string().contains("Recursion limit of 1 reached"), "{error}");
    let batch = app.batch(vec![json!(3), json!(2), json!(1)], &RunConfig::default()).await;
    assert_eq!(batch.unwrap(), [json!(5), json!(4), json!(3)]);
}

#[tokio::test]
async fn pregel_streams_values_and_updates() {
    let app = two_processes();
    let modes = [StreamMode::Values, StreamMode::Updates];
    let chunks: Vec<PregelOutput> =
        futures::StreamExt::collect::<Vec<_>>(app.stream(json!(2), RunConfig::default(), &modes))
            .await
            .into_iter()
            .map(Result::unwrap)
            .collect();
    let chunks: Vec<(StreamMode, Value)> = chunks.into_iter().map(|c| (c.mode, c.data)).collect();
    assert_eq!(
        chunks,
        [
            // As in Python, a task that wrote nothing to the output has `None`.
            (StreamMode::Updates, json!({ "one": null })),
            (StreamMode::Updates, json!({ "two": 4 })),
            (StreamMode::Values, json!(4))
        ]
    );
}

#[tokio::test]
async fn pregel_many_processes() {
    // test_invoke_many_processes_in_out
    let size = 100;
    let mut app = Pregel::new()
        .add_node("-1", NodeBuilder::new().subscribe_only("input").call(add_one).write_to(["-1"]))
        .add_channel("input", LastValue::new())
        .add_channel("output", LastValue::new())
        .add_channel("-1", LastValue::new());
    for i in 0..size - 2 {
        let (from, to) = ((i - 1).to_string(), i.to_string());
        let node = NodeBuilder::new().subscribe_only(&from).call(add_one).write_to([to.as_str()]);
        app = app.add_node(to.clone(), node).add_channel(to, LastValue::new());
    }
    let last = (size - 3).to_string();
    app = app
        .add_node(
            "last",
            NodeBuilder::new().subscribe_only(&last).call(add_one).write_to(["output"]),
        )
        .input_channel("input")
        .output_channel("output");
    let config = RunConfig::default().with_recursion_limit(usize::try_from(size).unwrap());
    assert_eq!(app.invoke(json!(2), &config).await.unwrap(), json!(2 + size));
}

#[tokio::test]
async fn pregel_concurrent_writes_need_a_topic() {
    // test_invoke_two_processes_two_in_two_out_invalid and _valid
    let build = |output: Box<dyn Fn(Pregel) -> Pregel>| {
        output(
            Pregel::new()
                .add_node(
                    "one",
                    NodeBuilder::new().subscribe_only("input").call(add_one).write_to(["output"]),
                )
                .add_node(
                    "two",
                    NodeBuilder::new().subscribe_only("input").call(add_one).write_to(["output"]),
                )
                .add_channel("input", LastValue::new())
                .input_channel("input")
                .output_channel("output"),
        )
    };
    let invalid = build(Box::new(|p| p.add_channel("output", LastValue::new())));
    let error = invalid.invoke(json!(2), &RunConfig::default()).await.unwrap_err();
    assert!(matches!(error, Error::InvalidUpdate(_)), "{error}");
    let valid = build(Box::new(|p| p.add_channel("output", Topic::new())));
    assert_eq!(valid.invoke(json!(2), &RunConfig::default()).await.unwrap(), json!([3, 3]));
}

#[tokio::test]
async fn pregel_validates_like_python() {
    let unsubscribed = Pregel::new()
        .add_node(
            "one",
            NodeBuilder::new().subscribe_only("other").call(add_one).write_to(["output"]),
        )
        .add_channel("input", LastValue::new())
        .add_channel("other", LastValue::new())
        .add_channel("output", LastValue::new())
        .input_channel("input")
        .output_channel("output");
    let error = unsubscribed.invoke(json!(1), &RunConfig::default()).await.unwrap_err();
    assert!(error.to_string().ends_with("Input channel input is not subscribed to by any node"));
    let unknown = Pregel::new()
        .add_node("one", NodeBuilder::new().subscribe_only("nope").call(add_one))
        .add_channel("input", LastValue::new())
        .input_channel("input");
    let error = unknown.invoke(json!(1), &RunConfig::default()).await.unwrap_err();
    let expected = "Node one reads channel 'nope' not in known channels: '['input']'";
    assert!(error.to_string().ends_with(expected), "{error}");
    let twice = NodeBuilder::new().subscribe_to(["a"]).subscribe_only("b").build();
    assert!(twice.is_err());
    let empty = two_processes().invoke(Value::Null, &RunConfig::default()).await.unwrap_err();
    assert!(empty.to_string().ends_with("Received no input for input"));
}

#[tokio::test]
async fn pregel_sends_run_nodes_with_their_argument() {
    let app = Pregel::new()
        .add_node(
            "plan",
            NodeBuilder::new().subscribe_only("input").call(|x| async move { Ok(x) }).write_sends(
                |x| {
                    let n = x.as_i64().unwrap();
                    Ok((0..n).map(|i| Send::new("work", json!(i * 10))).collect())
                },
            ),
        )
        .add_node("work", NodeBuilder::new().call(add_one).write_to(["output"]))
        .add_channel("input", LastValue::new())
        .add_channel("output", Topic::new())
        .input_channel("input")
        .output_channel("output");
    assert_eq!(app.invoke(json!(3), &RunConfig::default()).await.unwrap(), json!([1, 11, 21]));
}

#[tokio::test]
async fn pregel_checkpoints_carry_channels_across_runs() {
    // test_invoke_checkpoint_two, without the retried error.
    let saver = Arc::new(InMemorySaver::new());
    let add = |x: Value| async move {
        Ok(json!(x["total"].as_i64().unwrap() + x["input"].as_i64().unwrap()))
    };
    let node = NodeBuilder::new()
        .subscribe_to(["input"])
        .read_from(["total"])
        .call(add)
        .write_to(["output", "total"]);
    let app = Pregel::new()
        .add_node("one", node)
        .add_channel("total", BinaryOperatorAggregate::typed(|a: i64, b: i64| a + b).unwrap())
        .add_channel("input", LastValue::new())
        .add_channel("output", LastValue::new())
        .input_channel("input")
        .output_channel("output")
        .checkpointer(Arc::clone(&saver) as Arc<dyn CheckpointSaver>);
    let thread = |id: &str| RunConfig::thread(id).unwrap();
    let total = |id: &str| {
        let saver = Arc::clone(&saver);
        let key = ThreadKey { thread_id: id.to_owned(), namespace: String::new() };
        async move {
            let saved = saver.get(&CheckpointConfig::from_key(&key, None)).await.unwrap().unwrap();
            saved.channel_values["total"].clone()
        }
    };
    assert_eq!(app.invoke(json!(2), &thread("1")).await.unwrap(), json!(2));
    assert_eq!(total("1").await, json!(2));
    assert_eq!(app.invoke(json!(3), &thread("1")).await.unwrap(), json!(5));
    assert_eq!(total("1").await, json!(7));
    assert_eq!(app.invoke(json!(5), &thread("2")).await.unwrap(), json!(5));
    assert_eq!(total("2").await, json!(5));
    assert_eq!(total("1").await, json!(7));
}

#[tokio::test]
async fn pregel_delta_channels_store_writes_between_snapshots() {
    // Python's low-level Pregel with a DeltaChannel: each task's writes are
    // stored on the checkpoint it ran at, and the channel is a snapshot
    // only when due; a later run rebuilds it from those writes.
    fn extend(state: Value, writes: Vec<Value>) -> langchain_core::Result<Value> {
        let mut items = state.as_array().cloned().unwrap_or_default();
        items.extend(writes);
        Ok(Value::Array(items))
    }
    let saver: Arc<dyn CheckpointSaver> = Arc::new(InMemorySaver::new());
    let delta = DeltaChannel::new(extend, json!([])).with_snapshot_frequency(3).unwrap();
    let app = Pregel::new()
        .add_node(
            "one",
            NodeBuilder::new().subscribe_only("input").call(add_one).write_to(["items"]),
        )
        .add_channel("input", LastValue::new())
        .add_channel("items", delta)
        .input_channel("input")
        .output_channel("items")
        .checkpointer(Arc::clone(&saver));
    let config = RunConfig::thread("d").unwrap();
    assert_eq!(app.invoke(json!(1), &config).await.unwrap(), json!([2]));
    let all = saver
        .list(Some(&CheckpointConfig::new("d")), &langgraph_checkpoint::ListOptions::default())
        .await
        .unwrap();
    // Newest first: the loop checkpoint does not store `items`, and its
    // parent (the input checkpoint) holds the write of `one`.
    assert!(!all[0].checkpoint.channel_values.contains_key("items"));
    assert_eq!(
        all[0].metadata.extra.get("counters_since_delta_snapshot"),
        Some(&json!({"items": [1, 2]}))
    );
    assert!(all[1].pending_writes.iter().any(|(_, c, v)| c == "items" && *v == json!(2)));
    assert_eq!(app.invoke(json!(5), &config).await.unwrap(), json!([2, 6]));
    assert_eq!(app.invoke(json!(7), &config).await.unwrap(), json!([2, 6, 8]));
    let latest = saver.get_tuple(&CheckpointConfig::new("d")).await.unwrap().unwrap();
    assert_eq!(latest.checkpoint.channel_values["items"], json!({"__delta_snapshot__": [2, 6, 8]}));
}
