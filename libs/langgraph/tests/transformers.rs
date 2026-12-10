//! Stream transformers, LangGraph's `compile(transformers=...)` and
//! `stream_events(version="v3")`, and step limits.

#![allow(clippy::unwrap_used)]

use std::sync::{Arc, Mutex};

use async_trait::async_trait;
use futures::StreamExt;
use langchain_core::{Error, Result};
use langgraph::*;
use serde::{Deserialize, Serialize};
use serde_json::Value;

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
struct Log(Vec<String>);

impl State for Log {
    type Update = String;

    fn apply(&mut self, update: String) -> Result<()> {
        self.0.push(update);
        Ok(())
    }
}

/// Shouts custom events, drops the state, notes node ends, and fails on `boom`.
struct Shout;

impl StreamTransformer for Shout {
    fn required_modes(&self) -> Vec<StreamMode> {
        vec![StreamMode::Tasks, StreamMode::Custom]
    }

    fn event(&mut self, mut event: Event) -> Result<Vec<Event>> {
        match &mut event.kind {
            EventKind::Custom(Value::String(text)) if text == "boom" => {
                Err(Error::InvalidInput("boom".into()))
            }
            EventKind::Custom(Value::String(text)) => {
                *text = text.to_uppercase();
                Ok(vec![event])
            }
            EventKind::State(_) => Ok(Vec::new()),
            EventKind::Ended => {
                let note = Event { kind: EventKind::Custom("ended".into()), ..event.clone() };
                Ok(vec![note, event])
            }
            _ => Ok(vec![event]),
        }
    }
}

fn graph(said: &'static [&'static str]) -> Graph<Log> {
    let factory: StreamTransformerFactory = Arc::new(|| Box::new(Shout));
    StateGraph::<Log>::new()
        .add_node("a", move |_, context: Context| async move {
            for text in said {
                context.emit(text)?;
                context.dispatch_custom_event("said", text)?;
            }
            Ok("a".to_owned())
        })
        .add_edge(START, "a")
        .add_edge("a", END)
        .compile_with(CompileOptions { transformers: vec![factory], ..Default::default() })
        .unwrap()
}

async fn stream(graph: &Graph<Log>) -> Vec<Result<StreamItem<Log>>> {
    graph.stream_events_v3(Input::New("in".into()), RunConfig::default(), &[]).collect().await
}

fn customs(items: &[Result<StreamItem<Log>>]) -> Vec<Value> {
    let events = items.iter().filter_map(|item| match item {
        Ok(StreamItem::Event(Event { kind: EventKind::Custom(value), .. })) => Some(value.clone()),
        _ => None,
    });
    events.collect()
}

#[tokio::test]
async fn v3_events_pass_through_the_transformers() {
    let items = stream(&graph(&["hi"])).await;
    // Changed, added, and dropped; the events of tasks are not passed on, as
    // in LangGraph, but what the transformer added in their place is.
    assert_eq!(customs(&items), [Value::from("HI"), Value::from("ended")]);
    assert!(items.iter().all(|item| !matches!(
        item,
        Ok(StreamItem::Event(Event { kind: EventKind::State(_) | EventKind::Ended, .. }))
    )));
    // The output is the run's own, Python's `run.output`.
    let output = items.iter().find_map(|item| match item {
        Ok(StreamItem::Output(output)) => Some(output.state.clone()),
        _ => None,
    });
    assert_eq!(output.unwrap(), Log(vec!["in".into(), "a".into()]));
}

#[tokio::test]
async fn transformers_given_with_the_call_run_after_those_of_the_graph() {
    struct Exclaim;
    impl StreamTransformer for Exclaim {
        fn event(&mut self, mut event: Event) -> Result<Vec<Event>> {
            if let EventKind::Custom(Value::String(text)) = &mut event.kind {
                text.push('!');
            }
            Ok(vec![event])
        }
    }
    let extra: StreamTransformerFactory = Arc::new(|| Box::new(Exclaim));
    let items: Vec<_> = graph(&["hi"])
        .stream_events_v3(Input::New("in".into()), RunConfig::default(), &[extra])
        .collect()
        .await;
    assert_eq!(customs(&items), [Value::from("HI!"), Value::from("ended!")]);
}

#[tokio::test]
async fn stream_and_v2_events_are_not_transformed() {
    let modes = [StreamMode::Custom, StreamMode::Values, StreamMode::Tasks];
    let items: Vec<_> = graph(&["hi"])
        .stream(Input::New("in".into()), RunConfig::default(), &modes)
        .collect()
        .await;
    assert_eq!(customs(&items), [Value::from("hi")]);
    assert!(items.iter().any(|item| matches!(
        item,
        Ok(StreamItem::Event(Event { kind: EventKind::State(_), .. }))
    )));
    let events: Vec<StreamEvent> = graph(&["hi"])
        .stream_events(Input::New("in".into()), RunConfig::default())
        .map(Result::unwrap)
        .collect()
        .await;
    assert_eq!(custom_chunks(&events), [Value::from("hi")]);
}

#[tokio::test]
async fn a_failing_transformer_ends_the_stream() {
    let items = stream(&graph(&["boom", "later"])).await;
    assert_eq!(items.len(), 1);
    assert!(matches!(&items[0], Err(Error::InvalidInput(text)) if text == "boom"));
}

#[tokio::test]
async fn nested_graphs_go_through_the_transformers_of_the_outer_one() {
    // The inner graph's own transformers are not used, as in LangGraph.
    let inner = graph(&["deep"]);
    let outer = StateGraph::<Log>::new()
        .add_node("call", move |_, context: Context| {
            let inner = inner.clone();
            async move {
                context.invoke(&inner, "inner", "x".into()).await?;
                Ok("call".to_owned())
            }
        })
        .add_edge(START, "call")
        .add_edge("call", END)
        .compile()
        .unwrap();
    let items: Vec<_> =
        outer.stream_events_v3(Input::New("in".into()), RunConfig::default(), &[]).collect().await;
    // Without a transformer that asks for them, as in Python, custom events
    // are not streamed at all.
    assert_eq!(customs(&items), Vec::<Value>::new());
    let factory: StreamTransformerFactory = Arc::new(|| Box::new(Shout));
    let items: Vec<_> = outer
        .stream_events_v3(Input::New("in".into()), RunConfig::default(), &[factory])
        .collect()
        .await;
    let nested: Vec<(String, Value)> = items
        .iter()
        .filter_map(|item| match item {
            Ok(StreamItem::Event(Event { namespace, kind: EventKind::Custom(value), .. })) => {
                Some((namespace.clone(), value.clone()))
            }
            _ => None,
        })
        .collect();
    assert_eq!(nested.len(), 3, "{nested:?}");
    assert_eq!(nested[0].1, Value::from("DEEP"));
    assert!(!nested[0].0.is_empty());
    assert!(nested.iter().skip(1).all(|(_, value)| value == "ended"));
}

/// Keeps every event it is given.
#[derive(Default)]
struct Recorder(Mutex<Vec<StreamEvent>>);

#[async_trait]
impl CallbackHandler for Recorder {
    async fn on_event(&self, event: &StreamEvent) -> Result<()> {
        self.0.lock().unwrap().push(event.clone());
        Ok(())
    }
}

fn custom_chunks(events: &[StreamEvent]) -> Vec<Value> {
    let custom = events.iter().filter(|event| event.event == EventType::OnCustomEvent);
    custom.filter_map(|event| event.data.chunk.clone()).collect()
}

#[tokio::test]
async fn callbacks_see_events_as_they_happened() {
    let recorder = Arc::new(Recorder::default());
    let config = RunConfig::default().with_callback(recorder.clone());
    let items: Vec<_> =
        graph(&["hi"]).stream_events_v3(Input::New("in".into()), config, &[]).collect().await;
    assert_eq!(customs(&items)[0], Value::from("HI"));
    assert_eq!(custom_chunks(&recorder.0.lock().unwrap()), [Value::from("hi")]);
}

#[tokio::test]
async fn every_event_comes_before_the_end_of_a_busy_run() {
    // More events than the runtime lets a receiver take in one go.
    let said: &'static [&'static str] = Box::leak(vec!["x"; 1000].into_boxed_slice());
    let items = stream(&graph(said)).await;
    assert_eq!(customs(&items).len(), 1001);
    let events: Vec<StreamEvent> = graph(said)
        .stream_events(Input::New("in".into()), RunConfig::default())
        .map(Result::unwrap)
        .collect()
        .await;
    assert_eq!(custom_chunks(&events).len(), 1000);
}

#[test]
fn a_set_step_limit_wins_over_a_default() {
    if std::env::var_os("LANGGRAPH_DEFAULT_RECURSION_LIMIT").is_none() {
        assert_eq!(RunConfig::default().step_limit().unwrap(), RunConfig::DEFAULT_STEP_LIMIT);
    }
    assert_eq!(RunConfig::default().with_default_step_limit(9_999).step_limit().unwrap(), 9_999);
    let set = RunConfig::default().with_step_limit(5).with_default_step_limit(9_999);
    assert_eq!(set.step_limit().unwrap(), 5);
}

/// A node that loops `times` times, then ends.
fn looping(times: usize) -> Graph<Log> {
    StateGraph::<Log>::new()
        .add_node("a", |_, _| async { Ok("a".to_owned()) })
        .add_edge(START, "a")
        .add_conditional_edges(
            "a",
            move |s: &Log| if s.0.len() > times { END } else { "a" },
            ["a", END],
        )
        .compile()
        .unwrap()
}

#[tokio::test]
async fn steps_are_counted_like_langgraph() {
    // The input takes a step of its own, Python's `__start__`: a run from new
    // input finishes within the limit...
    let config = RunConfig::default().with_recursion_limit(3);
    assert_eq!(looping(2).invoke("in".into(), &config).await.unwrap().state.0.len(), 3);
    // ... and fails after executing one step more, Python's
    // `GraphRecursionError`, even if nothing is left to run.
    let error = looping(3).invoke("in".into(), &config).await.unwrap_err();
    let Error::LimitExceeded(message) = &error else { panic!("{error}") };
    assert!(message.starts_with("Recursion limit of 3 reached without hitting a stop condition."));
    assert!(message.ends_with("errors/GRAPH_RECURSION_LIMIT"), "{message}");
    // The fourth step ran: its update reached the stream.
    let items: Vec<_> = looping(usize::MAX - 1)
        .stream(Input::New("in".into()), config, &[StreamMode::Updates])
        .collect()
        .await;
    let updates = items
        .iter()
        .filter(|item| matches!(item, Ok(StreamItem::Event(Event { node, .. })) if node == "a"))
        .count();
    assert_eq!(updates, 3);
    assert!(matches!(items.last(), Some(Err(Error::LimitExceeded(_)))));
}

#[test]
fn the_default_step_limit_is_langgraphs() {
    assert_eq!(RunConfig::DEFAULT_STEP_LIMIT, 10_007);
}
