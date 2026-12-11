//! Stream transformers and v3 runs, LangGraph's `compile(transformers=...)`
//! and `stream_events(version="v3")`, and step limits.

#![allow(clippy::unwrap_used)]

use std::sync::{Arc, Mutex};

use async_trait::async_trait;
use futures::StreamExt;
use langchain_core::testing::FakeChatModel;
use langchain_core::{AiMessage, ChatRequest, Error, Message, Result};
use langgraph::prebuilt::MessagesState;
use langgraph::runtime::{LifecyclePayload, ModeTransformer, SubgraphStatus, ToolCallStream};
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

/// Shouts custom events, drops those saying `drop`, fails on `boom`, and
/// keeps what it shouted in a named channel.
struct Shout {
    said: StreamChannel<String>,
}

impl StreamTransformer for Shout {
    fn required_stream_modes(&self) -> Vec<StreamMode> {
        vec![StreamMode::Custom]
    }

    fn init(&mut self) -> Vec<(String, Projection)> {
        vec![("said".into(), Projection::channel(self.said.clone()))]
    }

    fn process(&mut self, event: &mut ProtocolEvent) -> Result<bool> {
        if event.method != "custom" {
            return Ok(true);
        }
        match &mut event.data {
            Value::String(text) if text == "boom" => Err(Error::InvalidInput("boom".into())),
            Value::String(text) if text == "drop" => Ok(false),
            Value::String(text) => {
                *text = text.to_uppercase();
                self.said.push(text.clone())?;
                Ok(true)
            }
            _ => Ok(true),
        }
    }
}

fn shout() -> StreamTransformerFactory {
    Arc::new(|_: &[String]| {
        Box::new(Shout { said: StreamChannel::named("said") }) as Box<dyn StreamTransformer>
    })
}

fn graph(said: &'static [&'static str]) -> Graph<Log> {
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
        .compile_with(CompileOptions { transformers: vec![shout()], ..Default::default() })
        .unwrap()
}

fn run(graph: &Graph<Log>, extra: &[StreamTransformerFactory]) -> GraphRunStream<Log> {
    graph.stream_events_v3(Input::New("in".into()), RunConfig::default(), extra).unwrap()
}

async fn events(run: &GraphRunStream<Log>) -> Vec<Result<ProtocolEvent>> {
    run.events().unwrap().collect().await
}

fn of(events: &[Result<ProtocolEvent>], method: &str) -> Vec<Value> {
    events
        .iter()
        .filter_map(|event| event.as_ref().ok())
        .filter(|event| event.method == method)
        .map(|event| event.data.clone())
        .collect()
}

#[tokio::test]
async fn v3_events_pass_through_the_transformers() {
    let run = run(&graph(&["hi", "drop"]), &[]);
    let all = events(&run).await;
    // Changed and dropped; a named channel writes to the main log as
    // `custom:<name>`, before the event it came from, as in Python.
    assert_eq!(of(&all, "custom"), [json!("HI")]);
    assert_eq!(of(&all, "custom:said"), [json!("HI")]);
    let methods: Vec<&str> = all.iter().map(|e| e.as_ref().unwrap().method.as_str()).collect();
    assert_eq!(methods, ["values", "custom:said", "custom", "values"]);
    // Tasks events feed the lifecycle and subgraph projections and are not
    // kept; the log is numbered from 1.
    let seq: Vec<u64> = all.iter().map(|e| e.as_ref().unwrap().seq.unwrap()).collect();
    assert_eq!(seq, [1, 2, 3, 4]);
    let first = all[0].as_ref().unwrap().to_json();
    assert_eq!(first["type"], "event");
    assert_eq!(first["method"], "values");
    assert_eq!(first["params"]["namespace"], json!([]));
    assert_eq!(first["params"]["data"], json!(["in"]));
    assert_eq!(first["params"]["interrupts"], json!([]));
    assert_eq!(first["seq"], 1);
    // Python's `run.output`: the last values of the graph.
    assert_eq!(run.output().await.unwrap(), Some(json!(["in", "a"])));
    assert!(!run.interrupted().await.unwrap());
    let result = run.result().await.unwrap().unwrap();
    assert_eq!(result.state, Log(vec!["in".into(), "a".into()]));
}

#[tokio::test]
async fn projections_read_the_run_as_they_go() {
    let run = run(&graph(&["hi", "there"]), &[]);
    let values: Vec<Value> =
        run.values().unwrap().subscribe().unwrap().map(Result::unwrap).collect().await;
    assert_eq!(values, [json!(["in"]), json!(["in", "a"])]);
    // A channel has one reader.
    assert!(run.values().unwrap().subscribe().is_err());
    // A projection nobody made is an error naming those that exist.
    let missing = run.updates().unwrap_err().to_string();
    assert!(
        missing.contains("registered projections: lifecycle, messages, subgraphs, values"),
        "{missing}"
    );
    // Items of channels subscribed after the run are gone, as in Python.
    let said: StreamChannel<String> = run.projection("said").unwrap();
    let late: Vec<String> = said.subscribe().unwrap().map(Result::unwrap).collect().await;
    assert!(late.is_empty());
}

#[tokio::test]
async fn interleave_keeps_the_order_items_were_made_in() {
    let run = run(&graph(&["x", "y"]), &[]);
    let items: Vec<(String, Box<dyn std::any::Any + Send>)> =
        run.interleave(&["values", "said"]).unwrap().map(Result::unwrap).collect().await;
    let order: Vec<String> = items
        .into_iter()
        .map(|(name, item)| match name.as_str() {
            "values" => format!("values {}", item.downcast::<Value>().unwrap()),
            _ => format!("said {}", item.downcast::<String>().unwrap()),
        })
        .collect();
    assert_eq!(order, ["values [\"in\"]", "said X", "said Y", "values [\"in\",\"a\"]"]);
}

#[tokio::test]
async fn transformers_given_with_the_call_run_after_those_of_the_graph() {
    struct Exclaim;
    impl StreamTransformer for Exclaim {
        fn init(&mut self) -> Vec<(String, Projection)> {
            Vec::new()
        }
        fn process(&mut self, event: &mut ProtocolEvent) -> Result<bool> {
            if let (true, Value::String(text)) = (event.method == "custom", &mut event.data) {
                text.push('!');
            }
            Ok(true)
        }
    }
    let extra: StreamTransformerFactory = Arc::new(|_: &[String]| Box::new(Exclaim) as _);
    let run = run(&graph(&["hi"]), &[extra]);
    assert_eq!(of(&events(&run).await, "custom"), [json!("HI!")]);
}

#[tokio::test]
async fn transformers_may_not_share_a_projection_name() {
    let error = graph(&["hi"])
        .stream_events_v3(Input::New("in".into()), RunConfig::default(), &[shout()])
        .unwrap_err();
    assert!(error.to_string().contains("said"), "{error}");
}

#[tokio::test]
async fn stream_and_v2_events_are_not_transformed() {
    let modes = [StreamMode::Custom, StreamMode::Values, StreamMode::Tasks];
    let items: Vec<_> = graph(&["hi"])
        .stream(Input::New("in".into()), RunConfig::default(), &modes)
        .collect()
        .await;
    let customs: Vec<Value> = items
        .iter()
        .filter_map(|item| match item {
            Ok(StreamItem::Event(Event { kind: EventKind::Custom(value), .. })) => {
                Some(value.clone())
            }
            _ => None,
        })
        .collect();
    assert_eq!(customs, [Value::from("hi")]);
    let events: Vec<StreamEvent> = graph(&["hi"])
        .stream_events(Input::New("in".into()), RunConfig::default())
        .map(Result::unwrap)
        .collect()
        .await;
    assert_eq!(custom_chunks(&events), [Value::from("hi")]);
}

#[tokio::test]
async fn a_failing_transformer_fails_the_run() {
    let run = run(&graph(&["boom", "later"]), &[]);
    let all = events(&run).await;
    assert!(matches!(all.last(), Some(Err(Error::InvalidInput(text))) if text == "boom"));
    assert!(run.output().await.is_err());
}

fn outer(inner: Graph<Log>) -> Graph<Log> {
    StateGraph::<Log>::new()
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
        .unwrap()
}

#[tokio::test]
async fn nested_graphs_have_lifecycles_and_projections_of_their_own() {
    let outer = outer(graph(&["deep"]));
    // The inner graph's own transformers are not used, as in LangGraph.
    let custom = ModeTransformer::factory(StreamMode::Custom);
    let run =
        outer.stream_events_v3(Input::New("in".into()), RunConfig::default(), &[custom]).unwrap();
    let subgraphs = run.subgraphs().unwrap().subscribe().unwrap();
    let lifecycle = run.lifecycle().unwrap().subscribe().unwrap();
    let handles: Vec<SubgraphRunStream> = subgraphs.map(Result::unwrap).collect().await;
    assert_eq!(handles.len(), 1);
    let child = &handles[0];
    assert_eq!(child.path().len(), 1);
    assert!(child.path()[0].starts_with("call:"));
    assert_eq!(child.graph_name(), Some("call"));
    assert_eq!(child.status(), SubgraphStatus::Completed);
    let events: Vec<LifecyclePayload> = lifecycle.map(Result::unwrap).collect().await;
    let kinds: Vec<SubgraphStatus> = events.iter().map(|e| e.event).collect();
    assert_eq!(kinds, [SubgraphStatus::Started, SubgraphStatus::Completed]);
    assert_eq!(events[0].graph_name.as_deref(), Some("call"));
    assert_eq!(
        events[0].trigger_call_id.as_deref(),
        child.path()[0].split_once(':').map(|(_, id)| id)
    );
    assert_eq!(serde_json::to_value(&events[1]).unwrap()["event"], "completed");
    // The custom projection of the root shows only its own graph.
    let custom: StreamChannel<Value> = run.projection("custom").unwrap();
    assert!(custom.subscribe().unwrap().collect::<Vec<_>>().await.is_empty());
    assert_eq!(run.output().await.unwrap(), Some(json!(["in", "call"])));
}

#[tokio::test]
async fn a_subgraph_handle_shows_its_graph() {
    let outer = outer(graph(&["deep"]));
    let run = outer.stream_events_v3(Input::New("in".into()), RunConfig::default(), &[]).unwrap();
    let mut subgraphs = run.subgraphs().unwrap().subscribe().unwrap();
    let child = subgraphs.next().await.unwrap().unwrap();
    let values: Vec<Value> =
        child.values().unwrap().subscribe().unwrap().map(Result::unwrap).collect().await;
    // As in Python, the handle exists from the first task of the subgraph,
    // after the values of its input.
    assert_eq!(values, [json!(["x", "a"])]);
    assert_eq!(child.output().await.unwrap(), Some(json!(["x", "a"])));
    // Reading the subgraph ran the run only until it ended: the main log,
    // subscribed now, gets the rest.
    let log: Vec<ProtocolEvent> = run.events().unwrap().map(Result::unwrap).collect().await;
    let last = log.last().unwrap();
    assert_eq!((last.method.as_str(), &last.data), ("values", &json!(["in", "call"])));
}

/// A messages graph whose node calls a model.
fn model_graph(model: Arc<FakeChatModel>) -> Graph<MessagesState> {
    StateGraph::<MessagesState>::new()
        .add_node("agent", move |state: Arc<MessagesState>, context: Context| {
            let model = Arc::clone(&model);
            async move {
                let request = ChatRequest::new(state.messages.clone());
                let reply = context.generate(model.as_ref(), &request).await?;
                Ok(vec![Message::Ai(reply)])
            }
        })
        .add_edge(START, "agent")
        .compile()
        .unwrap()
}

#[tokio::test]
async fn model_replies_stream_as_chat_model_streams() {
    let model = FakeChatModel::new([Ok(AiMessage::new("hello world"))]).with_chunk_chars(3);
    let graph = model_graph(Arc::new(model));
    let run = graph
        .stream_events_v3(Input::New(vec![Message::human("hi")]), RunConfig::default(), &[])
        .unwrap();
    let mut messages = run.messages().unwrap().subscribe().unwrap();
    let reply = messages.next().await.unwrap().unwrap();
    assert_eq!(reply.node(), Some("agent"));
    let deltas: Vec<String> = reply.text().stream().map(Result::unwrap).collect().await;
    assert_eq!(deltas, ["hel", "lo ", "wor", "ld"]);
    assert_eq!(reply.text().get().await.unwrap().unwrap(), "hello world");
    let output = reply.output().await.unwrap().unwrap();
    assert_eq!(output.text(), "hello world");
    assert!(output.id.as_deref().unwrap().starts_with("lc_run--"));
    // The reply the node returns has the same id: it is not streamed again.
    assert!(messages.next().await.is_none());
    let events = reply.events();
    assert_eq!(events[0]["event"], "message-start");
    assert_eq!(events.last().unwrap()["event"], "message-finish");
}

#[tokio::test]
async fn tool_calls_have_a_projection_with_their_transformer() {
    let graph = StateGraph::<Log>::new()
        .add_node("tools", |_, context: Context| async move {
            let call = langchain_core::ToolCall {
                extras: Default::default(),
                id: "c1".into(),
                name: "search".into(),
                args: json!({"q": "x"}),
            };
            context.tool_started(&call);
            context.tool_progress_for(&call.id, json!("half"))?;
            let message = langchain_core::messages::ToolMessage::new("c1", "search", "found");
            context.tool_ended(&message);
            Ok("tools".to_owned())
        })
        .add_edge(START, "tools")
        .add_edge("tools", END)
        .compile()
        .unwrap();
    let run = graph
        .stream_events_v3(
            Input::New("in".into()),
            RunConfig::default(),
            &[ToolCallTransformer::factory()],
        )
        .unwrap();
    let calls: Vec<ToolCallStream> =
        run.tool_calls().unwrap().subscribe().unwrap().map(Result::unwrap).collect().await;
    assert_eq!(calls.len(), 1);
    assert_eq!(calls[0].tool_name(), "search");
    assert_eq!(calls[0].input(), &json!({"q": "x"}));
    assert!(calls[0].completed());
    assert_eq!(calls[0].output(), Some(json!("found")));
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
    let run = graph(&["hi"]).stream_events_v3(Input::New("in".into()), config, &[]).unwrap();
    assert_eq!(of(&events(&run).await, "custom"), [json!("HI")]);
    assert_eq!(custom_chunks(&recorder.0.lock().unwrap()), [Value::from("hi")]);
}

#[tokio::test]
async fn every_event_comes_before_the_end_of_a_busy_run() {
    // More events than the runtime lets a receiver take in one go.
    let said: &'static [&'static str] = Box::leak(vec!["x"; 1000].into_boxed_slice());
    let run = run(&graph(said), &[]);
    assert_eq!(of(&events(&run).await, "custom").len(), 1000);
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
