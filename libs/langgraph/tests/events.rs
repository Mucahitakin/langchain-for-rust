//! Run events: `stream_events`, callback handlers, and the prebuilt tool node.

#![allow(clippy::unwrap_used, clippy::panic)]

use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use async_trait::async_trait;
use futures::StreamExt;
use langchain_core::testing::FakeChatModel;
use langchain_core::tools::{FnTool, ToolLimits};
use langchain_core::{
    AiMessage, ChatRequest, ContentBlock, Error, Message, Result, Tool, ToolCall,
};
use langgraph::func::{EntryContext, Entrypoint, Task};
use langgraph::prebuilt::{
    MessagesState, ToolCallWithContext, ToolErrors, ToolNode, route_tool_calls, tools_condition,
};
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

fn two_nodes() -> Graph<Log> {
    StateGraph::<Log>::new()
        .add_node("a", |_, _| async { Ok("a".to_owned()) })
        .add_node("b", |_, _| async { Ok("b".to_owned()) })
        .add_edge(START, "a")
        .add_edge("a", "b")
        .add_edge("b", END)
        .compile()
        .unwrap()
}

async fn collect<S: State>(
    graph: &Graph<S>,
    input: S::Update,
    config: RunConfig,
) -> Vec<StreamEvent> {
    graph.stream_events(Input::New(input), config).map(|event| event.unwrap()).collect().await
}

fn names(events: &[StreamEvent]) -> Vec<String> {
    events.iter().map(|event| format!("{} {}", event.event, event.name)).collect()
}

fn find<'a>(events: &'a [StreamEvent], kind: EventType, name: &str) -> &'a StreamEvent {
    events.iter().find(|event| event.event == kind && event.name == name).unwrap()
}

#[tokio::test]
async fn a_two_node_graph_reports_nested_runs_in_order() {
    let config = RunConfig::default().with_tags(["t"]).with_metadata("user", "u1");
    let events = collect(&two_nodes(), "in".into(), config).await;
    assert_eq!(
        names(&events),
        [
            "on_chain_start LangGraph",
            // The state after the input, like Python's values stream.
            "on_chain_stream LangGraph",
            "on_chain_start a",
            "on_chain_end a",
            "on_chain_stream LangGraph",
            "on_chain_start b",
            "on_chain_end b",
            "on_chain_stream LangGraph",
            "on_chain_end LangGraph",
        ]
    );
    let root = &events[0];
    assert!(root.parent_ids.is_empty());
    assert_eq!(root.data.input, Some(json!("in")));
    assert_eq!(events[8].run_id, root.run_id);
    assert_eq!(events[8].data.output, Some(json!(["in", "a", "b"])));
    assert_eq!(events[1].data.chunk, Some(json!(["in"])));
    assert_eq!(events[4].data.chunk, Some(json!(["in", "a"])));

    let (start_a, end_a) = (&events[2], &events[3]);
    assert_eq!(start_a.run_id, end_a.run_id);
    assert_ne!(start_a.run_id, root.run_id);
    assert_eq!(start_a.parent_ids, std::slice::from_ref(&root.run_id));
    assert_eq!(start_a.data.input, Some(json!(["in"])));
    assert_eq!(end_a.data.output, Some(json!("a")));
    assert_eq!(start_a.metadata["langgraph_node"], "a");
    assert_eq!(start_a.metadata["langgraph_step"], 1);
    assert_eq!(events[5].metadata["langgraph_step"], 2);
    assert!(events.iter().all(|event| event.tags == ["t"] && event.metadata["user"] == "u1"));
}

#[tokio::test]
async fn a_subgraph_is_a_run_inside_the_node_that_calls_it() {
    let inner = StateGraph::<Log>::new()
        .add_node("x", |_, _| async { Ok("x".to_owned()) })
        .add_edge(START, "x")
        .compile()
        .unwrap();
    let graph = StateGraph::<Log>::new()
        .add_node("outer", move |_, ctx: Context| {
            let inner = inner.clone();
            async move {
                let state = ctx.invoke(&inner, "inner", "go".into()).await?;
                Ok(state.0.join(","))
            }
        })
        .add_edge(START, "outer")
        .compile()
        .unwrap();
    let events = collect(&graph, "in".into(), RunConfig::default().with_run_name("main")).await;
    assert_eq!(
        names(&events),
        [
            "on_chain_start main",
            "on_chain_stream main",
            "on_chain_start outer",
            "on_chain_start inner",
            "on_chain_stream inner",
            "on_chain_start x",
            "on_chain_end x",
            "on_chain_stream inner",
            "on_chain_end inner",
            "on_chain_end outer",
            "on_chain_stream main",
            "on_chain_end main",
        ]
    );
    let (root, outer, inner) = (&events[0], &events[2], &events[3]);
    assert_eq!(inner.parent_ids, [root.run_id.clone(), outer.run_id.clone()]);
    assert_eq!(
        events[5].parent_ids,
        [root.run_id.clone(), outer.run_id.clone(), inner.run_id.clone()]
    );
    assert_eq!(events[8].data.output, Some(json!(["go", "x"])));
    assert_eq!(events[5].metadata["langgraph_node"], "x");
}

fn model_graph(model: Arc<FakeChatModel>) -> Graph<MessagesState> {
    StateGraph::<MessagesState>::new()
        .add_node("agent", move |state: Arc<MessagesState>, ctx: Context| {
            let model = Arc::clone(&model);
            async move {
                let request = ChatRequest::new(state.messages.clone());
                Ok(vec![Message::Ai(ctx.generate(&*model, &request).await?)])
            }
        })
        .add_edge(START, "agent")
        .compile()
        .unwrap()
}

#[tokio::test]
async fn model_calls_report_start_chunks_and_end() {
    let model = FakeChatModel::new([Ok(AiMessage::new("hello world"))]).with_chunk_chars(3);
    let graph = model_graph(Arc::new(model));
    let events = collect(&graph, vec![Message::human("hi")], RunConfig::default()).await;
    let models: Vec<&StreamEvent> =
        events.iter().filter(|event| event.event.run_type() == "chat_model").collect();
    let kinds: Vec<&str> = models.iter().map(|event| event.event.as_str()).collect();
    assert_eq!(
        kinds,
        [
            "on_chat_model_start",
            "on_chat_model_stream",
            "on_chat_model_stream",
            "on_chat_model_stream",
            "on_chat_model_stream",
            "on_chat_model_end",
        ]
    );
    let texts: Vec<&str> = models[1..5]
        .iter()
        .map(|event| event.data.chunk.as_ref().unwrap()["deltas"][0]["text"].as_str().unwrap())
        .collect();
    assert_eq!(texts.concat(), "hello world");
    let node = find(&events, EventType::OnChainStart, "agent");
    let start = models[0];
    assert_eq!(start.name, "fake");
    assert_eq!(start.parent_ids, [events[0].run_id.clone(), node.run_id.clone()]);
    assert!(models.iter().all(|event| event.run_id == start.run_id));
    assert_eq!(start.metadata["langgraph_node"], "agent");
    assert_eq!(start.metadata["ls_provider"], "fake");
    assert_eq!(start.data.input.as_ref().unwrap()["messages"][0]["role"], "human");
    assert_eq!(models[5].data.output.as_ref().unwrap()["content"][0]["text"], "hello world");
}

#[tokio::test]
async fn messages_mode_and_run_events_work_together() {
    let model = FakeChatModel::new([Ok(AiMessage::new("abcd"))]).with_chunk_chars(2);
    let graph = model_graph(Arc::new(model));
    let seen = Arc::new(Recorder::default());
    let config = RunConfig::default().with_callback(seen.clone());
    let items: Vec<_> = graph
        .stream(Input::New(vec![Message::human("hi")]), config, &[StreamMode::Messages])
        .collect()
        .await;
    let chunks = items
        .iter()
        .filter(|item| {
            matches!(item, Ok(StreamItem::Event(Event { kind: EventKind::Message { .. }, .. })))
        })
        .count();
    assert_eq!(chunks, 2);
    let streamed =
        seen.events().iter().filter(|event| event.event == EventType::OnChatModelStream).count();
    assert_eq!(streamed, 2);
}

fn tool(name: &str, fail: bool) -> Arc<dyn Tool> {
    let tool = FnTool::new(name, "test", move |args: Map<String, Value>| async move {
        if fail {
            return Err(Error::Tool("broken".into()));
        }
        Ok(format!("got {}", Value::Object(args)))
    });
    Arc::new(tool.unwrap())
}

fn call(id: &str, name: &str) -> ToolCall {
    ToolCall {
        extras: Default::default(),
        id: id.into(),
        name: name.into(),
        args: json!({"x": id}),
    }
}

fn reply_with(calls: Vec<ToolCall>) -> Message {
    let content = calls.into_iter().map(ContentBlock::ToolCall).collect();
    Message::Ai(AiMessage { content, ..AiMessage::default() })
}

fn tools_graph(node: ToolNode) -> Graph<MessagesState> {
    StateGraph::<MessagesState>::new()
        .add_node("tools", node.node())
        .add_edge(START, "tools")
        .compile()
        .unwrap()
}

#[tokio::test]
async fn the_tool_node_answers_in_order_and_reports_tools() {
    let node = ToolNode::new([tool("good", false), tool("bad", false), tool("broken", true)])
        .unwrap()
        .with_tool_errors(ToolErrors::Message)
        .with_max_concurrency(2);
    let graph = tools_graph(node);
    let input = vec![reply_with(vec![call("1", "good"), call("2", "broken"), call("3", "nope")])];
    let events = collect(&graph, input.clone(), RunConfig::default()).await;

    let output = graph.invoke(input, &RunConfig::default()).await.unwrap();
    let answers: Vec<_> = output.state.messages[1..]
        .iter()
        .map(|message| match message {
            Message::Tool(message) => message.clone(),
            other => panic!("{other:?}"),
        })
        .collect();
    let ids: Vec<&str> = answers.iter().map(|answer| answer.tool_call_id.as_str()).collect();
    assert_eq!(ids, ["1", "2", "3"]);
    assert_eq!(answers[0].content, r#"got {"x":"1"}"#);
    assert!(!answers[0].is_error);
    assert_eq!(answers[1].content, "Error: ToolException('broken')\n Please fix your mistakes.");
    assert!(answers[1].is_error);
    assert!(answers[2].is_error);
    assert!(answers[2].content.contains("nope is not a valid tool"), "{}", answers[2].content);
    assert!(answers[2].content.contains("bad, broken, good"), "{}", answers[2].content);

    let tools: Vec<String> =
        names(&events).into_iter().filter(|name| name.starts_with("on_tool")).collect();
    assert_eq!(tools.len(), 4, "{tools:?}");
    let good = find(&events, EventType::OnToolStart, "good");
    let end = find(&events, EventType::OnToolEnd, "good");
    assert_eq!(good.run_id, end.run_id);
    assert_eq!(good.data.input, Some(json!({"x": "1"})));
    assert_eq!(good.metadata["tool_call_id"], "1");
    assert_eq!(end.data.output.as_ref().unwrap()["content"], r#"got {"x":"1"}"#);
    let node = find(&events, EventType::OnChainStart, "tools");
    assert_eq!(good.parent_ids.last(), Some(&node.run_id));
    let failed = find(&events, EventType::OnToolError, "broken");
    assert_eq!(failed.data.error.as_deref(), Some("tool error: broken"));
    assert!(events.iter().all(|event| event.name != "nope"));
}

#[tokio::test]
async fn tool_errors_can_be_custom_or_raised() {
    let input = vec![reply_with(vec![call("1", "broken")])];
    let custom = ToolNode::new([tool("broken", true)])
        .unwrap()
        .with_tool_errors(ToolErrors::With(Arc::new(|call, _| format!("sorry {}", call.id))));
    let output = tools_graph(custom).invoke(input.clone(), &RunConfig::default()).await.unwrap();
    assert_eq!(output.state.messages[1].text(), "sorry 1");

    let raised = ToolNode::new([tool("broken", true)]).unwrap().with_tool_errors(ToolErrors::Raise);
    let error = tools_graph(raised).invoke(input.clone(), &RunConfig::default()).await.unwrap_err();
    assert!(matches!(error, Error::Tool(_)), "{error}");

    // LangGraph's default raises every error but arguments that do not fit.
    let default = ToolNode::new([tool("broken", true)]).unwrap();
    let error = tools_graph(default).invoke(input, &RunConfig::default()).await.unwrap_err();
    assert!(matches!(error, Error::Tool(_)), "{error}");
    let typed: Arc<dyn Tool> = Arc::new(
        FnTool::new("typed", "", |_: Map<String, Value>| async move {
            Err::<String, _>(Error::InvalidInput(
                "arguments do not match the schema: invalid type: string \"x\", expected i64"
                    .into(),
            ))
        })
        .unwrap(),
    );
    let wrong = vec![reply_with(vec![ToolCall {
        extras: Default::default(),
        id: "1".into(),
        name: "typed".into(),
        args: json!({"n": "x"}),
    }])];
    let output = tools_graph(ToolNode::new([typed]).unwrap())
        .invoke(wrong, &RunConfig::default())
        .await
        .unwrap();
    let text = output.state.messages[1].text();
    assert!(
        text.starts_with("Error invoking tool 'typed' with kwargs {'n': 'x'} with error:\n "),
        "{text}"
    );
    assert!(text.ends_with("\n Please fix the error and try again."), "{text}");

    let not_a_reply = vec![Message::human("hi")];
    let plain = ToolNode::new([tool("broken", true)]).unwrap();
    assert!(tools_graph(plain).invoke(not_a_reply, &RunConfig::default()).await.is_err());
}

#[tokio::test]
async fn the_tool_node_respects_tool_limits() {
    let slow: Arc<dyn Tool> = Arc::new(
        FnTool::new("slow", "", |_: Map<String, Value>| async {
            tokio::time::sleep(std::time::Duration::from_secs(5)).await;
            Ok("x".repeat(100))
        })
        .unwrap(),
    );
    let long: Arc<dyn Tool> = Arc::new(
        FnTool::new("long", "", |_: Map<String, Value>| async { Ok("x".repeat(100)) }).unwrap(),
    );
    let limits = ToolLimits { timeout: std::time::Duration::from_millis(10), max_output_bytes: 80 };
    let node = ToolNode::new([slow, long])
        .unwrap()
        .with_limits(limits)
        .with_tool_errors(ToolErrors::Message);
    let input = vec![reply_with(vec![call("1", "slow"), call("2", "long")])];
    let output = tools_graph(node).invoke(input, &RunConfig::default()).await.unwrap();
    let texts: Vec<String> = output.state.messages[1..].iter().map(Message::text).collect();
    assert_eq!(texts[0], "Error: ToolException('the tool timed out')\n Please fix your mistakes.");
    assert_eq!(texts[1], format!("{}\n[output truncated]", "x".repeat(80)));
}

#[tokio::test]
async fn the_classic_agent_loop_runs_and_streams() {
    let model = FakeChatModel::new([
        Ok(match reply_with(vec![call("1", "good"), call("2", "good")]) {
            Message::Ai(reply) => reply,
            _ => unreachable!(),
        }),
        Ok(AiMessage::new("done")),
    ])
    .with_chunk_chars(2);
    let model = Arc::new(model);
    let agent = Arc::clone(&model);
    let graph = StateGraph::<MessagesState>::new()
        .add_node("agent", move |state: Arc<MessagesState>, ctx: Context| {
            let model = Arc::clone(&agent);
            async move {
                let request = ChatRequest::new(state.messages.clone());
                Ok(vec![Message::Ai(ctx.generate(&*model, &request).await?)])
            }
        })
        .add_node("tools", ToolNode::new([tool("good", false)]).unwrap().node())
        .add_edge(START, "agent")
        .add_conditional_edges("agent", tools_condition, ["tools", END])
        .add_edge("tools", "agent")
        .compile()
        .unwrap();
    let filter = EventFilter::new().include_types(["chat_model", "tool"]).exclude_names(["nobody"]);
    let events: Vec<StreamEvent> = graph
        .stream_events_with(Input::New(vec![Message::human("hi")]), RunConfig::default(), filter)
        .map(|event| event.unwrap())
        .collect()
        .await;
    let kinds: Vec<&str> = events.iter().map(|event| event.event.as_str()).collect();
    assert_eq!(kinds.first(), Some(&"on_chat_model_start"));
    assert_eq!(kinds.iter().filter(|kind| **kind == "on_tool_start").count(), 2);
    assert_eq!(kinds.iter().filter(|kind| **kind == "on_tool_end").count(), 2);
    assert_eq!(kinds.iter().filter(|kind| **kind == "on_chat_model_end").count(), 2);
    assert_eq!(kinds.last(), Some(&"on_chat_model_end"));
    assert_eq!(model.requests().len(), 2);
    assert_eq!(model.requests()[1].messages.len(), 4);
}

#[tokio::test]
async fn one_task_per_call_with_send() {
    let graph = StateGraph::<MessagesState>::new()
        .add_node("plan", |state: Arc<MessagesState>, _| async move {
            let Some(Message::Ai(reply)) = state.messages.last() else { unreachable!() };
            let sends: Vec<Goto> = reply
                .tool_calls()
                .map(|call| Goto::send("tools", ToolCallWithContext::new(call.clone(), &*state)?))
                .collect::<Result<_>>()?;
            Ok(Command::goto(sends))
        })
        .add_node_with_input(
            "tools",
            ToolNode::new([tool("good", false)]).unwrap().input_node::<MessagesState>(),
        )
        .add_edge(START, "plan")
        .compile()
        .unwrap();
    let route = route_tool_calls::<MessagesState>("tools", END);
    let input = vec![reply_with(vec![call("1", "good"), call("2", "good")])];
    assert_eq!(route(&MessagesState { messages: input.clone() }), "tools");
    let output = graph.invoke(input, &RunConfig::default()).await.unwrap();
    assert_eq!(output.state.messages.len(), 3);
    assert_eq!(route(&output.state), END);
}

#[tokio::test]
async fn custom_events_carry_the_run_that_dispatched_them() {
    let graph = StateGraph::<Log>::new()
        .add_node("a", |_, ctx: Context| async move {
            ctx.dispatch_custom_event("progress", json!({"done": 1}))?;
            Ok("a".to_owned())
        })
        .add_edge(START, "a")
        .compile()
        .unwrap();
    let events = collect(&graph, "in".into(), RunConfig::default()).await;
    let custom = find(&events, EventType::OnCustomEvent, "progress");
    assert_eq!(custom.data.chunk, Some(json!({"done": 1})));
    assert_eq!(custom.run_id, find(&events, EventType::OnChainStart, "a").run_id);

    // Without listeners nothing is reported and nothing fails.
    let output = graph.invoke("in".into(), &RunConfig::default()).await.unwrap();
    assert_eq!(output.state.0, ["in", "a"]);
    let listens = StateGraph::<Log>::new()
        .add_node("a", |_, ctx: Context| async move { Ok(ctx.has_event_listeners().to_string()) })
        .add_edge(START, "a")
        .compile()
        .unwrap();
    let quiet = listens.invoke("in".into(), &RunConfig::default()).await.unwrap();
    assert_eq!(quiet.state.0[1], "false");
    let events = collect(&listens, "in".into(), RunConfig::default()).await;
    assert_eq!(events.last().unwrap().data.output, Some(json!(["in", "true"])));
}

#[tokio::test]
async fn filters_pick_events_by_name_type_and_tag() {
    let graph = two_nodes();
    let run = |filter: EventFilter| {
        graph
            .stream_events_with(
                Input::New("in".into()),
                RunConfig::default().with_tags(["t"]),
                filter,
            )
            .map(|event| event.unwrap())
            .collect::<Vec<_>>()
    };
    let only_a = run(EventFilter::new().include_names(["a"])).await;
    assert_eq!(names(&only_a), ["on_chain_start a", "on_chain_end a"]);
    let no_nodes = run(EventFilter::new().exclude_names(["a", "b"])).await;
    assert_eq!(no_nodes.len(), 5);
    assert!(run(EventFilter::new().include_types(["tool"])).await.is_empty());
    assert_eq!(run(EventFilter::new().include_tags(["t"])).await.len(), 9);
    assert!(run(EventFilter::new().exclude_tags(["t"])).await.is_empty());
}

#[derive(Default)]
struct Recorder {
    events: Mutex<Vec<StreamEvent>>,
    starts: AtomicUsize,
}

impl Recorder {
    fn events(&self) -> Vec<StreamEvent> {
        self.events.lock().unwrap().clone()
    }
}

#[async_trait]
impl CallbackHandler for Recorder {
    async fn on_event(&self, event: &StreamEvent) -> Result<()> {
        self.events.lock().unwrap().push(event.clone());
        if event.event == EventType::OnChainStart {
            self.on_chain_start(event).await?;
        }
        Ok(())
    }

    async fn on_chain_start(&self, _event: &StreamEvent) -> Result<()> {
        self.starts.fetch_add(1, Ordering::SeqCst);
        Ok(())
    }
}

#[tokio::test]
async fn handlers_see_the_events_of_the_stream() {
    let recorder = Arc::new(Recorder::default());
    let config = RunConfig::default().with_callback(recorder.clone());
    let streamed = collect(&two_nodes(), "in".into(), config.clone()).await;
    assert_eq!(recorder.events(), streamed);
    assert_eq!(recorder.starts.load(Ordering::SeqCst), 3);

    // Plain runs report to handlers too.
    let invoked = Arc::new(Recorder::default());
    let config = RunConfig::default().with_callbacks([invoked.clone() as Arc<dyn CallbackHandler>]);
    let _ = two_nodes().invoke("in".into(), &config).await.unwrap();
    assert_eq!(names(&invoked.events()), names(&streamed));
}

struct Failing {
    panics: bool,
    strict: bool,
}

#[async_trait]
impl CallbackHandler for Failing {
    fn raise_error(&self) -> bool {
        self.strict
    }

    async fn on_chain_end(&self, _event: &StreamEvent) -> Result<()> {
        if self.panics {
            panic!("handler panicked");
        }
        Err(Error::Config("handler failed".into()))
    }
}

#[tokio::test]
async fn failing_handlers_do_not_break_the_run_unless_strict() {
    let recorder = Arc::new(Recorder::default());
    let config = RunConfig::default()
        .with_callback(Arc::new(Failing { panics: true, strict: false }))
        .with_callback(Arc::new(Failing { panics: false, strict: false }))
        .with_callback(recorder.clone());
    let output = two_nodes().invoke("in".into(), &config).await.unwrap();
    assert_eq!(output.state.0, ["in", "a", "b"]);
    assert_eq!(recorder.events().len(), 9);

    let strict =
        RunConfig::default().with_callback(Arc::new(Failing { panics: false, strict: true }));
    let error = two_nodes().invoke("in".into(), &strict).await.unwrap_err();
    assert!(error.to_string().contains("handler failed"), "{error}");
}

struct Flag(Arc<AtomicBool>);

impl Drop for Flag {
    fn drop(&mut self) {
        self.0.store(true, Ordering::SeqCst);
    }
}

#[tokio::test]
async fn dropping_the_stream_stops_the_run() {
    let dropped = Arc::new(AtomicBool::new(false));
    let flag = Arc::clone(&dropped);
    let recorder = Arc::new(Recorder::default());
    let graph = StateGraph::<Log>::new()
        .add_node("wait", move |_, _| {
            let guard = Flag(Arc::clone(&flag));
            async move {
                let _guard = guard;
                futures::future::pending::<()>().await;
                Ok("never".to_owned())
            }
        })
        .add_edge(START, "wait")
        .compile()
        .unwrap();
    let config = RunConfig::default().with_callback(recorder.clone());
    let mut events = graph.stream_events(Input::New("in".into()), config);
    let first = events.next().await.unwrap().unwrap();
    assert_eq!(first.event, EventType::OnChainStart);
    let input = events.next().await.unwrap().unwrap();
    assert_eq!(input.event, EventType::OnChainStream);
    let third = events.next().await.unwrap().unwrap();
    assert_eq!(third.name, "wait");
    assert!(!dropped.load(Ordering::SeqCst));
    drop(events);
    assert!(dropped.load(Ordering::SeqCst));
    // Nothing holds the handler any more: no task was left behind.
    assert_eq!(Arc::strong_count(&recorder), 1);
}

#[tokio::test]
async fn failed_runs_end_with_an_error_event_and_the_error() {
    let graph = StateGraph::<Log>::new()
        .add_node("a", |_, _| async { Err::<String, _>(Error::Tool("boom".into())) })
        .add_edge(START, "a")
        .compile()
        .unwrap();
    let items: Vec<Result<StreamEvent>> =
        graph.stream_events(Input::New("in".into()), RunConfig::default()).collect().await;
    let (last, events) = items.split_last().unwrap();
    assert!(matches!(last, Err(Error::Tool(_))));
    let events: Vec<StreamEvent> =
        events.iter().map(|event| event.as_ref().unwrap().clone()).collect();
    assert_eq!(
        names(&events),
        [
            "on_chain_start LangGraph",
            "on_chain_stream LangGraph",
            "on_chain_start a",
            "on_chain_error a",
            "on_chain_error LangGraph"
        ]
    );
    assert_eq!(events[3].data.error.as_deref(), Some("tool error: boom"));
}

#[tokio::test]
async fn interrupted_nodes_end_with_an_error_event() {
    let graph = StateGraph::<Log>::new()
        .add_node("ask", |_, ctx: Context| async move {
            let answer: String = ctx.interrupt("why?")?;
            Ok(answer)
        })
        .add_edge(START, "ask")
        .compile_with(CompileOptions {
            checkpointer: Some(Arc::new(InMemorySaver::new())),
            ..CompileOptions::default()
        })
        .unwrap();
    let config = RunConfig::thread("t").unwrap();
    let events = collect(&graph, "in".into(), config.clone()).await;
    assert_eq!(events[3].event, EventType::OnChainError);
    assert_eq!(events[4].event, EventType::OnChainEnd);
    assert_eq!(events[0].metadata["thread_id"], "t");
    let resumed: Vec<StreamEvent> = graph
        .stream_events(Input::Resume(Answers::One(json!("because"))), config)
        .map(|event| event.unwrap())
        .collect()
        .await;
    assert_eq!(resumed[0].data.input, Some(json!({"resume": "because"})));
    assert_eq!(resumed.last().unwrap().data.output, Some(json!(["in", "because"])));
}

#[tokio::test]
async fn entrypoints_report_their_values_and_tasks() {
    let double = Task::new("double", |x: i64, _ctx| async move { Ok(x * 2) }).unwrap();
    let workflow = Entrypoint::builder("workflow")
        .build(move |x: i64, ctx: EntryContext| {
            let double = double.clone();
            async move { double.call(&ctx, x).await }
        })
        .unwrap();
    let events: Vec<StreamEvent> = workflow
        .stream_events(Input::New(4), RunConfig::default())
        .map(|event| event.unwrap())
        .collect()
        .await;
    assert_eq!(
        names(&events),
        [
            "on_chain_start workflow",
            "on_chain_start workflow",
            "on_chain_start double",
            "on_chain_end double",
            "on_chain_end workflow",
            "on_chain_stream workflow",
            "on_chain_end workflow",
        ]
    );
    assert_eq!(events[0].data.input, Some(json!(4)));
    assert_eq!(events[1].data.input, Some(json!(4)));
    assert_eq!(events[3].data.output, Some(json!(8)));
    assert_eq!(events[4].data.output, Some(json!(8)));
    assert_eq!(events[5].data.chunk, Some(json!(8)));
    assert_eq!(events[6].data.output, Some(json!(8)));
    assert_eq!(events[2].parent_ids, [events[0].run_id.clone(), events[1].run_id.clone()]);

    let recorder = Arc::new(Recorder::default());
    let config = RunConfig::default().with_callback(recorder.clone());
    assert_eq!(workflow.invoke(4, &config).await.unwrap().state, Some(8));
    assert_eq!(recorder.events().last().unwrap().data.output, Some(json!(8)));
}

#[tokio::test]
async fn model_replies_are_named_after_their_run_like_python() {
    // Python gives a reply without a provider id `lc_run--<run id>`, the id of
    // the chat model run its callbacks report.
    let model = FakeChatModel::new([Ok(AiMessage::new("hello"))]).with_chunk_chars(2);
    let graph = model_graph(Arc::new(model));
    let events = collect(&graph, vec![Message::human("hi")], RunConfig::default()).await;
    let models: Vec<&StreamEvent> =
        events.iter().filter(|event| event.event.run_type() == "chat_model").collect();
    let expected = format!("lc_run--{}", models[0].run_id);
    for chunk in models.iter().filter_map(|event| event.data.chunk.as_ref()) {
        assert_eq!(chunk["id"], expected.as_str());
    }
    let end = models.last().unwrap().data.output.as_ref().unwrap();
    assert_eq!(end["id"], expected.as_str());

    // Without listeners, a run of its own: `lc_run--<run id>-0`.
    let model = FakeChatModel::new([Ok(AiMessage::new("hello"))]);
    let graph = model_graph(Arc::new(model));
    let output = graph.invoke(vec![Message::human("hi")], &RunConfig::default()).await.unwrap();
    let id = output.state.messages[1].id().unwrap().to_owned();
    assert!(id.starts_with("lc_run--") && id.ends_with("-0") && id.len() > 12, "{id}");
}
