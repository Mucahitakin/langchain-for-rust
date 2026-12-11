//! Redacting what an agent streams, Python's `_PIIStreamTransformer`, which
//! applies to `stream_events(version="v3")` only.

#![allow(clippy::unwrap_used)]

use std::sync::{Arc, Mutex};

use async_trait::async_trait;
use futures::StreamExt;
use langchain::agents::middleware::{Pii, PiiKind, PiiStrategy};
use langchain::agents::*;
use langchain::core::callbacks::{CallbackHandler, EventType, StreamEvent};
use langchain::core::messages::AiMessageChunk;
use langchain::testing::FakeChatModel;
use langchain::tools::FnTool;
use langchain::*;
use langgraph::{
    Event, EventKind, ProtocolEvent, RunConfig, RunOutput, Status, StreamItem, StreamMessage,
    StreamMode,
};
use schemars::JsonSchema;
use serde::Deserialize;
use serde_json::json;

const EMAIL: &str = "alice@example.com";

#[derive(Deserialize, JsonSchema)]
struct Text {
    text: String,
}

fn echo() -> FnTool {
    FnTool::new("echo", "Repeats.", |x: Text| async move { Ok(x.text) }).unwrap()
}

/// A reply long enough that some of it streams before the model call ends.
fn long_reply() -> String {
    format!("Write to {EMAIL} today. {}Bye.", "Padding words go here. ".repeat(10))
}

fn model(replies: Vec<Result<AiMessage>>) -> Arc<FakeChatModel> {
    Arc::new(FakeChatModel::new(replies).with_chunk_chars(3))
}

fn redacting(pii: Pii, model: Arc<FakeChatModel>) -> Agent {
    Agent::builder(model).tool(echo()).middleware(pii).build().unwrap()
}

fn output_pii(strategy: PiiStrategy) -> Pii {
    Pii::new(PiiKind::Email, strategy).unwrap().apply_to_output(true)
}

/// A v3 run of the agent.
fn start(agent: &Agent) -> langgraph::GraphRunStream<AgentState> {
    let input = Agent::input(vec![Message::human("hi")]);
    agent.stream_events_v3(input, &RunConfig::default(), &[]).unwrap()
}

/// The main event log of a v3 run.
async fn events(agent: &Agent) -> Result<Vec<ProtocolEvent>> {
    let run = start(agent);
    run.events().unwrap().collect::<Vec<_>>().await.into_iter().collect()
}

/// The protocol events of model output in the log.
fn message_events(events: &[ProtocolEvent]) -> Vec<&serde_json::Value> {
    events.iter().filter(|e| e.method == "messages").map(|e| &e.data[0]).collect()
}

/// Streamed text deltas, as they went out.
fn texts(events: &[ProtocolEvent]) -> Vec<String> {
    message_events(events)
        .into_iter()
        .filter(|e| e["event"] == "content-block-delta" && e["delta"]["type"] == "text-delta")
        .map(|e| e["delta"]["text"].as_str().unwrap().to_owned())
        .collect()
}

/// Whole text blocks, as their finish carries them.
fn finished(events: &[ProtocolEvent]) -> Vec<String> {
    message_events(events)
        .into_iter()
        .filter(|e| e["event"] == "content-block-finish" && e["content"]["type"] == "text")
        .map(|e| e["content"]["text"].as_str().unwrap().to_owned())
        .collect()
}

#[tokio::test]
async fn streamed_text_is_redacted_even_when_split_across_chunks() {
    let reply = long_reply();
    let redacted = reply.replace(EMAIL, "[REDACTED_EMAIL]");
    let agent = redacting(output_pii(PiiStrategy::Redact), model(vec![Ok(AiMessage::new(&reply))]));
    let events = events(&agent).await.unwrap();
    let texts = texts(&events);
    // Tasks events feed LangGraph's projections and are not kept.
    assert!(events.iter().all(|event| event.method != "tasks"));
    assert!(texts.iter().all(|text| !text.contains('@')), "{texts:?}");
    // Text further back than the lookback streams before the call ends; the
    // last 128 characters are held back, and the finish carries it all.
    let sent = texts.concat();
    assert!(!sent.is_empty());
    assert_eq!(sent.chars().count(), redacted.chars().count() - 128);
    assert!(redacted.starts_with(&sent));
    assert_eq!(finished(&events), [redacted]);
}

#[tokio::test]
async fn the_messages_projection_shows_the_redacted_reply() {
    let reply = long_reply();
    let redacted = reply.replace(EMAIL, "[REDACTED_EMAIL]");
    let agent = redacting(output_pii(PiiStrategy::Redact), model(vec![Ok(AiMessage::new(&reply))]));
    let run = start(&agent);
    let mut messages = run.messages().unwrap().subscribe().unwrap();
    let first = messages.next().await.unwrap().unwrap();
    let deltas: Vec<String> = first.text().stream().map(Result::unwrap).collect().await;
    // The held-back tail comes from the finish, as Python's
    // `ChatModelStream` takes it.
    assert_eq!(deltas.concat(), redacted);
    assert_eq!(first.output().await.unwrap().unwrap().text(), redacted);
}

#[tokio::test]
async fn short_replies_come_out_whole_at_the_end_of_the_call() {
    let agent = redacting(
        output_pii(PiiStrategy::Mask),
        model(vec![Ok(AiMessage::new(format!("mail {EMAIL}")))]),
    );
    let events = events(&agent).await.unwrap();
    assert_eq!(texts(&events).concat(), "");
    assert_eq!(finished(&events), ["mail alice@****.com"]);
}

#[tokio::test]
async fn tool_events_and_state_snapshots_are_redacted() {
    let call = ContentBlock::ToolCall(ToolCall {
        extras: Default::default(),
        id: "1".into(),
        name: "echo".into(),
        args: json!({ "text": format!("to {EMAIL}") }),
    });
    let replies = vec![
        Ok(AiMessage { content: vec![call], ..AiMessage::default() }),
        Ok(AiMessage::new("done")),
    ];
    let pii = Pii::new(PiiKind::Email, PiiStrategy::Redact).unwrap().apply_to_tool_results(true);
    let agent = redacting(pii, model(replies));
    let events = events(&agent).await.unwrap();
    assert!(events.iter().all(|event| !event.to_json().to_string().contains(EMAIL)), "{events:#?}");
    let tools: Vec<&serde_json::Value> =
        events.iter().filter(|e| e.method == "tools").map(|e| &e.data).collect();
    assert_eq!(tools[0]["event"], "tool-started");
    assert_eq!(tools[0]["input"], json!({ "text": "to [REDACTED_EMAIL]" }));
    let ended = tools.iter().find(|tool| tool["event"] == "tool-finished").unwrap();
    assert_eq!(ended["output"]["content"], "to [REDACTED_EMAIL]");
    assert!(events.iter().any(|event| event.method == "values"));
}

#[tokio::test]
async fn blocking_fails_the_stream() {
    let agent = redacting(
        output_pii(PiiStrategy::Block),
        model(vec![Ok(AiMessage::new(format!("mail {EMAIL}")))]),
    );
    let error = events(&agent).await.unwrap_err();
    assert!(error.to_string().contains("Detected 1 instance(s) of email"), "{error}");
    let run = start(&redacting(
        output_pii(PiiStrategy::Block),
        model(vec![Ok(AiMessage::new(format!("mail {EMAIL}")))]),
    ));
    assert!(run.output().await.is_err());
}

#[tokio::test]
async fn only_input_checks_install_no_transformer() {
    let pii = Pii::new(PiiKind::Email, PiiStrategy::Redact).unwrap();
    let agent = redacting(pii, model(vec![Ok(AiMessage::new(format!("mail {EMAIL}")))]));
    let events = events(&agent).await.unwrap();
    assert_eq!(texts(&events).concat(), format!("mail {EMAIL}"));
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

fn streamed(events: &[StreamEvent]) -> String {
    let chunks = events.iter().filter(|event| event.event == EventType::OnChatModelStream);
    let chunks = chunks.filter_map(|event| event.data.chunk.clone());
    chunks.map(|chunk| serde_json::from_value::<AiMessageChunk>(chunk).unwrap().text()).collect()
}

#[tokio::test]
async fn only_v3_streams_are_redacted() {
    let reply = long_reply();
    let agent = redacting(output_pii(PiiStrategy::Redact), model(vec![Ok(AiMessage::new(&reply))]));
    // Python's `astream_events(version="v2")`.
    let recorder = Arc::new(Recorder::default());
    let config = RunConfig::default().with_callback(recorder.clone());
    let input = Agent::input(vec![Message::human("hi")]);
    let events: Vec<StreamEvent> =
        agent.stream_events(input, &config).map(Result::unwrap).collect().await;
    assert_eq!(streamed(&events), reply);
    assert_eq!(streamed(&recorder.0.lock().unwrap()), reply);
    // Python's `stream`.
    let agent = redacting(output_pii(PiiStrategy::Redact), model(vec![Ok(AiMessage::new(&reply))]));
    let input = Agent::input(vec![Message::human("hi")]);
    let items: Vec<_> =
        agent.stream(input, &RunConfig::default(), &[StreamMode::Messages]).collect().await;
    let chunks: String = items
        .into_iter()
        .filter_map(|item| match item.unwrap() {
            StreamItem::Event(Event {
                kind: EventKind::Message { message: StreamMessage::Chunk(chunk), .. },
                ..
            }) => Some(chunk.text()),
            _ => None,
        })
        .collect();
    assert_eq!(chunks, reply);
}

/// Hides every state snapshot's text, before LangGraph's projections.
struct Blank;

impl langgraph::StreamTransformer for Blank {
    fn before_builtins(&self) -> bool {
        true
    }

    fn init(&mut self) -> Vec<(String, langgraph::Projection)> {
        Vec::new()
    }

    fn process(&mut self, event: &mut ProtocolEvent) -> Result<bool> {
        if event.method == "values" {
            event.data = json!("hidden");
        }
        Ok(true)
    }
}

#[tokio::test]
async fn the_output_is_the_run_s_own_but_the_snapshots_are_transformed() {
    let blank: langgraph::StreamTransformerFactory =
        Arc::new(|_: &[String]| Box::new(Blank) as Box<dyn langgraph::StreamTransformer>);
    let agent = Agent::builder(model(vec![Ok(AiMessage::new("hello"))]))
        .transformer(blank)
        .build()
        .unwrap();
    let run = start(&agent);
    // Python's `run.values`.
    let values: Vec<serde_json::Value> =
        run.values().unwrap().subscribe().unwrap().map(Result::unwrap).collect().await;
    assert!(!values.is_empty() && values.iter().all(|state| *state == json!("hidden")));
    // Python's `run.output` is what the graph streamed, before transformers.
    let output = run.output().await.unwrap().unwrap();
    assert_eq!(output["messages"][1]["content"][0]["text"], "hello", "{output}");
    // The typed state, for `AgentOutcome`.
    let done = run.result().await.unwrap().unwrap();
    let outcome = AgentOutcome::from(RunOutput { state: done.state, status: Status::Done });
    assert_eq!(outcome.text(), "hello");
    assert_eq!(outcome.finish, Finish::Completed);
}

#[tokio::test]
async fn an_agent_inside_another_streams_through_the_outer_one_s_transformers() {
    // The inner agent redacts, the outer one does not: as in Python, only the
    // transformers of the outermost graph apply.
    let ask = || {
        let inner = redacting(
            output_pii(PiiStrategy::Redact),
            model(vec![Ok(AiMessage::new(format!("mail {EMAIL}")))]),
        );
        agent_as_tool("helper", "Helps.", inner).unwrap()
    };
    let replies = || {
        let call = ContentBlock::ToolCall(ToolCall {
            extras: Default::default(),
            id: "1".into(),
            name: "helper".into(),
            args: json!({ "task": "go" }),
        });
        vec![
            Ok(AiMessage { content: vec![call], ..AiMessage::default() }),
            Ok(AiMessage::new("ok")),
        ]
    };
    let plain = Agent::builder(model(replies())).agent_tool(ask()).build().unwrap();
    let seen = events(&plain).await.unwrap();
    assert!(texts(&seen).concat().contains(EMAIL), "{seen:#?}");
    assert!(seen.iter().any(|event| event.method == "messages" && !event.namespace.is_empty()));
    // With the transformer on the outer agent, the inner one's text is redacted.
    let outer = Agent::builder(model(replies()))
        .agent_tool(ask())
        .middleware(output_pii(PiiStrategy::Redact))
        .build()
        .unwrap();
    let seen = events(&outer).await.unwrap();
    assert!(seen.iter().any(|event| !event.namespace.is_empty()));
    let texts = finished(&seen).concat();
    assert!(!texts.contains(EMAIL) && texts.contains("[REDACTED_EMAIL]"), "{texts}");
}
