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
use langgraph::{Event, EventKind, RunConfig, RunOutput, Status, StreamItem, StreamMode};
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

/// The events of a v3 stream, and its output.
async fn run(agent: &Agent) -> Result<(Vec<Event>, Option<AgentState>)> {
    let input = Agent::input(vec![Message::human("hi")]);
    let mut stream = agent.stream_events_v3(input, &RunConfig::default(), &[]);
    let (mut events, mut output) = (Vec::new(), None);
    while let Some(item) = stream.next().await {
        match item? {
            StreamItem::Event(event) => events.push(event),
            StreamItem::Output(done) => output = Some(done.state),
        }
    }
    Ok((events, output))
}

async fn events(agent: &Agent) -> Result<Vec<Event>> {
    Ok(run(agent).await?.0)
}

fn texts(events: &[Event]) -> Vec<String> {
    let chunks = events.iter().filter_map(|event| match &event.kind {
        EventKind::Message(chunk) => Some(chunk),
        _ => None,
    });
    chunks.map(AiMessageChunk::text).collect()
}

#[tokio::test]
async fn streamed_text_is_redacted_even_when_split_across_chunks() {
    let reply = long_reply();
    let agent = redacting(output_pii(PiiStrategy::Redact), model(vec![Ok(AiMessage::new(&reply))]));
    let events = events(&agent).await.unwrap();
    let texts = texts(&events);
    // The ends of nodes were seen, but are not passed on, as in Python.
    assert!(events.iter().all(|event| !matches!(event.kind, EventKind::Ended)));
    assert!(texts.iter().all(|text| !text.contains('@')), "{texts:?}");
    assert_eq!(texts.concat(), reply.replace(EMAIL, "[REDACTED_EMAIL]"));
    // Text further back than the lookback streams before the call ends, and
    // the last 128 characters come out together at the end.
    let first = texts.iter().position(|text| !text.is_empty()).unwrap();
    assert!(first < texts.len() - 1, "{texts:?}");
    assert_eq!(texts.last().unwrap().chars().count(), 128);
}

#[tokio::test]
async fn short_replies_come_out_whole_at_the_end_of_the_call() {
    let agent = redacting(
        output_pii(PiiStrategy::Mask),
        model(vec![Ok(AiMessage::new(format!("mail {EMAIL}")))]),
    );
    let events = events(&agent).await.unwrap();
    let texts = texts(&events);
    assert_eq!(texts.concat(), "mail alice@****.com");
    assert_eq!(texts.last().unwrap(), "mail alice@****.com");
    // The held-back text comes before the state after the model's step.
    let last_text = events.iter().rposition(|e| matches!(e.kind, EventKind::Message(_)));
    let last_state = events.iter().rposition(|e| matches!(e.kind, EventKind::State(_)));
    assert!(last_text.unwrap() < last_state.unwrap());
}

#[tokio::test]
async fn tool_events_and_state_snapshots_are_redacted() {
    let call = ContentBlock::ToolCall(ToolCall {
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
    assert!(events.iter().all(|event| !format!("{event:?}").contains(EMAIL)), "{events:#?}");
    let started = events.iter().find_map(|event| match &event.kind {
        EventKind::ToolStarted(call) => Some(call.args.clone()),
        _ => None,
    });
    assert_eq!(started.unwrap(), json!({ "text": "to [REDACTED_EMAIL]" }));
    let ended = events.iter().find_map(|event| match &event.kind {
        EventKind::ToolEnded(result) => Some(result.content.clone()),
        _ => None,
    });
    assert_eq!(ended.unwrap(), "to [REDACTED_EMAIL]");
    assert!(events.iter().any(|event| matches!(event.kind, EventKind::State(_))));
}

#[tokio::test]
async fn blocking_fails_the_stream() {
    let agent = redacting(
        output_pii(PiiStrategy::Block),
        model(vec![Ok(AiMessage::new(format!("mail {EMAIL}")))]),
    );
    let error = events(&agent).await.unwrap_err();
    assert!(error.to_string().contains("Detected 1 instance(s) of email"), "{error}");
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
    let events: Vec<Event> = items
        .into_iter()
        .filter_map(|item| match item.unwrap() {
            StreamItem::Event(event) => Some(event),
            StreamItem::Output(_) => None,
        })
        .collect();
    assert_eq!(texts(&events).concat(), reply);
}

/// Hides every state snapshot's text.
struct Blank;

impl langgraph::StreamTransformer for Blank {
    fn event(&mut self, mut event: Event) -> Result<Vec<Event>> {
        if let EventKind::State(state) = &mut event.kind {
            *state = json!("hidden");
        }
        Ok(vec![event])
    }
}

#[tokio::test]
async fn the_output_is_the_run_s_own_but_the_snapshots_are_transformed() {
    let blank: langgraph::StreamTransformerFactory = Arc::new(|| Box::new(Blank));
    let agent = Agent::builder(model(vec![Ok(AiMessage::new("hello"))]))
        .transformer(blank)
        .build()
        .unwrap();
    let (events, output) = run(&agent).await.unwrap();
    // Python's `run.output`, which `AgentOutcome` needs as the run left it.
    let outcome = AgentOutcome::from(RunOutput { state: output.unwrap(), status: Status::Done });
    assert_eq!(outcome.text(), "hello");
    assert_eq!(outcome.finish, Finish::Completed);
    // Python's `run.values`.
    let states: Vec<&serde_json::Value> = events
        .iter()
        .filter_map(|event| match &event.kind {
            EventKind::State(state) => Some(state),
            _ => None,
        })
        .collect();
    assert!(!states.is_empty() && states.iter().all(|state| **state == json!("hidden")));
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
    // With the transformer on the outer agent, the inner one's text is redacted.
    let outer = Agent::builder(model(replies()))
        .agent_tool(ask())
        .middleware(output_pii(PiiStrategy::Redact))
        .build()
        .unwrap();
    let seen = events(&outer).await.unwrap();
    assert!(seen.iter().any(|event| !event.namespace.is_empty()));
    let texts = texts(&seen).concat();
    assert!(!texts.contains(EMAIL) && texts.contains("[REDACTED_EMAIL]"), "{texts}");
}
